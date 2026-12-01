"""Project files (feature maps + alignment state) and the on-disk feature cache."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable

import h5py
import numpy as np

from . import __version__
from .config import AlignConfig
from .features import FeatureStack, SliceImage, build_features, preview_rgb
from .io import cache_dir, files_digest
from .pipeline import SliceAlignment, StackResult, stack_positions

PROJECT_SUFFIX = ".stackreg"
FORMAT_VERSION = 1
FEATURE_CACHE_VERSION = 1
Progress = Callable[[float, str], None]


def _json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def _strings(group, name, values):
    group.create_dataset(name, data=np.array(list(values), dtype=object), dtype=h5py.string_dtype())


# ---------------------------------------------------------------- features

def _write_features(g: h5py.Group, fs: FeatureStack, base: Path | None = None):
    g.attrs["n_sections"] = len(fs)
    g.attrs["bin_size"] = fs.bin_size
    g["weights"] = fs.weights
    g["explained_variance"] = fs.explained_variance
    _strings(g, "var_names", fs.var_names)
    for img in fs.images:
        s = g.create_group(f"s{img.index}")
        s.attrs["name"] = img.name
        s.attrs["path"] = str(Path(img.path).resolve())
        if base is not None:
            try:
                s.attrs["relpath"] = os.path.relpath(Path(img.path).resolve(), base)
            except ValueError:  # different drive
                pass
        s["coords"] = img.coords
        s["pix2coord"] = img.pix2coord
        s.create_dataset("feat", data=img.feat, compression="lzf", chunks=(1,) + img.feat.shape[1:])
        s.create_dataset("mask", data=img.mask.astype(np.uint8), compression="lzf")


def _read_features(g: h5py.Group, base: Path | None = None) -> FeatureStack:
    images = []
    for k in range(int(g.attrs["n_sections"])):
        s = g[f"s{k}"]
        path = Path(s.attrs["path"])
        if not path.exists() and base is not None and "relpath" in s.attrs:
            alt = (base / s.attrs["relpath"]).resolve()
            path = alt if alt.exists() else path
        feat = s["feat"][:]
        mask = s["mask"][:].astype(np.float32)
        images.append(SliceImage(k, str(s.attrs["name"]), path, s["coords"][:], s["pix2coord"][:], feat, mask,
                                 preview_rgb(feat, mask)))
    return FeatureStack(images, g["weights"][:], g["explained_variance"][:], g["var_names"].asstr()[:],
                        float(g.attrs["bin_size"]))


def feature_cache_key(paths, cfg: AlignConfig) -> str:
    return files_digest(paths, f"v{FEATURE_CACHE_VERSION}", cfg.spatial_key, cfg.n_components,
                        cfg.max_features, cfg.max_pca_samples, cfg.bin_size, cfg.seed)


def load_or_build_features(paths, cfg: AlignConfig, progress: Progress | None = None,
                           folder=None) -> FeatureStack:
    """`build_features` with an on-disk cache keyed by the input files and the feature settings."""
    progress = progress or (lambda f, m: None)
    paths = [Path(p) for p in paths]
    folder = Path(folder) if folder else cache_dir()
    path = folder / f"features_{feature_cache_key(paths, cfg)}.h5"
    if path.exists():
        try:
            with h5py.File(path, "r") as f:
                fs = _read_features(f["features"])
            if len(fs) == len(paths):
                progress(1.0, f"已载入缓存的特征图（{len(fs)} 张切片）")
                return fs
        except (OSError, KeyError):
            pass
    fs = build_features(paths, cfg, progress)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with h5py.File(tmp, "w") as f:
            _write_features(f.create_group("features"), fs)
        os.replace(tmp, path)
    except OSError as e:
        progress(1.0, f"特征图缓存写入失败（不影响结果）：{e}")
    return fs


# ---------------------------------------------------------------- projects

def save_project(path, res: StackResult) -> Path:
    path = Path(path)
    if path.suffix.lower() != PROJECT_SUFFIX:
        path = path.with_name(path.name + PROJECT_SUFFIX)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with h5py.File(tmp, "w") as f:
        f.attrs["format"] = "stackreg-project"
        f.attrs["version"] = FORMAT_VERSION
        f.attrs["software"] = f"StackReg {__version__}"
        f.attrs["config"] = _json(res.cfg.to_dict())
        f.attrs["reference"] = res.reference
        f.attrs["z_source"] = _json(res.z_source)
        f.attrs["damaged"] = _json(sorted(res.damaged))
        f["z"] = res.z
        _write_features(f.create_group("features"), res.fs, path.parent.resolve())
        g = f.create_group("alignments")
        for al in res.alignments:
            a = g.create_group(str(al.index))
            a["A"] = al.A
            a.attrs["params"] = _json(al.params)
            a.attrs["score"] = al.score
            a.attrs["targets"] = _json(al.targets)
            a.attrs["manual"] = al.manual
            if al.flow is not None:
                a.create_dataset("flow", data=al.flow.astype(np.float32), compression="lzf")
    os.replace(tmp, path)
    return path


def load_project(path) -> StackResult:
    path = Path(path)
    with h5py.File(path, "r") as f:
        if f.attrs.get("format") != "stackreg-project":
            raise ValueError(f"{path.name} 不是 StackReg 工程文件")
        cfg = AlignConfig.from_dict(json.loads(f.attrs["config"]))
        fs = _read_features(f["features"], path.parent.resolve())
        alignments = []
        for k in range(len(fs)):
            a = f["alignments"][str(k)]
            alignments.append(SliceAlignment(
                k, a["A"][:], json.loads(a.attrs["params"]), float(a.attrs["score"]),
                json.loads(a.attrs["targets"]), a["flow"][:] if "flow" in a else None, bool(a.attrs["manual"])))
        return StackResult(fs, alignments, int(f.attrs["reference"]), cfg, f["z"][:],
                           json.loads(f.attrs["z_source"]), json.loads(f.attrs["damaged"]))


def read_transforms(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def import_transforms(meta: dict, fs: FeatureStack) -> StackResult:
    """Rebuild a result from an exported transforms.json (linear transforms only) on matching features."""
    by_name = {img.path.name: img.index for img in fs.images}
    secs = meta["sections"]
    missing = [s["file"] for s in secs if s["file"] not in by_name]
    if missing or len(secs) != len(fs):
        raise ValueError("transforms.json 中的切片与当前输入文件夹不一致："
                         + (", ".join(missing[:5]) if missing else f"{len(secs)} vs {len(fs)} 张"))
    cfg = AlignConfig.from_dict(meta.get("config", {}))
    ref = by_name[next(s["file"] for s in secs if s["reference"])]
    P_ref = fs.images[ref].pix2coord
    alignments: list = [None] * len(fs)
    z = np.zeros(len(fs))
    for s in secs:
        k = by_name[s["file"]]
        M = np.array(s["matrix"], float)
        A = np.linalg.inv(P_ref) @ M @ fs.images[k].pix2coord
        score = s.get("score")
        alignments[k] = SliceAlignment(k, A, {"angle": s["rotation_deg"], "tx": s["tx"], "ty": s["ty"],
                                              "flip": s["flip"]},
                                       float("nan") if score is None else float(score), s.get("targets", []),
                                       manual=bool(s.get("manual")))
        z[k] = s.get("z", k)
    if not all("z" in s for s in secs):
        z, z_source = stack_positions(fs, cfg)
    else:
        z_source = [s.get("z_source", "manual") for s in sorted(secs, key=lambda s: by_name[s["file"]])]
    damaged = [by_name[s["file"]] for s in secs if s.get("damaged")]
    return StackResult(fs, alignments, ref, cfg, z, z_source, damaged)
