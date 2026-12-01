"""3-D exports of an aligned stack for downstream tools: ion volumes (OME-TIFF) and point clouds (CSV / PLY).

Nothing is interpolated between sections: a volume has one plane per section, and the
(possibly uneven) physical position of each plane is written next to it.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Callable

import numpy as np

from . import __version__
from .features import rasterize_values, spot_pixels
from .pipeline import StackResult
from .register import warp_field

Progress = Callable[[float, str], None]


def stack_z(res: StackResult) -> np.ndarray:
    """Section positions in x/y coordinate units."""
    return res.z * res.cfg.z_spacing


def resolve_channels(store, queries=(), top: int = 0) -> list[int]:
    idx = []
    for q in queries:
        j = store.find(str(q))
        if j is None:
            raise ValueError(f"找不到特征：{q}")
        if j not in idx:
            idx.append(j)
    for j in store.top_variable(top) if top > 0 else []:
        if j not in idx:
            idx.append(j)
    return idx


def pca_colors(res: StackResult) -> list[np.ndarray]:
    out = []
    for img in res.images:
        r, c = spot_pixels(img)
        out.append(img.rgb[r, c])
    return out


def write_points_csv(path, res: StackResult, channels: dict, progress: Progress | None = None):
    import pandas as pd

    progress = progress or (lambda f, m: None)
    z = stack_z(res)
    with open(path, "w", newline="", encoding="utf-8") as f:
        for i in range(len(res)):
            progress(i / len(res), f"写出点云 CSV：切片 {i + 1}/{len(res)}")
            xy = res.aligned_coords(i)
            df = pd.DataFrame({"section": np.int32(i), "x": xy[:, 0], "y": xy[:, 1], "z": z[i]})
            for name, values in channels.items():
                df[name] = values[i]
            df.to_csv(f, header=i == 0, index=False, float_format="%.6g")


def write_ply(path, res: StackResult, colors: list[np.ndarray]):
    z = stack_z(res)
    parts = []
    for i in range(len(res)):
        xy = res.aligned_coords(i)
        v = np.empty(len(xy), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                     ("red", "u1"), ("green", "u1"), ("blue", "u1")])
        v["x"], v["y"], v["z"] = xy[:, 0], xy[:, 1], z[i]
        rgb = np.asarray(colors[i], np.uint8)
        v["red"], v["green"], v["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        parts.append(v)
    verts = np.concatenate(parts)
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"comment StackReg {__version__}: aligned spots, z = section position x z_spacing\n"
              f"element vertex {len(verts)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(verts.tobytes())


def write_volume(path, res: StackResult, channels: dict, progress: Progress | None = None):
    """(C, Z, Y, X) float32 OME-TIFF on the reference canvas, one plane per section."""
    import tifffile

    progress = progress or (lambda f, m: None)
    names = list(channels)
    n, L = len(res), res.canvas
    vol = np.zeros((len(names), n, L, L), np.float32)
    for i in range(n):
        progress(i / n, f"生成体数据：切片 {i + 1}/{n}")
        al = res.alignments[i]
        mask = res.aligned(i)[1]
        for c, name in enumerate(names):
            vol[c, i] = warp_field(rasterize_values(res.images[i], channels[name][i]), al.A, al.flow) * mask
    b = float(res.fs.bin_size)
    z = stack_z(res)
    dz = float(np.median(np.abs(np.diff(z)))) if n > 1 else 1.0
    tifffile.imwrite(path, vol, ome=True, photometric="minisblack",
                     metadata={"axes": "CZYX", "Channel": {"Name": names},
                               "PhysicalSizeX": b, "PhysicalSizeY": b, "PhysicalSizeZ": dz or 1.0})

    P = res.images[res.reference].pix2coord
    side = Path(str(path).replace(".ome.tif", "") + "_planes.csv")
    with open(side, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["plane", "section", "file", "z"])
        for i, img in enumerate(res.images):
            w.writerow([i, i, img.path.name, f"{z[i]:.6g}"])
    info = {
        "software": f"StackReg {__version__}",
        "axes": "CZYX", "channels": names,
        "pixel_to_coordinate": "x = origin_x + col * pixel_size, y = origin_y + row * pixel_size",
        "origin_x": float(P[0, 2]), "origin_y": float(P[1, 2]), "pixel_size": b,
        "z": [float(v) for v in z], "z_spacing": res.cfg.z_spacing,
        "note": "one plane per section; planes may be unevenly spaced, see z",
        "values": "log1p of total-count normalised intensity (x1e4); 0 outside tissue",
    }
    Path(str(side).replace("_planes.csv", "_info.json")).write_text(json.dumps(info, ensure_ascii=False, indent=2),
                                                                   encoding="utf-8")


def export_3d(res: StackResult, outdir, store=None, ion_queries=(), top: int = 0, volume=True, points_csv=True,
              ply=True, colors=None, progress: Progress | None = None) -> list[Path]:
    progress = progress or (lambda f, m: None)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    channels = {}
    if store is not None and (ion_queries or top):
        for j in resolve_channels(store, ion_queries, top):
            channels[str(store.var_names[j])] = store.values(j)
    written = []
    if volume:
        if not channels:
            raise ValueError("导出体数据需要至少选择一个离子/特征")
        p = outdir / "ion_volume.ome.tif"
        write_volume(p, res, channels, lambda f, m: progress(0.6 * f, m))
        written.append(p)
    if points_csv:
        p = outdir / "points.csv"
        write_points_csv(p, res, channels, lambda f, m: progress(0.6 + 0.3 * f, m))
        written.append(p)
    if ply:
        p = outdir / "points.ply"
        progress(0.9, "写出 PLY 点云…")
        write_ply(p, res, colors if colors is not None else pca_colors(res))
        written.append(p)
    progress(1.0, f"3D 数据已导出到 {outdir}")
    return written
