from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import __version__, qc
from .pipeline import StackResult
from .project import save_project

Progress = Callable[[float, str], None]


def decompose(M: np.ndarray) -> dict:
    """Split the 2-D linear map of a 3x3 matrix into flip, rotation, scale and shear."""
    L = M[:2, :2].copy()
    flip = bool(np.linalg.det(L) < 0)
    if flip:
        L = L @ np.diag([-1.0, 1.0])
    angle = np.arctan2(L[1, 0], L[0, 0])
    c, s = np.cos(angle), np.sin(angle)
    U = np.array([[c, s], [-s, c]]) @ L
    sx, sy = U[0, 0], U[1, 1]
    return {"rotation_deg": float(np.degrees(angle)), "flip": flip, "scale_x": float(sx), "scale_y": float(sy),
            "shear": float(U[0, 1] / sy) if sy else 0.0, "tx": float(M[0, 2]), "ty": float(M[1, 2])}


def slice_records(res: StackResult) -> list[dict]:
    recs = []
    excluded = res.excluded
    for i, (img, al) in enumerate(zip(res.images, res.alignments)):
        M = res.matrix(i)
        recs.append({
            "index": i, "name": img.name, "file": img.path.name, "path": str(img.path),
            "reference": i == res.reference, "z": float(res.z[i]), "z_source": res.z_source[i],
            **decompose(M), "score": None if np.isnan(al.score) else round(float(al.score), 4),
            "targets": al.targets, "nonrigid": al.flow is not None, "manual": al.manual,
            "damaged": i in res.damaged, "excluded": i in excluded,
            "matrix": np.round(M, 8).tolist(),
        })
    return recs


def write_transforms(res: StackResult, outdir: Path, metrics: list[dict]):
    recs = slice_records(res)
    meta = {
        "software": f"StackReg {__version__}",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "description": "matrix maps original spatial coordinates (x, y, 1) to aligned coordinates "
                       "in the frame of the reference section; z is the section position "
                       "(multiply by z_spacing for x/y coordinate units)",
        "reference": {"index": res.reference, "name": res.images[res.reference].name},
        "bin_size": res.fs.bin_size,
        "z_spacing": res.cfg.z_spacing,
        "config": res.cfg.to_dict(),
        "sections": recs,
        "pair_metrics": metrics,
    }
    (outdir / "transforms.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    cols = ["index", "name", "file", "reference", "z", "z_source", "rotation_deg", "flip", "tx", "ty", "scale_x",
            "scale_y", "shear", "score", "nonrigid", "manual", "damaged", "excluded"]
    with open(outdir / "transforms.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(cols + ["m00", "m01", "m02", "m10", "m11", "m12"])
        for r in recs:
            m = r["matrix"]
            w.writerow([r[c] for c in cols] + m[0] + m[1])

    if metrics:
        with open(outdir / "pair_metrics.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(metrics[0].keys()))
            w.writeheader()
            w.writerows(metrics)


def write_aligned_h5ad(res: StackResult, outdir: Path, key: str = "spatial_aligned", progress: Progress | None = None):
    import anndata as ad

    progress = progress or (lambda f, m: None)
    outdir.mkdir(parents=True, exist_ok=True)
    n = len(res)
    for i, img in enumerate(res.images):
        progress(i / n, f"写出配准后的 h5ad {i + 1}/{n}: {img.path.name}")
        a = ad.read_h5ad(img.path)
        xy = res.aligned_coords(i)
        z = float(res.z[i]) * res.cfg.z_spacing
        a.obsm[key] = xy
        a.obsm[f"{key}_3d"] = np.c_[xy, np.full(len(xy), z)]
        a.obs["stackreg_section"] = np.int32(i)
        a.obs["stackreg_z"] = z
        a.uns["stackreg"] = {
            "section_index": i,
            "reference_index": res.reference,
            "reference_name": res.images[res.reference].name,
            "matrix": res.matrix(i),
            "nonrigid": res.alignments[i].flow is not None,
            "z_position": float(res.z[i]),
            "z_spacing": res.cfg.z_spacing,
            "input_spatial_key": res.cfg.spatial_key,
            "output_spatial_key": key,
            "software": f"StackReg {__version__}",
        }
        a.write_h5ad(outdir / img.path.name)
    progress(1.0, f"已写出 {n} 个 h5ad 文件到 {outdir}")


def write_qc(res: StackResult, outdir: Path, metrics: list[dict]):
    qdir = outdir / "qc"
    (qdir / "pairs").mkdir(parents=True, exist_ok=True)
    n = len(res)
    labels = [f"{i} {img.name}" if len(img.name) < 18 else str(i) for i, img in enumerate(res.images)]
    B = [res.before(i) for i in range(n)]
    A = [res.aligned(i) for i in range(n)]
    after = [qc.on_background(rgb, m) for _, m, rgb in A]
    qc.imwrite(qdir / "overview_before.png", qc.montage([qc.on_background(rgb, m) for _, m, rgb in B], labels))
    qc.imwrite(qdir / "overview_after.png", qc.montage(after, labels))

    for i in range(n - 1):
        img = qc.side_by_side([qc.overlay(B[i], B[i + 1]), qc.overlay(A[i], A[i + 1])],
                              [f"before {i}-{i + 1}", f"after {i}-{i + 1}"])
        qc.imwrite(qdir / "pairs" / f"pair_{i:03d}_{i + 1:03d}.png", img)

    L = res.canvas
    views = []
    for axis in (0, 1):
        for S in (B, A):
            views.append(qc.reslice([s[2] for s in S], [s[1] for s in S], L // 2, axis))
    qc.imwrite(qdir / "reslice.png", qc.montage(views, ["before (row)", "after (row)", "before (col)", "after (col)"],
                                                ncols=2, scale=2))
    _plot_metrics(metrics, qdir / "metrics.png")

    import tifffile
    tifffile.imwrite(outdir / "aligned_stack.tif", np.stack(after), photometric="rgb")


def _plot_metrics(metrics, path):
    if not metrics:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [f"{m['from']}-{m['to']}" for m in metrics]
    fig, axes = plt.subplots(2, 1, figsize=(max(8, len(x) * 0.35), 6), sharex=True)
    for ax, key, title in zip(axes, ("dice", "corr"), ("tissue overlap (Dice)", "molecular correlation")):
        ax.plot(x, [m[f"{key}_before"] for m in metrics], "o-", color="#999999", label="before")
        ax.plot(x, [m[f"{key}_after"] for m in metrics], "o-", color="#d62728", label="after")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower left")
    axes[1].tick_params(axis="x", rotation=90)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def export_result(res: StackResult, outdir, write_h5ad: bool = True, key: str = "spatial_aligned",
                  write_report: bool = True, progress: Progress | None = None) -> Path:
    progress = progress or (lambda f, m: None)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    progress(0.0, "计算配准质量指标…")
    metrics = res.pair_metrics()
    write_transforms(res, outdir, metrics)
    save_project(outdir / "project.stackreg", res)
    if write_report:
        progress(0.1, "生成质控图…")
        write_qc(res, outdir, metrics)
    if write_h5ad:
        write_aligned_h5ad(res, outdir / "aligned_h5ad", key, lambda f, m: progress(0.25 + 0.75 * f, m))
    progress(1.0, f"结果已保存到 {outdir}")
    return outdir
