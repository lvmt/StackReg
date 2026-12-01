from __future__ import annotations

import csv
import hashlib
import os
import re
import tempfile
from pathlib import Path

import numpy as np
import scipy.sparse as sp

SUFFIXES = (".h5ad",)


def cache_dir() -> Path:
    return Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()) / "StackReg" / "cache"


def files_digest(paths, *extra) -> str:
    """Short hash identifying a set of input files (path, size, mtime) plus extra settings."""
    h = hashlib.sha1("|".join(map(str, extra)).encode())
    for p in paths:
        st = Path(p).stat()
        h.update(f"|{Path(p).resolve()}|{st.st_size}|{st.st_mtime_ns}".encode())
    return h.hexdigest()[:16]


def _order_key(path: Path):
    m = re.match(r"\s*(\d+)", path.name)
    return (0, int(m.group(1)), path.name) if m else (1, 0, path.name)


def discover_slices(folder) -> list[Path]:
    """Return section files in stack order (leading integer of the file name)."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"文件夹不存在: {folder}")
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES]
    if len(files) < 2:
        raise FileNotFoundError(f"{folder} 中至少需要 2 个 .h5ad 切片文件，实际找到 {len(files)} 个")
    return sorted(files, key=_order_key)


def slice_name(path: Path) -> str:
    name = path.name
    for suf in SUFFIXES:
        if name.lower().endswith(suf):
            return name[: -len(suf)]
    return path.stem


def _trailing_number(name: str) -> int | None:
    body = re.sub(r"^\s*\d+[._\-\s]*", "", name)   # drop the leading stack-order number
    m = re.search(r"(\d+)\D*$", body)
    return int(m.group(1)) if m else None


def _longest_monotonic(items: list[tuple[int, int]]) -> list[int]:
    """Indices of the longest strictly increasing or strictly decreasing run of values (not contiguous)."""
    best: list[int] = []
    for sign in (1, -1):
        n = len(items)
        length, prev = [1] * n, [-1] * n
        for b in range(n):
            for a in range(b):
                if sign * items[a][1] < sign * items[b][1] and length[a] + 1 > length[b]:
                    length[b], prev[b] = length[a] + 1, a
        if n and max(length) > len(best):
            k, run = int(np.argmax(length)), []
            while k >= 0:
                run.append(items[k][0])
                k = prev[k]
            best = run[::-1]
    return best


def infer_z(paths) -> tuple[np.ndarray, list[str]]:
    """Section positions from the last number in each file name (e.g. "3.demo_40" -> 40).

    Numbers that break the monotonic order (e.g. a malformed name) count as missing
    and are interpolated; without enough usable numbers the stack index is used.
    Returns (z, source) with source "file", "interpolated" or "index" per section.
    """
    n = len(paths)
    raw = [_trailing_number(slice_name(Path(p))) for p in paths]
    keep = _longest_monotonic([(i, v) for i, v in enumerate(raw) if v is not None])
    if len(keep) < max(2, (n + 1) // 2):
        return np.arange(n, dtype=float), ["index"] * n
    xs = np.array(keep)
    ys = np.array([raw[i] for i in keep], float)
    step = float(np.median(np.diff(ys) / np.diff(xs)))
    idx = np.arange(n)
    z = np.interp(idx, xs, ys)
    z[idx < xs[0]] = ys[0] - (xs[0] - idx[idx < xs[0]]) * step
    z[idx > xs[-1]] = ys[-1] + (idx[idx > xs[-1]] - xs[-1]) * step
    kept = set(keep)
    return z, ["file" if i in kept else "interpolated" for i in range(n)]


def read_z_table(path, paths) -> np.ndarray:
    """Z positions from a two-column CSV: section index or file name, then z."""
    names = {p.name: i for i, p in enumerate(paths)} | {slice_name(p): i for i, p in enumerate(paths)}
    z = np.full(len(paths), np.nan)
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            key, val = row[0].strip(), row[1].strip()
            try:
                value = float(val)
            except ValueError:
                continue  # header
            i = names.get(key, int(key) if key.isdigit() else None)
            if i is not None and 0 <= i < len(paths):
                z[i] = value
    if np.isnan(z).any():
        missing = [paths[i].name for i in np.flatnonzero(np.isnan(z))]
        raise ValueError(f"Z 位置表缺少以下切片：{', '.join(missing[:5])}{' …' if len(missing) > 5 else ''}")
    return z


def get_coords(adata, spatial_key: str = "spatial") -> np.ndarray:
    if spatial_key in adata.obsm:
        coords = np.asarray(adata.obsm[spatial_key])[:, :2]
    elif {"x", "y"} <= set(adata.obs.columns):
        coords = adata.obs[["x", "y"]].to_numpy()
    else:
        raise KeyError(f"找不到空间坐标: obsm['{spatial_key}'] 或 obs['x'/'y'] 都不存在")
    return np.asarray(coords, dtype=np.float64)


def read_var_names(path: Path) -> np.ndarray:
    import anndata as ad

    a = ad.read_h5ad(path, backed="r")
    try:
        return np.asarray(a.var_names).astype(str)
    finally:
        a.file.close()


def read_matrix(path: Path, spatial_key: str = "spatial"):
    """Return (coords (n, 2), X csr float32, var_names)."""
    import anndata as ad

    a = ad.read_h5ad(path)
    coords = get_coords(a, spatial_key)
    X = a.X
    X = X.tocsr() if sp.issparse(X) else sp.csr_matrix(np.asarray(X))
    return coords, X.astype(np.float32), np.asarray(a.var_names).astype(str)
