from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import scipy.sparse as sp
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .config import AlignConfig
from .io import read_matrix, read_var_names, slice_name

TARGET_SUM = 1e4
Progress = Callable[[float, str], None]


@dataclass
class SliceImage:
    index: int
    name: str
    path: Path
    coords: np.ndarray      # (n, 2) original spatial coordinates
    pix2coord: np.ndarray   # (3, 3) homogeneous map: canvas pixel (col, row) -> coordinates
    feat: np.ndarray        # (C, L, L) per-section z-scored PCA channels, 0 outside tissue
    mask: np.ndarray        # (L, L) tissue mask in {0, 1}
    rgb: np.ndarray         # (L, L, 3) uint8 preview from the first three channels

    @property
    def canvas(self) -> int:
        return self.mask.shape[0]


@dataclass
class FeatureStack:
    images: list[SliceImage]
    weights: np.ndarray             # (C,) channel weights summing to 1
    explained_variance: np.ndarray  # (C,) PCA explained variance ratio
    var_names: np.ndarray           # variables entering the PCA
    bin_size: float

    def __len__(self):
        return len(self.images)


def _log_normalize(X: sp.csr_matrix) -> sp.csr_matrix:
    if X.nnz and X.data.min() < 0:
        return X.astype(np.float32)
    tot = np.asarray(X.sum(axis=1)).ravel()
    tot[tot <= 0] = 1.0
    Xn = (sp.diags((TARGET_SUM / tot).astype(np.float32)) @ X).tocsr()
    Xn.data = np.log1p(Xn.data)
    return Xn


def _col_stats(X: sp.csr_matrix):
    mu = np.asarray(X.mean(axis=0)).ravel()
    sq = np.asarray(X.multiply(X).mean(axis=0)).ravel()
    return mu, np.sqrt(np.maximum(sq - mu**2, 0.0))


def _shared_vars(paths) -> list[str]:
    shared = None
    for p in paths:
        names = read_var_names(p)
        if shared is None:
            shared, keep = list(names), set(names)
        else:
            keep &= set(names)
    shared = [v for v in shared if v in keep]
    if not shared:
        raise ValueError("各切片之间没有共同的特征（var_names 没有交集）")
    return shared


def _auto_bin_size(coords: np.ndarray, seed: int) -> float:
    rng = np.random.default_rng(seed)
    pts = coords if len(coords) <= 20000 else coords[rng.choice(len(coords), 20000, replace=False)]
    d, _ = cKDTree(pts).query(pts, k=2)
    nn = d[:, 1]
    nn = nn[nn > 0]
    return float(np.median(nn)) if len(nn) else 1.0


def _rasterize(coords, values, origin, b, L):
    c = np.rint((coords[:, 0] - origin[0]) / b).astype(np.int64)
    r = np.rint((coords[:, 1] - origin[1]) / b).astype(np.int64)
    ok = (c >= 0) & (c < L) & (r >= 0) & (r < L)
    flat = r[ok] * L + c[ok]
    cnt = np.bincount(flat, minlength=L * L).reshape(L, L).astype(np.float32)
    img = np.stack(
        [np.bincount(flat, weights=values[ok, j], minlength=L * L) for j in range(values.shape[1])]
    ).reshape(-1, L, L).astype(np.float32)
    filled = cnt > 0
    img[:, filled] /= cnt[filled]
    # bridge sampling gaps (e.g. hexagonal spot layouts) without filling real cavities
    mask = ndi.binary_closing(filled, structure=np.ones((3, 3), bool))
    gap = mask & ~filled
    if gap.any():
        w = ndi.gaussian_filter(filled.astype(np.float32), 1.0)
        for j in range(img.shape[0]):
            num = ndi.gaussian_filter(img[j], 1.0)
            img[j][gap] = num[gap] / np.maximum(w[gap], 1e-6)
    img[:, ~mask] = 0.0
    return img, mask.astype(np.float32)


def _zscore_in_mask(img, mask):
    inside = mask > 0
    for j in range(img.shape[0]):
        v = img[j][inside]
        img[j] = (img[j] - v.mean()) / (v.std() + 1e-6)
    img[:, ~inside] = 0.0
    return img


def spot_pixels(img: SliceImage) -> tuple[np.ndarray, np.ndarray]:
    """(rows, cols) of every spot in the section's own canvas."""
    inv = np.linalg.inv(img.pix2coord)
    p = img.coords @ inv[:2, :2].T + inv[:2, 2]
    L = img.canvas
    return (np.clip(np.rint(p[:, 1]), 0, L - 1).astype(np.int64),
            np.clip(np.rint(p[:, 0]), 0, L - 1).astype(np.int64))


def rasterize_values(img: SliceImage, values: np.ndarray) -> np.ndarray:
    """Per-spot values -> (L, L) image on the section's own canvas (0 outside tissue)."""
    P = img.pix2coord
    out, _ = _rasterize(img.coords, np.asarray(values, np.float64)[:, None], P[:2, 2], P[0, 0], img.canvas)
    return out[0]


def preview_rgb(feat, mask, lim: float = 2.5) -> np.ndarray:
    ch = np.zeros((3,) + mask.shape, np.float32)
    k = min(3, feat.shape[0])
    ch[:k] = feat[:k]
    rgb = np.clip((ch + lim) / (2 * lim), 0, 1) * 255
    rgb = np.moveaxis(rgb, 0, -1).astype(np.uint8)
    rgb[mask <= 0] = 0
    return rgb


def build_features(paths, cfg: AlignConfig, progress: Progress | None = None) -> FeatureStack:
    """Turn every section into a multi-channel image on a common canvas.

    Expression is total-count normalised and log-transformed, standardised per
    section (suppresses section-level batch shifts), and projected onto a PCA
    fitted jointly on all sections, so channels are comparable across the stack.
    """
    from sklearn.decomposition import PCA

    progress = progress or (lambda f, m: None)
    paths = [Path(p) for p in paths]
    n = len(paths)
    rng = np.random.default_rng(cfg.seed)

    progress(0.0, "读取特征名称…")
    shared = _shared_vars(paths)

    per_slice = max(200, cfg.max_pca_samples // n)
    coords_all, stats, samples = [], [], []
    for k, p in enumerate(paths):
        progress(0.45 * k / n, f"读取切片 {k + 1}/{n}: {p.name}")
        coords, X, names = read_matrix(p, cfg.spatial_key)
        cols = _cols_for(names, shared)
        Xl = _log_normalize(X[:, cols])
        stats.append(_col_stats(Xl))
        idx = rng.choice(Xl.shape[0], min(per_slice, Xl.shape[0]), replace=False)
        samples.append(Xl[idx])
        coords_all.append(coords)

    var_mean = np.mean([s[1] ** 2 for s in stats], axis=0)
    sel = np.argsort(var_mean)[::-1][: cfg.max_features]
    sel = np.sort(sel[var_mean[sel] > 0])
    pooled = np.vstack([_standardize(S[:, sel], st, sel) for S, st in zip(samples, stats)])
    n_comp = int(min(cfg.n_components, len(sel), pooled.shape[0] - 1))
    progress(0.47, f"拟合共享 PCA（{pooled.shape[0]} 个像素 × {len(sel)} 个特征）…")
    pca = PCA(n_components=n_comp, svd_solver="randomized", random_state=cfg.seed).fit(pooled)
    del pooled, samples

    b = cfg.bin_size or _auto_bin_size(coords_all[0], cfg.seed)
    radius = max(np.linalg.norm(c - c.mean(0), axis=1).max() for c in coords_all) / b
    L = int(np.ceil(2 * radius * 1.08)) + 8
    L += L % 2

    images = []
    for k, p in enumerate(paths):
        progress(0.5 + 0.5 * k / n, f"生成特征图 {k + 1}/{n}: {p.name}")
        coords, X, names = read_matrix(p, cfg.spatial_key)
        Xl = _log_normalize(X[:, _cols_for(names, shared)])[:, sel]
        pcs = np.vstack([
            pca.transform(_standardize(Xl[i:i + 20000], stats[k], sel))
            for i in range(0, Xl.shape[0], 20000)
        ])
        # centre the tissue, keeping lattice-arranged spots exactly on pixel centres
        cmin = coords.min(0)
        origin = cmin - b * np.round((cmin - (coords.mean(0) - (L - 1) / 2 * b)) / b)
        img, mask = _rasterize(coords, pcs, origin, b, L)
        img = _zscore_in_mask(img, mask)
        pix2coord = np.array([[b, 0, origin[0]], [0, b, origin[1]], [0, 0, 1]], float)
        images.append(SliceImage(k, slice_name(p), p, coords, pix2coord, img, mask, preview_rgb(img, mask)))

    ev = pca.explained_variance_ratio_
    w = np.sqrt(ev)
    progress(1.0, f"特征提取完成：{n} 张切片，画布 {L}×{L}，像素尺寸 {b:g}")
    return FeatureStack(images, (w / w.sum()).astype(np.float32), ev, np.asarray(shared)[sel], b)


def _cols_for(names, shared):
    if len(names) == len(shared) and np.array_equal(names, shared):
        return slice(None)
    pos = {v: i for i, v in enumerate(names)}
    return np.fromiter((pos[v] for v in shared), dtype=np.int64, count=len(shared))


def _standardize(Xs: sp.csr_matrix, stat, sel) -> np.ndarray:
    mu, sd = stat[0][sel], stat[1][sel]
    Z = (Xs.toarray() - mu) / np.where(sd > 0, sd, 1.0)
    return np.clip(Z, -10, 10).astype(np.float32)
