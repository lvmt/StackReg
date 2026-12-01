from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import scipy.fft as sfft
from scipy import ndimage as ndi
from scipy.optimize import minimize

from .config import AlignConfig

PARAM_NAMES = {
    "rigid": ("angle", "tx", "ty"),
    "similarity": ("angle", "tx", "ty", "log_s"),
    "affine": ("angle", "tx", "ty", "log_sx", "log_sy", "shear"),
}
PARAM_STEPS = {"angle": 1.0, "tx": 1.0, "ty": 1.0, "log_s": 0.02, "log_sx": 0.02, "log_sy": 0.02, "shear": 0.02}


# ---------------------------------------------------------------- transforms

def _T(tx, ty):
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], float)


def make_matrix(center, angle=0.0, tx=0.0, ty=0.0, flip=False, sx=1.0, sy=1.0, shear=0.0) -> np.ndarray:
    """3x3 map of pixel (col, row): flip, scale, shear and rotate about `center`, then translate."""
    th = np.deg2rad(angle)
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    K = np.array([[1, shear, 0], [0, 1, 0], [0, 0, 1]])
    S = np.diag([sx, sy, 1.0])
    F = np.diag([-1.0 if flip else 1.0, 1.0, 1.0])
    cx, cy = center
    return _T(cx + tx, cy + ty) @ R @ K @ S @ F @ _T(-cx, -cy)


def params_to_matrix(p: dict, center) -> np.ndarray:
    sx = np.exp(p.get("log_sx", p.get("log_s", 0.0)))
    sy = np.exp(p.get("log_sy", p.get("log_s", 0.0)))
    return make_matrix(center, p.get("angle", 0.0), p.get("tx", 0.0), p.get("ty", 0.0),
                       p.get("flip", False), sx, sy, p.get("shear", 0.0))


def matrix_to_params(A: np.ndarray, center) -> dict:
    """Inverse of `params_to_matrix` for rigid (optionally mirrored) maps."""
    L = A[:2, :2]
    flip = bool(np.linalg.det(L) < 0)
    R = L @ np.diag([-1.0, 1.0]) if flip else L
    c = np.asarray(center, float)
    t = A[:2, 2] - c + L @ c
    return {"angle": float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), "tx": float(t[0]), "ty": float(t[1]),
            "flip": flip}


def fit_points(src, dst, allow_flip=False) -> tuple[np.ndarray, float]:
    """Least-squares rigid map (optionally mirrored) taking src points (n, 2) onto dst; returns (A, RMS error)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    ms, md = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((src - ms).T @ (dst - md))
    R = Vt.T @ U.T
    # two points fit a mirror image exactly as well, so a flip needs at least three
    if np.linalg.det(R) < 0 and not (allow_flip and len(src) >= 3):
        R = Vt.T @ np.diag([1.0, -1.0]) @ U.T
    A = np.eye(3)
    A[:2, :2] = R
    A[:2, 2] = md - R @ ms
    rms = float(np.sqrt(((apply_points(A, src) - dst) ** 2).sum(1).mean()))
    return A, rms


def canvas_center(shape) -> tuple[float, float]:
    h, w = shape[-2:]
    return ((w - 1) / 2.0, (h - 1) / 2.0)


def warp(img: np.ndarray, A: np.ndarray, shape=None, nearest=False) -> np.ndarray:
    """Resample `img` ((H, W), (C, H, W) or (H, W, 3) uint8) so that pixel p moves to A @ p."""
    channels_last = img.ndim == 3 and img.dtype == np.uint8
    h, w = shape if shape is not None else (img.shape[:2] if channels_last else img.shape[-2:])
    M = np.ascontiguousarray(A[:2], dtype=np.float64)
    flags = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR

    def one(ch):
        return cv2.warpAffine(np.ascontiguousarray(ch), M, (w, h), flags=flags,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    if img.ndim == 2 or channels_last:
        return one(img)
    return np.stack([one(ch) for ch in img])


def warp_field(img: np.ndarray, A: np.ndarray, u: np.ndarray | None) -> np.ndarray:
    """Like `warp` but followed by a backward displacement field u (2, H, W) = (dx, dy)."""
    if u is None:
        return warp(img, A)
    h, w = u.shape[1:]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    Ai = np.linalg.inv(A)
    x, y = gx + u[0], gy + u[1]
    mx = (Ai[0, 0] * x + Ai[0, 1] * y + Ai[0, 2]).astype(np.float32)
    my = (Ai[1, 0] * x + Ai[1, 1] * y + Ai[1, 2]).astype(np.float32)

    def one(ch):
        return cv2.remap(np.ascontiguousarray(ch), mx, my, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    if img.ndim == 2 or (img.ndim == 3 and img.dtype == np.uint8):
        return one(img)
    return np.stack([one(ch) for ch in img])


def apply_points(A: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ A[:2, :2].T + A[:2, 2]


def invert_field_points(q: np.ndarray, u: np.ndarray, iters: int = 20) -> np.ndarray:
    """Solve x + u(x) = q for points q (n, 2) given a backward field u."""
    x = q.copy()
    for _ in range(iters):
        coords = [x[:, 1], x[:, 0]]
        d = np.stack([ndi.map_coordinates(u[k], coords, order=1, mode="nearest") for k in (0, 1)], 1)
        x = q - d
    return x


# ---------------------------------------------------------------- similarity

@dataclass
class Prepared:
    feat: np.ndarray   # (C, h, w)
    mask: np.ndarray   # (h, w)
    factor: int = 1
    box: tuple = (0, 0, 0, 0)  # (y0, y1, x0, x1) tissue bounding box used when this is the fixed image
    area: float = 0.0

    @property
    def crop_feat(self):
        y0, y1, x0, x1 = self.box
        return self.feat[:, y0:y1, x0:x1]

    @property
    def crop_mask(self):
        y0, y1, x0, x1 = self.box
        return self.mask[y0:y1, x0:x1]


def _blur(a, sigma):
    if sigma <= 0:
        return a
    if a.ndim == 2:
        return cv2.GaussianBlur(a, (0, 0), sigma)
    return np.stack([cv2.GaussianBlur(ch, (0, 0), sigma) for ch in a])


def _downsample(a, factor):
    if factor == 1:
        return a
    h, w = a.shape[-2:]
    size = (w // factor, h // factor)
    if a.ndim == 2:
        return cv2.resize(a, size, interpolation=cv2.INTER_AREA)
    return np.stack([cv2.resize(ch, size, interpolation=cv2.INTER_AREA) for ch in a])


def prepare(feat, mask, factor=1, sigma=1.0) -> Prepared:
    f = _blur(_downsample(feat.astype(np.float32), factor), sigma)
    m = _blur(_downsample(mask.astype(np.float32), factor), sigma)
    ys, xs = np.nonzero(m > 0.01)
    h, w = m.shape
    if len(ys):
        pad = 4
        box = (max(ys.min() - pad, 0), min(ys.max() + pad + 1, h), max(xs.min() - pad, 0), min(xs.max() + pad + 1, w))
    else:
        box = (0, h, 0, w)
    return Prepared(f, m, factor, box, float(m.sum()))


def score_parts(ff, fm, mf, mm, weights, total=None) -> tuple[float, float]:
    """(Dice overlap of tissue masks, weighted Pearson correlation of features inside the overlap).

    `total` overrides the Dice denominator (sum of both mask areas) when the
    images are crops that do not contain all of the moving tissue.
    """
    w = fm * mm
    sw = float(w.sum())
    if sw < 25:
        return 0.0, -1.0
    dice = 2 * sw / ((float(fm.sum() + mm.sum()) if total is None else total) + 1e-9)
    C = ff.shape[0]
    ww = w.ravel() / sw
    a = ff.reshape(C, -1)
    b = mf.reshape(C, -1)
    ma, mb = a @ ww, b @ ww
    aw = a * ww
    cov = (aw * b).sum(1) - ma * mb
    va = (aw * a).sum(1) - ma * ma
    vb = ((b * ww) * b).sum(1) - mb * mb
    r = cov / np.sqrt(np.maximum(va * vb, 1e-12))
    return dice, float(weights @ r)


def combined_score(dice, corr, mask_weight):
    return mask_weight * dice + (1 - mask_weight) * corr


def _score(F: Prepared, M: Prepared, A, weights, mask_weight):
    y0, y1, x0, x1 = F.box
    Ac = _T(-x0, -y0) @ A
    shape = (y1 - y0, x1 - x0)
    total = F.area + abs(np.linalg.det(A[:2, :2])) * M.area
    d, c = score_parts(F.crop_feat, F.crop_mask, warp(M.feat, Ac, shape), warp(M.mask, Ac, shape), weights, total)
    return combined_score(d, c, mask_weight)


# ---------------------------------------------------------------- linear registration

@dataclass
class PairResult:
    A: np.ndarray                 # moving canvas pixel -> fixed canvas pixel
    params: dict
    score: float
    coarse: list = field(default_factory=list)


def coarse_search(F: Prepared, M: Prepared, weights, cfg: AlignConfig, flips=(False,)):
    """Exhaustive rotation search with FFT cross-correlation for the translation."""
    h, w = F.mask.shape
    center = canvas_center(F.mask.shape)
    mw = cfg.mask_weight
    chan_w = np.concatenate([(1 - mw) * np.sqrt(weights), [mw * 3.0]]).astype(np.float32)
    Fst = np.concatenate([F.feat, F.mask[None]]) * chan_w[:, None, None]
    Mst = np.concatenate([M.feat, M.mask[None]])
    P = (sfft.next_fast_len(2 * h, real=True), sfft.next_fast_len(2 * w, real=True))
    Fhat = sfft.rfft2(Fst, s=P, workers=-1)
    yy, xx = np.mgrid[: P[0], : P[1]]
    max_shift = min(h, w) / 2.5
    window = np.hypot(yy - P[0] // 2, xx - P[1] // 2) <= max_shift

    rng = min(abs(cfg.max_rotation), 180.0)
    step = max(cfg.angle_step, 0.25)
    angles = np.arange(-rng, rng + 1e-9, step)
    if rng >= 180.0:
        angles = angles[angles < 180.0 - 1e-9]
    if not len(angles):
        angles = np.array([0.0])

    peaks = []
    for flip in flips:
        for ang in angles:
            Mr = warp(Mst, make_matrix(center, ang, flip=flip))
            cc = sfft.irfft2((Fhat * np.conj(sfft.rfft2(Mr, s=P, workers=-1))).sum(0), s=P, workers=-1)
            cc = np.fft.fftshift(cc)
            cc[~window] = -np.inf
            iy, ix = np.unravel_index(np.argmax(cc), cc.shape)
            p = {"angle": float(ang), "tx": float(ix - P[1] // 2), "ty": float(iy - P[0] // 2), "flip": flip}
            peaks.append((float(cc[iy, ix]), p))
    peaks.sort(key=lambda c: -c[0])

    # the correlation peak ranks angles cheaply; the exact score decides among the best
    cands = [(_score(F, M, params_to_matrix(p, center), weights, mw), p) for _, p in peaks[:12]]
    cands.sort(key=lambda c: -c[0])

    picked = []
    for s, p in cands:
        if all(p["flip"] != q["flip"] or _angle_diff(p["angle"], q["angle"]) > 2.5 * step for _, q in picked):
            picked.append((s, p))
        if len(picked) >= 3:
            break
    return picked


def _angle_diff(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def refine(F: Prepared, M: Prepared, init: dict, weights, cfg: AlignConfig, mode="rigid", xtol=1e-2):
    names = PARAM_NAMES[mode]
    center = canvas_center(F.mask.shape)
    base = dict(init)
    if mode == "similarity" and "log_s" not in base:
        base["log_s"] = 0.5 * (base.pop("log_sx", 0.0) + base.pop("log_sy", 0.0))
    x0 = np.array([base.get(k, 0.0) for k in names], float)
    steps = np.array([PARAM_STEPS[k] for k in names], float)

    def unpack(x):
        p = dict(base)
        p.update({k: float(v) for k, v in zip(names, x * steps)})
        return p

    def cost(x):
        p = unpack(x)
        pen = sum(p.get(k, 0.0) ** 2 for k in ("log_s", "log_sx", "log_sy", "shear"))
        return -(_score(F, M, params_to_matrix(p, center), weights, cfg.mask_weight) - cfg.scale_penalty * pen)

    res = minimize(cost, x0 / steps, method="Powell",
                   options={"xtol": xtol, "ftol": 1e-6, "maxfev": 300 * len(names)})
    x = res.x if res.fun <= cost(x0 / steps) else x0 / steps
    p = unpack(x)
    return p, _score(F, M, params_to_matrix(p, center), weights, cfg.mask_weight)


def register_pair(fixed_feat, fixed_mask, mov_feat, mov_mask, weights, cfg: AlignConfig,
                  quick=False) -> PairResult:
    """Find A (moving canvas pixel -> fixed canvas pixel) maximising tissue overlap + molecular similarity.

    `quick` stops after the rigid fit on the downsampled images.
    """
    L = fixed_mask.shape[0]
    ds = 2 if L >= 160 else 1
    Fd, Md = prepare(fixed_feat, fixed_mask, ds), prepare(mov_feat, mov_mask, ds)
    flips = (False, True) if cfg.allow_flip else (False,)
    cands = coarse_search(Fd, Md, weights, cfg, flips)

    best = None
    for _, p in cands:
        q, s = refine(Fd, Md, p, weights, cfg, "rigid", xtol=5e-2)
        if best is None or s > best[1]:
            best = (q, s)
    p = dict(best[0])
    p["tx"] *= ds
    p["ty"] *= ds
    if quick:
        return PairResult(params_to_matrix(p, canvas_center(fixed_mask.shape)), p, best[1])
    out = refine_from(fixed_feat, fixed_mask, mov_feat, mov_mask, weights, cfg, p)
    out.coarse = [(float(s_), dict(q)) for s_, q in cands]
    return out


def refine_from(fixed_feat, fixed_mask, mov_feat, mov_mask, weights, cfg: AlignConfig, init) -> PairResult:
    """Full-resolution local optimisation from `init` (a params dict or a 3x3 rigid matrix)."""
    center = canvas_center(fixed_mask.shape)
    p = matrix_to_params(init, center) if isinstance(init, np.ndarray) else dict(init)
    F1, M1 = prepare(fixed_feat, fixed_mask), prepare(mov_feat, mov_mask)
    p, s = refine(F1, M1, p, weights, cfg, "rigid", xtol=2e-2)
    if cfg.mode != "rigid":
        p, s = refine(F1, M1, p, weights, cfg, cfg.mode, xtol=2e-2)
    return PairResult(params_to_matrix(p, center), p, s)


# ---------------------------------------------------------------- non-rigid (demons)

def demons(fixed_feat, fixed_mask, mov_feat, mov_mask, weights, cfg: AlignConfig) -> np.ndarray:
    """Multi-channel, multi-resolution Thirion demons.

    Returns a backward displacement field u (2, H, W) = (dx, dy) such that
    moving(x + u(x)) ~ fixed(x).
    """
    mw = cfg.mask_weight
    cw = np.sqrt(np.concatenate([(1 - mw) * weights, [mw * 4.0]])).astype(np.float32)[:, None, None]
    F = np.concatenate([fixed_feat, fixed_mask[None]]).astype(np.float32) * cw
    M = np.concatenate([mov_feat, mov_mask[None]]).astype(np.float32) * cw
    H, W = fixed_mask.shape
    u = None
    prev = None
    for factor in (4, 2, 1):
        if min(H, W) // factor < 24:
            continue
        Fl = _blur(_downsample(F, factor), 1.0)
        Ml = _blur(_downsample(M, factor), 1.0)
        h, w = Fl.shape[1:]
        if u is None:
            u = np.zeros((2, h, w), np.float32)
        else:
            u = np.stack([cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR) for c in u]) * (prev / factor)
        prev = factor
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        gFy, gFx = np.gradient(Fl, axis=(1, 2))
        for _ in range(cfg.nonrigid_iters):
            mx, my = gx + u[0], gy + u[1]
            Mw = np.stack([cv2.remap(c, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                           for c in Ml])
            diff = Mw - Fl
            gMy, gMx = np.gradient(Mw, axis=(1, 2))
            gx_ = 0.5 * (gFx + gMx)
            gy_ = 0.5 * (gFy + gMy)
            den = (gx_ ** 2 + gy_ ** 2).sum(0) + (diff ** 2).sum(0) + 1e-6
            dux = -(diff * gx_).sum(0) / den
            duy = -(diff * gy_).sum(0) / den
            u[0] = _blur(u[0] + _blur(dux, 1.0), cfg.nonrigid_smooth)
            u[1] = _blur(u[1] + _blur(duy, 1.0), cfg.nonrigid_smooth)
    if u.shape[1:] != (H, W):
        u = np.stack([cv2.resize(c, (W, H), interpolation=cv2.INTER_LINEAR) for c in u]) * prev
    return u
