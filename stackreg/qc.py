"""Rendering helpers shared by the GUI and the exported QC report."""
from __future__ import annotations

import cv2
import numpy as np


def on_background(rgb: np.ndarray, mask: np.ndarray, bg: int = 255) -> np.ndarray:
    out = rgb.copy()
    out[mask <= 0.5] = bg
    return out


def gray(feat: np.ndarray, mask: np.ndarray, lim: float = 2.5) -> np.ndarray:
    """First feature channel scaled to [0, 1] inside the tissue, 0 outside."""
    g = np.clip((feat[0] + lim) / (2 * lim), 0, 1) * 0.75 + 0.25
    return np.where(mask > 0.5, g, 0.0).astype(np.float32)


def overlay(fixed: tuple, moving: tuple) -> np.ndarray:
    """Magenta = fixed section, green = moving section; agreement shows as grey/white."""
    gf = gray(fixed[0], fixed[1])
    gm = gray(moving[0], moving[1])
    rgb = np.stack([gf, gm, gf], -1)
    return (rgb * 255).astype(np.uint8)


def overlay_scalar(a, ma, b, mb, bg=0) -> np.ndarray:
    """Like `overlay` for two scalar images in [0, 1] with their tissue masks."""
    ga = np.where(ma > 0.5, 0.25 + 0.75 * a, 0.0)
    gb = np.where(mb > 0.5, 0.25 + 0.75 * b, 0.0)
    out = (np.stack([ga, gb, ga], -1) * 255).astype(np.uint8)
    out[(ma <= 0.5) & (mb <= 0.5)] = bg
    return out


_LUTS: dict = {}


def lut(name: str) -> np.ndarray:
    """(256, 3) uint8 colour table of a matplotlib colormap."""
    if name not in _LUTS:
        import matplotlib

        _LUTS[name] = (matplotlib.colormaps[name](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    return _LUTS[name]


def colorize(s01: np.ndarray, mask: np.ndarray, table: np.ndarray, bg: int = 255) -> np.ndarray:
    out = table[np.clip(s01 * 255, 0, 255).astype(np.uint8)]
    out[mask <= 0.5] = bg
    return out


def blend(rgb_a: np.ndarray, rgb_b: np.ndarray, alpha: float) -> np.ndarray:
    """alpha = 0 shows only a, 1 only b."""
    return ((1 - alpha) * rgb_a.astype(np.float32) + alpha * rgb_b.astype(np.float32)).astype(np.uint8)


def checkerboard(rgb_a: np.ndarray, rgb_b: np.ndarray, block: int) -> np.ndarray:
    h, w = rgb_a.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    pick = ((yy // block + xx // block) % 2).astype(bool)
    out = rgb_a.copy()
    out[pick] = rgb_b[pick]
    return out


def grid_lines(shape, spacing: int) -> np.ndarray:
    h, w = shape
    g = np.zeros((h, w), np.float32)
    g[::spacing, :] = 1
    g[:, ::spacing] = 1
    return g


def warped_grid(flow: np.ndarray, spacing: int) -> np.ndarray:
    """Grid lines deformed by a backward displacement field (dx, dy)."""
    h, w = flow.shape[1:]
    g = cv2.GaussianBlur(grid_lines((h, w), spacing), (0, 0), 0.6)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(g, gx + flow[0].astype(np.float32), gy + flow[1].astype(np.float32), cv2.INTER_LINEAR)


def draw_lines(rgb: np.ndarray, lines: np.ndarray, mask: np.ndarray | None = None, color=(40, 40, 40),
               threshold: float = 0.25) -> np.ndarray:
    out = rgb.copy()
    sel = lines > threshold
    if mask is not None:
        sel &= mask > 0.5
    out[sel] = color
    return out


def contour_overlay(base_rgb: np.ndarray, base_mask: np.ndarray, other_mask: np.ndarray,
                    color=(255, 0, 255), bg=255) -> np.ndarray:
    """Section on a plain background with the outline of another section drawn on top."""
    out = on_background(base_rgb, base_mask, bg)
    m = (other_mask > 0.5).astype(np.uint8)
    edge = m - cv2.erode(m, np.ones((3, 3), np.uint8))
    out[edge > 0] = color
    return out


def reslice(rgbs: list, masks: list, index: int, axis: int = 0, thickness: int = 4, bg=255) -> np.ndarray:
    """Virtual cross-section through the stack along one canvas row (axis=0) or column (axis=1)."""
    rows = []
    for rgb, m in zip(rgbs, masks):
        img = on_background(rgb, m, bg)
        line = img[index] if axis == 0 else img[:, index]
        rows.append(np.repeat(line[None], thickness, axis=0))
    return np.concatenate(rows, 0)


def montage(images: list, labels: list | None = None, ncols: int | None = None, pad: int = 4,
            scale: int = 1, bg=(255, 255, 255), fg=(0, 0, 0), highlight: dict | None = None) -> np.ndarray:
    """Grid of images with optional labels; `highlight` maps image index -> label colour."""
    n = len(images)
    ncols = ncols or int(np.ceil(np.sqrt(n * 1.4)))
    nrows = int(np.ceil(n / ncols))
    h, w = images[0].shape[:2]
    h, w = h * scale, w * scale
    fs = max(0.55, w / 200)
    top = int(round(40 * fs)) if labels else 0
    out = np.empty((nrows * (h + pad + top) + pad, ncols * (w + pad) + pad, 3), np.uint8)
    out[:] = bg
    for k, img in enumerate(images):
        r, c = divmod(k, ncols)
        y = pad + r * (h + pad + top) + top
        x = pad + c * (w + pad)
        if scale != 1:
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST)
        out[y:y + h, x:x + w] = img
        if labels:
            color = (highlight or {}).get(k, fg)
            cv2.putText(out, str(labels[k]), (x + 2, y - int(10 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs, color,
                        max(1, int(round(fs * 1.6))), cv2.LINE_AA)
    return out


def side_by_side(images: list, titles: list | None = None, pad: int = 6, scale: int = 2) -> np.ndarray:
    return montage(images, titles, ncols=len(images), pad=pad, scale=scale)


def imwrite(path, rgb: np.ndarray):
    """cv2.imwrite that tolerates non-ASCII paths on Windows."""
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise IOError(f"无法编码图像: {path}")
    buf.tofile(str(path))
