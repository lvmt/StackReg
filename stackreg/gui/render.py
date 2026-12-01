"""Display images for the GUI, coloured either by the shared PCA or by a single ion."""
from __future__ import annotations

import numpy as np

from .. import qc
from ..features import preview_rgb, rasterize_values, spot_pixels
from ..register import apply_points, warp, warp_field


class Renderer:
    def __init__(self):
        self.res = None
        self.mode = "pca"
        self.ion_name: str | None = None
        self.ion_range = (0.0, 1.0)
        self.cmap = "magma"
        self.bg = (255, 255, 255)   # background around the tissue
        self._spot_ion: list | None = None
        self._raw_ion: list | None = None
        self._cache: dict = {}

    # ------------------------------------------------------------ state
    def set_result(self, res):
        self.res = res
        self._cache.clear()
        if self._spot_ion is not None:
            self._rasterize_ion()

    def set_pca(self):
        self.mode = "pca"
        self._spot_ion = self._raw_ion = None
        self._cache.clear()

    def set_ion(self, name: str, spot_values: list):
        self.mode, self.ion_name, self._spot_ion = "ion", name, spot_values
        self._rasterize_ion()
        self._cache.clear()

    def set_cmap(self, name: str):
        self.cmap = name
        self._cache.clear()

    def set_background(self, rgb):
        self.bg = tuple(rgb)
        self._cache.clear()

    def invalidate(self, idx=None):
        if idx is None:
            self._cache.clear()
            return
        idx = set(idx)
        for k in [k for k in self._cache if k[1] in idx]:
            del self._cache[k]

    def _rasterize_ion(self):
        if self.res is None or self._spot_ion is None:
            return
        self._raw_ion = [rasterize_values(img, v) for img, v in zip(self.res.images, self._spot_ion)]
        allv = np.concatenate(self._spot_ion)
        lo, hi = np.percentile(allv, [1, 99.5]) if len(allv) else (0.0, 1.0)
        self.ion_range = (float(lo), float(hi) if hi > lo else float(lo) + 1.0)

    # ------------------------------------------------------------ images
    def _place(self, arr, i, aligned, override):
        if not aligned:
            return arr
        if override is not None:
            return warp(arr, override)
        al = self.res.alignments[i]
        return warp_field(arr, al.A, al.flow)

    def _raw(self, i, aligned=True, override=None):
        """(values, mask): PCA channels (3, L, L) or raw ion intensity (L, L)."""
        key = ("raw", i, aligned, self.mode)
        if override is None and key in self._cache:
            return self._cache[key]
        img = self.res.images[i]
        if self.mode == "ion":
            vals = self._raw_ion[i]
        elif aligned and override is None:
            vals = self.res.aligned(i)[0][:3]
        else:
            vals = img.feat[:3]
        if not (self.mode == "pca" and aligned and override is None):
            vals = self._place(vals, i, aligned, override)
        if aligned and override is None:
            mask = self.res.aligned(i)[1]
        else:
            mask = (self._place(img.mask, i, aligned, override) > 0.5).astype(np.float32)
        out = (vals, mask)
        if override is None:
            self._cache[key] = out
        return out

    def scalar(self, i, aligned=True, override=None):
        """(values in [0, 1], mask) used for grey-level comparisons."""
        vals, mask = self._raw(i, aligned, override)
        if self.mode == "ion":
            lo, hi = self.ion_range
            s = np.clip((vals - lo) / (hi - lo), 0, 1)
        else:
            s = np.clip((vals[0] + 2.5) / 5.0, 0, 1)
        return np.where(mask > 0.5, s, 0).astype(np.float32), mask

    def color(self, i, aligned=True, override=None) -> np.ndarray:
        key = ("rgb", i, aligned, self.mode, self.cmap)
        if override is None and key in self._cache:
            return self._cache[key]
        if self.mode == "ion":
            s, mask = self.scalar(i, aligned, override)
            rgb = qc.colorize(s, mask, qc.lut(self.cmap), self.bg)
        else:
            vals, mask = self._raw(i, aligned, override)
            rgb = qc.on_background(preview_rgb(vals, mask), mask, self.bg)
        if override is None:
            self._cache[key] = rgb
        return rgb

    def mask(self, i, aligned=True, override=None):
        return self._raw(i, aligned, override)[1]

    def describe(self, i, aligned, c, r) -> str:
        vals, mask = self._raw(i, aligned)
        L = mask.shape[0]
        head = f"切片 {i} {self.res.images[i].name}  像素 ({c}, {r})"
        if not (0 <= r < L and 0 <= c < L) or mask[r, c] <= 0.5:
            return head + "  （组织外）"
        if self.mode == "ion":
            return head + f"  {self.ion_name}: {vals[r, c]:.3f}"
        return head + "  PC1–3: " + ", ".join(f"{v:+.2f}" for v in vals[:, r, c])

    # ------------------------------------------------------------ point clouds
    def spot_positions(self, i, aligned=True) -> np.ndarray:
        key = ("pos", i, aligned)
        if key not in self._cache:
            res = self.res
            if aligned:
                pos = res.aligned_coords(i)
            else:
                M = res.images[res.reference].pix2coord @ np.linalg.inv(res.images[i].pix2coord)
                pos = apply_points(M, res.images[i].coords)
            self._cache[key] = pos
        return self._cache[key]

    def spot_colors(self, i) -> np.ndarray:
        img = self.res.images[i]
        if self.mode == "ion":
            lo, hi = self.ion_range
            s = np.clip((self._spot_ion[i] - lo) / (hi - lo), 0, 1)
            return qc.lut(self.cmap)[(s * 255).astype(np.uint8)]
        r, c = spot_pixels(img)
        return img.rgb[r, c]
