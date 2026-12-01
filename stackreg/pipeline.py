from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from .config import AlignConfig
from .features import FeatureStack, preview_rgb
from .io import infer_z
from .register import (apply_points, canvas_center, combined_score, demons, invert_field_points,
                       make_matrix, prepare, register_pair, score_parts, warp, warp_field)

Progress = Callable[[float, str], None]


def _noop(f, m):
    pass


@dataclass
class SliceAlignment:
    index: int
    A: np.ndarray                  # section canvas pixel -> reference canvas pixel
    params: dict
    score: float                   # similarity to the registration target
    targets: list[int]             # sections blended into the registration target
    flow: np.ndarray | None = None   # backward displacement (dx, dy) in reference pixels
    manual: bool = False


@dataclass
class ManualEdit:
    section: int
    before: dict[int, tuple[np.ndarray, np.ndarray | None, bool]]


class StackResult:
    def __init__(self, fs: FeatureStack, alignments: list[SliceAlignment], reference: int, cfg: AlignConfig,
                 z=None, z_source=None, damaged=()):
        n = len(fs)
        self.fs = fs
        self.images = fs.images
        self.alignments = alignments
        self.reference = reference
        self.cfg = cfg
        self.z = np.arange(n, dtype=float) if z is None else np.asarray(z, float)
        self.z_source = list(z_source) if z_source is not None else ["index"] * n
        self.damaged: set[int] = set(damaged)
        self._manual_edits: list[ManualEdit] = []
        self._cache: dict[int, tuple] = {}
        self._pair_scores: dict[tuple[int, int, str], tuple[float, float]] = {}

    def __len__(self):
        return len(self.images)

    @property
    def canvas(self) -> int:
        return self.images[0].canvas

    @property
    def excluded(self) -> set[int]:
        """Sections not used as registration targets: user-excluded plus detected damaged ones."""
        return (set(self.cfg.exclude) | self.damaged) - {self.reference}

    def gap(self, i: int, j: int) -> float:
        return float(abs(self.z[j] - self.z[i]))

    def targets(self, i: int) -> list[int]:
        """Nearest reliable sections between section i and the reference (the reference always counts)."""
        ref = self.reference
        d = 1 if i < ref else -1
        excluded, out, j = self.excluded, [], i + d
        while len(out) < max(1, self.cfg.n_neighbors):
            if j == ref or j not in excluded:
                out.append(j)
            if j == ref:
                break
            j += d
        return out

    # ------------------------------------------------------------ geometry
    def matrix(self, i: int) -> np.ndarray:
        """Linear part of the mapping from original coordinates to aligned coordinates."""
        P_ref = self.images[self.reference].pix2coord
        return P_ref @ self.alignments[i].A @ np.linalg.inv(self.images[i].pix2coord)

    def aligned_coords(self, i: int) -> np.ndarray:
        img, al = self.images[i], self.alignments[i]
        q = apply_points(al.A @ np.linalg.inv(img.pix2coord), img.coords)
        if al.flow is not None:
            q = invert_field_points(q, al.flow)
        return apply_points(self.images[self.reference].pix2coord, q)

    # ------------------------------------------------------------ images
    def aligned(self, i: int):
        """(feat, mask, rgb) of section i in the reference canvas."""
        if i not in self._cache:
            img, al = self.images[i], self.alignments[i]
            feat = warp_field(img.feat, al.A, al.flow)
            mask = (warp_field(img.mask, al.A, al.flow) > 0.5).astype(np.float32)
            self._cache[i] = (feat, mask, preview_rgb(feat, mask))
        return self._cache[i]

    def before(self, i: int):
        img = self.images[i]
        return img.feat, img.mask, img.rgb

    def invalidate(self, idx=None):
        if idx is None:
            self._cache.clear()
            self._pair_scores.clear()
        else:
            for i in idx:
                self._cache.pop(i, None)
                for gap in (1, 2):
                    self._pair_scores.pop((i - gap, i, "after"), None)
                    self._pair_scores.pop((i, i + gap, "after"), None)

    # ------------------------------------------------------------ quality metrics
    def pair_metrics(self) -> list[dict]:
        """Agreement of adjacent sections before/after alignment.

        `corr_expected` is the correlation expected for the pair's physical gap, fitted on
        adjacent and skip-one pairs; `corr_skip` compares section i with section i + 2.
        """
        w, mw, n = self.fs.weights, self.cfg.mask_weight, len(self)
        prepared = {}

        def parts(i, j, tag):
            key = (i, j, tag)
            if key in self._pair_scores:
                return self._pair_scores[key]
            for k in (i, j):
                if (k, tag) not in prepared:
                    f, m, _ = (self.aligned if tag == "after" else self.before)(k)
                    prepared[k, tag] = prepare(f, m)
            A, B = prepared[i, tag], prepared[j, tag]
            self._pair_scores[key] = score_parts(A.feat, A.mask, B.feat, B.mask, w)
            return self._pair_scores[key]

        out = []
        for i in range(n - 1):
            row = {"from": i, "to": i + 1, "gap": self.gap(i, i + 1)}
            for tag in ("before", "after"):
                d, c = parts(i, i + 1, tag)
                row[f"dice_{tag}"] = d
                row[f"corr_{tag}"] = c
                row[f"score_{tag}"] = combined_score(d, c, mw)
            if i + 2 < n:
                row["skip_gap"] = self.gap(i, i + 2)
                row["corr_skip"] = parts(i, i + 2, "after")[1]
            out.append(row)

        expect = _distance_trend([(r["gap"], r["corr_after"]) for r in out]
                                 + [(r["skip_gap"], r["corr_skip"]) for r in out if "corr_skip" in r])
        for r in out:
            r["corr_expected"] = expect(r["gap"])
            if "corr_skip" in r:
                r["corr_skip_expected"] = expect(r["skip_gap"])
        return out

    # ------------------------------------------------------------ manual correction
    def downstream(self, i: int) -> list[int]:
        """Sections whose registration chain passes through section i (including i)."""
        if i == self.reference:
            return list(range(len(self)))
        if i > self.reference:
            return list(range(i, len(self)))
        return list(range(0, i + 1))

    def compose(self, i: int, D: np.ndarray, propagate=True) -> list[int]:
        """Apply an extra linear move D (reference canvas pixels) after section i's current transform."""
        idx = self.downstream(i) if propagate else [i]
        before = {j: (self.alignments[j].A.copy(), self.alignments[j].flow, self.alignments[j].manual) for j in idx}
        matrices = {j: D @ state[0] for j, state in before.items()}
        for j, matrix in matrices.items():
            al = self.alignments[j]
            al.A = matrix
            al.flow = None
            al.manual = True
        self._manual_edits.append(ManualEdit(i, before))
        self.invalidate(idx)
        return idx

    def apply_manual(self, i: int, angle=0.0, tx=0.0, ty=0.0, flip=False, propagate=True) -> list[int]:
        """Rigid move about the section's aligned centroid."""
        return self.compose(i, self.manual_matrix(i, angle, tx, ty, flip), propagate)

    def set_matrix(self, i: int, A: np.ndarray, propagate=True) -> list[int]:
        """Replace section i's transform with A, moving the sections beyond it along with it."""
        return self.compose(i, A @ np.linalg.inv(self.alignments[i].A), propagate)

    @property
    def last_manual_edit(self) -> ManualEdit | None:
        return self._manual_edits[-1] if self._manual_edits else None

    def undo_manual(self, i: int | None = None, propagate=True) -> list[int]:
        """Undo one complete edit. Legacy callers may specify a slice; its checkbox is irrelevant."""
        if not self._manual_edits:
            return []
        pos = len(self._manual_edits) - 1
        if i is not None:
            # A slice-scoped caller can undo an independent edit, but never split
            # an operation or overwrite a newer edit on any of its members.
            newer = set()
            while pos >= 0 and i not in self._manual_edits[pos].before:
                newer.update(self._manual_edits[pos].before)
                pos -= 1
            if pos < 0 or not newer.isdisjoint(self._manual_edits[pos].before):
                return []
        edit = self._manual_edits.pop(pos)
        for j, state in edit.before.items():
            al = self.alignments[j]
            al.A, al.flow, al.manual = state
        changed = list(edit.before)
        self.invalidate(changed)
        return changed

    def discard_superseded_edits(self, indices):
        """Drop snapshots invalidated by re-registration, including older overlapping edits."""
        replaced = set(indices)
        kept = []
        for edit in reversed(self._manual_edits):
            if replaced.isdisjoint(edit.before):
                kept.append(edit)
            else:
                replaced.update(edit.before)
        self._manual_edits = kept[::-1]

    def manual_matrix(self, i, angle=0.0, tx=0.0, ty=0.0, flip=False) -> np.ndarray:
        _, mask, _ = self.aligned(i)
        ys, xs = np.nonzero(mask)
        center = (xs.mean(), ys.mean()) if len(xs) else canvas_center(mask.shape)
        return make_matrix(center, angle, tx, ty, flip)


def _distance_trend(points):
    """Robust straight-line fit of correlation against physical gap (never increasing with distance)."""
    g = np.array([p[0] for p in points], float)
    c = np.array([p[1] for p in points], float)
    if not len(c):
        return lambda x: 0.0
    if np.ptp(g) < 1e-9:
        med = float(np.median(c))
        return lambda x: med
    from scipy.stats import theilslopes

    slope = min(float(theilslopes(c, g)[0]), 0.0)
    icpt = float(np.median(c - slope * g))
    return lambda x: icpt + slope * float(x)


def _robust_cut(v: np.ndarray, k: float) -> tuple[float, float]:
    med = float(np.median(v))
    return med, k * 1.4826 * (float(np.median(np.abs(v - med))) + 1e-6)


def review_reasons(metrics: list[dict], damaged=()) -> list[list[str]]:
    """Adjacent pairs involving a damaged section, or whose agreement is an outlier for their physical gap."""
    if not metrics:
        return []
    corr = np.array([m["corr_after"] for m in metrics])
    expected = np.array([m.get("corr_expected", np.nan) for m in metrics])
    resid = corr - np.where(np.isnan(expected), np.median(corr), expected)
    med, spread = _robust_cut(resid, 3.0)
    damaged = set(damaged)
    reasons = []
    for r, m in zip(resid, metrics):
        pair = []
        if r < med - spread:
            pair.append(f"分子相关 {m['corr_after']:.3f}，相对同等间距的预期偏低")
        if m["dice_after"] < 0.8:
            pair.append(f"轮廓 Dice {m['dice_after']:.3f}，低于 0.800")
        for section in (m["from"], m["to"]):
            if section in damaged:
                pair.append(f"切片 {section} 疑似破损")
        reasons.append(pair)
    return reasons


def flag_suspicious(metrics: list[dict], damaged=()) -> list[bool]:
    return [bool(reason) for reason in review_reasons(metrics, damaged)]


def find_damaged(metrics: list[dict], reference: int) -> list[int]:
    """Sections that agree poorly with both neighbours while those neighbours agree with each other."""
    if len(metrics) < 3:
        return []
    scores = {}
    for s in range(1, len(metrics)):
        a, b = metrics[s - 1], metrics[s]
        if "corr_skip" not in a:
            continue
        adjacent = 0.5 * ((a["corr_after"] - a["corr_expected"]) + (b["corr_after"] - b["corr_expected"]))
        scores[s] = (a["corr_skip"] - a["corr_skip_expected"]) - adjacent
    if not scores:
        return []
    v = np.array(list(scores.values()))
    med, spread = _robust_cut(v, 3.0)
    return [s for s, x in scores.items() if s != reference and x > max(med + spread, 0.08)]


def _blend(items, weights):
    """Mask-aware weighted average of (feat, mask) images."""
    wsum = float(sum(weights))
    feat = sum(w * f for (f, _), w in zip(items, weights))
    mass = sum(w * m for (_, m), w in zip(items, weights))
    feat = np.where(mass > 1e-6, feat / np.maximum(mass, 1e-6), 0.0).astype(np.float32)
    return feat, (mass / wsum).astype(np.float32)


def _agreement(a, b, weights, mask_weight) -> float:
    A, B = prepare(a[0], a[1]), prepare(b[0], b[1])
    return combined_score(*score_parts(A.feat, A.mask, B.feat, B.mask, weights), mask_weight)


def stack_positions(fs: FeatureStack, cfg: AlignConfig) -> tuple[np.ndarray, list[str]]:
    n = len(fs)
    if cfg.z_positions is not None:
        if len(cfg.z_positions) != n:
            raise ValueError(f"Z 位置个数 ({len(cfg.z_positions)}) 与切片数 ({n}) 不一致")
        return np.asarray(cfg.z_positions, float), ["manual"] * n
    return infer_z([img.path for img in fs.images])


def choose_reference(fs: FeatureStack, cfg: AlignConfig, progress: Progress | None = None) -> int:
    """Pick the middle-third section that agrees best with both of its neighbours.

    A torn or folded section makes a poor anchor: every other section would be
    rotated into its frame and its direct neighbours registered against it.
    """
    progress = progress or _noop
    n = len(fs)
    if n <= 4:
        return n // 2
    lo, hi = n // 3, n - n // 3
    cands = [i for i in range(lo, hi) if i not in cfg.exclude] or list(range(lo, hi))
    keys = list(range(max(lo - 1, 0), min(hi, n - 1)))
    tick = _Ticker(len(keys), progress)

    def run(j):
        a, b = fs.images[j], fs.images[j + 1]
        s = register_pair(a.feat, a.mask, b.feat, b.mask, fs.weights, cfg, quick=True).score
        tick(f"评估参考切片候选：切片 {j} ↔ {j + 1}，相似度 {s:.3f}")
        return s

    with _thread_pool(min(4, os.cpu_count() or 1)) as pool:
        pair = dict(zip(keys, pool.map(run, keys)))

    def quality(i):
        return min(pair[j] for j in (i - 1, i) if j in pair)

    return max(cands, key=lambda i: (round(quality(i), 3), -abs(i - (n - 1) / 2)))


def register_sections(res: StackResult, indices, progress: Progress | None = None):
    """(Re-)register sections outward from the reference.

    Each section is registered to a blend of its nearest reliable sections on the way back
    to the reference, weighted by inverse physical distance, so excluded or damaged
    sections are bridged instead of followed. Re-registered sections lose any non-rigid
    field and manual correction.
    """
    tick = progress if isinstance(progress, _Ticker) else _Ticker(len(indices), progress or _noop)
    ref, fs, cfg = res.reference, res.fs, res.cfg
    sides = (sorted(i for i in indices if i > ref), sorted((i for i in indices if i < ref), reverse=True))

    def run(seq):
        for i in seq:
            img = res.images[i]
            neigh = res.targets(i)
            target = _blend([res.aligned(j)[:2] for j in neigh], [1.0 / max(res.gap(i, j), 1e-6) for j in neigh])
            pr = register_pair(target[0], target[1], img.feat, img.mask, fs.weights, cfg)
            res.alignments[i] = SliceAlignment(i, pr.A, pr.params, pr.score, neigh)
            res.invalidate([i])
            p = pr.params
            tick(f"切片 {i} ({img.name}) → {neigh}: 旋转 {p['angle']:+.1f}°, "
                 f"平移 ({p['tx']:+.1f}, {p['ty']:+.1f}){', 镜像' if p.get('flip') else ''}, 相似度 {pr.score:.3f}")

    previous = {i: res.alignments[i] for seq in sides for i in seq}
    try:
        with _thread_pool(2) as pool:
            list(pool.map(run, sides))
    finally:
        res.discard_superseded_edits(i for i, old in previous.items() if res.alignments[i] is not old)


def refine_nonrigid(res: StackResult, indices, progress: Progress | None = None) -> list[int]:
    """Demons refinement of `indices` towards their linearly aligned neighbours.

    A field is kept only where it improves agreement with those neighbours.
    Returns the sections that kept one.
    """
    indices = [i for i in indices if i != res.reference]
    tick = progress if isinstance(progress, _Ticker) else _Ticker(len(indices), progress or _noop)
    n, fs, cfg = len(res), res.fs, res.cfg
    lin = {}
    for j in set(indices) | {k for i in indices for k in (i - 1, i + 1) if 0 <= k < n}:
        # linear-only warps, so targets do not depend on the order sections are refined in
        img, A = res.images[j], res.alignments[j].A
        lin[j] = (warp(img.feat, A), (warp(img.mask, A) > 0.5).astype(np.float32))
    excluded = res.excluded

    def run(i):
        img, al = res.images[i], res.alignments[i]
        neigh = [j for j in (i - 1, i + 1) if 0 <= j < n]
        good = [j for j in neigh if j not in excluded] or neigh
        target = _blend([lin[j] for j in good], [1.0 / max(res.gap(i, j), 1e-6) for j in good])
        flow = demons(target[0], target[1], lin[i][0], lin[i][1], fs.weights, cfg)
        moved = (warp_field(img.feat, al.A, flow), (warp_field(img.mask, al.A, flow) > 0.5).astype(np.float32))
        before = _agreement(target, lin[i], fs.weights, cfg.mask_weight)
        after = _agreement(target, moved, fs.weights, cfg.mask_weight)
        keep = after > before + 1e-3
        al.flow = flow if keep else None
        tick(f"非刚性微调切片 {i} ({img.name})：相似度 {before:.3f} → {after:.3f}"
             + ("" if keep else "，无改善，保留线性结果"))
        return keep

    previous = {i: res.alignments[i].flow for i in indices}
    try:
        with _thread_pool(min(4, os.cpu_count() or 1)) as pool:
            kept = list(pool.map(run, indices))
    finally:
        res.discard_superseded_edits(i for i, old in previous.items() if res.alignments[i].flow is not old)
        res.invalidate(indices)
    return [i for i, k in zip(indices, kept) if k]


def align_stack(fs: FeatureStack, cfg: AlignConfig, progress: Progress | None = None) -> StackResult:
    """Align every section into the frame of the reference section.

    Sections are processed outward from the reference; each one is registered to a
    blend of its nearest already-aligned neighbours, which damps error propagation.
    Sections that look damaged after the first pass stop serving as targets and the
    sections beyond them are registered again.
    """
    progress = progress or _noop
    n = len(fs)
    z, z_source = stack_positions(fs, cfg)
    if cfg.reference is not None and 0 <= cfg.reference < n:
        ref = cfg.reference
    else:
        ref = choose_reference(fs, cfg, lambda f, m: progress(0.1 * f, m))
        progress(0.1, f"自动选择参考切片：{ref} ({fs.images[ref].name})")
        outer = progress
        progress = lambda f, m: outer(0.1 + 0.9 * f, m)  # noqa: E731

    alignments: list = [None] * n
    alignments[ref] = SliceAlignment(ref, np.eye(3), {"angle": 0.0, "tx": 0.0, "ty": 0.0, "flip": False},
                                     float("nan"), [])
    res = StackResult(fs, alignments, ref, cfg, z, z_source)
    others = [i for i in range(n) if i != ref]
    tick = _Ticker(len(others) * (2 if cfg.nonrigid else 1), progress)
    register_sections(res, others, tick)

    if cfg.auto_damaged and n >= 4:
        bad = [s for s in find_damaged(res.pair_metrics(), ref) if s not in res.excluded]
        if bad:
            res.damaged.update(bad)
            redo = sorted(set().union(*(set(res.downstream(s)) - {s} for s in bad)))
            tick.add(len(redo))
            progress(tick.fraction, f"疑似破损切片：{bad}，不再作为配准目标；重新配准其外侧的 {len(redo)} 张切片")
            register_sections(res, redo, tick)

    if cfg.nonrigid:
        refine_nonrigid(res, others, tick)
    progress(1.0, f"配准完成（参考切片 {ref}: {fs.images[ref].name}）")
    return res


class _Ticker:
    """Thread-safe progress counter."""

    def __init__(self, total: int, progress: Progress):
        self.total, self.done, self.progress = max(total, 1), 0, progress
        self.lock = threading.Lock()

    @property
    def fraction(self) -> float:
        return min(self.done / self.total, 0.99)

    def add(self, k: int):
        with self.lock:
            self.total += k

    def __call__(self, msg: str):
        with self.lock:
            self.done += 1
            self.progress(self.fraction, msg)


@contextmanager
def _thread_pool(workers: int):
    # images are small, so OpenCV's own thread pool only adds overhead next to ours
    prev = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            yield pool
    finally:
        cv2.setNumThreads(prev)
