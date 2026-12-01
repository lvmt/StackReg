"""On-disk, feature-major copy of the normalised intensities for fast single-ion lookup."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import h5py
import numpy as np

from .features import _cols_for, _log_normalize, _shared_vars
from .io import cache_dir, files_digest, read_matrix

CACHE_VERSION = 1
Progress = Callable[[float, str], None]


def _as_float(names) -> np.ndarray:
    out = np.full(len(names), np.nan)
    for i, v in enumerate(names):
        try:
            out[i] = float(v)
        except ValueError:
            pass
    return out


class IonStore:
    """Normalised (total-count, log1p) intensities stored feature-major, one dataset per section.

    Reading one feature from every section touches one small chunk per section.
    """

    def __init__(self, path):
        self.path = Path(path)
        self._f = h5py.File(self.path, "r")
        self.var_names = self._f["var_names"].asstr()[:]
        self.variance = self._f["variance"][:]
        self.n_sections = int(self._f.attrs["n_sections"])
        self._index = {v: i for i, v in enumerate(self.var_names)}
        self._numeric = _as_float(self.var_names)

    @classmethod
    def open_or_build(cls, paths, spatial_key: str = "spatial", progress: Progress | None = None,
                      folder=None) -> "IonStore":
        progress = progress or (lambda f, m: None)
        paths = [Path(p) for p in paths]
        folder = Path(folder) if folder else cache_dir()
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"ions_{files_digest(paths, f'v{CACHE_VERSION}', spatial_key)}.h5"
        if path.exists():
            try:
                store = cls(path)
                if store.n_sections == len(paths):
                    progress(1.0, "已载入离子图索引缓存")
                    return store
                store.close()
            except (OSError, KeyError):
                pass
            path.unlink(missing_ok=True)

        shared = _shared_vars(paths)
        n_var = len(shared)
        s1 = np.zeros(n_var)
        s2 = np.zeros(n_var)
        count = 0
        tmp = path.with_name(path.name + ".tmp")
        with h5py.File(tmp, "w") as f:
            f.create_dataset("var_names", data=np.array(shared, dtype=object), dtype=h5py.string_dtype())
            for k, p in enumerate(paths):
                progress(k / len(paths), f"建立离子图索引 {k + 1}/{len(paths)}: {p.name}")
                _, X, names = read_matrix(p, spatial_key)
                Xc = _log_normalize(X[:, _cols_for(names, shared)]).tocsc()
                s1 += np.asarray(Xc.sum(0)).ravel()
                s2 += np.asarray(Xc.multiply(Xc).sum(0)).ravel()
                count += Xc.shape[0]
                d = f.create_dataset(f"s{k}", shape=(n_var, Xc.shape[0]), dtype="f2",
                                     chunks=(1, Xc.shape[0]), compression="lzf")
                for j in range(0, n_var, 256):
                    block = Xc[:, j:j + 256].toarray().T
                    d[j:j + block.shape[0]] = np.clip(block, -65000, 65000).astype(np.float16)
            mean = s1 / max(count, 1)
            f.create_dataset("variance", data=s2 / max(count, 1) - mean ** 2)
            f.attrs["n_sections"] = len(paths)
        os.replace(tmp, path)
        progress(1.0, f"离子图索引已建立：{n_var} 个特征（缓存于 {folder}）")
        return cls(path)

    def find(self, query: str) -> int | None:
        """Exact name, else nearest numeric value (e.g. an m/z), else first substring match."""
        q = query.strip()
        if not q:
            return None
        if q in self._index:
            return self._index[q]
        try:
            x = float(q)
        except ValueError:
            ql = q.lower()
            return next((i for i, v in enumerate(self.var_names) if ql in v.lower()), None)
        if np.isfinite(self._numeric).any():
            return int(np.nanargmin(np.abs(self._numeric - x)))
        return None

    def top_variable(self, n: int = 40) -> list[int]:
        return list(np.argsort(self.variance)[::-1][:n])

    def values(self, j: int) -> list[np.ndarray]:
        return [self._f[f"s{k}"][j].astype(np.float32) for k in range(self.n_sections)]

    def close(self):
        self._f.close()
