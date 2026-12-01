from __future__ import annotations

import os

import numpy as np

from .._qt import API, QtWidgets, Signal
from . import theme

os.environ.setdefault("QT_API", API.lower())
import matplotlib  # noqa: E402
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False


class MetricsPlot(QtWidgets.QWidget):
    """Adjacent-section agreement before/after alignment plus per-section rotation; click to jump."""

    sectionClicked = Signal(int)

    def __init__(self):
        super().__init__()
        self.fig = Figure(figsize=(9, 7), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.axes = self.fig.subplots(3, 1, sharex=True)
        self.canvas.mpl_connect("button_press_event", self._click)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 8)
        hint = QtWidgets.QLabel("每个点表示该切片与上一张切片的一致性；点击图中任意位置跳转到对应切片。"
                                "红色背景 = 需要检查，橙色 = 疑似破损切片，蓝色虚线 = 参考切片，"
                                "红色虚线 = 按切片间距估计的期望相关性。")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        lay.addWidget(self.canvas, 1)
        self.n = 0
        self.marker = []
        self._data = None
        self.apply_theme()

    def apply_theme(self):
        t = theme.current()
        self.fig.set_facecolor(t.bg)
        if self._data is not None:
            self.update_data(*self._data)
        else:
            for ax in self.axes:
                self._style(ax, t)
            self.canvas.draw_idle()

    @staticmethod
    def _style(ax, t):
        ax.set_facecolor(t.panel)
        for s in ax.spines.values():
            s.set_color(t.border)
        ax.tick_params(colors=t.muted, labelsize=10)
        ax.grid(color=t.border, alpha=0.9, lw=0.6)
        ax.set_axisbelow(True)

    def update_data(self, metrics, flags, rotations, reference, current=None, damaged=()):
        self._data = (metrics, flags, rotations, reference, current, damaged)
        t = theme.current()
        before, after = t.faint, t.accent
        self.n = len(rotations)
        x = np.array([m["to"] for m in metrics])
        for ax in self.axes:
            ax.clear()
            self._style(ax, t)
            for xi, bad in zip(x, flags):
                if bad:
                    ax.axvspan(xi - 0.5, xi + 0.5, color=t.danger, alpha=0.13, lw=0, zorder=0)
            for d in damaged:
                ax.axvspan(d - 0.14, d + 0.14, color=t.warn, alpha=0.45, lw=0, zorder=0)
            ax.axvline(reference, color=t.ref, ls="--", lw=1)
        for ax, key, title in ((self.axes[0], "dice", "组织轮廓重叠 Dice（与上一张）"),
                               (self.axes[1], "corr", "分子特征相关性（与上一张）")):
            ax.plot(x, [m[f"{key}_before"] for m in metrics], "o-", color=before, ms=4.5, lw=1.2, label="配准前")
            ax.plot(x, [m[f"{key}_after"] for m in metrics], "o-", color=after, ms=5.5, lw=2.2, label="配准后")
            ax.set_title(title, fontsize=11.5, loc="left", color=t.text, pad=6)
        if metrics and "corr_expected" in metrics[0]:
            self.axes[1].plot(x, [m["corr_expected"] for m in metrics], "--", color=t.danger, lw=1, alpha=0.8,
                              label="按间距的期望值")
        gaps = np.array([m.get("gap", 1.0) for m in metrics])
        if len(gaps):
            usual = np.median(gaps)
            for xi, g in zip(x, gaps):
                if abs(g - usual) > 1e-6:
                    self.axes[0].annotate(f"间距 {g:g}", (xi, 1), xycoords=("data", "axes fraction"),
                                          xytext=(0, -3), textcoords="offset points", ha="center", va="top",
                                          fontsize=9, color=t.warn)
        for ax in self.axes[:2]:
            leg = ax.legend(loc="lower left", fontsize=9.5, frameon=True, facecolor=t.panel, edgecolor=t.border)
            for txt in leg.get_texts():
                txt.set_color(t.muted)
        ax = self.axes[2]
        idx = np.arange(self.n)
        colors = [t.ref if i == reference else t.warn if i in damaged else t.strong for i in idx]
        ax.bar(idx, rotations, color=colors, width=0.7)
        ax.axhline(0, color=t.muted, lw=0.8)
        ax.set_title("相对参考切片的旋转角（°）", fontsize=11.5, loc="left", color=t.text, pad=6)
        ax.set_xticks(idx)
        ax.set_xlim(-0.6, self.n - 0.4)
        self.marker = [a.axvline(-10, color=t.text, lw=1.2, alpha=0.5) for a in self.axes]
        self.set_current(current)

    def set_current(self, i):
        if self._data is not None:
            self._data = self._data[:4] + (i,) + self._data[5:]
        for m in self.marker:
            m.set_xdata([-10 if i is None else i] * 2)
        self.canvas.draw_idle()

    def _click(self, ev):
        if ev.xdata is None or not self.n:
            return
        self.sectionClicked.emit(int(np.clip(round(ev.xdata), 0, self.n - 1)))
