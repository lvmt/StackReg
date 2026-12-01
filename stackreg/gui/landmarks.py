"""Landmark-assisted registration: click matching points on two sections, fit a rigid map."""
from __future__ import annotations

import cv2
import numpy as np

from .. import qc
from .._qt import QtCore, QtWidgets, Signal
from ..register import apply_points, fit_points, matrix_to_params, refine_from
from .widgets import Titled, ZoomView, hbox

Qt = QtCore.Qt
W = QtWidgets
SCALE = 3  # display upsampling so markers stay legible
COLORS = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (0, 160, 160),
          (240, 50, 230), (128, 128, 0), (0, 0, 128), (170, 110, 40)]


class LandmarkPanel(W.QWidget):
    changed = Signal(int, list)   # (section, sections whose transform changed)

    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.fixed: list[tuple[float, float]] = []
        self.moving: list[tuple[float, float]] = []
        self.order: list[str] = []
        self.A = None
        lay = W.QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 8)

        self.sec_spin = W.QSpinBox()
        self.sec_spin.valueChanged.connect(lambda *_: self.clear())
        self.partner = W.QComboBox()
        self.partner.addItems(["上一张切片", "下一张切片"])
        self.partner.currentIndexChanged.connect(lambda *_: self.clear())
        self.flip = W.QCheckBox("允许镜像")
        self.flip.setToolTip("切片被翻面贴片时勾选（至少需要 3 对点）")
        self.flip.toggled.connect(lambda *_: self._update())
        undo = W.QPushButton("撤销上一点")
        undo.clicked.connect(self._undo)
        clear = W.QPushButton("清空")
        clear.clicked.connect(self.clear)
        lay.addLayout(hbox("当前切片", self.sec_spin, "  固定切片", self.partner, self.flip, undo, clear, None))
        hint = W.QLabel("在左图（固定切片，已配准）和中图（当前切片，原始方向）上依次点击同一解剖位置，编号相同的两个点为一对。"
                        "至少 2 对，建议 3–6 对并尽量分散。滚轮缩放、拖动平移。")
        hint.setWordWrap(True)
        hint.setObjectName("hint")
        lay.addWidget(hint)

        self.v_fixed, self.v_moving, self.v_preview = ZoomView(), ZoomView(), ZoomView()
        self.v_fixed.clicked.connect(lambda x, y: self._add("f", x, y))
        self.v_moving.clicked.connect(lambda x, y: self._add("m", x, y))
        self.t_fixed = Titled(self.v_fixed, "固定切片")
        self.t_moving = Titled(self.v_moving, "当前切片（原始）")
        self.t_preview = Titled(self.v_preview, "预览")
        lay.addLayout(hbox(self.t_fixed, self.t_moving, self.t_preview), 1)

        self.info = W.QLabel("")
        self.info.setObjectName("info")
        self.info.setWordWrap(True)
        self.propagate = W.QCheckBox("同时移动远离参考切片一侧的后续切片")
        self.propagate.setChecked(True)
        self.apply_btn = W.QPushButton("应用")
        self.apply_btn.clicked.connect(lambda: self._apply(False))
        self.refine_btn = W.QPushButton("应用并自动精修")
        self.refine_btn.setObjectName("primary")
        self.refine_btn.setToolTip("以关键点结果为初值，再按分子特征和组织轮廓与固定切片做局部优化")
        self.refine_btn.clicked.connect(lambda: self._apply(True))
        lay.addWidget(self.info)
        lay.addLayout(hbox(self.propagate, None, self.apply_btn, self.refine_btn))
        self._update()

    # ------------------------------------------------------------ state
    @property
    def res(self):
        return self.owner.result

    def reset(self):
        n = len(self.res) if self.res is not None else 1
        self.sec_spin.blockSignals(True)
        self.sec_spin.setRange(0, n - 1)
        self.sec_spin.blockSignals(False)
        self.clear()

    def set_section(self, i):
        if i is not None and i != self.sec_spin.value():
            self.sec_spin.setValue(i)

    def _pair(self):
        i = self.sec_spin.value()
        n = len(self.res)
        j = i - 1 if self.partner.currentIndex() == 0 else i + 1
        if not 0 <= j < n:
            j = i + 1 if j < 0 else i - 1
        return i, j

    def clear(self):
        self.fixed, self.moving, self.order = [], [], []
        self._update()

    def _add(self, which, x, y):
        if self.res is None:
            return
        (self.fixed if which == "f" else self.moving).append((x / SCALE, y / SCALE))
        self.order.append(which)
        self._update()

    def _undo(self):
        if self.order:
            (self.fixed if self.order.pop() == "f" else self.moving).pop()
            self._update()

    # ------------------------------------------------------------ drawing
    @staticmethod
    def _draw(rgb, pts):
        up = cv2.resize(rgb, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
        for k, (x, y) in enumerate(pts):
            c = COLORS[k % len(COLORS)]
            p = (int(round(x * SCALE)), int(round(y * SCALE)))
            cv2.circle(up, p, 7, (255, 255, 255), 4, cv2.LINE_AA)
            cv2.circle(up, p, 7, c, 2, cv2.LINE_AA)
            cv2.putText(up, str(k + 1), (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 4,
                        cv2.LINE_AA)
            cv2.putText(up, str(k + 1), (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2, cv2.LINE_AA)
        return up

    def refresh(self):
        self._update()

    def _update(self):
        res, R = self.res, self.owner.R
        ok = res is not None
        self.apply_btn.setEnabled(False)
        self.refine_btn.setEnabled(False)
        if not ok:
            self.info.setText("运行配准或打开工程后可用。")
            return
        i, j = self._pair()
        self.t_fixed.set_title(f"固定切片 {j}（已配准）")
        self.t_moving.set_title(f"当前切片 {i}（原始方向）")
        self.v_fixed.set_image(self._draw(R.color(j, True), self.fixed))
        self.v_moving.set_image(self._draw(R.color(i, False), self.moving))

        k = min(len(self.fixed), len(self.moving))
        self.A = None
        a, ma = R.scalar(j, True)
        if k >= 2:
            src, dst = np.array(self.moving[:k]), np.array(self.fixed[:k])
            self.A, rms = fit_points(src, dst, self.flip.isChecked())
            err = np.linalg.norm(apply_points(self.A, src) - dst, axis=1)
            d = matrix_to_params(self.A, (0.0, 0.0))
            self.info.setText(
                f"{k} 对点：旋转 {d['angle']:+.1f}°{'，镜像' if d['flip'] else ''}；"
                f"残差 RMS {rms:.2f} 像素（逐对：{', '.join(f'{e:.1f}' for e in err)}）。"
                + ("　残差偏大，请检查是否有点对应错误。" if rms > 5 else ""))
            b, mb = R.scalar(i, True, self.A)
            self.t_preview.set_title("关键点结果预览（品红=固定，绿=当前）")
            self.apply_btn.setEnabled(True)
            self.refine_btn.setEnabled(True)
        else:
            b, mb = R.scalar(i, True)
            need = "固定切片" if len(self.fixed) <= len(self.moving) else "当前切片"
            self.info.setText(f"已有 {k} 对点，至少需要 2 对。下一步：在{need}上点击。")
            self.t_preview.set_title("当前配准结果（品红=固定，绿=当前）")
        self.v_preview.set_image(cv2.resize(qc.overlay_scalar(a, ma, b, mb, R.bg), None, fx=SCALE, fy=SCALE,
                                            interpolation=cv2.INTER_NEAREST))

    # ------------------------------------------------------------ apply
    def _apply(self, refine: bool):
        if self.A is None:
            return
        res = self.res
        i, j = self._pair()
        A = self.A
        if refine:
            W.QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                fixed = res.aligned(j)
                img = res.images[i]
                pr = refine_from(fixed[0], fixed[1], img.feat, img.mask, res.fs.weights, res.cfg, A)
                A = pr.A
                self.owner._log(f"切片 {i}：关键点初值精修后相似度 {pr.score:.3f}")
            finally:
                W.QApplication.restoreOverrideCursor()
        changed = res.set_matrix(i, A, self.propagate.isChecked())
        self.changed.emit(i, changed)
        self.clear()
