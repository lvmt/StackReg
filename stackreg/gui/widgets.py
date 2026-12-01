from __future__ import annotations

import math
import traceback

import numpy as np

from .._qt import QtCore, QtGui, QtWidgets, Signal
from . import theme

Qt = QtCore.Qt


def to_pixmap(rgb: np.ndarray) -> QtGui.QPixmap:
    rgb = np.ascontiguousarray(rgb)
    h, w = rgb.shape[:2]
    return QtGui.QPixmap.fromImage(QtGui.QImage(rgb.tobytes(), w, h, 3 * w, QtGui.QImage.Format_RGB888).copy())


class ZoomView(QtWidgets.QGraphicsView):
    """Image view: wheel to zoom, drag to pan, double-click to fit; reports the hovered pixel."""

    hovered = Signal(int, int)   # (col, row); (-1, -1) when outside the image
    clicked = Signal(float, float)  # scene (x, y) of a left click that did not drag
    viewChanged = Signal()

    def __init__(self, placeholder: str = ""):
        super().__init__()
        self._scene = QtWidgets.QGraphicsScene(self)
        self.setScene(self._scene)
        self._item = QtWidgets.QGraphicsPixmapItem()
        self._item.setTransformationMode(Qt.FastTransformation)
        self._scene.addItem(self._item)
        self._text = self._scene.addText(placeholder)
        self.setDragMode(QtWidgets.QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QtWidgets.QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QtWidgets.QGraphicsView.AnchorViewCenter)
        self.apply_theme()
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setMouseTracking(True)
        self.setMinimumSize(120, 120)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.setToolTip("滚轮缩放，拖动平移，双击恢复全图")
        self._shape = None
        self._fit = True
        self._press = None

    def apply_theme(self):
        t = theme.current()
        self.setBackgroundBrush(QtGui.QColor(t.canvas))
        self._text.setDefaultTextColor(QtGui.QColor(t.faint))

    def set_image(self, rgb):
        if rgb is None:
            self._item.setPixmap(QtGui.QPixmap())
            self._text.show()
            self._shape = None
            return
        self._text.hide()
        h, w = rgb.shape[:2]
        self._item.setPixmap(to_pixmap(rgb))
        self._scene.setSceneRect(QtCore.QRectF(0, 0, w, h))
        if (h, w) != self._shape:
            self._shape = (h, w)
            self._fit = True
        if self._fit:
            self.fit()

    def fit(self):
        self._fit = True
        if self._shape is not None:
            self.fitInView(self._item, Qt.KeepAspectRatio)
        self.viewChanged.emit()

    def center(self) -> QtCore.QPointF:
        return self.mapToScene(self.viewport().rect().center())

    def wheelEvent(self, e):
        if self._shape is None:
            return
        f = 1.25 ** (e.angleDelta().y() / 120.0)
        self.scale(f, f)
        self._fit = False
        self.viewChanged.emit()

    def mouseDoubleClickEvent(self, e):
        self.fit()

    def mousePressEvent(self, e):
        self._press = e.pos() if e.button() == Qt.LeftButton else None
        super().mousePressEvent(e)

    def mouseReleaseEvent(self, e):
        super().mouseReleaseEvent(e)
        if self._press is not None and e.button() == Qt.LeftButton and self._shape is not None:
            if (e.pos() - self._press).manhattanLength() < 4:
                p = self.mapToScene(e.pos())
                self.clicked.emit(p.x(), p.y())
        self._press = None

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self._fit:
            self.fit()

    def scrollContentsBy(self, dx, dy):
        super().scrollContentsBy(dx, dy)
        self.viewChanged.emit()

    def mouseMoveEvent(self, e):
        super().mouseMoveEvent(e)
        if self._shape is None:
            return
        p = self.mapToScene(e.pos())
        c, r = int(math.floor(p.x())), int(math.floor(p.y()))
        h, w = self._shape
        self.hovered.emit(*((c, r) if 0 <= c < w and 0 <= r < h else (-1, -1)))

    def leaveEvent(self, e):
        super().leaveEvent(e)
        self.hovered.emit(-1, -1)


class ViewGroup:
    """Keeps zoom and pan of several same-sized ZoomViews in sync."""

    def __init__(self, *views: ZoomView):
        self.views = views
        self._busy = False
        for v in views:
            v.viewChanged.connect(lambda v=v: self._sync(v))

    def _sync(self, src: ZoomView):
        if self._busy:
            return
        self._busy = True
        try:
            for v in self.views:
                if v is src or v._shape != src._shape:
                    continue
                if src._fit:
                    v.fit()
                else:
                    v._fit = False
                    v.setTransform(src.transform())
                    v.centerOn(src.center())
        finally:
            self._busy = False


class Titled(QtWidgets.QWidget):
    def __init__(self, widget, title: str):
        super().__init__()
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self.label = QtWidgets.QLabel(title)
        self.label.setObjectName("viewTitle")
        lay.addWidget(self.label)
        lay.addWidget(widget, 1)

    def set_title(self, text: str):
        self.label.setText(text)


class Kpi(QtWidgets.QFrame):
    """Small labelled read-out for the header strip; tone: '', 'accent', 'warn' or 'danger'."""

    def __init__(self, label: str):
        super().__init__()
        self.setObjectName("kpi")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(12, 5, 14, 6)
        lay.setSpacing(0)
        self.label = QtWidgets.QLabel(label)
        self.label.setObjectName("kpiLabel")
        self.value = QtWidgets.QLabel("—")
        self.value.setObjectName("kpiValue")
        lay.addWidget(self.label)
        lay.addWidget(self.value)

    def set(self, value: str, tone: str = "", tip: str = ""):
        self.value.setText(value)
        self.setToolTip(tip)
        if self.property("tone") != tone:
            self.setProperty("tone", tone)
            for w in (self, self.value):
                w.style().unpolish(w)
                w.style().polish(w)


class Job(QtCore.QThread):
    progress = Signal(float, str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn(self.progress.emit))
        except Exception:
            self.failed.emit(traceback.format_exc())


def disclosure(label, content):
    """A keyboard-accessible toggle that leaves the contained settings intact."""
    button = QtWidgets.QToolButton()
    button.setText(label)
    button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
    button.setCheckable(True)

    def show_content(opened):
        content.setVisible(opened)
        button.setArrowType(Qt.DownArrow if opened else Qt.RightArrow)

    button.toggled.connect(show_content)
    show_content(False)
    return button


def hbox(*items, stretch_last=False):
    lay = QtWidgets.QHBoxLayout()
    lay.setSpacing(8)
    for it in items:
        if isinstance(it, str):
            label = QtWidgets.QLabel(it.strip())
            label.setObjectName("hint")
            lay.addWidget(label)
        elif isinstance(it, QtWidgets.QLayout):
            lay.addLayout(it)
        elif it is None:
            lay.addStretch(1)
        else:
            lay.addWidget(it)
    if stretch_last:
        lay.addStretch(1)
    return lay
