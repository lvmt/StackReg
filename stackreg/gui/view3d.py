"""Interactive 3-D point-cloud preview of the stacked sections (VTK)."""
from __future__ import annotations

from typing import Callable

import numpy as np

from .._qt import API, QtWidgets
from . import theme
from .widgets import hbox

try:
    import vtkmodules.qt

    vtkmodules.qt.PyQtImpl = API
    import vtkmodules.vtkInteractionStyle  # noqa: F401
    import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
    from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
    from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
    from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper, vtkRenderer

    VTK_ERROR = None
except Exception as e:  # pragma: no cover - depends on the local install
    VTK_ERROR = e

# provider(section, aligned) -> (positions (n, 2), colours (n, 3) uint8)
Provider = Callable[[int, bool], tuple]


class Stack3DView(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.provider: Provider | None = None
        self.n = 0
        self.z_units = np.zeros(0)
        self._dirty = False
        self._camera_set = False
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 8)

        self.state = QtWidgets.QComboBox()
        self.state.addItems(["配准后", "配准前（仅质心对齐）"])
        self.spacing = QtWidgets.QDoubleSpinBox()
        self.spacing.setRange(0.1, 500)
        self.spacing.setValue(3.0)
        self.spacing.setToolTip("典型（中位）层间距的显示长度，与 x/y 坐标同一单位；\n"
                                "各层按真实 Z 位置成比例排布，间距不均匀处会显示出来")
        self.size = QtWidgets.QSpinBox()
        self.size.setRange(1, 12)
        self.size.setValue(3)
        self.max_pts = QtWidgets.QSpinBox()
        self.max_pts.setRange(50, 5000)
        self.max_pts.setSingleStep(50)
        self.max_pts.setValue(800)
        self.max_pts.setSuffix(" 千")
        self.max_pts.setToolTip("点数过多时均匀抽样，以保持旋转流畅")
        self.first = QtWidgets.QSpinBox()
        self.last = QtWidgets.QSpinBox()
        reset = QtWidgets.QPushButton("重置视角")
        reset.clicked.connect(self.reset_camera)
        lay.addLayout(hbox("显示", self.state, "层间距", self.spacing, "点大小", self.size, "最多点数",
                           self.max_pts, "切片范围", self.first, "–", self.last, reset, None))
        self.state.currentIndexChanged.connect(lambda *_: self.refresh())
        self.first.valueChanged.connect(lambda *_: self.refresh())
        self.last.valueChanged.connect(lambda *_: self.refresh())
        self.spacing.editingFinished.connect(self.refresh)
        self.max_pts.editingFinished.connect(self.refresh)
        self.size.valueChanged.connect(self._set_point_size)

        if VTK_ERROR is not None:
            msg = QtWidgets.QLabel(f"3D 预览不可用（需要 VTK）：{VTK_ERROR}")
            msg.setWordWrap(True)
            lay.addWidget(msg, 1)
            self.widget = None
            return
        self.widget = QVTKRenderWindowInteractor(self)
        lay.addWidget(self.widget, 1)
        hint = QtWidgets.QLabel("左键拖动旋转，右键拖动或滚轮缩放，中键拖动平移。Z 轴按切片的 Z 位置排布。")
        hint.setObjectName("note")
        lay.addWidget(hint)
        self.renderer = vtkRenderer()
        self.apply_theme()
        self.widget.GetRenderWindow().AddRenderer(self.renderer)
        self.widget.GetRenderWindow().GetInteractor().SetInteractorStyle(vtkInteractorStyleTrackballCamera())
        self.mapper = vtkPolyDataMapper()
        self.mapper.SetColorModeToDirectScalars()
        self.actor = vtkActor()
        self.actor.SetMapper(self.mapper)
        self.actor.GetProperty().SetPointSize(self.size.value())
        self.renderer.AddActor(self.actor)
        self._initialized = False

    def apply_theme(self):
        if self.widget is None:
            return
        self.renderer.SetBackground(*(v / 255 for v in theme.current().rgb("canvas")))
        if getattr(self, "_initialized", False):
            self.widget.GetRenderWindow().Render()

    def set_z(self, z):
        z = np.asarray(z, float)
        step = float(np.median(np.abs(np.diff(z)))) if len(z) > 1 else 1.0
        self.z_units = (z - z[0]) / (step or 1.0)

    def set_stack(self, n: int, provider: Provider, z=None):
        self.n, self.provider = n, provider
        self.set_z(np.arange(n) if z is None else z)
        for w, v in ((self.first, 0), (self.last, n - 1)):
            w.blockSignals(True)
            w.setRange(0, n - 1)
            w.setValue(v)
            w.blockSignals(False)
        self.refresh()

    def showEvent(self, e):
        super().showEvent(e)
        if self.widget is not None and not self._initialized:
            self.widget.Initialize()
            self._initialized = True
        if self._dirty:
            self.refresh()

    def refresh(self):
        if self.widget is None or self.provider is None:
            return
        if not self.isVisible():
            self._dirty = True
            return
        self._dirty = False
        aligned = self.state.currentIndex() == 0
        lo, hi = sorted((self.first.value(), self.last.value()))
        pos, col = [], []
        for i in range(lo, hi + 1):
            xy, rgb = self.provider(i, aligned)
            pos.append(np.c_[xy[:, 0], -xy[:, 1], np.full(len(xy), self.z_units[i] * self.spacing.value())])
            col.append(rgb)
        pos = np.vstack(pos).astype(np.float32)
        col = np.vstack(col).astype(np.uint8)
        limit = self.max_pts.value() * 1000
        if len(pos) > limit:
            keep = np.random.default_rng(0).choice(len(pos), limit, replace=False)
            pos, col = pos[keep], col[keep]
        n = len(pos)
        pts = vtkPoints()
        pts.SetData(numpy_to_vtk(pos, deep=True))
        cells = vtkCellArray()
        cells.SetCells(n, numpy_to_vtkIdTypeArray(np.c_[np.ones(n, np.int64), np.arange(n)].ravel(), deep=True))
        poly = vtkPolyData()
        poly.SetPoints(pts)
        poly.SetVerts(cells)
        poly.GetPointData().SetScalars(numpy_to_vtk(col, deep=True))
        self.mapper.SetInputData(poly)
        if not self._camera_set:
            self.reset_camera()
        else:
            self.widget.GetRenderWindow().Render()

    def reset_camera(self):
        if self.widget is None:
            return
        cam = self.renderer.GetActiveCamera()
        cam.SetPosition(0, 0, 1)
        cam.SetFocalPoint(0, 0, 0)
        cam.SetViewUp(0, 1, 0)
        cam.Azimuth(35)
        cam.Elevation(25)
        self.renderer.ResetCamera()
        self._camera_set = True
        self.widget.GetRenderWindow().Render()

    def _set_point_size(self, v):
        if self.widget is not None:
            self.actor.GetProperty().SetPointSize(v)
            self.widget.GetRenderWindow().Render()

    def render_image(self) -> np.ndarray | None:
        """Snapshot of the current view (used for screenshots)."""
        if self.widget is None:
            return None
        from vtkmodules.util.numpy_support import vtk_to_numpy
        from vtkmodules.vtkRenderingCore import vtkWindowToImageFilter

        rw = self.widget.GetRenderWindow()
        rw.Render()
        f = vtkWindowToImageFilter()
        f.SetInput(rw)
        f.Update()
        out = f.GetOutput()
        w, h, _ = out.GetDimensions()
        img = vtk_to_numpy(out.GetPointData().GetScalars()).reshape(h, w, -1)[::-1, :, :3]
        return np.ascontiguousarray(img)
