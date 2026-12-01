from __future__ import annotations

from pathlib import Path

import numpy as np

from .._qt import QtCore, QtWidgets
from . import theme
from ..io import infer_z, read_z_table

Qt = QtCore.Qt
W = QtWidgets
SOURCE_LABELS = {"file": "文件名", "interpolated": "插值（编号缺失或异常）", "index": "序号", "manual": "手动"}


class ZDialog(W.QDialog):
    """Edit the physical position of every section."""

    def __init__(self, paths: list[Path], z, sources, parent=None):
        super().__init__(parent)
        self.setWindowTitle("切片 Z 位置")
        self.resize(720, 660)
        self.paths = paths
        lay = W.QVBoxLayout(self)
        note = W.QLabel("Z 位置决定切片在堆栈中的物理间距：配准时距离越近的相邻切片权重越大，质控按间距评估相似度，"
                        "3D 预览和导出也按此间距排布。默认取文件名末尾的编号（如 3.demo_<b>40</b>），"
                        "编号缺失或打乱顺序的切片按前后插值。双击 Z 值可修改。")
        note.setWordWrap(True)
        lay.addWidget(note)
        self.table = W.QTableWidget(len(paths), 4)
        self.table.setHorizontalHeaderLabels(["#", "文件", "来源", "Z"])
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(26)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        header = self.table.horizontalHeader()
        for c in (0, 2, 3):
            header.setSectionResizeMode(c, W.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, W.QHeaderView.Stretch)
        lay.addWidget(self.table, 1)
        self._fill(z, sources)
        self.table.itemChanged.connect(self._edited)

        auto = W.QPushButton("从文件名识别")
        auto.clicked.connect(lambda: self._fill(*infer_z(paths)))
        index = W.QPushButton("按序号等间距")
        index.clicked.connect(lambda: self._fill(np.arange(len(paths), dtype=float), ["index"] * len(paths)))
        load = W.QPushButton("导入 CSV…")
        load.setToolTip("两列：切片序号或文件名, Z")
        load.clicked.connect(self._load_csv)
        row = W.QHBoxLayout()
        for b in (auto, index, load):
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        box = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel)
        box.accepted.connect(self._accept)
        box.rejected.connect(self.reject)
        lay.addWidget(box)

    def _fill(self, z, sources):
        self.table.blockSignals(True)
        self.sources = list(sources)
        for i, p in enumerate(self.paths):
            for c, text in enumerate((str(i), p.name, SOURCE_LABELS.get(sources[i], sources[i]), f"{z[i]:g}")):
                item = W.QTableWidgetItem(text)
                if c < 3:
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                if sources[i] == "interpolated":
                    item.setBackground(theme.current().qcolor("warn", 50))
                self.table.setItem(i, c, item)
        self.table.blockSignals(False)

    def _edited(self, item):
        if item.column() == 3:
            self.sources[item.row()] = "manual"
            self.table.blockSignals(True)
            self.table.item(item.row(), 2).setText(SOURCE_LABELS["manual"])
            self.table.blockSignals(False)

    def _load_csv(self):
        path, _ = W.QFileDialog.getOpenFileName(self, "选择 Z 位置表", "", "CSV (*.csv *.txt)")
        if not path:
            return
        try:
            z = read_z_table(path, self.paths)
        except Exception as e:
            W.QMessageBox.warning(self, "StackReg", str(e))
            return
        self._fill(z, ["manual"] * len(z))

    def _accept(self):
        try:
            self.z = np.array([float(self.table.item(i, 3).text()) for i in range(len(self.paths))])
        except ValueError:
            W.QMessageBox.warning(self, "StackReg", "Z 值必须是数字")
            return
        d = np.diff(self.z)
        if not (np.all(d > 0) or np.all(d < 0)):
            W.QMessageBox.warning(self, "StackReg", "Z 位置必须随切片顺序严格递增（或严格递减）")
            return
        self.accept()


class Export3DDialog(W.QDialog):
    def __init__(self, outdir: str, ion: str, z_spacing: float, parent=None):
        super().__init__(parent)
        self.setWindowTitle("导出 3D 数据")
        lay = W.QVBoxLayout(self)
        form = W.QFormLayout()
        self.out_edit = W.QLineEdit(outdir)
        browse = W.QPushButton("浏览…")
        browse.clicked.connect(self._browse)
        row = W.QHBoxLayout()
        row.addWidget(self.out_edit, 1)
        row.addWidget(browse)
        form.addRow("输出文件夹", row)
        self.ions_edit = W.QLineEdit(ion)
        self.ions_edit.setPlaceholderText("如 885.55, 152.00（取最接近的 m/z）")
        form.addRow("离子 / 特征", self.ions_edit)
        self.top_spin = W.QSpinBox()
        self.top_spin.setRange(0, 500)
        form.addRow("另加高变异特征前 N 个", self.top_spin)
        self.vol_check = W.QCheckBox("离子体数据 ion_volume.ome.tif（C×Z×Y×X，每张切片一层，Fiji / Napari 可直接打开）")
        self.vol_check.setChecked(bool(ion))
        self.csv_check = W.QCheckBox("点云 points.csv（每个点的 x, y, z 和所选离子强度）")
        self.csv_check.setChecked(True)
        self.ply_check = W.QCheckBox("点云 points.ply（按当前着色，ParaView / CloudCompare 可打开）")
        self.ply_check.setChecked(True)
        for c in (self.vol_check, self.csv_check, self.ply_check):
            form.addRow(c)
        lay.addLayout(form)
        note = W.QLabel(f"z = 切片 Z 位置 × {z_spacing:g}（左侧「Z 位置」中的换算系数）。体数据不在切片之间插值，"
                        "各层的实际 Z 位置另存于 *_planes.csv。")
        note.setWordWrap(True)
        note.setObjectName("note")
        lay.addWidget(note)
        box = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel)
        box.accepted.connect(self._accept)
        box.rejected.connect(self.reject)
        lay.addWidget(box)

    def _browse(self):
        d = W.QFileDialog.getExistingDirectory(self, "选择输出文件夹", self.out_edit.text())
        if d:
            self.out_edit.setText(d)

    def options(self) -> dict:
        return {
            "outdir": self.out_edit.text().strip(),
            "ions": [s.strip() for s in self.ions_edit.text().replace("，", ",").split(",") if s.strip()],
            "top": self.top_spin.value(),
            "volume": self.vol_check.isChecked(),
            "points_csv": self.csv_check.isChecked(),
            "ply": self.ply_check.isChecked(),
        }

    def _accept(self):
        o = self.options()
        if not o["outdir"]:
            W.QMessageBox.warning(self, "StackReg", "请设置输出文件夹")
            return
        if not (o["volume"] or o["points_csv"] or o["ply"]):
            W.QMessageBox.warning(self, "StackReg", "请至少选择一种导出格式")
            return
        if o["volume"] and not (o["ions"] or o["top"]):
            W.QMessageBox.warning(self, "StackReg", "导出体数据需要至少选择一个离子 / 特征")
            return
        self.accept()
