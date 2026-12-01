from __future__ import annotations

import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

from .. import __version__, qc
from . import theme
from .._qt import API, QtCore, QtGui, QtWidgets, exec_
from ..config import AlignConfig
from ..io import cache_dir, infer_z
from .dialogs import SOURCE_LABELS, Export3DDialog, ZDialog
from .landmarks import LandmarkPanel
from .output import available_output, default_output, migrate_output, reserve_output
from .plots import MetricsPlot
from .render import Renderer
from .view3d import Stack3DView
from .widgets import Job, Kpi, Titled, ViewGroup, ZoomView, disclosure, hbox

Qt = QtCore.Qt
W = QtWidgets
QShortcut = getattr(QtWidgets, "QShortcut", None) or QtGui.QShortcut  # moved to QtGui in Qt 6

MODE_LABELS = [("rigid", "刚性（旋转 + 平移）"), ("similarity", "相似（+ 等比缩放）"), ("affine", "仿射（+ 缩放/剪切）")]
CMAPS = ["magma", "viridis", "inferno", "plasma", "turbo", "cividis", "gray"]
COMPARE = ["双色叠加", "透明度混合", "棋盘格", "闪烁切换", "当前切片 + 对比切片轮廓",
           "非刚性形变网格"]
OVERLAY, BLEND, CHECKER, FLICKER, CONTOUR, GRID = range(6)
PAGE_MARGINS = (14, 12, 14, 10)


def spin(lo, hi, value, step=None, suffix="", double=False, tip=""):
    s = W.QDoubleSpinBox() if double else W.QSpinBox()
    s.setRange(lo, hi)
    if step is not None:
        s.setSingleStep(step)
    s.setValue(value)
    if suffix:
        s.setSuffix(suffix)
    if tip:
        s.setToolTip(tip)
    return s


def combo(items, tip=""):
    c = W.QComboBox()
    c.addItems(items)
    if tip:
        c.setToolTip(tip)
    return c


class MainWindow(W.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"StackReg {__version__} — 连续切片自动配准")
        screen = self.screen().availableGeometry()
        self.resize(min(1780, screen.width()), min(960, screen.height() - 40))
        self._compact = None
        self._wide_sidebar_open = True
        self._wide_list_open = True
        self.settings = QtCore.QSettings("StackReg", "StackReg")
        self.paths: list[Path] = []
        self.fs = self.fs_key = self.result = None
        self.metrics: list[dict] = []
        self.flags: list[bool] = []
        self.review_reasons = []
        self._dirty_tabs = set()
        self.ions = None
        self.ions_key = None
        self.z_override: list[float] | None = None
        self.exclude: set[int] = set()
        self.dirty = self._has_user_edits = False
        self.job: Job | None = None
        self.R = Renderer()
        self._flick = False

        self.flick_timer = QtCore.QTimer(self)
        self.flick_timer.setInterval(450)
        self.flick_timer.timeout.connect(self._on_flick)
        self.play_timer = QtCore.QTimer(self)
        self.play_timer.timeout.connect(self._play_step)

        self.R.set_background(theme.current().rgb("canvas"))
        right = W.QWidget()
        rl = W.QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)
        rl.addWidget(self._build_display_bar())
        rl.addWidget(self._build_tabs(), 1)
        self.splitter = W.QSplitter()
        self.splitter.setHandleWidth(1)
        self.sidebar = self._build_settings()
        self.splitter.addWidget(self.sidebar)
        self.splitter.addWidget(right)
        self.splitter.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Expanding)
        self.splitter.setStretchFactor(1, 1)
        self._sidebar_width = 400
        self.splitter.setSizes([self._sidebar_width, 1160])
        central = W.QWidget()
        cl = W.QVBoxLayout(central)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)
        cl.addWidget(self._build_header())
        cl.addWidget(self.splitter, 1)
        self.splitter.splitterMoved.connect(self._update_sidebar_button)
        self.setCentralWidget(central)
        self._build_menu()
        self.statusBar().showMessage("选择包含 .h5ad 切片的文件夹，然后点击「开始配准」")

        default_in = self.settings.value("input_dir", "")
        if not default_in and (Path.cwd() / "datasets").is_dir():
            default_in = str(Path.cwd() / "datasets")
        if default_in:
            self.in_edit.setText(default_in)
            self._scan_input()
        self._set_busy(False)
        self._adapt_layout(self.width())

    # ================================================================== layout
    def _build_menu(self):
        files = self.menuBar().addMenu("文件")
        self.open_act = files.addAction("打开工程…")
        self.open_act.setShortcut(QtGui.QKeySequence.Open)
        self.open_act.triggered.connect(self._open_project)
        self.save_act = files.addAction("保存工程…")
        self.save_act.setShortcut(QtGui.QKeySequence.Save)
        self.save_act.triggered.connect(self._save_project)
        self.import_act = files.addAction("导入 transforms.json…")
        self.import_act.triggered.connect(self._import_transforms)
        files.addSeparator()
        self.export3d_act = files.addAction("导出 3D 数据（体数据 / 点云）…")
        self.export3d_act.triggered.connect(self._export_3d)
        view = self.menuBar().addMenu("视图")
        group = QtWidgets.QActionGroup(self) if hasattr(QtWidgets, "QActionGroup") else QtGui.QActionGroup(self)
        for name, label in (("dark", "深色主题"), ("light", "浅色主题")):
            act = view.addAction(label)
            act.setCheckable(True)
            act.setChecked(theme.current().name == name)
            act.triggered.connect(lambda _=False, n=name: self._set_theme(n))
            group.addAction(act)
        tools = self.menuBar().addMenu("工具")
        tools.addAction("打开缓存文件夹", self._open_cache)
        tools.addAction("清除缓存（特征图 + 离子图索引）", self._clear_cache)

    def _build_header(self):
        bar = W.QFrame()
        bar.setObjectName("header")
        h = W.QHBoxLayout(bar)
        h.setContentsMargins(18, 10, 18, 10)
        h.setSpacing(10)
        self.sidebar_button = W.QToolButton()
        self.sidebar_button.setObjectName("sidebarToggle")
        self.sidebar_button.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self.sidebar_button.setFixedSize(26, 26)
        self.sidebar_button.setFocusPolicy(Qt.StrongFocus)
        self._set_sidebar_indicator(True)
        self.sidebar_button.clicked.connect(self._toggle_sidebar)
        h.addWidget(self.sidebar_button)
        brand = W.QHBoxLayout()
        brand.setSpacing(0)
        for text, name in (("Stack", "wordmark"), ("Reg", "wordmarkAccent")):
            label = W.QLabel(text)
            label.setObjectName(name)
            brand.addWidget(label)
        title = W.QVBoxLayout()
        title.setSpacing(0)
        title.addLayout(brand)
        tag = W.QLabel(f"连续切片自动配准 · v{__version__}")
        tag.setObjectName("tagline")
        title.addWidget(tag)
        h.addLayout(title)
        h.addSpacing(24)
        self.kpi = {key: Kpi(label) for key, label in (
            ("sections", "切片"), ("reference", "参考切片"), ("dice", "相邻 Dice 前 → 后"),
            ("corr", "分子相关 前 → 后"), ("damaged", "疑似破损"))}
        for k in self.kpi.values():
            h.addWidget(k)
        self.review_button = W.QPushButton("需要检查")
        self.review_button.setToolTip("打开第一对需要检查的切片")
        self.review_button.clicked.connect(lambda: self._goto_review_pair(first=True))
        self.review_button.setEnabled(False)
        h.addWidget(self.review_button)
        h.addStretch(1)
        return bar

    def _toggle_sidebar(self):
        left, right = self.splitter.sizes()
        if left and not self.sidebar.isHidden():
            self._sidebar_width = left
            self.sidebar.hide()
        else:
            self.sidebar.show()
            self.splitter.setSizes([self._sidebar_width, max(1, left + right - self._sidebar_width)])
        self._update_sidebar_button()

    def _update_sidebar_button(self):
        width = self.splitter.sizes()[0]
        if width:
            self._sidebar_width = width
        self._set_sidebar_indicator(not self.sidebar.isHidden() and bool(width))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.centralWidget() is not None:
            self._adapt_layout(event.size().width())

    def _adapt_layout(self, width):
        compact = width < 1600
        if compact == self._compact:
            return
        if compact:
            if self._compact is False:
                left = self.splitter.sizes()[0]
                self._wide_sidebar_open = bool(left) and not self.sidebar.isHidden()
                if self._wide_sidebar_open:
                    self._sidebar_width = left
                self._wide_list_open = self.list_button.isChecked()
            self.sidebar.hide()
        elif self._compact is True:
            self.sidebar.setVisible(self._wide_sidebar_open)
            if self._wide_sidebar_open:
                left = self._sidebar_width
                self.splitter.setSizes([left, max(1, width - left)])
        self._compact = compact
        self.list_button.setChecked(not compact and self._wide_list_open)
        self._update_sidebar_button()

    def _set_sidebar_indicator(self, expanded):
        action = "收起侧栏" if expanded else "展开侧栏"
        self.sidebar_button.setText("‹" if expanded else "›")
        self.sidebar_button.setToolTip(action)
        self.sidebar_button.setAccessibleName(action)

    def _update_kpis(self):
        res = self.result
        if res is None:
            n = len(self.paths)
            self.kpi["sections"].set(str(n) if n else "—")
            for k in ("reference", "dice", "corr", "damaged"):
                self.kpi[k].set("—")
            return
        mean = {k: np.mean([m[k] for m in self.metrics]) for k in ("dice_before", "dice_after", "corr_before",
                                                                   "corr_after")}
        self.kpi["sections"].set(str(len(res)))
        self.kpi["reference"].set(f"#{res.reference}", "accent", res.images[res.reference].name)
        self.kpi["dice"].set(f"{mean['dice_before']:.3f} → {mean['dice_after']:.3f}")
        self.kpi["corr"].set(f"{mean['corr_before']:.3f} → {mean['corr_after']:.3f}")
        n_bad = sum(self.flags)
        self.review_button.setText(f"需要检查 · {n_bad} 对")
        self.review_button.setEnabled(n_bad > 0 and self.tabs.isEnabled())
        self.review_next.setVisible(n_bad > 0)
        bad = sorted(res.damaged | set(res.cfg.exclude))
        self.kpi["damaged"].set(", ".join(map(str, bad)) if bad else "无", "warn" if bad else "",
                                "不作为相邻切片的配准目标")

    def _update_legend(self):
        t = theme.current()
        self.ov_legend.setText(f"<span style='color:{t.accent}'>■</span> 参考切片　　"
                               f"<span style='color:{t.warn}'>■</span> 疑似破损 / 已排除")

    def _set_theme(self, name):
        t = theme.THEMES[name]
        theme.apply(W.QApplication.instance(), t)
        self.settings.setValue("theme", name)
        self.R.set_background(t.rgb("canvas"))
        for v in self.findChildren(ZoomView):
            v.apply_theme()
        self.metrics_plot.apply_theme()
        self.view3d.apply_theme()
        self._update_legend()
        if self.result is not None:
            self._populate_table()
            self._refresh_all()

    def _build_settings(self):
        panel = W.QWidget()
        panel.setObjectName("sidebarBody")
        lay = W.QVBoxLayout(panel)
        lay.setContentsMargins(12, 4, 12, 12)
        lay.setSpacing(4)

        data = W.QGroupBox("数据")
        f = W.QFormLayout(data)
        self.in_edit = W.QLineEdit()
        self.in_edit.editingFinished.connect(self._scan_input)
        f.addRow("输入文件夹", self._with_browse(self.in_edit, self._browse_input))
        self._custom_output = self.settings.value("custom_output_dir")
        if self._custom_output is None:
            legacy = self.settings.value("output_dir", "")
            self._custom_output = migrate_output(legacy, self.settings.value("input_dir", ""))
            self.settings.setValue("custom_output_dir", self._custom_output)
        self.out_edit = W.QLineEdit(self._custom_output)
        self.out_edit.setToolTip("默认随输入文件夹更新。手动指定后会保留；清空可恢复默认。")
        self.out_edit.textChanged.connect(self._remember_output)
        self.out_edit.editingFinished.connect(self._sync_output)
        self.key_edit = W.QLineEdit("spatial")
        self.key_edit.setToolTip("输入坐标所在的 obsm 键；找不到时使用 obs['x'], obs['y']")
        self.found_label = W.QLabel("尚未选择文件夹")
        self.found_label.setObjectName("sectionCaption")
        self.found_label.setWordWrap(True)
        f.addRow(self.found_label)
        lay.addWidget(data)

        zg = W.QWidget()
        f = W.QFormLayout(zg)
        self.z_label = W.QLabel("—")
        self.z_label.setObjectName("hint")
        self.z_label.setWordWrap(True)
        z_btn = W.QPushButton("查看 / 编辑…")
        z_btn.clicked.connect(self._edit_z)
        f.addRow(self.z_label)
        f.addRow(z_btn)
        self.zspacing_spin = spin(0.001, 1e6, 1.0, 0.1, double=True,
                                  tip="每个 Z 编号对应多少 x/y 坐标单位，用于导出 3D 坐标。\n"
                                      "例：像素 50 µm、坐标单位为像素、编号间隔 = 10 µm 切片厚度 → 0.2")
        self.zspacing_spin.setDecimals(4)
        self.zspacing_spin.valueChanged.connect(self._on_zspacing)
        f.addRow("Z 换算系数", self.zspacing_spin)

        reg = W.QGroupBox("配准参数")
        f = W.QFormLayout(reg)
        self.mode_combo = combo([m[1] for m in MODE_LABELS],
                                "同一样本的连续切片一般用刚性即可；切片有收缩/拉伸时可选相似或仿射")
        f.addRow("变换类型", self.mode_combo)
        self.ref_combo = combo(["自动选择（推荐）"], "所有切片都会对齐到参考切片的坐标系。自动模式在中间三分之一的切片里\n"
                                                  "挑选与相邻切片最一致的一张，避开破损切片")
        f.addRow("参考切片", self.ref_combo)
        lay.addWidget(reg)

        advanced = W.QWidget()
        f = W.QFormLayout(advanced)
        f.addRow("坐标键 (obsm)", self.key_edit)
        self.rot_spin = spin(0, 180, 180, suffix="°", tip="粗搜索的旋转范围 ±N 度；180 表示全方位搜索")
        f.addRow("旋转搜索范围 ±", self.rot_spin)
        self.step_spin = spin(0.5, 15, 3.0, suffix="°", double=True)
        f.addRow("角度步长", self.step_spin)
        self.flip_check = W.QCheckBox("检测镜像（翻面贴片）的切片")
        f.addRow(self.flip_check)
        self.maskw_spin = spin(0.0, 1.0, 0.3, 0.05, double=True, tip="相似度 = w × 组织轮廓重叠 + (1-w) × 分子特征相关性")
        f.addRow("轮廓权重", self.maskw_spin)
        self.neigh_spin = spin(1, 4, 2, tip="每张切片对齐到最近 N 张已配准切片的加权融合图，可抑制误差累积、跨过单张破损切片")
        f.addRow("融合相邻切片数", self.neigh_spin)
        self.ncomp_spin = spin(3, 30, 8, tip="所有切片共享的 PCA 主成分个数，作为配准用的多通道特征图")
        f.addRow("PCA 通道数", self.ncomp_spin)
        self.damaged_check = W.QCheckBox("自动检测并跳过破损切片")
        self.damaged_check.setChecked(True)
        self.damaged_check.setToolTip("与前后两张都不一致、而前后两张彼此一致的切片视为破损；\n"
                                      "其外侧的切片会跳过它，直接对齐到更可靠的切片")
        f.addRow(self.damaged_check)

        nr = W.QWidget()
        f = W.QFormLayout(nr)
        self.nr_check = W.QCheckBox("启用（校正组织局部形变，较慢）")
        f.addRow(self.nr_check)
        self.nr_smooth = spin(0.5, 10, 2.0, double=True, tip="越大形变越平滑、越保守")
        f.addRow("平滑度", self.nr_smooth)
        self.nr_iters = spin(5, 300, 50)
        f.addRow("每层迭代次数", self.nr_iters)

        exp = W.QWidget()
        f = W.QFormLayout(exp)
        f.addRow("输出文件夹", self._with_browse(self.out_edit, self._browse_output))
        self.h5ad_check = W.QCheckBox("写出配准后的 h5ad（保留全部原始数据）")
        self.h5ad_check.setChecked(True)
        f.addRow(self.h5ad_check)
        self.outkey_edit = W.QLineEdit("spatial_aligned")
        f.addRow("新坐标键 (obsm)", self.outkey_edit)
        self.report_check = W.QCheckBox("生成质控图和对齐后的图像堆栈")
        self.report_check.setChecked(True)
        f.addRow(self.report_check)
        for title, content in (("高级配准参数", advanced), ("切片间距（Z）", zg),
                               ("非刚性微调", nr), ("导出选项", exp)):
            toggle = disclosure(title, content)
            toggle.setObjectName("settingsFold")
            lay.addWidget(toggle, 0, Qt.AlignLeft)
            lay.addWidget(content)
            if content is nr:
                self.nr_check.toggled.connect(
                    lambda enabled, button=toggle: button.setText("非刚性微调 · 已启用" if enabled else "非刚性微调"))
        lay.addStretch(1)

        scroll = W.QScrollArea()
        scroll.setObjectName("sidebarScroll")
        scroll.setWidget(panel)
        self.settings_panel = panel
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        footer = W.QWidget()
        footer.setObjectName("sidebarFooter")
        footer.setAttribute(Qt.WA_StyledBackground, True)
        fl = W.QVBoxLayout(footer)
        fl.setContentsMargins(12, 12, 12, 12)
        fl.setSpacing(8)
        self.run_btn = W.QPushButton("开始配准")
        self.run_btn.setObjectName("primary")
        self.run_btn.clicked.connect(self._on_run)
        self.export_btn = W.QPushButton("导出结果")
        self.export_btn.setMinimumHeight(36)
        self.export_btn.clicked.connect(self._on_export)
        fl.addLayout(hbox(self.run_btn, self.export_btn))
        self.run_btn.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Fixed)
        self.progress = W.QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        fl.addWidget(self.progress)
        self.log = W.QPlainTextEdit()
        self.log.setObjectName("console")
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        self.log.setFixedHeight(150)
        self.log_button = disclosure("运行日志", self.log)
        self.log_button.setObjectName("settingsFold")
        self.log_summary = W.QLabel("就绪")
        self.log_summary.setTextFormat(Qt.PlainText)
        self.log_summary.setObjectName("hint")
        self.log_summary.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        log_row = W.QHBoxLayout()
        log_row.addWidget(self.log_button)
        log_row.addWidget(self.log_summary, 1)
        fl.addLayout(log_row)
        fl.addWidget(self.log)

        side = W.QWidget()
        side.setObjectName("sidebar")
        sl = W.QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(0)
        sl.addWidget(scroll, 1)
        sl.addWidget(footer)
        margins = lay.contentsMargins()
        expanded_width = max(group.sizeHint().width() for group in (advanced, zg, nr, exp))
        body_width = max(panel.sizeHint().width(), expanded_width + margins.left() + margins.right())
        side.setMinimumWidth(body_width + scroll.verticalScrollBar().sizeHint().width() + 8)
        return side

    def _with_browse(self, edit, slot):
        w = W.QWidget()
        h = W.QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(edit, 1)
        b = W.QPushButton("浏览…")
        b.clicked.connect(slot)
        h.addWidget(b)
        return w

    def _build_display_bar(self):
        bar = W.QFrame()
        bar.setObjectName("toolbar")
        self.src_combo = combo(["PCA 伪彩（配准所用特征）", "单个离子 / 特征"],
                               "所有视图（总览、浏览、对比、虚拟切面、3D）统一使用这里选择的着色")
        self.src_combo.currentIndexChanged.connect(self._on_source)
        self.ion_edit = W.QLineEdit()
        self.ion_edit.setPlaceholderText("输入 m/z 或特征名，回车")
        self.ion_edit.setMinimumWidth(170)
        self.ion_edit.returnPressed.connect(lambda: self._apply_ion(self.ion_edit.text()))
        self.top_combo = combo(["高变异特征…"], "按全部切片中的方差排序，快速挑选有空间结构的离子")
        self.top_combo.activated.connect(self._on_top_pick)
        self.cmap_combo = combo(CMAPS)
        self.cmap_combo.currentTextChanged.connect(self._on_cmap)
        self.range_label = W.QLabel("")
        self.range_label.setObjectName("rangeLabel")
        self.range_label.setToolTip("log 归一化强度，全部切片使用同一显示范围")
        self.ion_controls = W.QWidget()
        ion_layout = hbox("特征", self.ion_edit, self.top_combo, "色图", self.cmap_combo, self.range_label)
        ion_layout.setContentsMargins(0, 0, 0, 0)
        self.ion_controls.setLayout(ion_layout)
        self.ion_controls.hide()
        lay = hbox("着色", self.src_combo, self.ion_controls, None)
        lay.setContentsMargins(14, 6, 14, 6)
        bar.setLayout(lay)
        bar.setSizePolicy(W.QSizePolicy.Preferred, W.QSizePolicy.Fixed)
        self.display_bar = bar
        return bar

    def _build_tabs(self):
        self.tabs = W.QTabWidget()
        self.landmarks = LandmarkPanel(self)
        self.landmarks.changed.connect(self._after_manual_change)
        self.metrics_plot = MetricsPlot()
        self.metrics_plot.sectionClicked.connect(self._goto_section)
        self.view3d = Stack3DView()
        for page, title in ((self._tab_overview(), "总览"), (self._tab_player(), "切片浏览"),
                            (self._tab_inspect(), "逐张检查 / 手动修正"), (self.landmarks, "关键点配准"),
                            (self._tab_reslice(), "堆栈虚拟切面"), (self.metrics_plot, "质量曲线"),
                            (self.view3d, "3D 预览")):
            # Each page negotiates its own viewport; a hidden plot or 3-D toolbar
            # must not set the minimum size of the inspection page.
            viewport = W.QScrollArea()
            viewport.setFrameShape(W.QFrame.NoFrame)
            viewport.setWidgetResizable(True)
            viewport.setWidget(page)
            self.tabs.addTab(viewport, title)
        self.tabs.currentChanged.connect(lambda *_: self._on_tab())
        return self.tabs

    def _tab_overview(self):
        w = W.QWidget()
        v = W.QVBoxLayout(w)
        v.setContentsMargins(*PAGE_MARGINS)
        self.ov_state = combo(["配准后", "配准前（仅质心对齐）"])
        self.ov_state.currentIndexChanged.connect(lambda *_: self._update_overview())
        self.ov_legend = W.QLabel()
        self.ov_legend.setObjectName("note")
        self._update_legend()
        v.addLayout(hbox("显示", self.ov_state, None, self.ov_legend))
        self.ov_view = ZoomView("运行配准后在此显示全部切片")
        v.addWidget(self.ov_view, 1)
        return w

    def _tab_player(self):
        w = W.QWidget()
        v = W.QVBoxLayout(w)
        v.setContentsMargins(*PAGE_MARGINS)
        self.pl_slider = W.QSlider(Qt.Horizontal)
        self.pl_slider.valueChanged.connect(lambda *_: self._update_player())
        self.pl_prev = W.QPushButton("◀")
        self.pl_next = W.QPushButton("▶")
        self.pl_play = W.QPushButton("播放")
        self.pl_play.setCheckable(True)
        self.pl_prev.clicked.connect(lambda: self._step_player(-1))
        self.pl_next.clicked.connect(lambda: self._step_player(1))
        self.pl_play.toggled.connect(self._toggle_play)
        for b in (self.pl_prev, self.pl_next):
            b.setObjectName("icon")
            b.setFixedWidth(38)
        self.pl_play.setMinimumWidth(72)
        self.pl_fps = spin(1, 30, 4, suffix=" 张/秒")
        self.pl_fps.valueChanged.connect(lambda *_: self._toggle_play(self.pl_play.isChecked()))
        self.pl_loop = W.QCheckBox("循环")
        self.pl_loop.setChecked(True)
        self.pl_state = combo(["配准后", "配准前（仅质心对齐）"])
        self.pl_state.currentIndexChanged.connect(lambda *_: self._update_player())
        self.pl_onion = combo(["不叠加", "叠加上一张轮廓", "叠加上一张（半透明）"],
                              "逐张翻看时与上一张对照，配准好的切片轮廓应基本重合")
        self.pl_onion.currentIndexChanged.connect(lambda *_: self._update_player())
        self.pl_label = W.QLabel("")
        self.pl_label.setObjectName("info")
        self.pl_label.setMinimumWidth(80)
        v.addLayout(hbox(self.pl_prev, self.pl_play, self.pl_next, self.pl_slider, self.pl_label))
        v.addLayout(hbox("速度", self.pl_fps, self.pl_loop, "  显示", self.pl_state, "  对照", self.pl_onion, None))
        self.pl_info = W.QLabel("")
        self.pl_info.setObjectName("info")
        v.addWidget(self.pl_info)
        self.pl_view = ZoomView("运行配准后可逐张浏览")
        self.pl_view.hovered.connect(lambda c, r: self._hover(c, r, self.pl_slider.value(),
                                                              self.pl_state.currentIndex() == 0))
        v.addWidget(self.pl_view, 1)
        keys = W.QLabel("快捷键：← / → 上一张 / 下一张，空格 播放/暂停")
        keys.setObjectName("note")
        v.addWidget(keys)
        for key, fn in ((Qt.Key_Left, lambda: self._step_player(-1)), (Qt.Key_Right, lambda: self._step_player(1)),
                        (Qt.Key_Space, lambda: self.pl_play.toggle())):
            sc = QShortcut(QtGui.QKeySequence(key), w)
            sc.setContext(Qt.WidgetWithChildrenShortcut)
            sc.activated.connect(fn)
        return w

    def _tab_inspect(self):
        w = W.QWidget()
        g = W.QHBoxLayout(w)
        g.setContentsMargins(*PAGE_MARGINS)
        g.setSpacing(12)
        self.table = W.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["编号", "名称", "状态"])
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(W.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(28)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setHighlightSections(False)
        self.table.itemSelectionChanged.connect(self._on_select)
        self.table.horizontalHeader().setSectionResizeMode(1, W.QHeaderView.Stretch)
        self.table.setFixedWidth(245)
        self.table.horizontalHeader().setMaximumSectionSize(185)
        g.addWidget(self.table)

        right = W.QWidget()
        rv = W.QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(8)
        self.list_button = W.QToolButton()
        self.list_button.setText("切片列表")
        self.list_button.setCheckable(True)
        self.list_button.setChecked(True)
        self.list_button.toggled.connect(self.table.setVisible)
        self.pair_context = W.QLabel("尚未选择切片")
        self.pair_context.setObjectName("viewTitle")
        self.detail_button = W.QToolButton()
        self.detail_button.setText("详情")
        self.detail_button.setCheckable(True)
        self.detail_button.setEnabled(False)
        self.review_next = W.QPushButton("下一对待查切片")
        self.review_next.clicked.connect(lambda: self._goto_review_pair(first=False))
        self.review_next.hide()
        rv.addLayout(hbox(self.list_button, self.pair_context, None, self.review_next, self.detail_button))
        self.section_details = W.QLabel()
        self.section_details.setWordWrap(True)
        self.section_details.setTextFormat(Qt.PlainText)
        self.section_details.setObjectName("info")
        rv.addWidget(self.section_details)
        self.section_details.hide()
        self.detail_button.toggled.connect(self.section_details.setVisible)
        self.table.cellClicked.connect(lambda *_: self.detail_button.setChecked(True))
        self.table.cellActivated.connect(lambda *_: self.detail_button.setChecked(True))
        self.cmp_combo = combo(["上一张切片", "下一张切片"])
        self.cmp_combo.currentIndexChanged.connect(self._update_inspect_context)
        self.cmp_combo.currentIndexChanged.connect(self._refresh_pair)
        self.disp_combo = combo(COMPARE)
        self.disp_combo.currentIndexChanged.connect(lambda *_: self._on_compare_mode())
        self.param_label = W.QLabel("")
        self.param_slider = W.QSlider(Qt.Horizontal)
        self.param_slider.setFixedWidth(160)
        self.param_slider.valueChanged.connect(lambda *_: self._refresh_pair())
        rv.addLayout(hbox("对比", self.cmp_combo, "  方式", self.disp_combo, self.param_label, self.param_slider, None))
        self.pair_before = ZoomView()
        self.pair_after = ZoomView()
        self.pair_group = ViewGroup(self.pair_before, self.pair_after)
        self.pair_before.hovered.connect(lambda c, r: self._hover_pair(c, r, False))
        self.pair_after.hovered.connect(lambda c, r: self._hover_pair(c, r, True))
        self.t_before = Titled(self.pair_before, "配准前（仅质心对齐）")
        self.t_after = Titled(self.pair_after, "配准后")
        rv.addLayout(hbox(self.t_before, self.t_after), 1)
        self.pair_note = W.QLabel("")
        self.pair_note.setObjectName("warnNote")
        self.pair_note.setWordWrap(True)
        self.pair_note.hide()
        rv.addWidget(self.pair_note)

        man = W.QGroupBox("手动修正当前切片（在配准后坐标系中，绕切片中心）")
        mg = W.QVBoxLayout(man)
        self.d_angle = spin(-180, 180, 0, 0.5, "°", double=True)
        self.d_tx = spin(-1000, 1000, 0, 0.5, " px", double=True)
        self.d_ty = spin(-1000, 1000, 0, 0.5, " px", double=True)
        self.d_flip = W.QCheckBox("镜像")
        self.propagate = W.QCheckBox("同时移动远离参考切片一侧的后续切片")
        self.propagate.setChecked(True)
        for s in (self.d_angle, self.d_tx, self.d_ty):
            s.valueChanged.connect(lambda *_: self._refresh_pair())
        self.d_flip.toggled.connect(lambda *_: self._refresh_pair())
        mg.addLayout(hbox("旋转", self.d_angle, "平移 X", self.d_tx, "平移 Y", self.d_ty, self.d_flip))
        self.apply_btn = W.QPushButton("应用修正")
        self.apply_btn.clicked.connect(self._apply_manual)
        self.undo_btn = W.QPushButton("撤销上次修正")
        self.undo_btn.clicked.connect(self._undo_manual)
        reset = W.QPushButton("清零输入")
        reset.clicked.connect(self._reset_manual_inputs)
        mg.addLayout(hbox(self.propagate, None, self.apply_btn, self.undo_btn, reset))
        rv.addWidget(man)

        self.excl_btn = W.QPushButton("排除此切片（不作为配准目标）")
        self.excl_btn.setObjectName("ghost")
        self.excl_btn.setToolTip("破损切片不再作为相邻切片的配准目标，其外侧的切片会重新配准、直接对齐到更可靠的切片")
        self.excl_btn.clicked.connect(self._toggle_exclude)
        self.nr_cur_btn = W.QPushButton("非刚性微调：当前切片")
        self.nr_cur_btn.clicked.connect(lambda: self._run_nonrigid(False))
        self.nr_all_btn = W.QPushButton("全部切片")
        self.nr_all_btn.clicked.connect(lambda: self._run_nonrigid(True))
        self.nr_cur_btn.setToolTip("使用左侧「非刚性微调」中的参数；只在能提高与相邻切片一致性时保留形变")
        rv.addLayout(hbox(self.excl_btn, None, self.nr_cur_btn, self.nr_all_btn))
        g.addWidget(right, 1)
        self._on_compare_mode()
        return w

    def _tab_reslice(self):
        w = W.QWidget()
        rl = W.QVBoxLayout(w)
        rl.setContentsMargins(*PAGE_MARGINS)
        self.row_slider = W.QSlider(Qt.Horizontal)
        self.col_slider = W.QSlider(Qt.Horizontal)
        self.thick_spin = spin(1, 20, 4)
        for s in (self.row_slider, self.col_slider, self.thick_spin):
            s.valueChanged.connect(lambda *_: self._update_reslice())
        rl.addLayout(hbox("横切位置（行）", self.row_slider, "纵切位置（列）", self.col_slider, "层厚", self.thick_spin))
        grid = W.QGridLayout()
        self.rs_ref = ZoomView()
        self.rs_row_b, self.rs_row_a = ZoomView(), ZoomView()
        self.rs_col_b, self.rs_col_a = ZoomView(), ZoomView()
        self.rs_groups = (ViewGroup(self.rs_row_b, self.rs_row_a), ViewGroup(self.rs_col_b, self.rs_col_a))
        for view, axis, aligned in ((self.rs_row_b, 0, False), (self.rs_row_a, 0, True),
                                    (self.rs_col_b, 1, False), (self.rs_col_a, 1, True)):
            view.hovered.connect(lambda c, r, a=axis, al=aligned: self._hover_reslice(c, r, a, al))
        grid.addWidget(Titled(self.rs_ref, "参考切片（红=横切线，蓝=纵切线）"), 0, 0, 2, 1)
        grid.addWidget(Titled(self.rs_row_b, "横切面：配准前"), 0, 1)
        grid.addWidget(Titled(self.rs_row_a, "横切面：配准后"), 0, 2)
        grid.addWidget(Titled(self.rs_col_b, "纵切面：配准前"), 1, 1)
        grid.addWidget(Titled(self.rs_col_a, "纵切面：配准后"), 1, 2)
        for c in range(3):
            grid.setColumnStretch(c, 1)
        rl.addLayout(grid, 1)
        note = W.QLabel("每一行像素条对应一张切片（自上而下为切片 0 → N）。配准越好，组织边界和内部结构越连续。")
        note.setObjectName("note")
        rl.addWidget(note)
        return w

    # ================================================================== helpers
    def _log(self, msg):
        self.log.appendPlainText(msg)
        latest = msg.rstrip().rsplit("\n", 1)[-1]
        self.log_summary.setText(latest)
        self.log_summary.setToolTip(latest)

    def _set_busy(self, busy: bool):
        has = self.result is not None
        self.review_button.setEnabled(not busy and any(self.flags))
        self.settings_panel.setEnabled(not busy)
        self.run_btn.setEnabled(not busy)
        self.export_btn.setEnabled(not busy and has)
        self.display_bar.setEnabled(not busy and has)
        self.tabs.setEnabled(not busy)  # background jobs may be changing the result
        self._update_undo_button()
        for w in (self.apply_btn, self.excl_btn, self.nr_cur_btn, self.nr_all_btn,
                  self.save_act, self.export3d_act):
            w.setEnabled(not busy and has)
        for w in (self.open_act, self.import_act):
            w.setEnabled(not busy)

    def _browse_input(self):
        d = W.QFileDialog.getExistingDirectory(self, "选择切片文件夹", self.in_edit.text())
        if d:
            self.in_edit.setText(d)
            self._scan_input()

    def _browse_output(self):
        d = W.QFileDialog.getExistingDirectory(self, "选择输出文件夹", self.out_edit.text() or self.in_edit.text())
        if d:
            self.out_edit.setText(d)
            self._remember_output(d)

    def _remember_output(self, text):
        self._custom_output = text.strip()
        self.settings.setValue("custom_output_dir", self._custom_output)

    def _sync_output(self):
        if not self._custom_output:
            folder = self.in_edit.text().strip()
            path = str(default_output(folder)) if folder else ""
            self.out_edit.blockSignals(True)
            self.out_edit.setText(path)
            self.out_edit.blockSignals(False)

    def _result_output(self):
        return Path(self._custom_output) if self._custom_output else default_output(self.result.images[0].path.parent)

    def _scan_input(self):
        from ..io import discover_slices, slice_name

        text = self.in_edit.text().strip()
        self._sync_output()
        selected = self.ref_combo.currentData()
        try:
            self.paths = discover_slices(text) if text else []
        except OSError as e:
            self.paths = []
            self.found_label.setText(f"<span style='color:{theme.current().danger}'>{e}</span>")
        if not text:
            self.found_label.clear()

        self.ref_combo.clear()
        self.ref_combo.addItem("自动选择（推荐）")
        for i, path in enumerate(self.paths):
            self.ref_combo.addItem(f"{i}: {slice_name(path)}", str(path.resolve()))
        self._select_reference_path(selected)
        if not self.paths:
            return
        self.found_label.setText(f"找到 {len(self.paths)} 张切片，按文件名开头数字排序：<br>"
                                 f"{self.paths[0].name} … {self.paths[-1].name}")
        if self.z_override is not None and len(self.z_override) != len(self.paths):
            self.z_override = None
        self._update_z_label()
        self.settings.setValue("input_dir", text)
        if self.result is None:
            self._update_kpis()

    def _select_reference_path(self, path):
        row = 0
        if path is not None:
            row = self.ref_combo.findData(path)
            if row < 0:
                self.ref_combo.addItem(f"未找到：{Path(path).name}", path)
                row = self.ref_combo.count() - 1
        self.ref_combo.setCurrentIndex(row)

    def _config(self) -> AlignConfig:
        ref = self.ref_combo.currentIndex() - 1
        return AlignConfig(
            spatial_key=self.key_edit.text().strip() or "spatial", n_components=self.ncomp_spin.value(),
            mode=MODE_LABELS[self.mode_combo.currentIndex()][0], allow_flip=self.flip_check.isChecked(),
            max_rotation=float(self.rot_spin.value()), angle_step=self.step_spin.value(),
            mask_weight=self.maskw_spin.value(), n_neighbors=self.neigh_spin.value(),
            reference=ref if ref >= 0 else None, nonrigid=self.nr_check.isChecked(),
            nonrigid_smooth=self.nr_smooth.value(), nonrigid_iters=self.nr_iters.value(),
            z_positions=self.z_override, z_spacing=self.zspacing_spin.value(), exclude=sorted(self.exclude),
            auto_damaged=self.damaged_check.isChecked(),
        )

    def _apply_config(self, cfg: AlignConfig):
        """Show a loaded result's settings in the panel, so a re-run reproduces it."""
        self.key_edit.setText(cfg.spatial_key)
        self.mode_combo.setCurrentIndex([m[0] for m in MODE_LABELS].index(cfg.mode))
        self.rot_spin.setValue(int(cfg.max_rotation))
        self.step_spin.setValue(cfg.angle_step)
        self.flip_check.setChecked(cfg.allow_flip)
        self.maskw_spin.setValue(cfg.mask_weight)
        self.neigh_spin.setValue(cfg.n_neighbors)
        self.ncomp_spin.setValue(cfg.n_components)
        self.damaged_check.setChecked(cfg.auto_damaged)
        self.nr_check.setChecked(cfg.nonrigid)
        self.nr_smooth.setValue(cfg.nonrigid_smooth)
        self.nr_iters.setValue(cfg.nonrigid_iters)
        self.zspacing_spin.blockSignals(True)
        self.zspacing_spin.setValue(cfg.z_spacing)
        self.zspacing_spin.blockSignals(False)
        self.z_override = list(cfg.z_positions) if cfg.z_positions is not None else None
        self.exclude = set(cfg.exclude)

    # ================================================================== Z positions
    def _current_z(self):
        if self.result is not None:
            return self.result.z, self.result.z_source
        if self.z_override is not None:
            return np.asarray(self.z_override, float), ["manual"] * len(self.z_override)
        if self.paths:
            return infer_z(self.paths)
        return None, None

    def _update_z_label(self):
        z, src = self._current_z()
        if z is None:
            self.z_label.setText("—")
            return
        gaps = np.abs(np.diff(z))
        usual = float(np.median(gaps)) if len(gaps) else 0.0
        odd = int(np.sum(np.abs(gaps - usual) > 1e-6))
        kind = {"file": "文件名编号", "index": "序号（等间距）", "manual": "手动设置"}
        main = max(set(src), key=src.count)
        text = f"来源：{kind.get(main, main)}；常规间距 {usual:g}"
        if odd:
            text += f"，<b>{odd} 处间距不同</b>"
        n_interp = src.count("interpolated")
        if n_interp:
            text += f"；{n_interp} 张切片的编号缺失或异常，已插值"
        self.z_label.setText(text)

    def _edit_z(self):
        if not self.paths and self.result is None:
            return
        z, src = self._current_z()
        paths = [img.path for img in self.result.images] if self.result is not None else self.paths
        dlg = ZDialog(paths, z, src, self)
        if not exec_(dlg):
            return
        auto_z, auto_src = infer_z(paths)
        same = np.allclose(dlg.z, auto_z) and dlg.sources == auto_src
        self.z_override = None if same else dlg.z.tolist()
        if self.result is not None:
            res = self.result
            res.z, res.z_source = dlg.z.copy(), list(auto_src if same else dlg.sources)
            res.cfg.z_positions = self.z_override
            self._log("已更新 Z 位置（质控指标按新间距重新评估；配准权重在下次运行时生效）")
            self._populate_table(recompute=True)
            self.view3d.set_z(res.z)
            self.view3d.refresh()
            self._mark_dirty()
        self._update_z_label()

    def _on_zspacing(self, v):
        if self.result is not None:
            self.result.cfg.z_spacing = v
            self._mark_dirty()

    def _mark_dirty(self):
        self.dirty = self._has_user_edits = True

    def _start(self, fn, on_done):
        self._set_busy(True)
        self.progress.setValue(0)
        self.job = Job(fn)
        self.job.progress.connect(self._on_progress)
        self.job.done.connect(on_done)
        self.job.failed.connect(self._on_failed)
        self.job.finished.connect(lambda: self._set_busy(False))
        self.job.start()

    def _on_progress(self, frac, msg):
        self.progress.setValue(int(max(0.0, min(1.0, frac)) * 1000))
        self._log(msg)
        self.statusBar().showMessage(msg)

    def _on_failed(self, tb):
        self._sync_color_controls()
        self._show_logged_error("出错了", tb)

    def _show_logged_error(self, title, details):
        self._log(details)
        self.log_button.setChecked(True)
        if self.sidebar.isHidden() or self.splitter.sizes()[0] == 0:
            self._toggle_sidebar()
        W.QMessageBox.critical(self, title, details.strip().splitlines()[-1] + "\n\n详细信息见运行日志。")

    # ================================================================== run / export
    def _on_run(self):
        self._scan_input()
        if self.ref_combo.currentIndex() > len(self.paths):
            name = Path(self.ref_combo.currentData()).name
            W.QMessageBox.warning(self, "参考切片缺失", f"当前输入中找不到参考切片 {name}。请重新选择参考切片或选择自动模式。")
            return
        if not self.paths:
            W.QMessageBox.warning(self, "StackReg", "请先选择包含至少 2 个 .h5ad 文件的输入文件夹。")
            return
        if self._has_user_edits and not self._confirm_discard(
                "当前结果有未保存的修改。先保存工程再配准，还是放弃修改并运行？"):
            return
        cfg = self._config()
        paths = list(self.paths)
        previous_fs, previous_key = self.fs, self.fs_key
        self._log(f"===== 开始配准：{len(paths)} 张切片，模式 {cfg.mode}{'，非刚性微调' if cfg.nonrigid else ''} =====")

        def job(progress):
            from ..pipeline import align_stack
            from ..project import feature_cache_key, load_or_build_features

            key = feature_cache_key(paths, cfg)
            fs = previous_fs if key == previous_key else None
            if fs is None:
                fs = load_or_build_features(paths, cfg, lambda f, m: progress(0.4 * f, m))
            else:
                progress(0.4, "复用已提取的特征图")
            res = align_stack(fs, cfg, lambda f, m: progress(0.4 + 0.6 * f, m))
            return res, res.pair_metrics(), key

        self._start(job, self._on_run_done)

    def _on_run_done(self, out):
        res, metrics, key = out
        self._show_result(res, metrics, key)
        self.dirty = True
        if res.damaged:
            self._log(f"疑似破损切片：{sorted(res.damaged)}（已不作为配准目标，可在「逐张检查」中恢复）")
        self._log("配准完成。可在「切片浏览」「逐张检查」「质量曲线」「3D 预览」中检查结果，然后点击「导出结果」"
                  "或「文件 → 保存工程」。")

    def _show_result(self, res, metrics, fs_key):
        if fs_key is None or fs_key != self.fs_key:
            if self.ions is not None:
                self.ions.close()
            self.ions = self.ions_key = None
            self.R.set_pca()
            self._sync_color_controls()
            self.top_combo.clear()
            self.top_combo.addItem("高变异特征…")
            self.ion_edit.clear()
            self.ion_edit.setCompleter(None)
            self.range_label.clear()
        self._has_user_edits = False
        self.fs, self.fs_key, self.result, self.metrics = res.fs, fs_key, res, metrics
        self.R.set_result(res)
        n, L = len(res), res.canvas
        for s, hi, val in ((self.row_slider, L - 1, L // 2), (self.col_slider, L - 1, L // 2),
                           (self.pl_slider, n - 1, res.reference)):
            s.blockSignals(True)
            s.setRange(0, hi)
            s.setValue(val)
            s.blockSignals(False)
        self.view3d.set_stack(n, lambda i, aligned: (self.R.spot_positions(i, aligned), self.R.spot_colors(i)),
                              res.z)
        self.landmarks.reset()
        self._populate_table()
        self._refresh_all()
        self.table.selectRow(res.reference)
        self._update_z_label()
        self._set_busy(False)

    def _export_destination(self, target):
        source = self.result.images[0].path.resolve().parent
        try:
            target = Path(target).resolve()
            destination = available_output(target, source.name)
        except OSError as exc:
            W.QMessageBox.warning(self, "无法使用输出目录", str(exc))
            return None
        selected = self.in_edit.text().strip()
        if destination != target or not selected or Path(selected).resolve() != source:
            reason = "目标目录已有文件，本次将另存到独立子目录。" if destination != target else "当前显示的是上一次配准的结果。"
            answer = W.QMessageBox.question(self, "确认导出位置",
                                            f"{reason}\n\n结果来自：{source}\n本次将写入：{destination}\n\n继续导出？",
                                            W.QMessageBox.Yes | W.QMessageBox.Cancel, W.QMessageBox.Cancel)
            if answer != W.QMessageBox.Yes:
                return None
        return destination

    def _on_export(self):
        if self.result is None:
            return
        out = self._export_destination(self._result_output())
        if out is None:
            return
        res = self.result
        write_h5ad, report = self.h5ad_check.isChecked(), self.report_check.isChecked()
        key = self.outkey_edit.text().strip() or "spatial_aligned"

        def job(progress):
            from ..export import export_result
            with reserve_output(out):
                return export_result(res, out, write_h5ad=write_h5ad, key=key, write_report=report, progress=progress)

        self._start(job, self._on_export_done)

    def _on_export_done(self, outdir):
        self.dirty = self._has_user_edits = False
        box = W.QMessageBox(self)
        box.setWindowTitle("导出完成")
        box.setText(f"结果已保存到：\n{outdir}\n\n其中 project.stackreg 可通过「文件 → 打开工程」重新载入并继续修改。")
        open_btn = box.addButton("打开文件夹", W.QMessageBox.AcceptRole)
        box.addButton("关闭", W.QMessageBox.RejectRole)
        exec_(box)
        if box.clickedButton() is open_btn:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(outdir)))

    # ================================================================== projects
    def _project_dir(self):
        fallback = self._result_output() if self.result is not None else self.out_edit.text()
        return self.settings.value("project_dir", "") or str(fallback or Path.cwd())

    def _save_project(self) -> bool:
        if self.result is None:
            return False
        from ..project import PROJECT_SUFFIX, save_project

        path, _ = W.QFileDialog.getSaveFileName(self, "保存工程", str(Path(self._project_dir()) / "project.stackreg"),
                                                f"StackReg 工程 (*{PROJECT_SUFFIX})")
        if not path:
            return False
        try:
            path = save_project(path, self.result)
        except OSError as exc:
            self._show_logged_error("工程保存失败", str(exc))
            return False
        self.settings.setValue("project_dir", str(path.parent))
        self.dirty = self._has_user_edits = False
        self._log(f"工程已保存：{path}")
        self.statusBar().showMessage(f"工程已保存：{path}")
        return True

    def _confirm_discard(self, message="当前配准结果（含手动修正）尚未保存，是否先保存工程？") -> bool:
        if not (self.dirty and self.result is not None):
            return True
        ans = W.QMessageBox.question(self, "StackReg", message,
                                     W.QMessageBox.Save | W.QMessageBox.Discard | W.QMessageBox.Cancel,
                                     W.QMessageBox.Cancel)
        if ans == W.QMessageBox.Save:
            return self._save_project()
        return ans == W.QMessageBox.Discard

    def closeEvent(self, e):
        if self.job is not None and self.job.isRunning():
            W.QMessageBox.information(self, "StackReg", "后台任务仍在运行，请稍候。")
            e.ignore()
            return
        if self._confirm_discard():
            e.accept()
        else:
            e.ignore()

    def _open_project(self):
        if not self._confirm_discard():
            return
        path, _ = W.QFileDialog.getOpenFileName(self, "打开工程", self._project_dir(),
                                                "StackReg 工程 (*.stackreg);;所有文件 (*)")
        if not path:
            return
        self.settings.setValue("project_dir", str(Path(path).parent))
        self._log(f"===== 打开工程：{path} =====")

        def job(progress):
            from ..project import load_project

            progress(0.2, "读取工程文件…")
            res = load_project(path)
            progress(0.7, "计算配准质量指标…")
            return res, res.pair_metrics()

        self._start(job, lambda out: self._on_loaded(*out, msg=f"已打开工程 {Path(path).name}"))

    def _on_loaded(self, res, metrics, fs_key=None, *, msg):
        self._apply_config(res.cfg)
        folder = res.images[0].path.parent
        self.ref_combo.setCurrentIndex(0)
        self.in_edit.setText(str(folder))
        self._scan_input()
        if res.cfg.reference is not None:
            self._select_reference_path(str(res.images[res.reference].path.resolve()))
        missing = [img.path.name for img in res.images if not img.path.exists()]
        self._show_result(res, metrics, fs_key)
        self.dirty = False
        self._log(msg + f"：{len(res)} 张切片，参考切片 {res.reference}"
                  + (f"，非刚性形变 {sum(a.flow is not None for a in res.alignments)} 张" if res.cfg.nonrigid else ""))
        if missing:
            W.QMessageBox.warning(self, "StackReg", "以下原始数据文件找不到，可以查看和修改配准，但无法使用离子图或导出 h5ad：\n"
                                  + "\n".join(missing[:8]) + ("\n…" if len(missing) > 8 else ""))

    def _import_transforms(self):
        if not self._confirm_discard():
            return
        path, _ = W.QFileDialog.getOpenFileName(self, "导入 transforms.json", self._project_dir(),
                                                "transforms.json (*.json)")
        if not path:
            return
        from ..io import discover_slices
        from ..project import read_transforms

        try:
            meta = read_transforms(path)
            first = Path(meta["sections"][0].get("path", ""))
            folder = first.parent if first.name and first.exists() else Path(self.in_edit.text().strip())
            paths = discover_slices(folder)
        except Exception as e:
            W.QMessageBox.warning(self, "StackReg", f"无法导入：{e}\n\n旧版本导出的文件不含原始路径，请先在「输入文件夹」中选择对应的数据。")
            return
        cfg = AlignConfig.from_dict(meta.get("config", {}))
        self._log(f"===== 导入 {path}（数据：{folder}）=====")

        def job(progress):
            from ..project import feature_cache_key, import_transforms, load_or_build_features

            key = feature_cache_key(paths, cfg)
            fs = load_or_build_features(paths, cfg, lambda f, m: progress(0.8 * f, m))
            res = import_transforms(meta, fs)
            progress(0.9, "计算配准质量指标…")
            return res, res.pair_metrics(), key

        self._start(job, lambda out: self._on_loaded(*out, msg="已导入 transforms.json（仅线性变换，不含非刚性形变场）"))

    # ================================================================== 3-D export
    def _export_3d(self):
        if self.result is None:
            return
        out = str(self._result_output() / "export3d")
        dlg = Export3DDialog(out, self.R.ion_name if self.R.mode == "ion" else "", self.result.cfg.z_spacing, self)
        if not exec_(dlg):
            return
        o = dlg.options()
        out = self._export_destination(o["outdir"])
        if out is None:
            return
        o["outdir"] = out
        if (o["ions"] or o["top"]) and self.ions is None:
            self._ensure_ions(lambda: self._run_export_3d(o))
        else:
            self._run_export_3d(o)

    def _run_export_3d(self, o):
        res, store = self.result, self.ions
        colors = [self.R.spot_colors(i) for i in range(len(res))]

        def job(progress):
            from ..export3d import export_3d

            with reserve_output(o["outdir"]):
                return export_3d(res, o["outdir"], store if (o["ions"] or o["top"]) else None, o["ions"], o["top"],
                                 o["volume"], o["points_csv"], o["ply"], colors, progress)

        def done(files):
            self._log("已导出：\n" + "\n".join(f"  {p}" for p in files))
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(o["outdir"])))

        self._start(job, done)

    # ================================================================== damaged sections / non-rigid
    def _toggle_exclude(self):
        i = self._current()
        res = self.result
        if i is None or i == res.reference:
            return
        if i in res.excluded:
            res.damaged.discard(i)
            if i in res.cfg.exclude:
                res.cfg.exclude.remove(i)
            self.exclude.discard(i)
            verb = "恢复为配准目标"
        else:
            res.cfg.exclude = sorted(set(res.cfg.exclude) | {i})
            self.exclude.add(i)
            verb = "排除"
        redo = [j for j in res.downstream(i) if j != i]
        if not redo:
            self._log(f"切片 {i} 已{verb}（位于堆栈末端，无需重新配准）")
            self._after_manual_change(i, [i])
            return
        self._log(f"切片 {i} 已{verb}，重新配准外侧的 {len(redo)} 张切片…")

        def job(progress):
            from ..pipeline import register_sections

            register_sections(res, redo, progress)
            return redo

        self._start(job, lambda changed: self._after_manual_change(i, changed))

    def _run_nonrigid(self, everything: bool):
        res = self.result
        i = self._current()
        idx = [j for j in range(len(res)) if j != res.reference] if everything else ([i] if i is not None else [])
        idx = [j for j in idx if j != res.reference]
        if not idx:
            self.statusBar().showMessage("参考切片不需要非刚性微调")
            return
        res.cfg.nonrigid_smooth, res.cfg.nonrigid_iters = self.nr_smooth.value(), self.nr_iters.value()

        def job(progress):
            from ..pipeline import refine_nonrigid

            kept = refine_nonrigid(res, idx, progress)
            if kept:
                res.cfg.nonrigid = True
            return kept

        def done(kept):
            self._log(f"非刚性微调完成：{len(kept)}/{len(idx)} 张切片保留了形变场")
            self._after_manual_change(i if i is not None else res.reference, idx)

        self._start(job, done)

    # ================================================================== colouring
    def _sync_color_controls(self):
        ion_mode = self.R.mode == "ion"
        self.src_combo.blockSignals(True)
        self.src_combo.setCurrentIndex(int(ion_mode))
        self.src_combo.blockSignals(False)
        self.ion_controls.setVisible(ion_mode)

    def _on_source(self, idx):
        self.ion_controls.setVisible(idx == 1)
        if self.result is None:
            return
        if idx == 0:
            if self.R.mode == "ion":
                self.ion_edit.setText(self.R.ion_name)
            self.R.set_pca()
            self.range_label.setText("")
            self._refresh_all()
        else:
            self._ensure_ions(lambda: self._apply_ion(self.ion_edit.text() or self._top_name()))

    def _top_name(self):
        return self.ions.var_names[self.ions.top_variable(1)[0]]

    def _ensure_ions(self, then):
        key = (tuple(str(img.path) for img in self.result.images), self.result.cfg.spatial_key)
        if self.ions is not None and self.ions_key == key:
            then()
            return
        paths, skey = list(key[0]), key[1]

        def job(progress):
            from ..ions import IonStore
            return IonStore.open_or_build(paths, skey, progress)

        def done(store):
            self.ions, self.ions_key = store, key
            completer = W.QCompleter(list(store.var_names), self)
            completer.setCaseSensitivity(Qt.CaseInsensitive)
            completer.setFilterMode(Qt.MatchContains)
            completer.activated.connect(self._apply_ion)
            self.ion_edit.setCompleter(completer)
            self.top_combo.clear()
            self.top_combo.addItem("高变异特征…")
            self.top_combo.addItems([store.var_names[j] for j in store.top_variable(40)])
            then()

        self._log("首次使用离子图：正在为全部切片建立按特征读取的索引（只需一次，之后直接复用缓存）…")
        self._start(job, done)

    def _on_top_pick(self, idx):
        if idx > 0:
            self._apply_ion(self.top_combo.itemText(idx))

    def _apply_ion(self, query):
        if self.result is None:
            return
        if self.ions is None:
            self._ensure_ions(lambda: self._apply_ion(query))
            return
        j = self.ions.find(query or self._top_name())
        if j is None:
            self.statusBar().showMessage(f"找不到特征：{query}")
            return
        name = self.ions.var_names[j]
        self.R.set_ion(name, self.ions.values(j))
        self.ion_edit.setText(name)
        self._sync_color_controls()
        self.top_combo.setCurrentIndex(max(0, self.top_combo.findText(name)))
        lo, hi = self.R.ion_range
        self.range_label.setText(f"强度 {lo:.2f} – {hi:.2f}")
        self._log(f"着色：{name}")
        self._refresh_all()

    def _on_cmap(self, name):
        self.R.set_cmap(name)
        if self.R.mode == "ion":
            self._refresh_all()

    # ================================================================== views
    def _refresh_all(self):
        if self.result is None:
            return
        self._dirty_tabs.update(range(self.tabs.count()))
        self._refresh_visible_tab()

    def _refresh_visible_tab(self):
        tab = self.tabs.currentIndex()
        if tab in self._dirty_tabs:
            self._dirty_tabs.remove(tab)
            (self._update_overview, self._update_player, self._refresh_pair, self.landmarks.refresh,
             self._update_reslice, self._update_metrics_plot, self.view3d.refresh)[tab]()

    def _on_tab(self):
        self._refresh_visible_tab()
        compare = self.tabs.currentIndex() == 2 and self.disp_combo.currentIndex() == FLICKER
        self.flick_timer.start() if compare else self.flick_timer.stop()
        if self.tabs.currentIndex() != 1 and self.pl_play.isChecked():
            self.pl_play.setChecked(False)

    def _populate_table(self, recompute=False):
        from ..export import decompose
        from ..pipeline import review_reasons

        res = self.result
        n = len(res)
        if recompute:
            self.metrics = res.pair_metrics()
        self.review_reasons = review_reasons(self.metrics, res.damaged)
        self.flags = list(map(bool, self.review_reasons))
        user_excluded = set(res.cfg.exclude)
        t = theme.current()
        self.table.setRowCount(n)
        mono = theme.Fonts.mono_font(9)
        mono_bold = theme.Fonts.mono_font(9)
        mono_bold.setBold(True)
        bold = QtGui.QFont(theme.Fonts.ui)
        bold.setBold(True)
        rotations = []
        for i in range(n):
            d = decompose(res.matrix(i))
            rotations.append(d["rotation_deg"])
            al = res.alignments[i]
            bad = i > 0 and self.flags[i - 1]
            states = [label for active, label in (
                (i == res.reference, "参考"), (i in res.damaged, "疑似破损"), (i in user_excluded, "已排除"),
                (bad, "待查"), (al.manual, "已修正"), (d["flip"], "镜像"), (al.flow is not None, "非刚性")) if active]
            cells = [str(i), res.images[i].name, " · ".join(states) or "—"]
            for c, text in enumerate(cells):
                item = W.QTableWidgetItem(text)
                if c != 1:
                    item.setFont(mono_bold if i == res.reference else mono)
                    item.setTextAlignment(int(Qt.AlignRight | Qt.AlignVCenter))
                elif i == res.reference:
                    item.setFont(bold)
                if i == res.reference:
                    item.setForeground(t.qcolor("accent"))
                if i in res.damaged or i in user_excluded:
                    item.setBackground(t.qcolor("warn", 46))
                    item.setToolTip("疑似破损：与前后两张都不一致，而前后两张彼此一致。不作为其他切片的配准目标。")
                elif bad:
                    item.setBackground(t.qcolor("danger", 38))
                    item.setToolTip("；".join(self.review_reasons[i - 1]))
                if c in (1, 2):
                    item.setToolTip("\n".join(filter(None, (text, item.toolTip()))))
                self.table.setItem(i, c, item)
        self._update_inspect_context()
        self._update_kpis()
        self._rotations = rotations
        self._dirty_tabs.add(5)
        if self.tabs.currentIndex() == 5:
            self._refresh_visible_tab()

    def _update_metrics_plot(self):
        res = self.result
        self.metrics_plot.update_data(self.metrics, self.flags, self._rotations, res.reference, self._current(),
                                      res.damaged | set(res.cfg.exclude))

    def _update_overview(self):
        res = self.result
        if res is None:
            return
        aligned = self.ov_state.currentIndex() == 0
        imgs = [self.R.color(i, aligned) for i in range(len(res))]
        t = theme.current()
        labels = [f"{i}" + ("  REF" if i == res.reference else "  DAMAGED" if i in res.damaged
                            else "  EXCLUDED" if i in res.cfg.exclude else "") for i in range(len(res))]
        highlight = {i: t.rgb("warn") for i in res.damaged | set(res.cfg.exclude)}
        highlight[res.reference] = t.rgb("accent")
        self.ov_view.set_image(qc.montage(imgs, labels, pad=10, bg=self.R.bg, fg=t.rgb("muted"),
                                          highlight=highlight))

    # ---------------------------------------------------------------- player
    def _update_player(self):
        res = self.result
        if res is None:
            return
        i = self.pl_slider.value()
        aligned = self.pl_state.currentIndex() == 0
        rgb = self.R.color(i, aligned)
        onion = self.pl_onion.currentIndex()
        if onion and i > 0:
            if onion == 1:
                rgb = qc.contour_overlay(rgb, self.R.mask(i, aligned), self.R.mask(i - 1, aligned), bg=self.R.bg)
            else:
                rgb = qc.blend(rgb, self.R.color(i - 1, aligned), 0.4)
        self.pl_view.set_image(rgb)
        self.pl_label.setText(f"{i} / {len(res) - 1}")
        al = res.alignments[i]
        m = self.metrics[i - 1] if i > 0 else None
        self.pl_info.setText(
            f"<b>{res.images[i].name}</b>{'  ★参考切片' if i == res.reference else ''}　"
            f"旋转 {al.params.get('angle', 0):+.1f}°　"
            + (f"与上一张：Dice {m['dice_after']:.3f}，分子相关 {m['corr_after']:.3f}"
               + (f"　<span style='color:{theme.current().danger}'>需要检查</span>" if self.flags[i - 1] else "")
               if m else ""))

    def _step_player(self, d):
        if self.result is None:
            return
        n = len(self.result)
        i = self.pl_slider.value() + d
        if not 0 <= i < n:
            if not self.pl_loop.isChecked():
                self.pl_play.setChecked(False)
                return
            i %= n
        self.pl_slider.setValue(i)

    def _toggle_play(self, on):
        self.pl_play.setText("暂停" if on else "播放")
        if on:
            self.play_timer.start(int(1000 / self.pl_fps.value()))
        else:
            self.play_timer.stop()

    def _play_step(self):
        self._step_player(1)

    # ---------------------------------------------------------------- pair inspection
    def _current(self):
        if self.result is None:
            return None
        rows = self.table.selectionModel().selectedRows()
        return rows[0].row() if rows else None

    def _goto_review_pair(self, first):
        flagged = [i for i, reasons in enumerate(self.review_reasons) if reasons]
        if not flagged:
            return
        current = self._current()
        pair = -1 if first or current is None else min(current, self._partner(current))
        target = next((i for i in flagged if i > pair), flagged[0])
        self.cmp_combo.setCurrentIndex(0)
        self.disp_combo.setCurrentIndex(OVERLAY)
        self._goto_section(target + 1)
        self._reset_manual_inputs()

    def _goto_section(self, i):
        self.tabs.setCurrentIndex(2)
        self.table.selectRow(i)

    def _on_select(self):
        self._update_inspect_context()
        i = self._current()
        if i is not None:
            if self.tabs.currentIndex() == 5:
                self.metrics_plot.set_current(i)
            else:
                self._dirty_tabs.add(5)
            self.landmarks.set_section(i)
            res = self.result
            self.excl_btn.setText("恢复为配准目标" if i in res.excluded else "排除此切片（不作为配准目标）")
            self.excl_btn.setEnabled(i != res.reference and self.run_btn.isEnabled())
        self._reset_manual_inputs()

    def _partner(self, i):
        n = len(self.result)
        j = i - 1 if self.cmp_combo.currentIndex() == 0 else i + 1
        if not 0 <= j < n:
            j = i + 1 if j < 0 else i - 1
        return j

    def _manual_values(self):
        return self.d_angle.value(), self.d_tx.value(), self.d_ty.value(), self.d_flip.isChecked()

    def _manual_override(self, i):
        ang, tx, ty, flip = self._manual_values()
        if not (ang or tx or ty or flip):
            return None
        return self.result.manual_matrix(i, ang, tx, ty, flip) @ self.result.alignments[i].A

    def _on_compare_mode(self):
        self._update_inspect_context()
        mode = self.disp_combo.currentIndex()
        self.param_slider.blockSignals(True)
        if mode == BLEND:
            self.param_label.setText("  当前切片权重")
            self.param_slider.setRange(0, 100)
            self.param_slider.setValue(50)
        elif mode == CHECKER:
            self.param_label.setText("  格子大小")
            self.param_slider.setRange(4, 64)
            self.param_slider.setValue(16)
        elif mode == GRID:
            self.param_label.setText("  网格间距")
            self.param_slider.setRange(4, 40)
            self.param_slider.setValue(10)
        self.param_slider.blockSignals(False)
        show = mode in (BLEND, CHECKER, GRID)
        self.param_label.setVisible(show)
        self.param_slider.setVisible(show)
        self._on_tab()
        self._refresh_pair()

    def _on_flick(self):
        self._flick = not self._flick
        self._refresh_pair()

    def _compose(self, i, j, aligned, override=None):
        R, mode = self.R, self.disp_combo.currentIndex()
        if mode == OVERLAY:
            a, ma = R.scalar(j, aligned)
            b, mb = R.scalar(i, aligned, override)
            return qc.overlay_scalar(a, ma, b, mb, R.bg)
        ca, cb = R.color(j, aligned), R.color(i, aligned, override)
        if mode == BLEND:
            return qc.blend(ca, cb, self.param_slider.value() / 100)
        if mode == CHECKER:
            return qc.checkerboard(ca, cb, self.param_slider.value())
        if mode == FLICKER:
            return cb if self._flick else ca
        return qc.contour_overlay(cb, R.mask(i, aligned, override), R.mask(j, aligned), bg=R.bg)

    def _update_inspect_context(self):
        from ..export import decompose

        i = self._current()
        self.detail_button.setEnabled(i is not None)
        if i is None:
            self.pair_context.setText("尚未选择切片")
            self.section_details.clear()
            return
        res = self.result
        j = self._partner(i)
        mode = self.disp_combo.currentIndex()
        if mode == OVERLAY:
            self.pair_context.setText(f'<span style="color:#48ad68">■</span> 当前修正 #{i}（绿）　'
                                      f'<span style="color:#c369af">■</span> 对比 #{j}（品红）')
        elif mode == GRID:
            self.pair_context.setText(f"当前修正 #{i} · 形变网格")
        else:
            self.pair_context.setText(f"当前修正 #{i} · 对比 #{j}")
        self.pair_context.setToolTip(f"当前：{res.images[i].name}\n对比：{res.images[j].name}")
        d = decompose(res.matrix(i))
        score = res.alignments[i].score
        score_text = "—" if np.isnan(score) else f"{score:.3f}"
        m = self.metrics[min(i, j)]
        self.section_details.setText(
            f"#{i} {res.images[i].name}   Z {res.z[i]:g}（{SOURCE_LABELS.get(res.z_source[i], res.z_source[i])}）   "
            f"旋转 {d['rotation_deg']:+.1f}°   平移 X {d['tx']:+.1f} / Y {d['ty']:+.1f}   相似度 {score_text}\n"
            f"#{i} ↔ #{j}   间距 {m['gap']:g}   Dice {m['dice_before']:.3f} → {m['dice_after']:.3f}   "
            f"分子相关 {m['corr_before']:.3f} → {m['corr_after']:.3f}")

    def _refresh_pair(self):
        i = self._current()
        if i is None:
            return
        res, R = self.result, self.R
        j = self._partner(i)
        override = self._manual_override(i)
        note = ""
        if self.disp_combo.currentIndex() == GRID:
            al = res.alignments[i]
            spacing = self.param_slider.value()
            linear = override if override is not None else al.A
            base = R.color(i, True, linear)
            straight = qc.grid_lines(base.shape[:2], spacing)
            self.pair_before.set_image(qc.draw_lines(base, straight, R.mask(i, True, linear)))
            if al.flow is not None and override is None:
                after = qc.draw_lines(R.color(i, True), qc.warped_grid(al.flow, spacing), R.mask(i, True))
                mag = np.hypot(*al.flow)[R.mask(i, True) > 0.5]
                note = f"形变位移：平均 {mag.mean():.2f} px，最大 {mag.max():.2f} px"
            else:
                after = qc.draw_lines(base, straight, R.mask(i, True, linear))
                note = "该切片没有非刚性形变场（未启用非刚性微调，或已被手动修正清除）"
            self.pair_after.set_image(after)
            self.t_before.set_title("仅线性配准（规则网格）")
            self.t_after.set_title("非刚性微调后（网格显示局部形变）")
        else:
            self.pair_before.set_image(self._compose(i, j, False))
            self.pair_after.set_image(self._compose(i, j, True, override))
            extra = "（闪烁：当前 ↔ 对比）" if self.disp_combo.currentIndex() == FLICKER else ""
            self.t_before.set_title(f"配准前（仅质心对齐）{extra}")
            self.t_after.set_title(f"配准后{'（预览手动修正）' if override is not None else ''}{extra}")
            note = self._review_note(i, j)
        self._set_pair_note(note)

    def _set_pair_note(self, note):
        self.pair_note.setText(note)
        self.pair_note.setVisible(bool(note))

    def _review_note(self, i, j):
        pair = min(i, j)
        if self.review_reasons and self.review_reasons[pair]:
            return f"切片 {pair} ↔ {pair + 1}：" + "；".join(self.review_reasons[pair])
        return ""

    def _reset_manual_inputs(self):
        for w in (self.d_angle, self.d_tx, self.d_ty, self.d_flip):
            w.blockSignals(True)
        for s in (self.d_angle, self.d_tx, self.d_ty):
            s.setValue(0)
        self.d_flip.setChecked(False)
        for w in (self.d_angle, self.d_tx, self.d_ty, self.d_flip):
            w.blockSignals(False)
        if self.tabs.currentIndex() == 2:
            self._refresh_pair()
        else:
            self._dirty_tabs.add(2)

    def _after_manual_change(self, i, changed):
        self._log(f"切片 {i} 已更新，影响切片：{changed}")
        self._mark_dirty()
        self._update_undo_button()
        self.R.invalidate(changed)
        self._dirty_tabs.update(range(self.tabs.count()))
        if self._current() != i:
            self.table.selectRow(i)
        else:
            self._reset_manual_inputs()
        if self.tabs.currentIndex() == 2:
            self._dirty_tabs.discard(2)
            self.pair_after.viewport().repaint()
        self._populate_table(recompute=True)
        if self.tabs.currentIndex() == 2 and self.disp_combo.currentIndex() != GRID:
            self._set_pair_note(self._review_note(i, self._partner(i)))
        self._refresh_visible_tab()

    def _apply_manual(self):
        i = self._current()
        if i is None:
            return
        ang, tx, ty, flip = self._manual_values()
        if not (ang or tx or ty or flip):
            return
        propagate = self.propagate.isChecked()
        affected = self.result.downstream(i) if propagate else [i]
        if any(self.result.alignments[j].flow is not None for j in affected):
            self._log("注意：被修正切片的非刚性形变场已清除（仅保留线性变换）。")
        self._after_manual_change(i, self.result.apply_manual(i, ang, tx, ty, flip, propagate))

    def _update_undo_button(self):
        edit = self.result.last_manual_edit if self.result is not None else None
        label = "撤销上次修正"
        if edit is not None:
            label += f"（影响 {len(edit.before)} 张）"
        self.undo_btn.setText(label)
        self.undo_btn.setEnabled(edit is not None and self.run_btn.isEnabled())

    def _undo_manual(self):
        edit = self.result.last_manual_edit
        if edit is not None:
            self._after_manual_change(edit.section, self.result.undo_manual())

    # ---------------------------------------------------------------- reslice
    def _update_reslice(self):
        res = self.result
        if res is None:
            return
        n = len(res)
        r, c, t = self.row_slider.value(), self.col_slider.value(), self.thick_spin.value()
        for aligned, row_view, col_view in ((False, self.rs_row_b, self.rs_col_b), (True, self.rs_row_a, self.rs_col_a)):
            rgbs = [self.R.color(i, aligned) for i in range(n)]
            masks = [self.R.mask(i, aligned) for i in range(n)]
            row_view.set_image(qc.reslice(rgbs, masks, r, 0, t, bg=self.R.bg))
            col_view.set_image(qc.reslice(rgbs, masks, c, 1, t, bg=self.R.bg))
        ref = cv2.resize(self.R.color(res.reference, True), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        th = theme.current()
        cv2.line(ref, (0, 2 * r), (ref.shape[1] - 1, 2 * r), th.rgb("danger"), 1)
        cv2.line(ref, (2 * c, 0), (2 * c, ref.shape[0] - 1), th.rgb("ref"), 1)
        self.rs_ref.set_image(ref)

    # ---------------------------------------------------------------- hover read-out
    def _hover(self, c, r, i, aligned):
        if self.result is not None and c >= 0:
            self.statusBar().showMessage(self.R.describe(i, aligned, c, r))

    def _hover_pair(self, c, r, aligned):
        i = self._current()
        if i is not None:
            self._hover(c, r, i, aligned)

    def _hover_reslice(self, c, r, axis, aligned):
        if self.result is None or c < 0:
            return
        k = min(r // self.thick_spin.value(), len(self.result) - 1)
        if axis == 0:
            self._hover(c, self.row_slider.value(), k, aligned)
        else:
            self._hover(self.col_slider.value(), c, k, aligned)

    # ---------------------------------------------------------------- cache menu
    def _open_cache(self):
        d = cache_dir()
        d.mkdir(parents=True, exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(d)))

    def _clear_cache(self):
        self.fs_key = None
        if self.ions is not None:
            self.ions.close()
            self.ions = self.ions_key = None
        if self.R.mode == "ion":
            self.src_combo.setCurrentIndex(0)
        shutil.rmtree(cache_dir(), ignore_errors=True)
        self._log("已清除缓存（特征图和离子图索引，下次使用时重新生成）。")


def main() -> int:
    if API == "PyQt5":
        W.QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
        W.QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    W.QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = W.QApplication.instance() or W.QApplication(sys.argv)
    app.setApplicationName("StackReg")
    theme.Fonts.init()
    name = QtCore.QSettings("StackReg", "StackReg").value("theme", "dark")
    theme.apply(app, theme.THEMES.get(name, theme.DARK))
    app.setWindowIcon(theme.app_icon())
    w = MainWindow()
    w.show()
    return exec_(app)
