"""Colour themes, fonts and the application style sheet."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from .._qt import QtCore, QtGui, QtWidgets
from ..io import cache_dir


@dataclass(frozen=True)
class Theme:
    name: str
    bg: str           # window
    panel: str        # cards, header
    raised: str       # inputs, buttons
    hover: str
    border: str
    strong: str       # emphasised borders
    text: str
    muted: str
    faint: str
    accent: str
    accent_soft: str  # translucent accent for selections
    on_accent: str    # text on accent
    danger: str
    warn: str
    ref: str
    canvas: str       # background behind section images
    console: str      # log background

    def rgb(self, key: str) -> tuple[int, int, int]:
        h = getattr(self, key).lstrip("#")
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))

    def qcolor(self, key: str, alpha: int = 255) -> QtGui.QColor:
        c = QtGui.QColor(getattr(self, key))
        c.setAlpha(alpha)
        return c


DARK = Theme(
    name="dark", bg="#0e1114", panel="#151a1f", raised="#1b2128", hover="#232b34", border="#252d36",
    strong="#36424e", text="#e4e9ee", muted="#8995a3", faint="#5b6672", accent="#3ee6c1",
    accent_soft="rgba(62, 230, 193, 0.16)", on_accent="#04140f", danger="#ff6b6b", warn="#f5a524",
    ref="#6aa8ff", canvas="#0a0c0f", console="#0a0c0f",
)
LIGHT = Theme(
    name="light", bg="#f3f4f1", panel="#ffffff", raised="#f7f8f6", hover="#eceee9", border="#e1e4de",
    strong="#c9cec6", text="#1b2025", muted="#5f6a74", faint="#9aa3ab", accent="#0d9c80",
    accent_soft="rgba(13, 156, 128, 0.14)", on_accent="#ffffff", danger="#d64545", warn="#c77800",
    ref="#2f6fd6", canvas="#fbfbf9", console="#f7f8f6",
)
THEMES = {"dark": DARK, "light": LIGHT}
_current = DARK


def current() -> Theme:
    return _current


# ---------------------------------------------------------------- fonts

def _pick(*families: str) -> str:
    have = set(QtGui.QFontDatabase().families())
    return next((f for f in families if f in have), families[-1])


class Fonts:
    ui = "Microsoft YaHei UI"
    display = "Microsoft YaHei UI"
    mono = "Consolas"

    @classmethod
    def init(cls):
        cls.ui = _pick("Microsoft YaHei UI", "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "Sans Serif")
        cls.display = _pick("Bahnschrift", "DIN Alternate", cls.ui)
        cls.mono = _pick("Cascadia Mono", "JetBrains Mono", "Consolas", "Menlo", "Monospace")

    @classmethod
    def mono_font(cls, size: float = 9.0) -> QtGui.QFont:
        f = QtGui.QFont(cls.mono)
        f.setPointSizeF(size)
        f.setStyleHint(QtGui.QFont.Monospace)
        return f


# ---------------------------------------------------------------- generated icons

def _icon(kind: str, color: str) -> str:
    """Small chevron / check images for the style sheet (1x and @2x)."""
    folder = cache_dir() / "ui"
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{kind}-{color.lstrip('#')}"
    for scale, suffix in ((1, ""), (2, "@2x")):
        path = folder / f"{stem}{suffix}.png"
        if path.exists():
            continue
        s = 12 * scale
        img = QtGui.QImage(s, s, QtGui.QImage.Format_ARGB32)
        img.fill(QtCore.Qt.transparent)
        p = QtGui.QPainter(img)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        pen = QtGui.QPen(QtGui.QColor(color), 1.6 * scale)
        pen.setCapStyle(QtCore.Qt.RoundCap)
        pen.setJoinStyle(QtCore.Qt.RoundJoin)
        p.setPen(pen)
        pts = {"down": [(3, 4.5), (6, 7.5), (9, 4.5)], "up": [(3, 7.5), (6, 4.5), (9, 7.5)],
               "check": [(2.5, 6.2), (5, 8.7), (9.5, 3.5)]}[kind]
        p.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(x * scale, y * scale) for x, y in pts]))
        p.end()
        img.save(str(path))
    return (folder / f"{stem}.png").as_posix()


def app_icon(t: Theme = DARK) -> QtGui.QIcon:
    """Three offset section outlines: a stack being brought into register."""
    icon = QtGui.QIcon()
    for s in (16, 32, 64, 128):
        pm = QtGui.QPixmap(s, s)
        pm.fill(QtCore.Qt.transparent)
        p = QtGui.QPainter(pm)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setBrush(QtGui.QColor("#0e1114"))
        p.setPen(QtCore.Qt.NoPen)
        p.drawRoundedRect(QtCore.QRectF(0, 0, s, s), s * 0.22, s * 0.22)
        for k, alpha in enumerate((90, 160, 255)):
            c = QtGui.QColor(t.accent)
            c.setAlpha(alpha)
            p.setPen(QtGui.QPen(c, max(1.0, s * 0.07)))
            p.setBrush(QtCore.Qt.NoBrush)
            off = (k - 1) * s * 0.11
            p.drawRoundedRect(QtCore.QRectF(s * 0.24 + off, s * 0.28 - off, s * 0.48, s * 0.44), s * 0.08, s * 0.08)
        p.end()
        icon.addPixmap(pm)
    return icon


# ---------------------------------------------------------------- style sheet

QSS = """
* { outline: 0; }
QMainWindow::separator, QSplitter::handle { background: %(border)s; width: 1px; height: 1px; }
QToolTip { background: %(panel)s; color: %(text)s; border: 1px solid %(strong)s; padding: 6px 8px; border-radius: 6px; }

QMenuBar { background: %(panel)s; border-bottom: 1px solid %(border)s; padding: 2px 6px; }
QMenuBar::item { background: transparent; padding: 5px 10px; border-radius: 5px; color: %(muted)s; }
QMenuBar::item:selected { background: %(hover)s; color: %(text)s; }
QMenu { background: %(panel)s; border: 1px solid %(strong)s; padding: 6px; border-radius: 8px; }
QMenu::item { padding: 7px 26px 7px 14px; border-radius: 5px; }
QMenu::item:selected { background: %(accent_soft)s; color: %(text)s; }
QMenu::item:disabled { color: %(faint)s; }
QMenu::separator { height: 1px; background: %(border)s; margin: 5px 8px; }
QMenu::indicator { width: 14px; height: 14px; left: 6px; }

QFrame#header { background: %(panel)s; border-bottom: 1px solid %(border)s; }
QLabel#wordmark { font-family: "%(display)s"; font-size: 17pt; font-weight: 600; color: %(text)s; background: transparent; }
QLabel#wordmarkAccent { font-family: "%(display)s"; font-size: 17pt; font-weight: 600; color: %(accent)s; background: transparent; }
QLabel#tagline { color: %(faint)s; font-size: 8pt; background: transparent; }
QFrame#kpi { background: %(raised)s; border: 1px solid %(border)s; border-radius: 8px; }
QFrame#kpi[tone="danger"] { border-color: %(danger)s; }
QFrame#kpi[tone="warn"] { border-color: %(warn)s; }
QFrame#kpi[tone="accent"] { border-color: %(accent)s; }
QLabel#kpiLabel { color: %(muted)s; font-size: 7.5pt; background: transparent; }
QLabel#kpiValue { font-family: "%(display)s"; font-size: 12.5pt; color: %(text)s; background: transparent; }
QFrame#kpi[tone="danger"] QLabel#kpiValue { color: %(danger)s; }
QFrame#kpi[tone="warn"] QLabel#kpiValue { color: %(warn)s; }
QFrame#kpi[tone="accent"] QLabel#kpiValue { color: %(accent)s; }

QWidget#sidebar, QScrollArea#sidebarScroll, QWidget#sidebarBody { background: %(bg)s; border: none; }
QWidget#sidebarFooter { background: %(panel)s; border-top: 1px solid %(border)s; }
QGroupBox { background: %(panel)s; border: 1px solid %(border)s; border-radius: 10px; margin-top: 22px; padding: 12px 10px 8px 10px; }
QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; left: 4px; top: 2px; padding: 0 4px; color: %(muted)s; font-weight: 600; background: transparent; }
QGroupBox QLabel, QGroupBox QCheckBox { background: transparent; }

QLineEdit, QAbstractSpinBox, QComboBox { background: %(raised)s; border: 1px solid %(border)s; border-radius: 6px; padding: 4px 8px; min-height: 20px; selection-background-color: %(accent)s; selection-color: %(on_accent)s; }
QLineEdit:hover, QAbstractSpinBox:hover, QComboBox:hover { border-color: %(strong)s; }
QLineEdit:focus, QAbstractSpinBox:focus, QComboBox:focus, QComboBox:on { border-color: %(accent)s; }
QLineEdit:disabled, QAbstractSpinBox:disabled, QComboBox:disabled { color: %(faint)s; }
QAbstractSpinBox { padding-right: 20px; }
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button { subcontrol-origin: border; width: 18px; border: none; border-left: 1px solid %(border)s; background: transparent; }
QAbstractSpinBox::up-button { subcontrol-position: top right; border-top-right-radius: 6px; }
QAbstractSpinBox::down-button { subcontrol-position: bottom right; border-bottom-right-radius: 6px; }
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover { background: %(hover)s; }
QAbstractSpinBox::up-arrow { image: url(%(icon_up)s); width: 9px; height: 9px; }
QAbstractSpinBox::down-arrow { image: url(%(icon_down)s); width: 9px; height: 9px; }
QComboBox { padding-right: 26px; }
QComboBox::drop-down { subcontrol-origin: padding; subcontrol-position: center right; width: 24px; border: none; background: transparent; }
QComboBox::down-arrow { image: url(%(icon_down)s); width: 10px; height: 10px; }
QComboBox QAbstractItemView { background: %(panel)s; border: 1px solid %(strong)s; border-radius: 6px; padding: 4px; selection-background-color: %(accent_soft)s; selection-color: %(text)s; }

QPushButton, QToolButton { background: %(raised)s; border: 1px solid %(border)s; border-radius: 7px; padding: 6px 14px; color: %(text)s; }
QPushButton:hover, QToolButton:hover { background: %(hover)s; border-color: %(strong)s; }
QPushButton:pressed, QToolButton:pressed { background: %(border)s; }
QPushButton:checked, QToolButton:checked { background: %(accent_soft)s; border-color: %(accent)s; color: %(accent)s; }
QPushButton:disabled, QToolButton:disabled { color: %(faint)s; background: %(panel)s; border-color: %(border)s; }
QPushButton#primary { background: %(accent)s; color: %(on_accent)s; border: none; font-weight: 700; padding: 9px 14px; font-size: 10pt; }
QPushButton#primary:hover { background: %(accent)s; border: 2px solid %(text)s; }
QPushButton#primary:disabled { background: %(raised)s; color: %(faint)s; }
QPushButton#ghost { background: transparent; border: 1px solid %(strong)s; }
QPushButton#icon { padding: 5px 9px; min-width: 18px; }
QToolButton#sidebarToggle { background: transparent; border: 1px solid transparent; border-radius: 4px; padding: 0; color: %(muted)s; font-size: 13pt; }
QToolButton#sidebarToggle:hover { background: %(hover)s; color: %(text)s; }
QToolButton#sidebarToggle:focus { border-color: %(strong)s; }
QToolButton#settingsFold { background: transparent; border: 1px solid transparent; padding: 4px; color: %(muted)s; text-align: left; }
QToolButton#settingsFold:hover, QToolButton#settingsFold:focus { background: %(hover)s; color: %(text)s; }
QToolButton#settingsFold:checked { color: %(text)s; }

QCheckBox { spacing: 8px; }
QCheckBox::indicator { width: 15px; height: 15px; border: 1px solid %(strong)s; border-radius: 4px; background: %(raised)s; }
QCheckBox::indicator:hover { border-color: %(accent)s; }
QCheckBox::indicator:checked { background: %(accent)s; border-color: %(accent)s; image: url(%(icon_check)s); }
QCheckBox:disabled { color: %(faint)s; }

QSlider::groove:horizontal { height: 4px; background: %(border)s; border-radius: 2px; }
QSlider::sub-page:horizontal { background: %(accent)s; border-radius: 2px; }
QSlider::handle:horizontal { width: 14px; height: 14px; margin: -6px 0; border-radius: 8px; background: %(panel)s; border: 2px solid %(accent)s; }
QSlider::handle:horizontal:hover { background: %(accent)s; }

QProgressBar { background: %(raised)s; border: none; border-radius: 2px; max-height: 4px; min-height: 4px; }
QProgressBar::chunk { background: %(accent)s; border-radius: 2px; }

QTabWidget::pane { border: none; border-top: 1px solid %(border)s; background: %(bg)s; }
QTabBar { background: transparent; }
QTabBar::tab { background: transparent; color: %(muted)s; padding: 9px 16px 8px 16px; border: none; border-bottom: 2px solid transparent; margin-right: 2px; }
QTabBar::tab:hover { color: %(text)s; }
QTabBar::tab:selected { color: %(text)s; border-bottom: 2px solid %(accent)s; font-weight: 600; }
QTabBar::tab:disabled { color: %(faint)s; }

QFrame#toolbar { background: %(bg)s; border-bottom: 1px solid %(border)s; }
QFrame#toolbar QLabel { background: transparent; color: %(muted)s; }
QLabel#rangeLabel { color: %(faint)s; }

QTableWidget, QTableView { background: %(panel)s; alternate-background-color: %(raised)s; border: 1px solid %(border)s; border-radius: 8px; gridline-color: transparent; selection-background-color: %(accent_soft)s; selection-color: %(text)s; }
QHeaderView { background: transparent; }
QHeaderView::section { background: %(panel)s; color: %(muted)s; border: none; border-bottom: 1px solid %(border)s; padding: 7px 6px; font-weight: 600; }
QTableCornerButton::section { background: %(panel)s; border: none; }

QScrollArea { border: none; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 2px; }
QScrollBar::handle { background: %(strong)s; border-radius: 3px; min-height: 28px; min-width: 28px; }
QScrollBar::handle:hover { background: %(faint)s; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }

QPlainTextEdit#console { background: %(console)s; color: %(muted)s; border: 1px solid %(border)s; border-radius: 8px; padding: 6px; font-family: "%(mono)s"; font-size: 8.5pt; }
QStatusBar { background: %(panel)s; color: %(muted)s; border-top: 1px solid %(border)s; font-family: "%(mono)s"; font-size: 8.5pt; }
QStatusBar QLabel { background: transparent; color: %(muted)s; }

QGraphicsView { background: %(canvas)s; border: 1px solid %(border)s; border-radius: 8px; }
QLabel#viewTitle { color: %(muted)s; font-weight: 600; background: transparent; padding: 2px 2px 4px 2px; }
QLabel#hint { color: %(muted)s; }
QLabel#note { color: %(faint)s; }
QLabel#warnNote { color: %(danger)s; }
QLabel#info { color: %(text)s; font-family: "%(mono)s"; font-size: 8.5pt; }
QLabel#sectionCaption { color: %(faint)s; font-size: 8pt; }

QDialog { background: %(bg)s; }
QMessageBox { background: %(panel)s; }
QMessageBox QLabel { background: transparent; }
"""


def stylesheet(t: Theme) -> str:
    vals = asdict(t)
    vals.update(ui=Fonts.ui, display=Fonts.display, mono=Fonts.mono, icon_down=_icon("down", t.muted),
                icon_up=_icon("up", t.muted), icon_check=_icon("check", t.on_accent))
    return QSS % vals


def apply(app: QtWidgets.QApplication, t: Theme):
    global _current
    _current = t
    app.setStyle("Fusion")
    pal = QtGui.QPalette()
    for role, key in ((QtGui.QPalette.Window, "bg"), (QtGui.QPalette.Base, "raised"),
                      (QtGui.QPalette.AlternateBase, "panel"), (QtGui.QPalette.Button, "raised"),
                      (QtGui.QPalette.Text, "text"), (QtGui.QPalette.WindowText, "text"),
                      (QtGui.QPalette.ButtonText, "text"), (QtGui.QPalette.Highlight, "accent"),
                      (QtGui.QPalette.HighlightedText, "on_accent"), (QtGui.QPalette.ToolTipBase, "panel"),
                      (QtGui.QPalette.ToolTipText, "text"), (QtGui.QPalette.PlaceholderText, "faint"),
                      (QtGui.QPalette.Link, "accent")):
        pal.setColor(role, QtGui.QColor(getattr(t, key)))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.Text, QtGui.QColor(t.faint))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.WindowText, QtGui.QColor(t.faint))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.ButtonText, QtGui.QColor(t.faint))
    app.setPalette(pal)
    font = QtGui.QFont(Fonts.ui)
    font.setPointSizeF(9.5)
    app.setFont(font)
    app.setStyleSheet(stylesheet(t))
