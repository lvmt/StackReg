"""Qt binding shim: PyQt5 or PySide6 (force one with the STACKREG_QT environment variable)."""
import os

_order = [os.environ["STACKREG_QT"]] if os.environ.get("STACKREG_QT") else ["PyQt5", "PySide6"]

for _name in _order:
    try:
        if _name == "PyQt5":
            from PyQt5 import QtCore, QtGui, QtWidgets
            Signal = QtCore.pyqtSignal
        elif _name == "PySide6":
            from PySide6 import QtCore, QtGui, QtWidgets
            Signal = QtCore.Signal
        else:
            continue
        API = _name
        break
    except ImportError:
        continue
else:
    raise ImportError("图形界面需要安装 PyQt5 或 PySide6：pip install PyQt5")


def exec_(obj):
    return obj.exec() if hasattr(obj, "exec") else obj.exec_()
