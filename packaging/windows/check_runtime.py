"""Smoke-test the bundled runtime and generate the installer's multi-size icon."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import anndata
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from stackreg.gui import app
from stackreg.gui.view3d import VTK_ERROR


if VTK_ERROR is not None:
    raise RuntimeError("3D preview failed to load") from VTK_ERROR
qapp = app.W.QApplication([])
app.theme.Fonts.init()
window = app.MainWindow()
with TemporaryDirectory() as tmp:
    sample = Path(tmp) / "sample.h5ad"
    anndata.AnnData(np.eye(4)).write_h5ad(sample)
    PCA(2).fit(anndata.read_h5ad(sample).X)
    icon = Path(tmp) / "icon.png"
    if not app.theme.app_icon().pixmap(128, 128).save(str(icon)):
        raise RuntimeError("Unable to render application icon")
    with Image.open(icon) as img:
        img.save(sys.argv[1], sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128)])
print(window.windowTitle())
