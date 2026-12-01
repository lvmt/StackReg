"""Run on a clean Windows user account. Install, register synthetic data, export, uninstall."""
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory


def register_sample(folder):
    import anndata as ad
    import numpy as np
    from stackreg.cli import main
    from stackreg.project import load_project

    inputs = folder / "input"
    inputs.mkdir()
    pos = np.indices((30, 24)).reshape(2, -1).T.astype(float)
    values = np.random.default_rng(47).poisson(5, (len(pos), 12)).astype("float32")
    for i in range(2):
        ad.AnnData(values, obsm={"spatial": pos + [3*i, i]}).write_h5ad(inputs / f"{i}.h5ad")
    output = folder / "results"
    main([str(inputs), "-o", str(output), "--reference", "0", "--max-rotation", "0",
          "--no-cache", "--volume", "--pointcloud", "--export-top", "1"])
    assert len(load_project(output / "project.stackreg")) == 2
    assert "spatial_aligned" in ad.read_h5ad(output / "aligned_h5ad/1.h5ad").obsm
    assert (output / "qc/metrics.png").stat().st_size > 0
    assert (output / "export3d/points.ply").stat().st_size > 0
    assert list((output / "export3d").glob("*.tif*"))


def verify():
    import winreg

    uninstall_key = (r"Software\Microsoft\Windows\CurrentVersion\Uninstall"
                     r"\{8EDDC9EF-7F85-4E43-B2B2-2529AC0AEE50}_is1")
    try:
        winreg.OpenKey(winreg.HKEY_CURRENT_USER, uninstall_key).Close()
    except FileNotFoundError:
        pass
    else:
        raise SystemExit("Use a clean test account. StackReg is already installed for this user.")
    here = Path(__file__).resolve().parent
    version = runpy.run_path(str(here.parents[1] / "stackreg/__init__.py"))["__version__"]
    setup = here.parents[1] / "dist" / f"StackReg-{version}-Windows-x64-Setup.exe"
    flags = ["/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"]
    with TemporaryDirectory(prefix="StackReg QA ") as tmp:
        folder = Path(tmp)
        install = folder / "Installed App"
        subprocess.run([setup, *flags, "/NOICONS", f"/DIR={install}"], check=True)
        uninstall = next(install.glob("unins*.exe"))
        try:
            runtime = install / f"runtime-{version}"
            python = runtime / "python.exe"
            assert (install / "StackReg.exe").is_file()
            env = {**os.environ, "PATH": str(Path(os.environ["WINDIR"]) / "System32"),
                   "QT_QPA_PLATFORM": "offscreen", "QT_API": "pyside6", "STACKREG_QT": "PySide6",
                   "LOCALAPPDATA": str(folder), "MPLCONFIGDIR": str(folder / "matplotlib")}
            powershell = Path(os.environ["WINDIR"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
            subprocess.run([powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                            here / "check_window.ps1", install, runtime],
                           env={**env, "QT_QPA_PLATFORM": "windows"}, cwd=folder, check=True)
            subprocess.run([python, "-X", "utf8", "-B", here / "check_runtime.py", folder / "icon.ico"],
                           cwd=folder, env=env, check=True)
            subprocess.run([python, "-X", "utf8", "-B", __file__, "--sample", folder],
                           cwd=folder, env=env, check=True)
        finally:
            subprocess.run([uninstall, *flags], check=True)
        assert not (install / "StackReg.exe").exists()
        print("Install, GUI, registration, export, project reopen and uninstall passed.")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--sample"]:
        register_sample(Path(sys.argv[2]))
    else:
        verify()
