"""Build the offline x64 installer on Windows. See README.md."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = ROOT / "build"
OUTPUT = ROOT / "dist"
PYTHON_ZIP = "python-3.12.10-embed-amd64.zip"
PYTHON_SHA256 = "4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def embedded_python(runtime):
    archive = BUILD / "downloads" / PYTHON_ZIP
    archive.parent.mkdir(exist_ok=True, parents=True)
    if not archive.is_file() or digest(archive) != PYTHON_SHA256:
        url = "https://www.python.org/ftp/python/3.12.10/" + PYTHON_ZIP
        urllib.request.urlretrieve(url, archive)
    if digest(archive) != PYTHON_SHA256:
        raise ValueError("Unexpected checksum for the CPython embeddable package")
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(runtime)
    (runtime / "python312._pth").write_text(
        "python312.zip\n.\nLib\\site-packages\nimport site\n", encoding="ascii")


def compiler(name, candidates):
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    raise SystemExit(f"Missing {name}. See the Windows build instructions in README.md.")


def crt_directory():
    matches = []
    for key in ("ProgramFiles", "ProgramFiles(x86)"):
        base = Path(os.environ[key]) / "Microsoft Visual Studio"
        matches.extend(base.glob("2022/*/VC/Redist/MSVC/*/x64/Microsoft.VC143.CRT"))
    if not matches:
        raise SystemExit("Install Visual Studio 2022 C++ x64 build tools (VC143 redistributables).")
    return max(matches, key=lambda p: tuple(map(int, p.parents[1].name.split("."))))


def build(stage, version, iscc):
    runtime = stage / f"runtime-{version}"
    embedded_python(runtime)
    packages = runtime / "Lib" / "site-packages"
    subprocess.run(["uv", "pip", "install", "--target", packages, "--python-version", "3.12.10",
                    "--python-platform", "x86_64-pc-windows-msvc", "--index-url", "https://pypi.org/simple",
                    "--only-binary", ":all:", "--require-hashes", "-r", HERE / "requirements.lock"], check=True)
    for dll in crt_directory().glob("*.dll"):
        shutil.copy2(dll, runtime)
    for package in ("stackreg", "stackreg/gui"):
        destination = runtime / package
        destination.mkdir(parents=True, exist_ok=True)
        for module in (ROOT / package).glob("*.py"):
            shutil.copy2(module, destination)
    shutil.copy2(HERE / "requirements.lock", stage)
    shutil.copy2(HERE / "THIRD-PARTY.txt", stage)
    shutil.copytree(HERE / "licenses", stage / "licenses")

    # Use the bundled interpreter for this check so a host Conda/Qt install cannot mask missing DLLs.
    env = {**os.environ, "PATH": os.pathsep.join([str(runtime), str(Path(os.environ["WINDIR"]) / "System32")]),
           "QT_QPA_PLATFORM": "offscreen", "QT_API": "pyside6", "STACKREG_QT": "PySide6"}
    subprocess.run([runtime / "python.exe", "-X", "utf8", "-B", HERE / "check_runtime.py", stage / "StackReg.ico"],
                   cwd=stage, env=env, check=True)

    csc = compiler("C# compiler", [Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"])
    with tempfile.TemporaryDirectory(dir=BUILD) as src:
        attributes = Path(src) / "Version.cs"
        attributes.write_text(f'[assembly: System.Reflection.AssemblyVersion("{version}")]\n', encoding="ascii")
        subprocess.run([csc, "/nologo", "/target:winexe", "/platform:x64", "/reference:System.Windows.Forms.dll",
                        f"/win32icon:{stage / 'StackReg.ico'}", f"/out:{stage / 'StackReg.exe'}",
                        HERE / "StackReg.cs", attributes], check=True)
    OUTPUT.mkdir(exist_ok=True)
    subprocess.run([iscc, "/Qp", f"/DAppVersion={version}", f"/DStage={stage}", f"/DOutput={OUTPUT}",
                    HERE / "setup.iss"], check=True)
    setup = OUTPUT / f"StackReg-{version}-Windows-x64-Setup.exe"
    setup.with_suffix(".exe.sha256").write_text(f"{digest(setup)}  {setup.name}\n", encoding="ascii")
    print(setup)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iscc", help="Path to the Inno Setup 6 compiler")
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("The installer must be built on Windows.")
    iscc = compiler("Inno Setup 6", [args.iscc, shutil.which("ISCC"),
                    Path(os.environ["ProgramFiles(x86)"]) / "Inno Setup 6/ISCC.exe",
                    Path(os.environ["LOCALAPPDATA"]) / "Programs/Inno Setup 6/ISCC.exe"])
    version = re.search(r'^__version__ = "([0-9]+\.[0-9]+\.[0-9]+)"',
                        (ROOT / "stackreg/__init__.py").read_text(encoding="utf-8"), re.MULTILINE).group(1)
    BUILD.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="installer-", dir=BUILD) as temp:
        build(Path(temp), version, iscc)
