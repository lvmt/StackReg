"""Output paths for interactive exports."""
from contextlib import contextmanager
from pathlib import Path


def default_output(folder):
    src = Path(folder).resolve()
    return src.parent / (src.name + "_stackreg")


def migrate_output(legacy: str, last_input: str) -> str:
    """Old preferences contained the effective path with no auto/custom flag."""
    if not legacy:
        return ""
    target = Path(legacy).resolve()
    if last_input and target == default_output(last_input):
        return ""
    source_name = target.name.removesuffix("_stackreg")
    if source_name and source_name != target.name and (target.parent / source_name).is_dir():
        return ""
    return legacy


def available_output(target: Path, dataset: str) -> Path:
    if not target.exists() or not any(target.iterdir()):
        return target
    number = 1
    while True:
        candidate = target / f"{dataset}_run_{number:03d}"
        if not candidate.exists():
            return candidate
        number += 1


@contextmanager
def reserve_output(target: Path):
    """Claim an empty destination, rechecking after the GUI's directory preview."""
    target.mkdir(parents=True, exist_ok=True)
    marker = target / ".stackreg-exporting"
    try:
        marker.touch(exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(f"另一个导出任务正在使用 {target}，请重新选择输出目录。") from exc
    try:
        if any(path != marker for path in target.iterdir()):
            raise FileExistsError(f"输出目录已包含文件，请重新导出并选择独立目录：{target}")
        yield
    finally:
        marker.unlink()
