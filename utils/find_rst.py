from pathlib import Path
from typing import List


def find_rst_files(folder_path: Path) -> List[Path]:
    folder_path = Path(folder_path)

    if not folder_path.exists():
        raise FileNotFoundError(f"Folder does not exist: {folder_path}")

    if not folder_path.is_dir():
        raise NotADirectoryError(f"Not a directory: {folder_path}")

    rst_files = list(folder_path.rglob("*.rst"))
    return rst_files
