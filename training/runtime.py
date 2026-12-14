"""Training runtime setup shared by the command-line tools."""
from __future__ import annotations

import os
import sys
from pathlib import Path

_DLL_DIRECTORY_HANDLES = []


def configure_tensorflow_dll_search_path() -> None:
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    for directory in (Path(sys.prefix), Path(sys.prefix) / "Scripts"):
        if directory.is_dir():
            _DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(str(directory)))
