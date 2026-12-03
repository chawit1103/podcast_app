"""Small helpers that differ between macOS, Windows and Linux.

* venv_python(): a virtual environment keeps its Python in bin/python
  (macOS, Linux) or Scripts\\python.exe (Windows).
* setup_hint(): the install step to show in the app, as the user runs it on
  this system: a double-clickable .command file on macOS, a .bat file on
  Windows, `python podcast.py setup ...` on Linux.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

IS_MAC = sys.platform == "darwin"
IS_WINDOWS = sys.platform.startswith("win")

# setup name -> (macOS .command, Windows .bat, podcast.py argument)
_SETUP = {
    "draft": ("setup_draft.command", "setup_draft.bat", "setup draft"),
    "names": ("setup_names.command", "setup_names.bat", "setup names"),
    "voxcpm2": ("setup_voxcpm2_pt.command", "setup_voxcpm2.bat", "setup voxcpm2"),
    "mlx": ("setup_mlx.command", None, None),
}


def venv_python(venv: Path) -> Optional[Path]:
    """The Python of a virtual environment, or None if it is not there."""
    for rel in (("bin", "python"), ("Scripts", "python.exe"), ("bin", "python3")):
        p = Path(venv).joinpath(*rel)
        if p.is_file():
            return p
    return None


def setup_hint(name: str, platform: Optional[str] = None) -> str:
    """How to install an optional part, worded for this system."""
    plat = platform or sys.platform
    mac, win, cli = _SETUP[name]
    if plat == "darwin" and mac:
        return f"ดับเบิลคลิก podcast_app/{mac} ครั้งเดียว แล้วเปิดแอปใหม่"
    if plat.startswith("win") and win:
        return f"ดับเบิลคลิก podcast_app\\{win} ครั้งเดียว แล้วเปิดแอปใหม่"
    if cli:
        return f"รัน  python podcast_app/podcast.py {cli}  ครั้งเดียว แล้วเปิดแอปใหม่"
    return "ใช้ได้เฉพาะ Mac ชิป Apple Silicon"
