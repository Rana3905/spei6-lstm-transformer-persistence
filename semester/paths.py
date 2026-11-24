from __future__ import annotations
import os
import sys
from pathlib import Path
from . import FROZEN_DIR, PROJECT_ROOT
RAW_DIR = PROJECT_ROOT / "raw_data"
SPEI6_NC = Path(os.environ.get("SPEI6_NC", RAW_DIR / "spei_6.nc"))
BARREN_MASK_NC = Path(os.environ.get("BARREN_MASK_NC", RAW_DIR / "CA_green_hr_cover.nc"))

def ensure_project_on_path() -> None:
    root = str(FROZEN_DIR)
    if root not in sys.path:
        sys.path.insert(0, root)
