import os
import sys
from pathlib import Path
SEMESTER_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SEMESTER_DIR.parent
RUNS_DIR = PROJECT_ROOT / "outputs" / "runs"
DATA_DIR = PROJECT_ROOT / "data"
ORIGINAL_RUNS_DIR = PROJECT_ROOT / "original_runs"
FROZEN_DIR = PROJECT_ROOT / "frozen_h0"
for p in (str(FROZEN_DIR),):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
