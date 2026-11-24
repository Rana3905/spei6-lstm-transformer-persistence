from __future__ import annotations
import hashlib
import importlib
import importlib.metadata as md
import json
import platform
import subprocess
import sys
from typing import Any
from . import PROJECT_ROOT

def stable_hash(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
TRACKED_PACKAGES = ["numpy", "pandas", "xarray", "netCDF4", "scipy", "scikit-learn", "torch",
                    "lightgbm", "pyarrow", "pytest", "PyYAML", "matplotlib"]
_IMPORT_NAMES = {"scikit-learn": "sklearn", "PyYAML": "yaml"}

def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None

def git_state() -> dict:
    status = _git("status", "--porcelain")
    return {"commit": _git("rev-parse", "HEAD"), "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(status), "n_dirty_paths": len(status.splitlines()) if status else 0}

def package_versions() -> dict:
    out = {}
    for dist in TRACKED_PACKAGES:
        rec = {}
        try:
            rec["metadata"] = md.version(dist)
        except md.PackageNotFoundError:
            rec["metadata"] = None
        try:
            mod = importlib.import_module(_IMPORT_NAMES.get(dist, dist))
            rec["imported"] = getattr(mod, "__version__", None)
        except Exception as exc:
            rec["imported"] = f"import failed: {type(exc).__name__}"
        rec["mismatch"] = (rec["metadata"] is not None and rec["imported"] is not None
                           and not str(rec["imported"]).startswith(str(rec["metadata"]).split("+")[0]))
        out[dist] = rec
    return out

def record_environment() -> dict:
    env = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
           "packages": package_versions(), "git": git_state()}
    try:
        import torch
        env["cuda"] = {"available": torch.cuda.is_available(),
                       "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                       "torch_cuda": torch.version.cuda}
    except Exception:
        env["cuda"] = {"available": False}
    return env
