from __future__ import annotations
from dataclasses import asdict, dataclass
import numpy as np

@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str
    def to_dict(self) -> dict:
        return asdict(self)

def check_normalisation_train_only(X_train_raw: np.ndarray, means: np.ndarray, stds: np.ndarray,
                                   X_all_raw: np.ndarray | None = None) -> CheckResult:
    nf = X_train_raw.shape[-1]
    m = np.nanmean(X_train_raw.reshape(-1, nf), axis=0).astype(np.float32)
    s = np.nanstd(X_train_raw.reshape(-1, nf), axis=0).astype(np.float32)
    s[s == 0] = 1.0
    ok = bool(np.array_equal(m, np.asarray(means)) and np.array_equal(s, np.asarray(stds)))
    detail = "means/stds bit-identical to train-only recomputation" if ok else "MISMATCH"
    if X_all_raw is not None and ok:
        m_all = np.nanmean(X_all_raw.reshape(-1, nf), axis=0).astype(np.float32)
        detail += f"; differs from all-split mean: {not np.array_equal(m_all, m)}"
    return CheckResult("normalisation fitted on train only", ok, detail)
