from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from . import RUNS_DIR
from .metrics import evaluate_predictions

def persistence_predictions(test_keys: pd.DataFrame) -> np.ndarray:
    return test_keys["class_origin"].to_numpy().astype(np.int64)

def majority_class(train_y: np.ndarray) -> int:
    return int(np.bincount(np.asarray(train_y), minlength=4).argmax())

def baseline_frames(keys: pd.DataFrame) -> dict[str, pd.DataFrame]:
    test = keys[keys.split == "test"].reset_index(drop=True)
    maj = majority_class(keys.loc[keys.split == "train", "y"].to_numpy())
    preds = {"persistence": persistence_predictions(test), "majority": np.full(len(test), maj, dtype=np.int64)}
    out = {}
    for name, p in preds.items():
        f = test[["domain", "cell_id", "origin_idx", "target_idx", "h", "n", "target_month", "target_year",
                  "barren_mask", "y", "class_origin"]].copy()
        f["pred"] = p
        for k in range(4):
            f[f"p_{k}"] = (p == k).astype(np.float64)
        f["model"], f["seed"] = name, -1
        out[name] = f
    return out

def write_baselines(keys: pd.DataFrame, h: int, out_root: Path = RUNS_DIR / "baselines") -> dict:
    results = {}
    test = keys[keys.split == "test"].reset_index(drop=True)
    for name, frame in baseline_frames(keys).items():
        d = out_root / name / f"h{h}"
        d.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(d / "predictions.parquet", index=False)
        m = evaluate_predictions(test, frame["pred"].to_numpy())
        m["model"], m["h"] = name, h
        if name == "majority":
            m["majority_class"] = int(frame["pred"].iloc[0])
        (d / "metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        results[name] = m
    return results
