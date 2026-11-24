from __future__ import annotations
import numpy as np
import pandas as pd
from .config import CLASS_LABELS
from .paths import ensure_project_on_path
ensure_project_on_path()
from metrics_task_spec import multiclass_metrics
SEVERE = 3

def macro_f1_from_cm(cm: np.ndarray) -> float:
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    present = (support + predicted) > 0
    denom = support + predicted
    f1 = np.where(denom > 0, 2 * tp / np.where(denom > 0, denom, 1), 0.0)
    return float(f1[present].mean()) if present.any() else 0.0

def severe_block(y: np.ndarray, pred: np.ndarray) -> dict:
    m = y == SEVERE
    n = int(m.sum())
    out = {"n_severe": n, "severe_recall": float((pred[m] == SEVERE).mean()) if n else float("nan")}
    for k, lab in enumerate(CLASS_LABELS[:3]):
        out[f"severe_missed_as_{lab}"] = int((pred[m] == k).sum())
    out["severe_missed_total"] = n - int((pred[m] == SEVERE).sum())
    return out

def evaluate_predictions(keys: pd.DataFrame, pred: np.ndarray) -> dict:
    y = keys["y"].to_numpy()
    pred = np.asarray(pred, dtype=np.int64)
    if len(y) != len(pred):
        raise ValueError("predictions and keys differ in length")
    res = multiclass_metrics(y, pred)
    res.update(severe_block(y, pred))
    trans = keys["class_origin"].to_numpy() != y
    res["transition"] = {"n": int(trans.sum()), "share": float(trans.mean())}
    if trans.any():
        tm = multiclass_metrics(y[trans], pred[trans])
        res["transition"].update({"Accuracy": tm["Accuracy"], "Macro F1": tm["Macro F1"],
                                  "confusion_matrix": tm["confusion_matrix"], **severe_block(y[trans], pred[trans])})
    per_year = {}
    for yr, idx in keys.groupby("target_year").indices.items():
        sub = multiclass_metrics(y[idx], pred[idx])
        per_year[int(yr)] = {"n": int(len(idx)), "Accuracy": sub["Accuracy"], "Macro F1": sub["Macro F1"],
                             **severe_block(y[idx], pred[idx])}
    res["per_year"] = per_year
    keep = keys["barren_mask"].to_numpy() == 0
    nb = multiclass_metrics(y[keep], pred[keep])
    res["excluding_barren_mask"] = {"n": int(keep.sum()), "n_cells": int(keys.loc[keep, "cell_id"].nunique()),
                                    "Accuracy": nb["Accuracy"], "Macro F1": nb["Macro F1"],
                                    **severe_block(y[keep], pred[keep])}
    return res
