from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import semester
from semester import ORIGINAL_RUNS_DIR, RUNS_DIR, evaluate
from semester.evaluate import _aligned, circular_month_blocks, load_predictions, month_confusions
H, EXP = 1, "core"
MODELS = ["h0_lstm_attention", "lstm_last", "lstm_attn", "tf1", "tf2"]
SEV = 3
RUNS_IN = ORIGINAL_RUNS_DIR
OUT = RUNS_DIR / "analysis"

def configure(runs_dir: Path, out_dir: Path) -> None:
    global RUNS_IN, OUT
    RUNS_IN, OUT = Path(runs_dir), Path(out_dir)

def metrics_from_cm(c: np.ndarray) -> dict:
    tp = np.diagonal(c, axis1=-2, axis2=-1).astype(float)
    true_n, pred_n = c.sum(-1).astype(float), c.sum(-2).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        rec = np.where(true_n > 0, tp / true_n, 0.0)
        prec = np.where(pred_n > 0, tp / pred_n, 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    out = {"Accuracy": tp.sum(-1) / c.sum((-1, -2)), "Macro F1": f1.mean(-1),
           "Severe+ recall": rec[..., SEV], "Severe+ precision": prec[..., SEV], "Severe+ F1": f1[..., SEV]}
    for k, name in enumerate(["None", "Mild", "Moderate"]):
        out[f"{name} F1"] = f1[..., k]
    return out

def seed_mean(cms: np.ndarray, w: np.ndarray | None = None) -> dict:
    pooled = cms.sum(1) if w is None else np.einsum("m,smij->sij", w, cms)
    return {k: float(v.mean()) for k, v in metrics_from_cm(pooled).items()}

def bootstrap_vs(cms_a: np.ndarray, cms_b: np.ndarray, n_boot: int, seed: int = 20261124) -> dict:
    point_a, point_b = seed_mean(cms_a), seed_mean(cms_b)
    res = {k: {"a": point_a[k], "b": point_b[k], "delta": point_a[k] - point_b[k]} for k in point_a}
    rng = np.random.default_rng(seed)
    n_m = cms_a.shape[1]
    for b in (6, 12):
        reps = {k: np.empty(n_boot) for k in point_a}
        for i in range(n_boot):
            w = np.bincount(circular_month_blocks(n_m, b, rng), minlength=n_m).astype(float)
            ma, mb = seed_mean(cms_a, w), seed_mean(cms_b, w)
            for k in reps:
                reps[k][i] = ma[k] - mb[k]
        for k in reps:
            res[k][f"ci95_b{b}"] = [float(x) for x in np.quantile(reps[k], [0.025, 0.975])]
    for k in res:
        lo6, lo12 = res[k]["ci95_b6"], res[k]["ci95_b12"]
        res[k]["ci_excludes_zero_both"] = bool((lo6[0] > 0 and lo12[0] > 0) or (lo6[1] < 0 and lo12[1] < 0))
    return res

def disagreement(df: pd.DataFrame) -> dict:
    out = []
    for s, g in df.groupby("seed"):
        y, p, o = g["y"].to_numpy(), g["pred"].to_numpy(), g["class_origin"].to_numpy()
        diff = p != o
        trans = y != o
        onset = (o < SEV) & (y == SEV)
        sev = y == SEV
        out.append({
            "seed": int(s), "n": int(len(g)),
            "agreement_with_persistence": float((~diff).mean()),
            "n_disagree": int(diff.sum()),
            "wins_model_right_persistence_wrong": int((diff & (p == y)).sum()),
            "losses_persistence_right_model_wrong": int((diff & (o == y)).sum()),
            "both_wrong_when_disagree": int((diff & (p != y) & (o != y)).sum()),
            "transition_n": int(trans.sum()),
            "transition_correct": int((trans & (p == y)).sum()),
            "non_transition_n": int((~trans).sum()),
            "non_transition_correct": int((~trans & (p == y)).sum()),
            "severe_target_n": int(sev.sum()),
            "severe_wins": int((sev & diff & (p == y)).sum()),
            "severe_losses": int((sev & diff & (o == y)).sum()),
            "severe_onset_n": int(onset.sum()),
            "severe_onset_caught": int((onset & (p == SEV)).sum()),
            "severe_false_alarms_from_below": int(((o < SEV) & (y < SEV) & (p == SEV)).sum()),
        })
    keys = [k for k in out[0] if k != "seed"]
    return {"per_seed": out, "mean": {k: float(np.mean([r[k] for r in out])) for k in keys}}

def main(n_boot: int) -> None:
    evaluate.RUNS_DIR = RUNS_IN
    models = [m for m in MODELS if (RUNS_IN / EXP / m / f"h{H}").exists()]
    preds = {m: load_predictions(m, H, EXP) for m in models + ["persistence"]}
    aligned, months, n_keys = _aligned(preds)
    cms = {m: np.stack([v for _, v in sorted(month_confusions(df, months).items())]) for m, df in aligned.items()}
    rep = {"h": H, "n_common_keys": n_keys, "n_months": int(len(months)), "n_boot": n_boot,
           "note": "Δ = model (seed mean) − persistence; CIs from paired circular month-block bootstrap",
           "vs_persistence": {}, "disagreement": {}}
    for m in models:
        rep["vs_persistence"][m] = bootstrap_vs(cms[m], cms["persistence"], n_boot)
        rep["disagreement"][m] = disagreement(aligned[m])
        print(m, {k: round(v["delta"], 4) for k, v in rep["vs_persistence"][m].items()}, flush=True)
    rep["disagreement"]["persistence_reference"] = disagreement(aligned["persistence"])["mean"]
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "h1_supplementary.json"
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"wrote {out}")
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--runs-dir", type=Path, default=ORIGINAL_RUNS_DIR)
    ap.add_argument("--out", type=Path, default=RUNS_DIR / "analysis")
    a = ap.parse_args()
    configure(a.runs_dir, a.out)
    main(a.n_boot)
