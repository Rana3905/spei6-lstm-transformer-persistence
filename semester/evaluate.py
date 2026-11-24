from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from . import RUNS_DIR
from .config import BOOTSTRAP_BLOCKS, DELTA_MACRO_F1, N_BOOT
from .metrics import macro_f1_from_cm
KEY = ["cell_id", "origin_idx", "h"]

def load_predictions(model: str, h: int, experiment: str = "core", seeds=None) -> pd.DataFrame:
    base = RUNS_DIR / "baselines" / model / f"h{h}" / "predictions.parquet"
    if base.exists():
        return pd.read_parquet(base)
    frames = []
    for d in sorted((RUNS_DIR / experiment / model / f"h{h}").glob("seed*")):
        if seeds is None or int(d.name[4:]) in seeds:
            frames.append(pd.read_parquet(d / "predictions_test.parquet"))
    if not frames:
        raise FileNotFoundError(f"no predictions for {model} h={h} in {experiment}")
    return pd.concat(frames, ignore_index=True)

def month_confusions(pred: pd.DataFrame, months: np.ndarray) -> dict[int, np.ndarray]:
    out = {}
    m_index = {m: i for i, m in enumerate(months)}
    for seed, g in pred.groupby("seed"):
        cms = np.zeros((len(months), 4, 4), dtype=np.int64)
        mi = g["target_idx"].map(m_index).to_numpy()
        np.add.at(cms, (mi, g["y"].to_numpy(), g["pred"].to_numpy()), 1)
        out[int(seed)] = cms
    return out

def _aligned(preds: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], np.ndarray, int]:
    common = None
    for df in preds.values():
        per_seed = [set(map(tuple, g[KEY].to_numpy())) for _, g in df.groupby("seed")]
        ks = set.intersection(*per_seed)
        common = ks if common is None else common & ks
    ck = pd.DataFrame(sorted(common), columns=KEY)
    aligned = {m: df.merge(ck, on=KEY, how="inner") for m, df in preds.items()}
    months = np.sort(ck.merge(next(iter(aligned.values()))[KEY + ["target_idx"]].drop_duplicates(), on=KEY)["target_idx"].unique())
    return aligned, months, len(ck)

def seed_mean_f1(cms: dict[int, np.ndarray], month_idx: np.ndarray | None = None) -> tuple[float, list[float]]:
    vals = []
    for s in sorted(cms):
        c = cms[s] if month_idx is None else cms[s][month_idx]
        vals.append(macro_f1_from_cm(c.sum(axis=0)))
    return float(np.mean(vals)), vals

def circular_month_blocks(n_months: int, block: int, rng: np.random.Generator) -> np.ndarray:
    n_blocks = int(np.ceil(n_months / block))
    starts = rng.integers(0, n_months, size=n_blocks)
    return ((starts[:, None] + np.arange(block)[None, :]) % n_months).ravel()[:n_months]

def compare(model_a: str, model_b: str, h: int, experiment: str = "core", n_boot: int = N_BOOT,
            blocks=BOOTSTRAP_BLOCKS, seed: int = 20261124) -> dict:
    preds = {model_a: load_predictions(model_a, h, experiment), model_b: load_predictions(model_b, h, experiment)}
    aligned, months, n_keys = _aligned(preds)
    cms = {m: month_confusions(df, months) for m, df in aligned.items()}
    fa, fa_seeds = seed_mean_f1(cms[model_a])
    fb, fb_seeds = seed_mean_f1(cms[model_b])
    res = {"model_a": model_a, "model_b": model_b, "h": h, "n_common_keys": n_keys, "n_months": int(len(months)),
           "macro_f1_a_seeds": fa_seeds, "macro_f1_b_seeds": fb_seeds, "macro_f1_a_mean": fa, "macro_f1_b_mean": fb,
           "delta": fa - fb, "bootstrap": {}}
    res["per_seed_delta"] = [a - (fb_seeds[i] if len(fb_seeds) == len(fa_seeds) else fb) for i, a in enumerate(fa_seeds)]
    rng = np.random.default_rng(seed)
    for b in blocks:
        reps = np.empty(n_boot)
        for i in range(n_boot):
            idx = circular_month_blocks(len(months), b, rng)
            reps[i] = seed_mean_f1(cms[model_a], idx)[0] - seed_mean_f1(cms[model_b], idx)[0]
        lo, hi = np.quantile(reps, [0.025, 0.975])
        res["bootstrap"][f"b{b}"] = {"ci95": [float(lo), float(hi)], "n_blocks_approx": len(months) / b}
    year_of = aligned[model_a].drop_duplicates("target_idx").set_index("target_idx")["target_year"]
    years = year_of.loc[months].to_numpy()
    loyo = {}
    for yr in sorted(np.unique(years)):
        keep = np.where(years != yr)[0]
        loyo[int(yr)] = seed_mean_f1(cms[model_a], keep)[0] - seed_mean_f1(cms[model_b], keep)[0]
    res["leave_one_year_out_delta"] = loyo
    res["evidence"] = {
        "all_seeds_positive": all(d > 0 for d in res["per_seed_delta"]),
        "delta_at_least_threshold": res["delta"] >= DELTA_MACRO_F1,
        "ci_excludes_zero_all_blocks": all(v["ci95"][0] > 0 for v in res["bootstrap"].values()),
        "loyo_all_positive": all(v > 0 for v in loyo.values()),
        "threshold": DELTA_MACRO_F1,
    }
    res["evidence"]["supported_improvement"] = (res["evidence"]["all_seeds_positive"]
                                                and res["evidence"]["delta_at_least_threshold"]
                                                and res["evidence"]["ci_excludes_zero_all_blocks"])
    return res

def summarise_runs(model: str, h: int, experiment: str = "core") -> dict:
    rows = []
    for d in sorted((RUNS_DIR / experiment / model / f"h{h}").glob("seed*")):
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        rows.append({"seed": m["seed"], "Accuracy": m["Accuracy"], "Macro F1": m["Macro F1"],
                     "Severe+ recall": m["severe_recall"], "transition Macro F1": m["transition"].get("Macro F1"),
                     "epochs": m["epochs_run"], "runtime_s": m["runtime_seconds"], "params": m["parameters"]["total"]})
    df = pd.DataFrame(rows)
    num = df.drop(columns=["seed"])
    return {"model": model, "h": h, "n_seeds": len(df), "per_seed": rows,
            "mean": num.mean().to_dict(), "sd": num.std(ddof=1).to_dict() if len(df) > 1 else {}}

def plot_learning_curves(model: str, h: int, experiment: str, out: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for d in sorted((RUNS_DIR / experiment / model / f"h{h}").glob("seed*")):
        hist = pd.read_csv(d / "history.csv")
        ax[0].plot(hist.epoch, hist.train_loss, label=f"train {d.name}")
        ax[0].plot(hist.epoch, hist.val_loss, "--", label=f"val {d.name}")
        ax[1].plot(hist.epoch, hist.val_macro_f1, label=d.name)
    ax[0].set(xlabel="epoch", ylabel="weighted CE loss", title=f"{model}, h={h}: loss")
    ax[1].set(xlabel="epoch", ylabel="validation Macro F1", title="validation Macro F1")
    ax[0].legend(fontsize=7)
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out

def plot_confusion(cm, title: str, out: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .config import CLASS_LABELS
    cm = np.asarray(cm, dtype=float)
    rn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(rn, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{rn[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center", fontsize=7,
                    color="white" if rn[i, j] > 0.5 else "black")
    ax.set_xticks(range(4), CLASS_LABELS, rotation=30)
    ax.set_yticks(range(4), CLASS_LABELS)
    ax.set(xlabel="predicted", ylabel="true", title=title)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
