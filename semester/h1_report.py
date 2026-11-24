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
from semester.config import CLASS_LABELS
from semester.evaluate import compare, plot_confusion, plot_learning_curves
H = 1
EXP = "core"
MODELS = ["h0_lstm_attention", "lstm_last", "lstm_attn", "tf1", "tf2"]
BASELINES = ["persistence", "majority"]
G2_REF = {"Macro F1": 0.5648, "Accuracy": 0.8508, "tol": 0.01}
RUNS_IN = ORIGINAL_RUNS_DIR
IN = RUNS_IN / EXP
OUT = RUNS_DIR / "analysis"
FIG = OUT / "figures"

def configure(runs_dir: Path, out_dir: Path) -> None:
    global RUNS_IN, IN, OUT, FIG
    RUNS_IN, OUT = Path(runs_dir), Path(out_dir)
    IN, FIG = RUNS_IN / EXP, OUT / "figures"

def load_metrics(model: str) -> list[dict]:
    if model in BASELINES:
        return [json.loads((RUNS_IN / "baselines" / model / f"h{H}" / "metrics.json").read_text())]
    return [json.loads((d / "metrics.json").read_text()) for d in sorted((IN / model / f"h{H}").glob("seed*"))]

def summarise(model: str) -> dict:
    ms = load_metrics(model)
    def stat(vals):
        v = np.array(vals, dtype=float)
        return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "values": v.tolist()}
    s = {"model": model, "n_runs": len(ms),
         "Accuracy": stat([m["Accuracy"] for m in ms]), "Macro F1": stat([m["Macro F1"] for m in ms]),
         "Severe+ recall": stat([m["severe_recall"] for m in ms]),
         "Severe+ missed": {k: stat([m[f"severe_missed_as_{k}"] for m in ms]) for k in CLASS_LABELS[:3]},
         "transition Macro F1": stat([m["transition"].get("Macro F1", float("nan")) for m in ms]),
         "transition Accuracy": stat([m["transition"].get("Accuracy", float("nan")) for m in ms]),
         "excl. barren Macro F1": stat([m["excluding_barren_mask"]["Macro F1"] for m in ms]),
         "per_class": {c: {k: stat([m["per_class"][c][k] for m in ms]) for k in ("precision", "recall", "f1")}
                       for c in CLASS_LABELS},
         "confusion_matrix_sum": np.sum([m["confusion_matrix"] for m in ms], axis=0).tolist(),
         "per_year_macro_f1": {y: stat([m["per_year"][y]["Macro F1"] for m in ms]) for y in ms[0]["per_year"]}}
    if model not in BASELINES:
        s.update({"seeds": [m["seed"] for m in ms], "parameters": ms[0]["parameters"],
                  "runtime_s": stat([m["runtime_seconds"] for m in ms]), "epochs_run": [m["epochs_run"] for m in ms],
                  "best_epoch": [m["best_epoch"] for m in ms], "best_val_macro_f1": stat([m["best_val_macro_f1"] for m in ms])})
        hist = [pd.read_csv(d / "history.csv") for d in sorted((IN / model / f"h{H}").glob("seed*"))]
        s["final_train_val_gap"] = stat([float(h.val_loss.iloc[-1] - h.train_loss.iloc[-1]) for h in hist])
        flags = []
        for m, h in zip(ms, hist):
            if m["best_epoch"] <= 5:
                flags.append(f"seed {m['seed']}: best epoch {m['best_epoch']} (inside warmup)")
            if m["epochs_run"] >= 150:
                flags.append(f"seed {m['seed']}: hit max epochs without early stop")
            if not np.isfinite(h[["train_loss", "val_loss"]].to_numpy()).all():
                flags.append(f"seed {m['seed']}: non-finite loss")
        if s["Macro F1"]["sd"] > 0.01:
            flags.append(f"seed SD of Macro F1 {s['Macro F1']['sd']:.4f} > 0.01")
        s["stability_flags"] = flags
    return s

def g2(summary: dict) -> dict:
    mf, ac = summary["Macro F1"]["mean"], summary["Accuracy"]["mean"]
    res = {"reference": G2_REF, "macro_f1_mean": mf, "accuracy_mean": ac,
           "macro_f1_diff": mf - G2_REF["Macro F1"], "accuracy_diff": ac - G2_REF["Accuracy"]}
    res["pass"] = abs(res["macro_f1_diff"]) <= G2_REF["tol"] and abs(res["accuracy_diff"]) <= G2_REF["tol"]
    hist = json.loads((RUNS_DIR.parent.parent / "task1_results.json").read_text())["individual_runs"]["C"]
    res["historical_per_seed"] = {r["seed"]: {"Macro F1": r["Macro F1"], "Accuracy": r["Accuracy"], "epochs": r["epochs"]}
                                  for r in hist}
    res["reproduced_per_seed"] = dict(zip(summary["seeds"], zip(summary["Macro F1"]["values"], summary["Accuracy"]["values"],
                                                                summary["epochs_run"])))
    return res

def main(only_g2: bool, n_boot: int) -> None:
    evaluate.RUNS_DIR = RUNS_IN
    rep = {"h": H, "experiment": EXP}
    present = [m for m in MODELS if len(list((IN / m / f"h{H}").glob("seed*/metrics.json"))) == 3]
    rep["models_complete"] = present
    rep["summaries"] = {m: summarise(m) for m in BASELINES + present}
    if "h0_lstm_attention" in present:
        rep["G2"] = g2(rep["summaries"]["h0_lstm_attention"])
        print("G2:", json.dumps({k: rep["G2"][k] for k in ("macro_f1_mean", "accuracy_mean", "macro_f1_diff",
                                                           "accuracy_diff", "pass")}, indent=1))
    log = IN / "run_log.jsonl"
    rep["failed_runs"] = [json.loads(l) for l in log.read_text().splitlines() if '"failed"' in l] if log.exists() else []
    if only_g2:
        (OUT / "G2_report.json").write_text(json.dumps({"G2": rep.get("G2"), "failed_runs": rep["failed_runs"],
                                                         "h0_summary": rep["summaries"].get("h0_lstm_attention")},
                                                        indent=2), encoding="utf-8")
        return
    comps = [(m, "persistence") for m in present] + [(m, "majority") for m in present]
    pairs = [("lstm_attn", "lstm_last"), ("tf1", "lstm_last"), ("tf2", "lstm_last"), ("tf1", "lstm_attn"),
             ("tf2", "lstm_attn"), ("tf2", "tf1"), ("h0_lstm_attention", "lstm_attn")]
    comps += [p for p in pairs if p[0] in present and p[1] in present]
    rep["comparisons"] = [compare(a, b, H, EXP, n_boot=n_boot) for a, b in comps]
    FIG.mkdir(parents=True, exist_ok=True)
    for m in present:
        plot_learning_curves(m, H, EXP, FIG / f"learning_curves_{m}_h{H}.png")
    for m in BASELINES + present:
        plot_confusion(rep["summaries"][m]["confusion_matrix_sum"], f"{m}, h={H} (summed over seeds)",
                       FIG / f"confusion_{m}_h{H}.png")
    plot_bars(rep, FIG / f"macro_f1_severe_recall_h{H}.png")
    (OUT / "h1_report.json").write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    (OUT / "h1_report.md").write_text(render(rep), encoding="utf-8")
    print(f"wrote {OUT / 'h1_report.md'}")

def plot_bars(rep: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(rep["summaries"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for a, key in zip(ax, ["Macro F1", "Severe+ recall"]):
        mean = [rep["summaries"][n][key]["mean"] for n in names]
        sd = [rep["summaries"][n][key]["sd"] for n in names]
        a.bar(range(len(names)), mean, yerr=sd, capsize=3, color=["#999999", "#bbbbbb"] + ["#4c72b0"] * (len(names) - 2))
        a.set_xticks(range(len(names)), names, rotation=30, ha="right")
        a.set_title(f"{key}, h={H} (mean ± SD over seeds)")
        a.axhline(rep["summaries"]["persistence"][key]["mean"], ls="--", c="k", lw=0.8, label="persistence")
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)

def f(x, d=4):
    return f"{x:.{d}f}"

def ms(s, key):
    return f"{s[key]['mean']:.4f} ± {s[key]['sd']:.4f}"

def render(rep: dict) -> str:
    S = rep["summaries"]
    L = [f"# h = {H} results (experiment `{EXP}`)", "",
         "All models: H0-C test set (33,496 samples, 500 cells, target months 2012-12 … 2018-12), seeds 42/123/2026, "
         "identical recipe. Baselines are deterministic (one value). Mean ± SD over seeds.", ""]
    if "G2" in rep:
        g = rep["G2"]
        L += ["## G2: historical reproduction", "",
              f"- Reference (task1_results.json, Scenario C): Macro F1 {G2_REF['Macro F1']} ± 0.0012, Accuracy {G2_REF['Accuracy']}; tolerance ±{G2_REF['tol']}",
              f"- Reproduced: Macro F1 {f(g['macro_f1_mean'])} (Δ {g['macro_f1_diff']:+.4f}), Accuracy {f(g['accuracy_mean'])} (Δ {g['accuracy_diff']:+.4f}) → **{'PASS' if g['pass'] else 'FAIL'}**",
              "- Per seed (historical → reproduced Macro F1 / Accuracy / epochs):"]
        for s, hv in g["historical_per_seed"].items():
            rv = g["reproduced_per_seed"].get(int(s)) or g["reproduced_per_seed"].get(s)
            L.append(f"  - seed {s}: {f(hv['Macro F1'])} / {f(hv['Accuracy'])} / {hv['epochs']} → "
                     f"{f(rv[0])} / {f(rv[1])} / {rv[2]}")
        L.append("")
    L += ["## 1–4. Overall, Severe+ and transition performance", "",
          "| Model | Params | Accuracy | Macro F1 | Severe+ recall | Severe+ missed as None / Mild / Moderate (mean) | Transition Macro F1 | Macro F1 excl. barren cells |",
          "|---|---|---|---|---|---|---|---|"]
    for n, s in S.items():
        p = s.get("parameters", {}).get("total", "–")
        miss = " / ".join(f"{s['Severe+ missed'][c]['mean']:.0f}" for c in CLASS_LABELS[:3])
        L.append(f"| {n} | {p} | {ms(s, 'Accuracy')} | {ms(s, 'Macro F1')} | {ms(s, 'Severe+ recall')} | {miss} | "
                 f"{ms(s, 'transition Macro F1')} | {ms(s, 'excl. barren Macro F1')} |")
    L += ["", "### Per-class precision / recall / F1 (mean over seeds)", "",
          "| Model | " + " | ".join(f"{c} P / R / F1" for c in CLASS_LABELS) + " |", "|---|" + "---|" * 4]
    for n, s in S.items():
        cells = [" / ".join(f"{s['per_class'][c][k]['mean']:.3f}" for k in ("precision", "recall", "f1")) for c in CLASS_LABELS]
        L.append(f"| {n} | " + " | ".join(cells) + " |")
    L += ["", "## 5–7. Confusion matrices, learning curves, cost", "",
          "Figures in `figures/` (confusion matrices summed over seeds, row-normalised; learning curves per seed).", "",
          "| Model | Params (total / effective) | Epochs run | Best epoch | Best val Macro F1 | Runtime per run (s) | Final val−train loss gap |",
          "|---|---|---|---|---|---|---|"]
    for n, s in S.items():
        if n in BASELINES:
            continue
        L.append(f"| {n} | {s['parameters']['total']} / {s['parameters']['effective']} | {s['epochs_run']} | {s['best_epoch']} | "
                 f"{ms(s, 'best_val_macro_f1')} | {s['runtime_s']['mean']:.0f} ± {s['runtime_s']['sd']:.0f} | "
                 f"{s['final_train_val_gap']['mean']:+.3f} |")
    L += ["", "## 8. Paired comparisons (month-block bootstrap, Macro F1 recomputed per replicate)", "",
          "Δ = seed-mean Macro F1(A) − Macro F1(B) on identical keys. Evidence criteria (pre-specified, not a significance test): "
          "all seeds positive, Δ ≥ 0.01, 95% CI excludes 0 for b = 6 and b = 12.", "",
          "| A − B | Δ | per-seed Δ | 95% CI b=6 | 95% CI b=12 | LOYO Δ range | Supported improvement |", "|---|---|---|---|---|---|---|"]
    for c in rep.get("comparisons", []):
        lo = c["leave_one_year_out_delta"]
        L.append(f"| {c['model_a']} − {c['model_b']} | {c['delta']:+.4f} | {', '.join(f'{d:+.3f}' for d in c['per_seed_delta'])} | "
                 f"[{c['bootstrap']['b6']['ci95'][0]:+.4f}, {c['bootstrap']['b6']['ci95'][1]:+.4f}] | "
                 f"[{c['bootstrap']['b12']['ci95'][0]:+.4f}, {c['bootstrap']['b12']['ci95'][1]:+.4f}] | "
                 f"{min(lo.values()):+.3f} … {max(lo.values()):+.3f} | {'yes' if c['evidence']['supported_improvement'] else 'no'} |")
    L += ["", "## 10. Failed or unstable runs", ""]
    L += [f"- FAILED {r['model']} seed {r['seed']}: {r['error']}" for r in rep["failed_runs"]] or ["- No failed runs."]
    for n, s in S.items():
        for fl in s.get("stability_flags", []):
            L.append(f"- {n}: {fl}")
    L += ["", "## Per-year Macro F1 (mean over seeds)", "",
          "| Model | " + " | ".join(S["persistence"]["per_year_macro_f1"].keys()) + " |",
          "|---|" + "---|" * len(S["persistence"]["per_year_macro_f1"])]
    for n, s in S.items():
        L.append(f"| {n} | " + " | ".join(f"{v['mean']:.3f}" for v in s["per_year_macro_f1"].values()) + " |")
    return "\n".join(L) + "\n"
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--g2-only", action="store_true")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--runs-dir", type=Path, default=ORIGINAL_RUNS_DIR)
    ap.add_argument("--out", type=Path, default=RUNS_DIR / "analysis")
    a = ap.parse_args()
    configure(a.runs_dir, a.out)
    main(a.g2_only, a.n_boot)
