from __future__ import annotations
import argparse
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import semester
from semester import RUNS_DIR
from semester.config import RunConfig
from semester.train import run

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--horizons", type=int, nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--no-deterministic", action="store_true")
    a = ap.parse_args()
    for h in a.horizons:
        for m in a.models:
            for s in a.seeds:
                kw = {}
                if a.max_epochs is not None:
                    kw["max_epochs"] = a.max_epochs
                if a.patience is not None:
                    kw["patience"] = a.patience
                cfg = RunConfig(experiment=a.experiment, model=m, horizon=h, seed=s,
                                deterministic=not a.no_deterministic, **kw)
                t0 = time.time()
                try:
                    d = run(cfg)
                    status = {"status": "ok", "run_dir": str(d)}
                    print(f"done: {d} ({time.time() - t0:.0f}s)", flush=True)
                except Exception as exc:
                    status = {"status": "failed", "error": f"{type(exc).__name__}: {exc}",
                              "traceback": traceback.format_exc()}
                    print(f"FAILED: {cfg.model} h={h} seed={s}: {status['error']}", flush=True)
                log = RUNS_DIR / a.experiment / "run_log.jsonl"
                log.parent.mkdir(parents=True, exist_ok=True)
                with open(log, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), "model": m,
                                        "h": h, "seed": s, "seconds": round(time.time() - t0, 1), **status}) + "\n")
if __name__ == "__main__":
    main()
