from __future__ import annotations
import argparse
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import semester as sem
from semester import DATA_DIR, PROJECT_ROOT, RUNS_DIR
from semester.baselines import write_baselines
from semester.data import _sha256, build_horizon, common_test_keys, h0_reference_sha256, load_horizon, save_horizon
from semester.paths import BARREN_MASK_NC, SPEI6_NC
from semester import legacy_h0 as legacy
REBUILD_DIR = RUNS_DIR / "data_rebuild"

def h0_check() -> str:
    for p in (SPEI6_NC, BARREN_MASK_NC):
        if not p.exists():
            raise SystemExit(f"input file not found: {p} (see README.md, 'Rebuilding the dataset')")
    got, want = _sha256(SPEI6_NC), h0_reference_sha256()
    if got != want:
        raise SystemExit(f"spei_6.nc SHA-256 {got} differs from the recorded {want}")
    meta = json.loads((DATA_DIR / "C_h1_meta.json").read_text(encoding="utf-8"))
    if _sha256(DATA_DIR / meta["keys"]) != meta["keys_sha256"]:
        raise SystemExit("bundled data/C_h1_keys.parquet does not match its recorded checksum")
    load_horizon(1, DATA_DIR)
    return "spei_6.nc SHA-256 matches the recorded value; bundled data/ files match their checksums"

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=[1])
    args = ap.parse_args()
    print("[pre] ", h0_check())
    sample = legacy.load_h0_sample()
    assert sample.reproduction_identical
    sha = h0_reference_sha256()
    built, summary = {}, {}
    for h in args.horizons:
        d = build_horizon(h, sample)
        built[h] = d
        meta = save_horizon(d, out_dir=REBUILD_DIR, spei_sha256=sha)
        if h == 1:
            arrays, keys, _ = load_horizon(1, DATA_DIR)
            same = (set(arrays) == set(d.arrays) and keys.equals(d.keys)
                    and all(arrays[k].dtype == v.dtype and np.array_equal(arrays[k], v) for k, v in d.arrays.items()))
            meta["h1_identical_to_bundled_dataset"] = same
            print("h=1 identical to the bundled dataset (all arrays and the split table):", same)
        base = write_baselines(d.keys, h)
        summary[h] = {"samples": meta["n_samples"], "embargoed": meta["n_embargoed"],
                      **{f"{b}_{k}": base[b][k] for b in base for k in ("Accuracy", "Macro F1", "severe_recall")}}
        print(f"h={h}: {summary[h]}")
    if len(built) > 1:
        ck = common_test_keys(built)
        ck.to_parquet(REBUILD_DIR / "common_test_keys.parquet", index=False)
        summary["common_test_keys"] = {"horizons": sorted(built), "n": int(len(ck))}
        print("common (cell, target) test keys across horizons:", len(ck))
    (REBUILD_DIR / "data_build_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("[post]", h0_check())
if __name__ == "__main__":
    main()
