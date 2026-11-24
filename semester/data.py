from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import pandas as pd
from . import DATA_DIR, PROJECT_ROOT
from .config import SEQ_LEN, SPEI_TIMESCALE
from . import legacy_h0 as legacy
SPLITS = ("train", "val", "test")
DOMAIN = legacy.DOMAIN

@dataclass
class HorizonData:
    h: int
    arrays: dict
    keys: pd.DataFrame
    X_raw: dict
    n_embargoed: dict
    meta: dict = field(default_factory=dict)

def _frozen_raw():
    return legacy._frozen("load_data_task1_kz_raw")

def barren_flags(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    import xarray as xr
    from .paths import BARREN_MASK_NC
    with xr.open_dataset(BARREN_MASK_NC) as m:
        v = m["mask_array"].sel(lat=xr.DataArray(lats), lon=xr.DataArray(lons), method="nearest").values
    return (v == 0).astype(np.int8)

def build_horizon(h: int, sample: legacy.H0Sample) -> HorizonData:
    if h < 1:
        raise ValueError("h must be >= 1")
    raw = _frozen_raw()
    values, times = sample.values, sample.times
    per_cell = []
    for c in range(values.shape[1]):
        series = values[:, c]
        rows = []
        for t in range(SEQ_LEN - 1, len(series) - h):
            window = series[t - (SEQ_LEN - 1):t + 1]
            target = series[t + h]
            if np.isnan(window).any() or np.isnan(target):
                continue
            rows.append((t, window, raw.spei_to_class_4(target)))
        per_cell.append(rows)
    out = {sp: {"X": [], "y": [], "k": []} for sp in SPLITS}
    n_emb = {"train": 0, "val": 0}
    for c, rows in enumerate(per_cell):
        n = len(rows)
        if n == 0:
            continue
        tr, va = int(n * 0.7), int(n * 0.85)
        lab = ["train"] * tr + ["val"] * (va - tr) + ["test"] * (n - va)
        first_val = rows[tr][0] + h if va > tr else None
        first_test = rows[va][0] + h if n > va else None
        for (t, window, y), sp in zip(rows, lab):
            tgt = t + h
            if sp == "train" and first_val is not None and tgt > first_val - h:
                n_emb["train"] += 1
                continue
            if sp == "val" and first_test is not None and tgt > first_test - h:
                n_emb["val"] += 1
                continue
            out[sp]["X"].append(window)
            out[sp]["y"].append(y)
            out[sp]["k"].append((c, t))
    X_raw = {sp: np.array(out[sp]["X"], dtype=np.float32).reshape(-1, SEQ_LEN, 1) for sp in SPLITS}
    y = {sp: np.array(out[sp]["y"], dtype=np.int64) for sp in SPLITS}
    X_tr, X_va, X_te, mean, std = raw.normalize_and_guard(X_raw["train"], X_raw["val"], X_raw["test"])
    arrays = {"X_train": X_tr, "y_train": y["train"], "X_val": X_va, "y_val": y["val"],
              "X_test": X_te, "y_test": y["test"], "means": mean, "stds": std}
    flags = barren_flags(sample.lats, sample.lons)
    frames = []
    for sp in SPLITS:
        k = np.asarray(out[sp]["k"], dtype=np.int64).reshape(-1, 2)
        f = pd.DataFrame({"domain": DOMAIN, "variant": f"C_h{h}", "split": sp,
                          "cell_id": k[:, 0], "origin_idx": k[:, 1]})
        f["h"], f["n"], f["L"], f["E"] = h, SPEI_TIMESCALE, SEQ_LEN, SEQ_LEN
        f["target_idx"] = f["origin_idx"] + h
        f["input_start_idx"] = f["origin_idx"] - (SEQ_LEN - 1)
        f["input_end_idx"] = f["origin_idx"]
        f["row"] = np.arange(len(f), dtype=np.int64)
        f["y"] = y[sp]
        ci, oi, ti = f["cell_id"].to_numpy(), f["origin_idx"].to_numpy(), f["target_idx"].to_numpy()
        f["spei_origin"] = values[oi, ci]
        f["spei_target"] = values[ti, ci]
        f["class_origin"] = np.array([raw.spei_to_class_4(v) for v in f["spei_origin"]], dtype=np.int64)
        f["lat"], f["lon"] = sample.lats[ci], sample.lons[ci]
        f["target_month"] = times[ti].strftime("%Y-%m")
        f["target_year"] = times[ti].year.astype(np.int64)
        f["barren_mask"] = flags[ci]
        frames.append(f)
    keys = pd.concat(frames, ignore_index=True)
    meta = {"h": h, "n_samples": {sp: int((keys.split == sp).sum()) for sp in SPLITS},
            "n_embargoed": n_emb, "class_counts": {sp: np.bincount(y[sp], minlength=4).tolist() for sp in SPLITS},
            "rule": "H0 per-cell 70/15/15 + Rule F embargo (train tgt <= first val tgt - h; val tgt <= first test tgt - h)"}
    return HorizonData(h, arrays, keys, X_raw, n_emb, meta)

def common_test_keys(datasets: dict[int, HorizonData]) -> pd.DataFrame:
    common = None
    for d in datasets.values():
        k = d.keys.loc[d.keys.split == "test", ["cell_id", "target_idx"]]
        common = k if common is None else common.merge(k, on=["cell_id", "target_idx"], how="inner")
    return common.drop_duplicates().sort_values(["cell_id", "target_idx"]).reset_index(drop=True)

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def save_horizon(d: HorizonData, out_dir: Path = DATA_DIR, spei_sha256: str | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    npz = out_dir / f"C_h{d.h}.npz"
    kp = out_dir / f"C_h{d.h}_keys.parquet"
    np.savez(npz, **d.arrays)
    d.keys.to_parquet(kp, index=False)
    meta = dict(d.meta)
    meta.update({"npz": npz.name, "npz_sha256": _sha256(npz), "keys": kp.name, "keys_sha256": _sha256(kp),
                 "spei_6_nc_sha256": spei_sha256})
    (out_dir / f"C_h{d.h}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta

def load_horizon(h: int, data_dir: Path = DATA_DIR) -> tuple[dict, pd.DataFrame, dict]:
    meta = json.loads((data_dir / f"C_h{h}_meta.json").read_text(encoding="utf-8"))
    npz = data_dir / meta["npz"]
    if _sha256(npz) != meta["npz_sha256"]:
        raise RuntimeError(f"{npz} checksum mismatch: rebuild with research/semester/build_data.py")
    arrays = dict(np.load(npz))
    keys = pd.read_parquet(data_dir / meta["keys"])
    return arrays, keys, meta

def h0_reference_sha256() -> str:
    doc = json.loads((DATA_DIR / "C_h1_meta.json").read_text(encoding="utf-8"))
    return doc["spei_6_nc_sha256"]
