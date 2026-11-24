import json
import numpy as np
import pandas as pd
import pytest
from semester.data import load_horizon
from semester.paths import SPEI6_NC
needs_data = pytest.mark.skipif(not SPEI6_NC.exists(), reason="spei_6.nc not present (git-ignored data)")
pytestmark = [pytest.mark.slow, pytest.mark.rebuild, needs_data]

@pytest.mark.parametrize("h", [1])
def test_target_availability_at_split_boundaries(horizons, h):
    k = horizons[h].keys
    g = k.groupby(["cell_id", "split"])["target_idx"].agg(["min", "max"]).unstack("split")
    assert (g[("max", "train")] <= g[("min", "val")] - h).all()
    assert (g[("max", "val")] <= g[("min", "test")] - h).all()
    assert (g[("max", "train")] <= g[("min", "test")] - h).all()

@pytest.mark.parametrize("h", [1])
def test_no_future_observations_in_inputs(sample, horizons, h):
    d = horizons[h]
    for sp in ("train", "val", "test"):
        k = d.keys[d.keys.split == sp]
        assert (k["input_end_idx"] == k["origin_idx"]).all()
        assert (k["target_idx"] == k["origin_idx"] + h).all() and (k["input_end_idx"] < k["target_idx"]).all()
        idx = k["origin_idx"].to_numpy()[:, None] + np.arange(-5, 1)[None, :]
        expected = sample.values[idx, k["cell_id"].to_numpy()[:, None]].astype(np.float32)
        assert np.array_equal(d.X_raw[sp][:, :, 0], expected), sp

@pytest.mark.parametrize("h", [1])
def test_labels_and_normalisation_use_no_future_or_heldout_data(sample, horizons, h):
    from semester.leakage import check_normalisation_train_only
    from load_data_task1_kz_raw import spei_to_class_4
    d = horizons[h]
    for sp in ("train", "val", "test"):
        k = d.keys[d.keys.split == sp]
        tv = sample.values[k["target_idx"].to_numpy(), k["cell_id"].to_numpy()]
        assert np.array_equal(np.array([spei_to_class_4(v) for v in tv]), d.arrays[f"y_{sp}"])
    allx = np.concatenate([d.X_raw["train"], d.X_raw["val"], d.X_raw["test"]])
    chk = check_normalisation_train_only(d.X_raw["train"], d.arrays["means"], d.arrays["stds"], allx)
    assert chk.passed, chk.detail

@pytest.mark.parametrize("h", [1])
def test_saved_datasets_match_fresh_build(horizons, h):
    arrays, keys, meta = load_horizon(h)
    d = horizons[h]
    for k, v in d.arrays.items():
        assert np.array_equal(arrays[k], v), k
    assert keys.equals(d.keys)

def test_persistence_uses_raw_origin_class(horizons):
    from load_data_task1_kz_raw import spei_to_class_4
    k = horizons[1].keys
    assert np.array_equal(k["class_origin"].to_numpy(), np.array([spei_to_class_4(v) for v in k["spei_origin"]]))
