import ast
import numpy as np
import pytest
import torch
from sklearn.metrics import f1_score
from semester.config import H0_RECIPE, RunConfig
from semester.evaluate import circular_month_blocks, seed_mean_f1
from semester.metrics import macro_f1_from_cm, severe_block
from semester.models import (MODEL_REGISTRY, H0LSTMAttention, SinusoidalPositionalEncoding, build_model,
                                      parameter_report)
EXPECTED_PARAMS = {"h0_lstm_attention": 30100, "lstm_last": 25348, "lstm_attn": 29572, "tf1": 14020,
                   "tf2": 26724, "tf3": 39428}

@pytest.mark.parametrize("name", list(MODEL_REGISTRY))
def test_shapes_and_parameter_counts(name):
    torch.manual_seed(0)
    m = build_model(name).eval()
    logits, attn = m(torch.randn(7, 6, 1), return_attn=True)
    assert logits.shape == (7, 4)
    if attn is not None:
        assert attn.shape == (7, 6) and torch.allclose(attn.sum(1), torch.ones(7))
    assert parameter_report(m)["total"] == EXPECTED_PARAMS[name]

@pytest.mark.parametrize("name", ["lstm_last", "lstm_attn", "tf1", "tf2"])
def test_no_cross_sample_information_flow(name):
    torch.manual_seed(0)
    m = build_model(name).eval()
    x = torch.randn(5, 6, 1)
    with torch.no_grad():
        full = m(x)
        x2 = x.clone()
        x2[1:] += 10.0
        assert torch.allclose(m(x2)[0], full[0], atol=1e-6)

def test_controlled_models_have_no_soil_branch():
    for name in ("lstm_last", "lstm_attn", "tf1", "tf2"):
        assert not any("soil" in n for n, _ in build_model(name).named_parameters()), name

def test_h0_wrapper_equals_frozen_model_with_zero_soil():
    torch.manual_seed(0)
    w = H0LSTMAttention().eval()
    x = torch.randn(4, 6, 1)
    with torch.no_grad():
        assert torch.equal(w(x), w.model(x, torch.zeros(4, 31)))
    assert parameter_report(w)["zero_gradient_by_construction"] == 248

def test_sinusoidal_encoding_values():
    pe = SinusoidalPositionalEncoding(32).pe
    assert torch.allclose(pe[0, 0::2], torch.zeros(16)) and torch.allclose(pe[0, 1::2], torch.ones(16))
    assert torch.isclose(pe[3, 0], torch.tensor(np.sin(3.0), dtype=torch.float32))

def test_macro_f1_from_cm_matches_sklearn():
    rng = np.random.default_rng(1)
    for _ in range(20):
        y = rng.integers(0, 4, 300)
        p = np.where(rng.random(300) < 0.6, y, rng.integers(0, 4, 300))
        cm = np.zeros((4, 4), int)
        np.add.at(cm, (y, p), 1)
        assert macro_f1_from_cm(cm) == pytest.approx(f1_score(y, p, average="macro", zero_division=0))

def test_bootstrap_blocks_and_pairing():
    idx = circular_month_blocks(73, 12, np.random.default_rng(0))
    assert len(idx) == 73 and idx.min() >= 0 and idx.max() < 73
    cms = {42: np.random.default_rng(0).integers(0, 5, (73, 4, 4))}
    a, _ = seed_mean_f1(cms, idx)
    b, _ = seed_mean_f1({42: cms[42].copy()}, idx)
    assert a == b

def test_severe_block_counts_misses():
    y = np.array([3, 3, 3, 3, 0])
    p = np.array([3, 0, 1, 2, 0])
    s = severe_block(y, p)
    assert s["n_severe"] == 4 and s["severe_recall"] == 0.25 and s["severe_missed_total"] == 3
    assert s["severe_missed_as_None"] == 1 and s["severe_missed_as_Mild"] == 1 and s["severe_missed_as_Moderate"] == 1

def test_run_refuses_to_overwrite(tmp_path):
    from semester.train import run
    d = tmp_path / "exp" / "lstm_last" / "h1" / "seed42"
    d.mkdir(parents=True)
    (d / "metrics.json").write_text("{}")
    with pytest.raises(FileExistsError):
        run(RunConfig("exp", "lstm_last", 1, 42), out_root=tmp_path)
