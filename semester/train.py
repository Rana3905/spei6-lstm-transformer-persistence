from __future__ import annotations
import json
import random
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset
from . import DATA_DIR, RUNS_DIR
from .config import EVAL_BATCH, GRAD_CLIP, RunConfig
from .data import load_horizon
from .metrics import evaluate_predictions, multiclass_metrics
from .models import build_model, parameter_report
from .provenance import stable_hash
from .provenance import record_environment
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
KEY_COLS = ["domain", "cell_id", "origin_idx", "target_idx", "h", "n", "target_month", "target_year",
            "barren_mask", "y", "class_origin"]

def set_determinism(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=True)

def class_weights(y_train: np.ndarray, max_cw: float) -> torch.Tensor:
    cw = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    return torch.tensor(np.clip(np.sqrt(cw), None, max_cw).astype(np.float32))

def lr_lambda_factory(warmup: int, max_epochs: int):
    def lr_lambda(epoch):
        if epoch < warmup:
            return epoch / warmup
        return 0.5 * (1 + np.cos(np.pi * (epoch - warmup) / (max_epochs - warmup)))
    return lr_lambda

@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, criterion: nn.Module | None = None, y: np.ndarray | None = None):
    model.eval()
    probs, loss_sum = [], 0.0
    for i in range(0, len(X), EVAL_BATCH):
        xb = torch.from_numpy(X[i:i + EVAL_BATCH]).to(DEVICE)
        logits = model(xb)
        if criterion is not None:
            yb = torch.from_numpy(y[i:i + EVAL_BATCH]).to(DEVICE)
            loss_sum += criterion(logits, yb).item() * len(xb)
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    p = np.concatenate(probs)
    return p, (loss_sum / len(X) if criterion is not None else None)

def _pred_frame(keys: pd.DataFrame, probs: np.ndarray, cfg: RunConfig) -> pd.DataFrame:
    f = keys[KEY_COLS].reset_index(drop=True).copy()
    f["pred"] = probs.argmax(1).astype(np.int64)
    for k in range(probs.shape[1]):
        f[f"p_{k}"] = probs[:, k].astype(np.float64)
    f["model"], f["seed"] = cfg.model, cfg.seed
    return f

def run(cfg: RunConfig, out_root: Path = RUNS_DIR, data_dir: Path = DATA_DIR) -> Path:
    run_dir = out_root / cfg.experiment / cfg.model / f"h{cfg.horizon}" / f"seed{cfg.seed}"
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"{run_dir} exists; refusing to overwrite (use a new experiment name)")
    run_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now()
    t0 = time.time()
    arrays, keys, data_meta = load_horizon(cfg.horizon, data_dir)
    k_tr, k_va, k_te = (keys[keys.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    for s, k in (("train", k_tr), ("val", k_va), ("test", k_te)):
        if not np.array_equal(k["y"].to_numpy(), arrays[f"y_{s}"]):
            raise RuntimeError(f"keys and arrays misaligned for split {s}")
    rcp = cfg.recipe
    config_doc = {**cfg.to_dict(), "config_hash": stable_hash(cfg.to_dict()), "device": str(DEVICE),
                  "data_meta": data_meta}
    (run_dir / "config.json").write_text(json.dumps(config_doc, indent=2), encoding="utf-8")
    set_determinism(cfg.seed, cfg.deterministic)
    model = build_model(cfg.model).to(DEVICE)
    params = parameter_report(model)
    gen = torch.Generator().manual_seed(cfg.seed)
    train_ld = DataLoader(TensorDataset(torch.from_numpy(arrays["X_train"]), torch.from_numpy(arrays["y_train"])),
                          batch_size=rcp["BATCH_SIZE"], shuffle=True, generator=gen)
    criterion = nn.CrossEntropyLoss(weight=class_weights(arrays["y_train"], rcp["MAX_CW"]).to(DEVICE),
                                    label_smoothing=rcp["LABEL_SMOOTH"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=rcp["LR"], weight_decay=rcp["WEIGHT_DECAY"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda_factory(rcp["WARMUP"], rcp["MAX_EPOCHS"]))
    history, best_f1, best_epoch, best_state, no_imp = [], 0.0, 0, None, 0
    for epoch in range(1, cfg.max_epochs + 1):
        te0 = time.time()
        model.train()
        tl, n = 0.0, 0
        for xb, yb in train_ld:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            tl += loss.item() * len(xb)
            n += len(xb)
        lr_used = optimizer.param_groups[0]["lr"]
        scheduler.step()
        vprob, vloss = predict(model, arrays["X_val"], criterion, arrays["y_val"])
        vf1 = multiclass_metrics(arrays["y_val"], vprob.argmax(1))["Macro F1"]
        history.append({"epoch": epoch, "train_loss": tl / n, "val_loss": vloss, "val_macro_f1": vf1,
                        "lr": lr_used, "seconds": time.time() - te0})
        if vf1 > best_f1:
            best_f1, best_epoch, no_imp = vf1, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= cfg.patience:
                break
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save(best_state, run_dir / "best.pt")
    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    tprob, _ = predict(model, arrays["X_test"])
    vprob, _ = predict(model, arrays["X_val"])
    _pred_frame(k_te, tprob, cfg).to_parquet(run_dir / "predictions_test.parquet", index=False)
    _pred_frame(k_va, vprob, cfg).to_parquet(run_dir / "predictions_val.parquet", index=False)
    metrics = evaluate_predictions(k_te, tprob.argmax(1))
    runtime = time.time() - t0
    metrics.update({"model": cfg.model, "h": cfg.horizon, "seed": cfg.seed, "epochs_run": len(history),
                    "best_epoch": best_epoch, "best_val_macro_f1": best_f1, "parameters": params,
                    "runtime_seconds": runtime,
                    "peak_gpu_memory_mb": (torch.cuda.max_memory_allocated() / 2**20) if DEVICE.type == "cuda" else None})
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    manifest = {"started": started.isoformat(timespec="seconds"), "finished": datetime.now().isoformat(timespec="seconds"),
                "config_hash": config_doc["config_hash"],
                "data": {"npz_sha256": data_meta["npz_sha256"], "keys_sha256": data_meta["keys_sha256"],
                         "spei_6_nc_sha256": data_meta.get("spei_6_nc_sha256")},
                "deterministic_flags": {"cudnn.deterministic": torch.backends.cudnn.deterministic,
                                        "cudnn.benchmark": torch.backends.cudnn.benchmark,
                                        "use_deterministic_algorithms": torch.are_deterministic_algorithms_enabled()},
                "environment": record_environment()}
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return run_dir
