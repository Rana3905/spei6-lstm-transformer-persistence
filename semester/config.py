from __future__ import annotations
from dataclasses import asdict, dataclass, field
SEEDS = (42, 123, 2026)
CORE_HORIZONS = (1, 3)
CONDITIONAL_HORIZONS = (6,)
CLASS_LABELS = ["None", "Mild", "Moderate", "Severe+"]
N_CLASSES = 4
SEQ_LEN = 6
SPEI_TIMESCALE = 6
H0_RECIPE = {
    "BATCH_SIZE": 64, "LR": 5e-4, "WEIGHT_DECAY": 5e-3, "LABEL_SMOOTH": 0.1,
    "MAX_EPOCHS": 150, "PATIENCE": 30, "MAX_CW": 2.0, "WARMUP": 5,
}
GRAD_CLIP = 1.0
EVAL_BATCH = 128
DELTA_MACRO_F1 = 0.01
BOOTSTRAP_BLOCKS = (6, 12)
N_BOOT = 10_000

@dataclass(frozen=True)
class RunConfig:
    experiment: str
    model: str
    horizon: int
    seed: int
    max_epochs: int = H0_RECIPE["MAX_EPOCHS"]
    patience: int = H0_RECIPE["PATIENCE"]
    deterministic: bool = True
    recipe: dict = field(default_factory=lambda: dict(H0_RECIPE))
    def to_dict(self) -> dict:
        return asdict(self)
