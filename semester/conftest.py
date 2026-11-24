import sys
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import semester

@pytest.fixture(scope="session")
def sample():
    from semester import legacy_h0
    return legacy_h0.load_h0_sample()

@pytest.fixture(scope="session")
def horizons(sample):
    from semester.data import build_horizon
    return {h: build_horizon(h, sample) for h in (1,)}
