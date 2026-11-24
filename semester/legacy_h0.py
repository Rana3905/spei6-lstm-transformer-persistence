from __future__ import annotations
import importlib
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .paths import SPEI6_NC, ensure_project_on_path
DOMAIN = "ceda_spei6_bbox_seed42_500"

def _frozen(name: str):
    ensure_project_on_path()
    return importlib.import_module(name)

@dataclass
class H0Sample:
    values: np.ndarray
    lats: np.ndarray
    lons: np.ndarray
    times: pd.DatetimeIndex
    reproduction_identical: bool

def load_h0_sample() -> H0Sample:
    import xarray as xr
    raw = _frozen("load_data_task1_kz_raw")
    frozen_values = raw.load_and_sample_spei(str(SPEI6_NC))
    with xr.open_dataset(SPEI6_NC) as ds:
        var = next((c for c in ["spei", "SPEI", "Standardized_Precipitation_Evapotranspiration_Index"]
                    if c in ds.data_vars), list(ds.data_vars)[0])
        lat_name = "lat" if "lat" in ds.coords else "latitude"
        lon_name = "lon" if "lon" in ds.coords else "longitude"
        kz = ds[var].sel({lon_name: slice(raw.KZ_LON_MIN, raw.KZ_LON_MAX), lat_name: slice(raw.KZ_LAT_MIN, raw.KZ_LAT_MAX)})
        if kz.sizes[lat_name] == 0:
            kz = ds[var].sel({lon_name: slice(raw.KZ_LON_MIN, raw.KZ_LON_MAX), lat_name: slice(raw.KZ_LAT_MAX, raw.KZ_LAT_MIN)})
        times = pd.DatetimeIndex(kz["time"].values)
        stacked = kz.stack(location=(lat_name, lon_name))
        values = stacked.values
        locs = stacked["location"].values
    values = np.where(np.abs(values) > raw.SPEI_PLAUSIBLE_RANGE, np.nan, values)
    valid = ~np.isnan(values).all(axis=0)
    values, locs = values[:, valid], locs[valid]
    rng = np.random.default_rng(raw.SEED)
    idx = rng.choice(values.shape[1], size=min(raw.MAX_GRID_CELLS, values.shape[1]), replace=False)
    values, locs = values[:, idx], locs[idx]
    identical = bool(np.array_equal(values, frozen_values, equal_nan=True))
    return H0Sample(values=frozen_values, lats=np.array([l[0] for l in locs], dtype=np.float64),
                    lons=np.array([l[1] for l in locs], dtype=np.float64), times=times,
                    reproduction_identical=identical)
