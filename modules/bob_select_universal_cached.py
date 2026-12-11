"""Adds two analogue-selection methods, "universal_global" and
"universal_bob", to every cyclone already in data/bob_cyclone_analogues_
era5/bob_selection_era5.json -- built ENTIRELY from data already sitting in
this experiment's Drive-backed rollout_cache (ROLLOUT_CACHE_DIR), with ZERO
new ERA5 downloads. This is a fast, zero-cost stand-in for the full
cold-fetch "universal" method (bob_select_universal_era5.py, ~14.8h
one-time prefetch) -- same idea (pool = all already-available data, not a
+-WINDOW_DAYS window), but it can only use what's already on disk, so it
carries real approximations. Read these before trusting the results:

  - The only existing cache of real ERA5 state is rollout_cache's
    `{t0}.nc` files (bob_enkf_era5.py's rollout()), each holding GraphCast's
    `{var}_true` fields -- the REAL ERA5 ground truth 24h AFTER t0, on the
    FULL GLOBAL grid. So every "timestamp" in this script's pool is really
    t0+24h, not t0 itself. This 24h shift is applied uniformly to every
    query (each cyclone's own day0) and every candidate alike, so it does
    not bias relative distances, but it does mean the selected analogue
    dates are one day later than the nominal ones bob_select_era5.py
    would have picked for the same underlying day0.
  - VAR_LIST (bob_enkf_era5.py) does not include sea_surface_temperature
    or total_column_water_vapour, so the search below uses only 4 of the
    original 6 ANALOGUE_FEATURES: geopotential@500, mean_sea_level_pressure,
    u_component_of_wind@850, v_component_of_wind@850. SST/TCWV are dropped.
  - "universal_global": Euclidean distance on the full global grid
    (matches bob_select_era5.py's "global", region=None).
  - "universal_bob": same 4 features, cropped to BOB_REGION via
    era5_source.crop (matches "bob"'s region crop) -- same anomaly/
    standardize convention as analogue_search._pool_climatology (per-cell
    mean AND std over the pool).
  - Pool = every distinct t0 already present in ROLLOUT_CACHE_DIR, shared
    across all 20 cyclones (no +-WINDOW_DAYS restriction -- the whole
    point of this experiment). Each cyclone's own target year is excluded
    from its candidates, same convention as bob_select_era5.py.
  - A cyclone whose own day0 (shifted +24h) isn't itself already in the
    pool is skipped (it would need its own fresh rollout first).
  - IMPORTANT: the analogues this script selects are NOT already rolled
    out themselves (their timestamps are t0+24h, generally a different
    real date than any t0 already cached) -- running rollout()/correct()
    on these selections will need fresh ERA5 downloads + fresh GraphCast
    rollouts, same cost this script was written to avoid. This script
    only answers "which analogues would a no-window search pick, and how
    does that compare to the existing +-5-day selection" -- not new RMSE
    numbers.

Run (on Colab, Drive already mounted so ROLLOUT_CACHE_DIR resolves; no
network access needed):
    python3 -I modules/bob_select_universal_cached.py
"""
import datetime
import gc
import glob
import json
import os
import sys

import numpy as np
import xarray as xr

DEJA_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, DEJA_ROOT)

from modules import era5_source  # noqa: E402
from modules.bob_enkf_era5 import ROLLOUT_CACHE_DIR  # noqa: E402
from modules.bob_select_era5 import BOB_REGION, K_ANALOGUES, OUT_SELECTION_JSON  # noqa: E402

FEATURES = [("geopotential", 500), ("mean_sea_level_pressure", None),
            ("u_component_of_wind", 850), ("v_component_of_wind", 850)]


def _feature_fields(ds: xr.Dataset, region=None) -> np.ndarray:
    """Stacked (len(FEATURES), lat, lon) array from one cached `{t0}.nc`'s
    `{var}_true` fields, cropped to `region` if given -- mirrors
    analogue_search._load_fields/_crop exactly, just reading from an
    already-open rollout_cache Dataset instead of era5_source's cache."""
    chunks = []
    for var, level in FEATURES:
        da = ds[f"{var}_true"]
        if level is not None:
            da = da.sel(level=level)
        arr = da.values.astype(np.float32)
        if region is not None:
            lat, lon, pad = region
            lat_idx, lon_idx = era5_source.latlon_to_idx(lat, lon)
            arr = era5_source.crop(arr, lat_idx, lon_idx, pad)
        chunks.append(arr)
    return np.stack(chunks)


def build_pool() -> dict:
    """real_ts (t0+24h, a genuine ERA5 timestamp) -> t0_str (the cached
    rollout_cache key to read it back from), for every `.nc` file already
    on disk. No network access."""
    pool = {}
    for p in sorted(glob.glob(os.path.join(ROLLOUT_CACHE_DIR, "*.nc"))):
        t0_str = os.path.basename(p)[:-3]
        real_ts = (datetime.datetime.fromisoformat(t0_str) + datetime.timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%S")
        pool[real_ts] = t0_str
    return pool


def _climatology(fields_by_ts: dict) -> tuple:
    """Per-cell (mean, std) over the whole pool -- same convention as
    analogue_search._pool_climatology (anomalize + standardize)."""
    stacked = np.stack(list(fields_by_ts.values())).astype(np.float64)
    mean = stacked.mean(axis=0)
    std = stacked.std(axis=0)
    std[std == 0] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def _knn(fields_by_ts: dict, query_ts: str, mean: np.ndarray, std: np.ndarray,
         exclude_year: int, k: int) -> list:
    q = ((fields_by_ts[query_ts] - mean) / std).reshape(-1)
    dists = []
    for ts, fields in fields_by_ts.items():
        if ts == query_ts:
            continue
        cand_year = (datetime.datetime.fromisoformat(ts) - datetime.timedelta(hours=24)).year
        if cand_year == exclude_year:
            continue
        v = ((fields - mean) / std).reshape(-1)
        dists.append((ts, float(np.linalg.norm(v - q))))
    dists.sort(key=lambda x: x[1])
    return dists[:k]


def main(k: int = K_ANALOGUES):
    pool = build_pool()
    print(f"Pool: {len(pool)} distinct already-cached timestamps (zero new downloads)")
    if not pool:
        print("Nothing in ROLLOUT_CACHE_DIR yet -- nothing to search over.")
        return

    print("Loading cached fields (global + bob-cropped) for the whole pool ...")
    global_fields, bob_fields = {}, {}
    for i, (real_ts, t0_str) in enumerate(pool.items()):
        # open_dataset (not load_dataset) keeps variables lazy/on-disk until
        # .sel()+.values pulls just the one (var, level) slice we need --
        # load_dataset eagerly materializes the WHOLE file (11 VAR_LIST vars
        # x 13 levels x pred+true, ~42MB) per cyclone even though only 4
        # fields are used, which balloons RAM to near-OOM across 705 files.
        ds = xr.open_dataset(os.path.join(ROLLOUT_CACHE_DIR, f"{t0_str}.nc"))
        global_fields[real_ts] = _feature_fields(ds)
        bob_fields[real_ts] = _feature_fields(ds, region=BOB_REGION)
        ds.close()
        del ds
        if (i + 1) % 50 == 0:
            gc.collect()
            print(f"  loaded {i + 1}/{len(pool)}")

    g_mean, g_std = _climatology(global_fields)
    b_mean, b_std = _climatology(bob_fields)

    with open(OUT_SELECTION_JSON) as f:
        selection = json.load(f)

    n_done = 0
    for name, entry in selection.items():
        day0 = entry["day0"]
        day0_shifted = (datetime.datetime.fromisoformat(day0) + datetime.timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%S")
        if day0_shifted not in pool:
            print(f"  {name}: day0 ({day0}) not in cached pool -- skipping (needs its own rollout first)")
            continue
        target_year = datetime.datetime.fromisoformat(day0).year

        g_top = _knn(global_fields, day0_shifted, g_mean, g_std, target_year, k)
        b_top = _knn(bob_fields, day0_shifted, b_mean, b_std, target_year, k)
        entry["universal_global_analogues"] = [ts for ts, _ in g_top]
        entry["universal_global_distances"] = [d for _, d in g_top]
        entry["universal_bob_analogues"] = [ts for ts, _ in b_top]
        entry["universal_bob_distances"] = [d for _, d in b_top]
        n_done += 1
        print(f"  {name}: {len(g_top)} universal_global + {len(b_top)} universal_bob analogues selected")

    with open(OUT_SELECTION_JSON, "w") as f:
        json.dump(selection, f, indent=2)
    print(f"\nDone -- {n_done}/{len(selection)} cyclones got universal_global_analogues / "
          f"universal_bob_analogues -> {OUT_SELECTION_JSON}")
    if n_done < len(selection):
        print(f"{len(selection) - n_done} cyclone(s) skipped: their own day0 (shifted +24h) "
              "isn't in the cached pool yet.")


if __name__ == "__main__":
    main()
