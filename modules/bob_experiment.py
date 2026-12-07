"""Large-scale Bay-of-Bengal cyclone EnKF experiment: 100 IBTrACS-identified
BoB cyclones (1979-2023, top 100 by peak recorded wind), each corrected with
a K=40 analogue-conditioned EnKF, under three analogue-selection methods:

  "global"   -- 40 nearest analogues by *global* (full-field) VAEformer-latent
                L2 distance. Candidate pool = +-WINDOW_DAYS around the
                target's calendar date, across every other available year.
  "bob"      -- identical search, but latent distance is computed on a
                Bay-of-Bengal-cropped patch only (region= in
                analogue_search.find_k_nearest_analogues), not the full globe.
  "sameday"  -- no distance calculation at all: the same calendar day
                (month/day, same synoptic hour) in the 40 years nearest the
                target's own year (excluding it).

All three feed the *same* correction math: an all-variable (no IBTrACS)
embedding in EMBED_BOX, PCA-reduced, LOO-ridge-calibrated Kalman correction
applied over CORRECTION_BOX -- i.e. the analogue-SELECTION method is the
only thing that varies. This generalizes graphcast/enkf_cyclone_check.py's
single-target experiment to 100 targets x 3 methods, and intentionally
drops that script's IBTrACS-embedding addition (chat established it
measurably did nothing on the one target tested there).

Every one of the ~100 targets + up to 3*100*40 (heavily deduplicated, since
many cyclones share nearby candidate windows) analogues needs the *same*
two-step pipeline -- decode its already-S3-decoded VAEformer latent to
physical fields, then run a GraphCast-small 24h rollout -- so this is
organized as resumable, per-timestamp-cached phases, matching the project's
established cra5/graphcast conda-env split:

  phase "build"    (no special env): regenerate the 100-cyclone list from
                    IBTrACS -- data/bob_100_cyclones.json.
  phase "select"   (`cra5` env -- needs analogue_search/boto3): for all 100
                    cyclones x 3 methods, pick the 40 analogue timestamps
                    each needs; dedupe into the full set of distinct
                    timestamps requiring decode+rollout --
                    data/bob_selection.json, data/bob_all_timestamps.json.
  phase "decode"   (`cra5` env -- needs torch + cra5 pkg): for every distinct
                    timestamp, reconstruct its (t-6h,t0,t+24h) physical-field
                    window from its S3 latent and cache it --
                    data/bob_cache/states/{ts}.nc (skips timestamps already
                    cached, so a killed run can resume).
  phase "rollout"  (`graphcast` env -- needs jax/haiku/weathernext): for
                    every distinct timestamp, run GraphCast-small's 24h
                    rollout on its cached state and cache (pred_24h,
                    true_24h, embed_vector) -- data/bob_cache/rollouts/{ts}.nc
                    + {ts}_embed.npy (also resumable).
  phase "correct"  (no special env -- pure numpy/xarray): for each of the
                    100 x 3 (cyclone, method) pairs, assemble its 40
                    analogues' cached (pred,true,embed), run the
                    LOO-ridge-calibrated correction, score raw/EnKF/truth
                    RMSE per variable over CORRECTION_BOX --
                    data/bob_results.json (per-cyclone-per-method) and
                    data/bob_summary.json (mean/std per variable per method
                    across the 100 cyclones).

Cost note: "select" fetches each candidate's latent at most once per run
(_search_both_regions shares one download pass across the "global" and "bob"
distance computations, backed by a persistent on-disk cache in
CACHE_LATENTS_DIR so overlapping candidate pools across cyclones aren't
re-fetched either). Within ap-southeast-2 (same region as the bucket) that's
free data transfer, just request costs (negligible) and wall-clock; see
analogue_search.py's own cost note for the per-request math. Run
"select"/"decode" on an EC2 instance there, not on this Mac, to avoid
cross-region egress.

Instance-type note: "build" and "select" only import pandas/numpy/boto3/
heapq (checked -- _load_latent itself has no torch/jax dependency), so they
are safe on Graviton (arm64) instances: official aarch64 wheels exist for
all of them, and neither phase does GPU-bound work, so a c7g/m7g family
instance gives the same throughput as the x86 equivalent at lower cost.
"decode" (torch) and "rollout" (jax/haiku) should stay on x86 GPU instances
(g4dn/g5) -- they're written to prefer CUDA when present (decode_all's
device=, rollout_all's JAX_PLATFORMS handling), and Graviton's benefit is
irrelevant once the work is GPU-bound.

Run:
    python3 -I modules/bob_experiment.py build
    conda run -n cra5      python3 -I modules/bob_experiment.py select
    conda run -n cra5      python3 -I modules/bob_experiment.py decode
    conda run -n graphcast python3 -I modules/bob_experiment.py rollout
    python3 -I modules/bob_experiment.py correct

Each phase takes --n/--k to shrink the problem for a smoke test, e.g.:
    python3 -I modules/bob_experiment.py select --n 2 --k 3

To split decode/rollout across several parallel (e.g. Spot) instances, pass
--shard i/N (0-indexed) on each, e.g. --shard 0/4, --shard 1/4, ... --shard 3/4.
"""
import argparse
import dataclasses
import datetime
import functools
import json
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

DEJA_ROOT = "/Users/pinak/Documents/Github/deja"
DEJA_DATA_DIR = f"{DEJA_ROOT}/data"

# Read-only external dependencies (sibling projects) -- never written to.
GRAPHCAST_ROOT = "/Users/pinak/Documents/graphcast"
GRAPHCAST_DATA_DIR = f"{GRAPHCAST_ROOT}/data"
CRA5_CODE_ROOT = "/Users/pinak/Documents/weather-latents/CRA5"
IBTRACS_CSV = "/Users/pinak/Documents/weather-latents/ibtracs/ibtracs.ALL.list.v04r01.csv"

CYCLONES_JSON = f"{DEJA_DATA_DIR}/bob_100_cyclones.json"
SELECTION_JSON = f"{DEJA_DATA_DIR}/bob_selection.json"
ALL_TIMESTAMPS_JSON = f"{DEJA_DATA_DIR}/bob_all_timestamps.json"
CACHE_STATES_DIR = f"{DEJA_DATA_DIR}/bob_cache/states"
CACHE_ROLLOUTS_DIR = f"{DEJA_DATA_DIR}/bob_cache/rollouts"
CACHE_LATENTS_DIR = f"{DEJA_DATA_DIR}/bob_cache/latents"  # transient speed cache for phase "select"; safe to delete after
RESULTS_JSON = f"{DEJA_DATA_DIR}/bob_results.json"
SUMMARY_JSON = f"{DEJA_DATA_DIR}/bob_summary.json"
TIMING_DIR = f"{DEJA_DATA_DIR}/bob_timing"


def _record_timing(phase, shard_index, shard_count, n_items, elapsed_seconds, extra=None):
    """Appends one timing record to its own file (one per phase+shard, so
    parallel shards never race on a shared file); merge_timing() combines
    them. Used to get real per-step wall-clock rates from the pilot run,
    for extrapolating full-scale cost/duration."""
    os.makedirs(TIMING_DIR, exist_ok=True)
    record = dict(
        phase=phase, shard_index=shard_index, shard_count=shard_count,
        n_items=n_items, elapsed_seconds=elapsed_seconds,
        seconds_per_item=elapsed_seconds / n_items if n_items else None,
        recorded_at=datetime.datetime.utcnow().isoformat(),
        **(extra or {}),
    )
    path = f"{TIMING_DIR}/{phase}_{shard_index}of{shard_count}.json"
    with open(path, "w") as f:
        json.dump(record, f, indent=2)
    print(f"[timing] {phase} shard {shard_index}/{shard_count}: "
          f"{n_items} items in {elapsed_seconds:.1f}s "
          f"({record['seconds_per_item']:.2f}s/item)" if n_items else
          f"[timing] {phase}: {elapsed_seconds:.1f}s")


def merge_timing():
    """Combines every per-phase-per-shard timing file in TIMING_DIR into
    one summary dict and saves it to {TIMING_DIR}/_summary.json."""
    records = []
    if os.path.isdir(TIMING_DIR):
        for fn in sorted(os.listdir(TIMING_DIR)):
            if fn.endswith(".json") and not fn.startswith("_"):
                with open(f"{TIMING_DIR}/{fn}") as f:
                    records.append(json.load(f))
    by_phase = {}
    for r in records:
        by_phase.setdefault(r["phase"], []).append(r)
    summary = {}
    for phase, recs in by_phase.items():
        total_items = sum(r["n_items"] for r in recs)
        total_seconds = sum(r["elapsed_seconds"] for r in recs)
        summary[phase] = dict(
            shards=len(recs), total_items=total_items, total_seconds=total_seconds,
            seconds_per_item=total_seconds / total_items if total_items else None,
        )
    with open(f"{TIMING_DIR}/_summary.json", "w") as f:
        json.dump(dict(by_phase=summary, records=records), f, indent=2)
    print(json.dumps(summary, indent=2))
    return summary

N_CYCLONES = 100
K_ANALOGUES = 40
WINDOW_DAYS = 5          # +-N days around each target's calendar date, searched in each candidate year
MIN_PEAK_WIND_KT = 34    # tropical-storm strength; keeps genuine cyclones out of weak-depression noise
ARCHIVE_YEAR_MIN, ARCHIVE_YEAR_MAX = 1979, 2023  # full CRA5-decoded latent archive (deja/README.md)

# ~2.5deg grid (analogue_search.py); (2*5+1)=11 cells ~27.5deg box, matching
# this project's other Bay-of-Bengal boxes (EMBED_BOX/CORRECTION_BOX below).
BOB_REGION = dict(lat=15.0, lon=87.5, pad_cells=5)

METHODS = ["global", "bob", "sameday"]

# Same schema as graphcast/enkf_cyclone_check.py -- duplicated (not
# imported) so this module never needs jax/haiku at import time; phase
# "rollout" is the only place that needs the graphcast env.
VAR_LIST = [
    "2m_temperature", "mean_sea_level_pressure",
    "10m_u_component_of_wind", "10m_v_component_of_wind",
    "total_precipitation_6hr",
    "temperature", "geopotential",
    "u_component_of_wind", "v_component_of_wind", "vertical_velocity",
    "specific_humidity",
]
LEVEL_VARS = {"temperature", "geopotential", "u_component_of_wind", "v_component_of_wind",
              "vertical_velocity", "specific_humidity"}
LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]

EMBED_BOX = dict(lat=slice(0, 25), lon=slice(75, 100))       # tight Bay-of-Bengal storm box
CORRECTION_BOX = dict(lat=slice(-5, 30), lon=slice(65, 105))  # wider box the correction is applied over


# --------------------------------------------------------------------------
# phase "build": 100-cyclone list from IBTrACS
# --------------------------------------------------------------------------

def build_bob_cyclones(n_cyclones=N_CYCLONES):
    """Top `n_cyclones` Bay-of-Bengal storms by peak recorded wind, 1979-2023,
    each day0 = the (synoptic-hour-snapped) time of its minimum recorded
    pressure (best-available agency, IMD first) -- same "peak-intensity day"
    convention build_cyclone_states.py used for its hand-picked 20."""
    ibtracs = pd.read_csv(IBTRACS_CSV, skiprows=[1], low_memory=False)
    ibtracs["ISO_TIME"] = pd.to_datetime(ibtracs["ISO_TIME"])
    ibtracs["SEASON"] = pd.to_numeric(ibtracs["SEASON"], errors="coerce")
    bob = ibtracs[(ibtracs.BASIN == "NI") & (ibtracs.SUBBASIN == "BB")].copy()
    bob = bob[(bob.SEASON >= ARCHIVE_YEAR_MIN) & (bob.SEASON <= ARCHIVE_YEAR_MAX)]

    agency_fallback = ["NEWDELHI", "WMO", "USA"]

    def best_series(group, field):
        for agency in agency_fallback:
            s = pd.to_numeric(group[f"{agency}_{field}"], errors="coerce")
            if s.notna().any():
                return s
        return pd.Series(np.nan, index=group.index)

    records = []
    for sid, group in bob.groupby("SID"):
        wind = best_series(group, "WIND")
        pres = best_series(group, "PRES")
        if wind.notna().sum() == 0:
            continue
        peak_wind = float(wind.max())
        if peak_wind < MIN_PEAK_WIND_KT:
            continue
        t_peak = group.loc[pres.idxmin(), "ISO_TIME"] if pres.notna().sum() > 0 else group.loc[wind.idxmax(), "ISO_TIME"]
        records.append(dict(sid=sid, name=group["NAME"].iloc[0], peak_wind_kt=peak_wind, t_peak=t_peak))

    records.sort(key=lambda r: -r["peak_wind_kt"])
    top = records[:n_cyclones]

    def snap_synoptic(t):
        hour = t.hour + t.minute / 60
        snapped_hour = int(round(hour / 6) * 6) % 24
        day_shift = 1 if round(hour / 6) * 6 == 24 else 0
        return pd.Timestamp(t.date()) + pd.Timedelta(days=day_shift, hours=snapped_hour)

    out = [dict(sid=r["sid"], name=r["name"], day0=snap_synoptic(r["t_peak"]).isoformat(), peak_wind_kt=r["peak_wind_kt"])
           for r in top]

    os.makedirs(DEJA_DATA_DIR, exist_ok=True)
    with open(CYCLONES_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"{len(records)} storms >= {MIN_PEAK_WIND_KT}kt found; kept top {len(out)} -> {CYCLONES_JSON}")


# --------------------------------------------------------------------------
# phase "select": analogue timestamps per cyclone per method
# --------------------------------------------------------------------------

def _candidate_pool(day0_dt, years, window_days=WINDOW_DAYS):
    """Every synoptic (00/06/12/18Z) timestamp within +-window_days days of
    day0_dt's calendar date, across `years` -- shared by the "global" and
    "bob" searches (they differ only in the `region` passed to the search,
    not in which candidates are considered)."""
    candidates = []
    for year in years:
        try:
            center = day0_dt.replace(year=year)
        except ValueError:
            center = day0_dt.replace(year=year, day=28)  # Feb 29 in a non-leap year
        for day_offset in range(-window_days, window_days + 1):
            day = center + datetime.timedelta(days=day_offset)
            for hour in (0, 6, 12, 18):
                ts = day.replace(hour=hour, minute=0, second=0)
                candidates.append(ts.strftime("%Y-%m-%dT%H:%M:%S"))
    return sorted(set(candidates))


def _search_both_regions(s3, query_ts, candidate_timestamps, k, region):
    """One pass over `candidate_timestamps`: each candidate's raw latent is
    downloaded at most once (checked against CACHE_LATENTS_DIR first, so a
    later cyclone whose pool overlaps this one reads it from local disk
    instead of re-fetching from S3), and BOTH the global (full-field) and
    region-cropped L2 distance are computed from that same array. Replaces
    two separate find_k_nearest_analogues() calls -- which would each
    independently re-download every candidate -- with one; nothing here is
    computed that wasn't already needed, it just avoids fetching the same
    already-decoded S3 file twice."""
    import heapq
    from modules.analogue_search import _crop, _latlon_to_idx, _load_latent

    os.makedirs(CACHE_LATENTS_DIR, exist_ok=True)

    def load_cached(ts):
        path = f"{CACHE_LATENTS_DIR}/{ts}.npy"
        if os.path.exists(path):
            return np.load(path)
        latent = _load_latent(s3, ts)
        np.save(path, latent)
        return latent

    query_latent = load_cached(query_ts)
    lat_idx, lon_idx = _latlon_to_idx(region["lat"], region["lon"])
    pad = region["pad_cells"]
    query_global = query_latent.reshape(-1)
    query_bob = _crop(query_latent, lat_idx, lon_idx, pad).reshape(-1)

    global_heap, bob_heap = [], []
    for ts in candidate_timestamps:
        latent = load_cached(ts)
        d_global = float(np.linalg.norm(query_global - latent.reshape(-1)))
        d_bob = float(np.linalg.norm(query_bob - _crop(latent, lat_idx, lon_idx, pad).reshape(-1)))

        if len(global_heap) < k:
            heapq.heappush(global_heap, (-d_global, ts))
        elif -d_global > global_heap[0][0]:
            heapq.heapreplace(global_heap, (-d_global, ts))
        if len(bob_heap) < k:
            heapq.heappush(bob_heap, (-d_bob, ts))
        elif -d_bob > bob_heap[0][0]:
            heapq.heapreplace(bob_heap, (-d_bob, ts))

    global_res = [ts for _, ts in sorted((-nd, ts) for nd, ts in global_heap)]
    bob_res = [ts for _, ts in sorted((-nd, ts) for nd, ts in bob_heap)]
    return global_res, bob_res


def select_analogues_for_all(n_cyclones=N_CYCLONES, k_analogues=K_ANALOGUES, max_years=None, window_days=None):
    """`max_years`: for cheap local smoke-testing only -- truncates the
    candidate pool to the `max_years` years closest to each target's own
    year *before* searching, instead of all ~44 available years. Leave it
    None for a real run (uses every available year, as described in the
    module docstring's cost note); a small value here shrinks S3 traffic
    roughly linearly, at the cost of a much weaker (fewer-candidate) search."""
    import time
    import boto3
    sys.path.insert(0, DEJA_ROOT)

    t_start = time.time()
    s3 = boto3.client("s3")
    with open(CYCLONES_JSON) as f:
        cyclones = json.load(f)[:n_cyclones]

    selection = {}
    all_timestamps = set()
    for i, c in enumerate(cyclones):
        name, day0_str = c["name"], c["day0"]
        day0_dt = datetime.datetime.fromisoformat(day0_str)
        target_year = day0_dt.year
        other_years = [y for y in range(ARCHIVE_YEAR_MIN, ARCHIVE_YEAR_MAX + 1) if y != target_year]
        other_years.sort(key=lambda y: abs(y - target_year))
        sameday_years = sorted(other_years[:k_analogues])
        search_years = other_years[:max_years] if max_years is not None else other_years

        pool = _candidate_pool(day0_dt, search_years, window_days=window_days if window_days is not None else WINDOW_DAYS)
        print(f"[{i + 1}/{len(cyclones)}] {name} ({day0_str}): candidate pool = {len(pool)}")

        global_ts, bob_ts = _search_both_regions(s3, day0_str, pool, k_analogues, region=BOB_REGION)

        sameday_ts = []
        for year in sameday_years:
            try:
                ts_dt = day0_dt.replace(year=year)
            except ValueError:
                ts_dt = day0_dt.replace(year=year, day=28)
            sameday_ts.append(ts_dt.strftime("%Y-%m-%dT%H:%M:%S"))

        entry = dict(
            day0=day0_str,
            global_analogues=global_ts,
            bob_analogues=bob_ts,
            sameday_analogues=sameday_ts,
        )
        selection[name] = entry
        for ts in [day0_str, *entry["global_analogues"], *entry["bob_analogues"], *sameday_ts]:
            all_timestamps.add(ts)

    with open(SELECTION_JSON, "w") as f:
        json.dump(selection, f, indent=2)
    with open(ALL_TIMESTAMPS_JSON, "w") as f:
        json.dump(sorted(all_timestamps), f, indent=2)
    print(f"\n{len(cyclones)} cyclones x {len(METHODS)} methods -> "
          f"{len(all_timestamps)} distinct timestamps need decode+rollout")
    _record_timing("select", 0, 1, len(cyclones), time.time() - t_start,
                    extra=dict(distinct_timestamps=len(all_timestamps), k_analogues=k_analogues))


# --------------------------------------------------------------------------
# phase "decode": S3 latent -> cached physical-field window, per timestamp
# --------------------------------------------------------------------------

def decode_all(shard_index=0, shard_count=1):
    """`shard_index`/`shard_count`: split the distinct-timestamp list across
    this many parallel workers (e.g. several cheap Spot instances), each
    running with a different `shard_index`. Assignment is by position in
    the sorted master list (stable regardless of what's already cached), so
    shards never duplicate work and each remains independently resumable."""
    import time
    sys.path.insert(0, CRA5_CODE_ROOT)
    sys.path.insert(0, GRAPHCAST_ROOT)
    sys.path.insert(0, DEJA_ROOT)
    import boto3
    import torch
    from build_analogues import LEVEL_VAR_MAP, SAMPLE_NC, SURFACE_VAR_MAP, regrid_to_1deg
    from modules.analogue_search import _load_latent

    t_start = time.time()
    os.makedirs(CACHE_STATES_DIR, exist_ok=True)
    with open(ALL_TIMESTAMPS_JSON) as f:
        timestamps = json.load(f)
    if shard_count > 1:
        timestamps = [ts for i, ts in enumerate(timestamps) if i % shard_count == shard_index]
        print(f"shard {shard_index}/{shard_count}: {len(timestamps)} timestamps assigned")

    todo = [ts for ts in timestamps if not os.path.exists(f"{CACHE_STATES_DIR}/{ts}.nc")]
    print(f"{len(timestamps)} timestamps total, {len(todo)} not yet cached")
    if not todo:
        _record_timing("decode", shard_index, shard_count, 0, time.time() - t_start)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading CRA5 VAEformer decoder (decoder network only, device={device}) ...")
    api = __import__("cra5.api", fromlist=["cra5_api"]).cra5_api(device=device)
    s3 = boto3.client("s3")

    sample = xr.load_dataset(SAMPLE_NC, decode_timedelta=True)
    land_sea_mask = sample["land_sea_mask"].values.astype(np.float32)
    geopotential_at_surface = sample["geopotential_at_surface"].values.astype(np.float32)
    lat = sample["lat"].values.astype(np.float32)
    lon = sample["lon"].values.astype(np.float32)

    def reconstruct_physical(ts):
        latent = _load_latent(s3, ts)
        y_hat = torch.from_numpy(latent).unsqueeze(0).to(api.device)
        with torch.no_grad():
            x_hat = api.latent_to_reconstruction(y_hat)
            x_hat = api.de_normalization(x_hat.squeeze(0))
        return x_hat.cpu().numpy()

    item_seconds = []
    for i, t0_str in enumerate(todo):
        t_item = time.time()
        t0_dt = datetime.datetime.fromisoformat(t0_str)
        window = [t0_dt + datetime.timedelta(hours=h) for h in (-6, 0, 24)]
        print(f"[{i + 1}/{len(todo)}] {t0_str}")

        level_data = {v: np.empty((3, len(LEVELS), 181, 360), dtype=np.float32) for v in LEVEL_VAR_MAP}
        surface_data = {v: np.empty((3, 181, 360), dtype=np.float32) for v in SURFACE_VAR_MAP}
        tp_acc = np.empty((3, 181, 360), dtype=np.float32)
        datetimes = np.empty(3, dtype="datetime64[ns]")

        for ti, dt in enumerate(window):
            ts = dt.strftime("%Y-%m-%dT%H:%M:%S")
            x = reconstruct_physical(ts)
            for gc_name, cra5_prefix in LEVEL_VAR_MAP.items():
                for li, lvl in enumerate(LEVELS):
                    ch = api.vname_to_channels[f"{cra5_prefix}_{lvl}"]
                    level_data[gc_name][ti, li] = regrid_to_1deg(x[ch])
            for gc_name, cra5_name in SURFACE_VAR_MAP.items():
                ch = api.vname_to_channels[cra5_name]
                surface_data[gc_name][ti] = regrid_to_1deg(x[ch])
            ch_tp = api.vname_to_channels["tp"]
            tp_mm = regrid_to_1deg(x[ch_tp])
            tp_acc[ti] = np.clip(tp_mm, 0, None) * 6.0 / 1000.0
            datetimes[ti] = np.datetime64(pd.Timestamp(ts))

        data_vars = {
            "geopotential_at_surface": (("lat", "lon"), geopotential_at_surface),
            "land_sea_mask": (("lat", "lon"), land_sea_mask),
            "total_precipitation_6hr": (("time", "lat", "lon"), tp_acc),
        }
        for gc_name in SURFACE_VAR_MAP:
            data_vars[gc_name] = (("time", "lat", "lon"), surface_data[gc_name])
        for gc_name in LEVEL_VAR_MAP:
            data_vars[gc_name] = (("time", "level", "lat", "lon"), level_data[gc_name])

        ds = xr.Dataset(
            data_vars=data_vars,
            coords=dict(
                lat=lat, lon=lon, level=np.array(LEVELS, dtype=np.int32),
                time=np.array([np.timedelta64(-6, "h"), np.timedelta64(0, "h"), np.timedelta64(24, "h")]),
                datetime=("time", datetimes),
            ),
        )
        ds.to_netcdf(f"{CACHE_STATES_DIR}/{t0_str}.nc")
        item_seconds.append(time.time() - t_item)

    _record_timing("decode", shard_index, shard_count, len(todo), time.time() - t_start,
                    extra=dict(device=device, item_seconds=item_seconds))


# --------------------------------------------------------------------------
# phase "rollout": GraphCast-small 24h forecast + embedding, per timestamp
# --------------------------------------------------------------------------

def _expand_to_6step(ds_i, day0_datetime):
    t0 = ds_i.isel(time=1)
    t24 = ds_i.isel(time=2)
    new_time = np.array([np.timedelta64(d, "h") for d in [-6, 0, 6, 12, 18, 24]])
    new_datetime = np.array([np.datetime64(day0_datetime + pd.Timedelta(hours=h)) for h in [-6, 0, 6, 12, 18, 24]])
    data_vars = {}
    for v in ds_i.data_vars:
        if "time" not in ds_i[v].dims:
            data_vars[v] = ds_i[v]
            continue
        pieces = [ds_i[v].isel(time=0), t0[v], t0[v], t0[v], t0[v], t24[v]]
        data_vars[v] = xr.concat(pieces, dim="time")
    out = xr.Dataset(data_vars)
    return out.assign_coords(time=new_time, datetime=("time", new_datetime),
                              lat=ds_i["lat"], lon=ds_i["lon"], level=ds_i["level"])


def embed_vector_no_ibtracs(ds_t0):
    """All-variable embedding (every VAR_LIST field, all 13 levels where
    applicable, within EMBED_BOX) -- no IBTrACS scalars; see chat (they
    measurably did nothing in enkf_cyclone_check.py's one-target test)."""
    chunks = []
    for var in VAR_LIST:
        da = ds_t0[var].sel(**EMBED_BOX)
        chunks.append(np.asarray(da.values, dtype=np.float64).reshape(-1))
    return np.concatenate(chunks)


def rollout_all(shard_index=0, shard_count=1):
    """`shard_index`/`shard_count`: see decode_all's docstring -- same scheme."""
    import time
    sys.path.insert(0, GRAPHCAST_ROOT)
    import platform
    if platform.system() == "Darwin":
        os.environ.setdefault("JAX_PLATFORMS", "mps")
    # else: leave unset on EC2 so JAX auto-selects cuda (GPU instance) or cpu.
    import jax
    import haiku as hk
    from weathernext.utils import autoregressive, casting, checkpoint, data_utils, normalization, rollout
    from weathernext.weathernext1_graph import graphcast

    t_start = time.time()
    os.makedirs(CACHE_ROLLOUTS_DIR, exist_ok=True)
    with open(ALL_TIMESTAMPS_JSON) as f:
        timestamps = json.load(f)
    if shard_count > 1:
        timestamps = [ts for i, ts in enumerate(timestamps) if i % shard_count == shard_index]
        print(f"shard {shard_index}/{shard_count}: {len(timestamps)} timestamps assigned")
    todo = [ts for ts in timestamps if not os.path.exists(f"{CACHE_ROLLOUTS_DIR}/{ts}.nc")]
    print(f"{len(timestamps)} timestamps total, {len(todo)} not yet rolled out")
    if not todo:
        _record_timing("rollout", shard_index, shard_count, 0, time.time() - t_start)
        return

    print("JAX devices:", jax.devices())
    with open(f"{GRAPHCAST_DATA_DIR}/params/GraphCast_small.npz", "rb") as f:
        ckpt = checkpoint.load(f, graphcast.CheckPoint)
    diffs_stddev_by_level = xr.load_dataset(f"{GRAPHCAST_DATA_DIR}/stats/diffs_stddev_by_level.nc").compute()
    mean_by_level = xr.load_dataset(f"{GRAPHCAST_DATA_DIR}/stats/mean_by_level.nc").compute()
    stddev_by_level = xr.load_dataset(f"{GRAPHCAST_DATA_DIR}/stats/stddev_by_level.nc").compute()

    def construct_wrapped_graphcast(model_config, task_config):
        predictor = graphcast.GraphCast(model_config, task_config)
        predictor = casting.Bfloat16Cast(predictor)
        predictor = normalization.InputsAndResiduals(
            predictor, diffs_stddev_by_level=diffs_stddev_by_level,
            mean_by_level=mean_by_level, stddev_by_level=stddev_by_level)
        return autoregressive.Predictor(predictor, gradient_checkpointing=True)

    @hk.transform_with_state
    def run_forward(model_config, task_config, inputs, targets_template, forcings):
        predictor = construct_wrapped_graphcast(model_config, task_config)
        return predictor(inputs, targets_template=targets_template, forcings=forcings)

    def with_configs(fn):
        return functools.partial(fn, model_config=ckpt.model_config, task_config=ckpt.task_config)

    def with_params(fn):
        return functools.partial(fn, params=ckpt.params, state={})

    def drop_state(fn):
        return lambda **kw: fn(**kw)[0]

    run_forward_fn = drop_state(with_params(jax.jit(with_configs(run_forward.apply))))
    task_config_kwargs = dataclasses.asdict(ckpt.task_config)

    item_seconds = []
    for i, t0_str in enumerate(todo):
        t_item = time.time()
        print(f"[{i + 1}/{len(todo)}] {t0_str}")
        ds_i = xr.load_dataset(f"{CACHE_STATES_DIR}/{t0_str}.nc", decode_timedelta=True)
        day0 = datetime.datetime.fromisoformat(t0_str)
        ds6 = _expand_to_6step(ds_i, day0)
        ds_batch = ds6.expand_dims(batch=1)
        dt_vals = ds6["datetime"].values
        ds_batch = ds_batch.assign_coords(datetime=(("batch", "time"), dt_vals[np.newaxis, :]))

        inputs, targets, forcings = data_utils.extract_inputs_targets_forcings(
            ds_batch, target_lead_times=["6h", "12h", "18h", "24h"], **task_config_kwargs)
        true_24h = targets.isel(time=-1)
        with jax.default_device(jax.devices()[0]):
            predictions = rollout.chunked_prediction(
                run_forward_fn, rng=jax.random.PRNGKey(0), inputs=inputs,
                targets_template=targets * np.nan, forcings=forcings, num_steps_per_chunk=1)
        pred_24h = predictions.isel(time=-1)

        embed = embed_vector_no_ibtracs(ds_i.isel(time=1))
        out_ds = xr.Dataset({
            **{f"{v}_pred": pred_24h[v] for v in VAR_LIST},
            **{f"{v}_true": true_24h[v] for v in VAR_LIST},
        })
        out_ds.to_netcdf(f"{CACHE_ROLLOUTS_DIR}/{t0_str}.nc")
        np.save(f"{CACHE_ROLLOUTS_DIR}/{t0_str}_embed.npy", embed)
        item_seconds.append(time.time() - t_item)

    _record_timing("rollout", shard_index, shard_count, len(todo), time.time() - t_start,
                    extra=dict(jax_devices=[str(d) for d in jax.devices()], item_seconds=item_seconds,
                               first_item_includes_jit_compile=True))


# --------------------------------------------------------------------------
# phase "correct": assemble each (cyclone, method)'s EnKF correction + RMSE
# --------------------------------------------------------------------------

def _flatten_vars(ds, var_names, box, suffix):
    chunks, schema = [], []
    for v in var_names:
        da = ds[f"{v}_{suffix}"].sel(**box)
        arr = np.asarray(da.values, dtype=np.float64)
        schema.append((v, arr.shape))
        chunks.append(arr.reshape(-1))
    return np.concatenate(chunks), schema


def _unflatten_vec(vec, schema):
    out, i = {}, 0
    for v, shape in schema:
        n = int(np.prod(shape))
        out[v] = vec[i:i + n].reshape(shape)
        i += n
    return out


def _build_weight_vector(schema, diffs_stddev_by_level):
    chunks = []
    for v, shape in schema:
        if v in LEVEL_VARS:
            sigma = diffs_stddev_by_level[v].sel(level=LEVELS).values.astype(np.float64)
            sigma = np.broadcast_to(sigma.reshape((1,) * (len(shape) - 3) + (len(LEVELS), 1, 1)), shape)
        else:
            sigma = np.full(shape, float(diffs_stddev_by_level[v].values), dtype=np.float64)
        chunks.append((1.0 / np.maximum(sigma, 1e-12) ** 2).reshape(-1))
    return np.concatenate(chunks)


def _fit_stats(s_sub, e_sub):
    sbar, ebar = s_sub.mean(axis=0), e_sub.mean(axis=0)
    Sc, Ec = s_sub - sbar, e_sub - ebar
    n = s_sub.shape[0]
    Pss = (Sc.T @ Sc) / (n - 1)
    Pes = (Ec.T @ Sc) / (n - 1)
    return sbar, ebar, Pss, Pes


def _loo_ridge_correct(E, S_an, s_t, w):
    """Shared correction math (identical to enkf_cyclone_check.py's, minus
    IBTrACS): standardize each variable-block, PCA to the max dims the
    ensemble supports, LOO-calibrate lambda/alpha, return the corrected
    error vector for the target."""
    n_analogue = E.shape[0]
    S_all = np.vstack([S_an, s_t[None, :]])

    n_cells = (EMBED_BOX["lat"].stop - EMBED_BOX["lat"].start + 1) * \
              (EMBED_BOX["lon"].stop - EMBED_BOX["lon"].start + 1)
    offsets, off = [], 0
    for var in VAR_LIST:
        n = n_cells * len(LEVELS) if var in LEVEL_VARS else n_cells
        offsets.append((off, off + n))
        off += n
    S_all_std = np.empty_like(S_all)
    for lo, hi in offsets:
        block = S_all[:, lo:hi]
        mu, sd = block.mean(), block.std()
        S_all_std[:, lo:hi] = (block - mu) / (sd + 1e-12)

    Xc = S_all_std - S_all_std.mean(axis=0, keepdims=True)
    U, Sv, _ = np.linalg.svd(Xc, full_matrices=False)
    scores = U * Sv
    k = n_analogue - 1  # ensemble is small -- use the max PCA dims it can support
    s_reduced_all = scores[:, :k]
    s_an_reduced, s_t_reduced = s_reduced_all[:n_analogue], s_reduced_all[n_analogue]

    sbar_full, ebar_full, Pss_full, Pes_full = _fit_stats(s_an_reduced, E)
    ref_scale = np.trace(Pss_full) / k
    lam_candidates = ref_scale * np.array([0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300])

    best_lam, best_loss = None, np.inf
    loo_cache = {}
    idx_all = np.arange(n_analogue)
    for lam in lam_candidates:
        preds, total_loss = [], 0.0
        for j in idx_all:
            idx = idx_all[idx_all != j]
            sbar_j, ebar_j, Pss_j, Pes_j = _fit_stats(s_an_reduced[idx], E[idx])
            v = np.linalg.solve(Pss_j + lam * np.eye(k), s_an_reduced[j] - sbar_j)
            ehat_j = ebar_j + Pes_j @ v
            preds.append(ehat_j)
            total_loss += np.sum(w * (ehat_j - E[j]) ** 2)
        total_loss /= n_analogue
        loo_cache[lam] = preds
        if total_loss < best_loss:
            best_loss, best_lam = total_loss, lam

    c_all = np.stack(loo_cache[best_lam], axis=0)
    num = np.sum(w[None, :] * c_all * E)
    den = np.sum(w[None, :] * c_all * c_all)
    alpha_star = float(np.clip(num / den, 0.0, 1.0))

    v_t = np.linalg.solve(Pss_full + best_lam * np.eye(k), s_t_reduced - sbar_full)
    ehat_t = ebar_full + Pes_full @ v_t
    return ehat_t, dict(k=k, lambda_star=float(best_lam), alpha_star=alpha_star)


def correct_all(n_cyclones=N_CYCLONES):
    import time
    t_start = time.time()
    with open(SELECTION_JSON) as f:
        selection = json.load(f)
    diffs_stddev_by_level = xr.load_dataset(f"{GRAPHCAST_DATA_DIR}/stats/diffs_stddev_by_level.nc").compute()

    cache = {}

    def load_rollout(ts):
        if ts not in cache:
            ds = xr.load_dataset(f"{CACHE_ROLLOUTS_DIR}/{ts}.nc", decode_timedelta=True)
            embed = np.load(f"{CACHE_ROLLOUTS_DIR}/{ts}_embed.npy")
            cache[ts] = (ds, embed)
        return cache[ts]

    names = list(selection.keys())[:n_cyclones]
    results = []
    for i, name in enumerate(names):
        entry = selection[name]
        ds_t, embed_t = load_rollout(entry["day0"])
        schema = None
        print(f"[{i + 1}/{len(names)}] {name}")

        for method, key in [("global", "global_analogues"), ("bob", "bob_analogues"), ("sameday", "sameday_analogues")]:
            analogue_ts = entry[key]
            error_vecs, embed_vecs = [], []
            for ts in analogue_ts:
                ds_a, embed_a = load_rollout(ts)
                diff = {v: (ds_a[f"{v}_true"].sel(**CORRECTION_BOX).values
                            - ds_a[f"{v}_pred"].sel(**CORRECTION_BOX).values) for v in VAR_LIST}
                if schema is None:
                    _, schema = _flatten_vars(ds_a, VAR_LIST, CORRECTION_BOX, "true")
                error_vecs.append(np.concatenate([diff[v].reshape(-1) for v in VAR_LIST]))
                embed_vecs.append(embed_a)

            E = np.stack(error_vecs, axis=0)
            S_an = np.stack(embed_vecs, axis=0)
            w = _build_weight_vector(schema, diffs_stddev_by_level)

            ehat_t, fit_info = _loo_ridge_correct(E, S_an, embed_t, w)
            correction = _unflatten_vec(ehat_t, schema)

            raw_pred = ds_t[[f"{v}_pred" for v in VAR_LIST]].rename({f"{v}_pred": v for v in VAR_LIST})
            truth = ds_t[[f"{v}_true" for v in VAR_LIST]].rename({f"{v}_true": v for v in VAR_LIST})
            corrected = raw_pred.copy(deep=True)
            for v, shape in schema:
                sub = raw_pred[v].sel(**CORRECTION_BOX).values + fit_info["alpha_star"] * correction[v].reshape(shape)
                corrected[v].loc[dict(**CORRECTION_BOX)] = sub

            rmse_table = []
            for v, shape in schema:
                true_v = truth[v].sel(**CORRECTION_BOX).values
                raw_v = raw_pred[v].sel(**CORRECTION_BOX).values
                enkf_v = corrected[v].sel(**CORRECTION_BOX).values
                rmse_raw = float(np.sqrt(np.nanmean((raw_v - true_v) ** 2)))
                rmse_enkf = float(np.sqrt(np.nanmean((enkf_v - true_v) ** 2)))
                pct = 100 * (rmse_enkf - rmse_raw) / rmse_raw if rmse_raw > 0 else 0.0
                rmse_table.append(dict(variable=v, rmse_raw=rmse_raw, rmse_enkf=rmse_enkf, pct_change=pct))

            results.append(dict(cyclone=name, method=method, analogue_timestamps=analogue_ts,
                                 **fit_info, rmse_table=rmse_table))

    os.makedirs(DEJA_DATA_DIR, exist_ok=True)
    with open(RESULTS_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved per-cyclone-per-method results -> {RESULTS_JSON}")
    _record_timing("correct", 0, 1, len(names), time.time() - t_start)

    summarize(results)


def summarize(results=None):
    if results is None:
        with open(RESULTS_JSON) as f:
            results = json.load(f)

    summary = {}
    for method in METHODS:
        per_var = {}
        for r in results:
            if r["method"] != method:
                continue
            for row in r["rmse_table"]:
                per_var.setdefault(row["variable"], []).append(row)
        method_summary = {}
        for var, rows in per_var.items():
            raw = np.array([row["rmse_raw"] for row in rows])
            enkf = np.array([row["rmse_enkf"] for row in rows])
            pct = np.array([row["pct_change"] for row in rows])
            method_summary[var] = dict(
                n=len(rows),
                rmse_raw_mean=float(raw.mean()), rmse_raw_std=float(raw.std()),
                rmse_enkf_mean=float(enkf.mean()), rmse_enkf_std=float(enkf.std()),
                pct_change_mean=float(pct.mean()), pct_change_std=float(pct.std()),
            )
        summary[method] = method_summary

    with open(SUMMARY_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary -> {SUMMARY_JSON}")
    for method, per_var in summary.items():
        print(f"\n=== {method} ===")
        print(f"{'variable':28s} {'raw RMSE':>18s} {'EnKF RMSE':>18s} {'% change':>18s}")
        for var, s in per_var.items():
            print(f"{var:28s} {s['rmse_raw_mean']:8.4f}+-{s['rmse_raw_std']:<7.4f} "
                  f"{s['rmse_enkf_mean']:8.4f}+-{s['rmse_enkf_std']:<7.4f} "
                  f"{s['pct_change_mean']:+7.2f}+-{s['pct_change_std']:<7.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("phase", choices=["build", "select", "decode", "rollout", "correct", "summarize", "timing"])
    parser.add_argument("--n", type=int, default=N_CYCLONES, help="use only the first N cyclones (smoke testing)")
    parser.add_argument("--k", type=int, default=K_ANALOGUES, help="analogues per method (smoke testing)")
    parser.add_argument("--max-years", type=int, default=None,
                         help="shrink the search candidate pool to this many years (smoke testing only; "
                              "omit for a real run, see select_analogues_for_all's docstring)")
    parser.add_argument("--window-days", type=int, default=None,
                         help="shrink +-days around each target's calendar date (smoke testing only; "
                              "omit for a real run, default WINDOW_DAYS)")
    parser.add_argument("--shard", type=str, default=None,
                         help="decode/rollout only: split the timestamp list across N parallel "
                              "(e.g. Spot) instances, each given a distinct 'i/N' (0-indexed), "
                              "e.g. --shard 0/4 on one instance, --shard 1/4 on another, etc.")
    args = parser.parse_args()
    shard_index, shard_count = 0, 1
    if args.shard is not None:
        shard_index, shard_count = (int(x) for x in args.shard.split("/"))

    if args.phase == "build":
        build_bob_cyclones(n_cyclones=args.n)
    elif args.phase == "select":
        select_analogues_for_all(n_cyclones=args.n, k_analogues=args.k, max_years=args.max_years,
                                  window_days=args.window_days)
    elif args.phase == "decode":
        decode_all(shard_index=shard_index, shard_count=shard_count)
    elif args.phase == "rollout":
        rollout_all(shard_index=shard_index, shard_count=shard_count)
    elif args.phase == "correct":
        correct_all(n_cyclones=args.n)
    elif args.phase == "summarize":
        summarize()
    elif args.phase == "timing":
        merge_timing()
