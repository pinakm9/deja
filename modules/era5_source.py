"""Shared access layer for ERA5, read directly from a public GCS zarr
archive -- this repo no longer reads from the (now-deleted) S3-hosted,
VAEformer-decoded CRA5 latent archive; see git history for that version.

Store choice (measured, not assumed -- see chat): the obvious first choice,
gs://gcp-public-data-arco-era5's full 37-pressure-level store, chunks each
variable as (1, 37, 721, 1440) -- one chunk already covers *every* level and
the *whole* global grid for a single timestep, so reading just level 500
still downloads+decompresses all 37 levels (measured ~9.4s/field). Instead
this module defaults to WeatherBench2's companion "wb13" store (same
ARCO-ERA5 data, re-exported at gs://weatherbench2/datasets/era5/) which only
carries the 13 pressure levels GraphCast's own schema uses (LEVEL_VAR_MAP in
the sibling graphcast project's build_analogues.py) -- same variable names,
same full 0.25 deg resolution, same 6-hourly cadence this project already
uses throughout, just ~2.85x less data per chunk since there's 13 levels
instead of 37. Measured ~4.6s/field, roughly 2x faster, for zero loss of
anything this project actually reads. Tradeoffs to know about:
  - Only the 13 GraphCast levels are available -- ANALOGUE_FEATURES
    (analogue_search.py) must pick from
    [50,100,150,200,250,300,400,500,600,700,850,925,1000]. Fine for every
    level this project currently uses (500, 850); if a future feature needs
    a level outside that set, fall back to FULL_ARCO_ERA5_PATH below.
  - Covers 1959-01-01 through 2023-01-10 (a fixed historical pull, not
    rolling) -- covers enkf.py's TARGET_T0 (2022-06-15) and the bulk of
    bob_experiment.py's ARCHIVE_YEAR_MAX=2023 cyclones, but not the last
    ~3.5 weeks of 2023; fall back to FULL_ARCO_ERA5_PATH for dates after
    2023-01-10.

Its variable names are ERA5's own long-form names (`geopotential`,
`temperature`, `mean_sea_level_pressure`, ...), which is exactly the
vocabulary the sibling `graphcast` project's LEVEL_VAR_MAP/SURFACE_VAR_MAP
already use -- no name translation needed.

`regrid_to_1deg` is a byte-for-byte copy of the sibling graphcast project's
build_analogues.regrid_to_1deg (duplicated rather than imported, since this
module must not depend on that sibling project): this store's native grid
starts at 90N like CRA5's did, so the same `[::4, ::4]` subsample + lat-flip
turns it into the ascending-latitude 181x360, 1 deg grid the rest of this
project's pipeline (GraphCast schema, analogue_search.py's feature vectors)
already assumes.

Performance note, part 2: candidate pools of hundreds to thousands of
timestamps (enkf.py, bob_experiment.py) are dominated by per-request fetch
cost, not compute. Candidate timestamps are independent of each other, so
`fetch_fields_concurrent` (below) issues many of them at once via a thread
pool -- this matters a lot, and is environment-dependent:
  - From a developer's own Mac (this machine, cold, sequential): ~4.6-9.4s
    per (timestamp, variable) fetch; only ~1.4x faster with 16 concurrent
    workers -- likely bandwidth/CPU-bound on that machine, not server-side.
  - From Google Colab (measured directly, see chat): the *same* 16-worker
    `fetch_fields_concurrent` sustained ~0.135s per (timestamp, variable)
    fetch (37 timestamps x 4 features in 20.0s, cold) -- roughly 35-70x
    faster than the Mac number above. Colab sits inside Google's own
    network, next to this data; this is the number that actually matters
    for real runs. MEASURED_CONCURRENT_SECONDS_PER_FETCH below defaults to
    this Colab figure -- call `benchmark()` to re-measure on whatever you're
    actually running on, and pass its result to `estimate_fetch_seconds()`.
The on-disk cache `fetch_field_cached` keeps (keyed by variable/level/
timestamp) matters regardless of environment: a candidate pool that
overlaps across repeated queries (e.g. bob_experiment.py's 100 cyclones)
pays the fetch cost at most once per distinct (variable, level, timestamp),
never per query.
"""
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
import xarray as xr

from modules.profiling import log_usage

ARCO_ERA5_PATH = "gs://weatherbench2/datasets/era5/1959-2023_01_10-wb13-6h-1440x721.zarr"
FULL_ARCO_ERA5_PATH = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"

GRID_RES_DEG = 1.0
GRID_SHAPE = (181, 360)  # (lat, lon) after regrid_to_1deg; lat ascending (-90..90), lon 0..359

DEJA_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CACHE_DIR = os.path.join(DEJA_ROOT, "data", "era5_cache")
DEFAULT_MAX_WORKERS = 16  # see the performance note above; tune to taste/connection

# Measured on Google Colab (CPU runtime, 16 concurrent workers, cold cache):
# 37 timestamps x 1 variable in 20.0s -- see the module docstring. This is
# an *effective concurrent* rate, not a per-request latency: use it directly
# with estimate_fetch_seconds(), don't divide/multiply it by worker count.
MEASURED_CONCURRENT_SECONDS_PER_FETCH = 20.0 / 37

# wb13's last available 6-hourly timestamp (its coverage ends 2023-01-10;
# see module docstring). A query/candidate after this needs FULL_ARCO_ERA5_PATH.
WB13_COVERAGE_END = "2023-01-10T18:00:00"

_ds_cache: dict = {}  # keyed by path -- was a single Optional[xr.Dataset] (bug: a
                      # second dataset(FULL_ARCO_ERA5_PATH) call after the default
                      # had already opened silently returned the WRONG store).


def dataset(path: str = ARCO_ERA5_PATH) -> xr.Dataset:
    """Lazily opened handle on an ERA5 zarr store (anonymous GCS access),
    cached per `path` so switching stores mid-run (see store_for_timestamp)
    doesn't silently keep returning whichever one opened first. Opening
    only reads consolidated zarr metadata -- no variable data is fetched
    until a slice of it is actually read. Pass `path=FULL_ARCO_ERA5_PATH`
    for a level or date outside the default wb13 store's coverage (see
    module docstring)."""
    if path not in _ds_cache:
        _ds_cache[path] = xr.open_zarr(path, chunks=None, storage_options=dict(token="anon"))
    return _ds_cache[path]


def store_for_timestamp(timestamp: str) -> str:
    """Which store covers `timestamp`: the faster default wb13 store if
    it's within wb13's coverage (through WB13_COVERAGE_END), else
    FULL_ARCO_ERA5_PATH. `fetch_field` uses this automatically when no
    explicit `path` is given, so callers (including analogue_search.py,
    which never passes `path`) transparently get the right store per
    timestamp without needing to know about the wb13/full split."""
    return ARCO_ERA5_PATH if timestamp <= WB13_COVERAGE_END else FULL_ARCO_ERA5_PATH


def regrid_to_1deg(arr_721x1440: np.ndarray) -> np.ndarray:
    """0.25 deg (721, 1440), descending latitude (row 0 = 90N) -> 1 deg
    (181, 360), ascending latitude (row 0 = 90S) -- the orientation the
    GraphCast schema and this project's sample files use."""
    sub = arr_721x1440[::4, ::4]
    return sub[::-1, :].copy()


_PRECIP_ACCUM_RE = re.compile(r"^total_precipitation_(\d+)hr$")


def _derive_precip_accum(timestamp: str, hours: int, path: str) -> np.ndarray:
    """GraphCast's schema wants `total_precipitation_{hours}hr`: the sum of
    ERA5's raw hourly `total_precipitation` over the `hours` hours ending at
    `timestamp` (ERA5's own accumulation convention). WeatherBench2's
    6-hourly wb13 store (ARCO_ERA5_PATH) already provides this precomputed
    under that exact name -- fetch_field reads it directly and never calls
    this. Only FULL_ARCO_ERA5_PATH (ERA5's native 1-hourly archive, used for
    dates past wb13's 2023-01-10 cutoff) lacks it, so this derives it from
    `hours` consecutive hourly reads there. Uses positional (isel) lookup,
    not .sel(time=[...]): FULL_ARCO_ERA5_PATH's time index has duplicate
    timestamps (a known quirk of that archive), and pandas refuses a
    multi-label .sel against a non-unique index."""
    ds = dataset(path)
    time_vals = ds["time"].values
    end = np.datetime64(timestamp)
    total = None
    for offset in np.arange(hours - 1, -1, -1).astype("timedelta64[h]"):
        t = end - offset
        idx = np.searchsorted(time_vals, t)
        if idx >= len(time_vals) or time_vals[idx] != t:
            raise KeyError(f"timestamp {t} not found in {path}")
        arr = ds["total_precipitation"].isel(time=idx).values.astype(np.float64)
        total = arr if total is None else total + arr
    return regrid_to_1deg(total.astype(np.float32))


def fetch_field(timestamp: str, variable: str, level: Optional[int] = None, path: Optional[str] = None) -> np.ndarray:
    """One ERA5 field at one timestamp, regridded to 1 deg: (181, 360)
    float32. `level` (hPa) is required for pressure-level variables
    (geopotential, temperature, u/v/w, specific_humidity, ...) and must be
    omitted for surface variables (mean_sea_level_pressure, 2m_temperature,
    10m_u/v_component_of_wind, land_sea_mask, geopotential_at_surface, ...).
    `path`: which zarr store to read from; defaults (None) to
    store_for_timestamp(timestamp) -- auto-picks FULL_ARCO_ERA5_PATH for a
    date past wb13's coverage, so a candidate pool spanning the cutoff (e.g.
    a 2023 cyclone) just works without the caller tracking stores itself.
    A `total_precipitation_{N}hr` variable not carried by that store (see
    _derive_precip_accum) is derived rather than failing outright."""
    store_path = path or store_for_timestamp(timestamp)
    ds = dataset(store_path)
    m = _PRECIP_ACCUM_RE.match(variable)
    if m and variable not in ds.data_vars:
        return _derive_precip_accum(timestamp, int(m.group(1)), store_path)
    da = ds[variable]
    if "time" in da.dims:
        da = da.sel(time=np.datetime64(timestamp))
    if level is not None:
        da = da.sel(level=level)
    return regrid_to_1deg(da.values.astype(np.float32))


def _cache_path(cache_dir: str, variable: str, level: Optional[int], timestamp: str) -> str:
    return os.path.join(cache_dir, variable, str(level) if level is not None else "sfc", f"{timestamp}.npy")


def fetch_field_cached(
    timestamp: str,
    variable: str,
    level: Optional[int] = None,
    cache_dir: str = DEFAULT_CACHE_DIR,
) -> np.ndarray:
    """fetch_field(), but persisted to a local .npy keyed by (variable, level,
    timestamp) -- a repeat request for the same field (e.g. a candidate
    timestamp shared by two different queries/cyclones) is a local disk
    read instead of a ~9.4s remote chunk fetch. Store selection (wb13 vs.
    FULL_ARCO_ERA5_PATH) is automatic per timestamp -- see fetch_field."""
    cache_path = _cache_path(cache_dir, variable, level, timestamp)
    if os.path.exists(cache_path):
        return np.load(cache_path)
    field = fetch_field(timestamp, variable, level)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.save(cache_path, field)
    return field


@log_usage
def fetch_fields_concurrent(
    timestamps: List[str],
    variable: str,
    level: Optional[int] = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
    cache_dir: str = DEFAULT_CACHE_DIR,
) -> List[np.ndarray]:
    """fetch_field_cached() for many timestamps at once, in parallel (see
    the module docstring's performance note for why this -- not avoiding
    bytes read -- is the real lever on wall-clock time here). Returns
    fields in the same order as `timestamps`. Already-cached timestamps
    resolve immediately; only the rest hit the network, concurrently.

    Decorated with @log_usage (modules/profiling.py): every call appends a
    time/memory/hardware record to profiling.USAGE_LOG and prints a one-line
    summary -- this is the per-variable call site whose aggregate cost
    MEASURED_CONCURRENT_SECONDS_PER_FETCH above is derived from, so logging
    it directly keeps future re-measurements traceable to a real recorded
    call instead of a one-off print in some other script."""
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        return list(ex.map(lambda ts: fetch_field_cached(ts, variable, level, cache_dir), timestamps))


def fetch_field_all_levels(
    timestamp: str,
    variable: str,
    levels: List[int],
    path: Optional[str] = None,
) -> Dict[int, np.ndarray]:
    """Every one of `levels` for one pressure-level ERA5 field at one
    timestamp, in a single chunk read -- the fix for fetch_field's
    redundant-chunk problem: wb13 (and FULL_ARCO_ERA5_PATH) chunk a
    pressure-level variable as one chunk per timestep covering *every*
    level already (measured: wb13's `temperature`/`geopotential` chunks are
    (1, 13, 721, 1440)), so asking for one level via fetch_field still
    downloads+decompresses that whole chunk, then discards every level but
    the one requested. Calling fetch_field once per level (as
    bob_enkf_era5.py's _prefetch_window() used to) therefore re-fetches the
    *same* chunk once per level -- 13x more GCS reads than necessary for a
    13-level variable. This reads the chunk once and slices every
    requested level out of that one decompressed array instead. Returns
    {level: (181, 360) float32 array}, regridded like fetch_field."""
    store_path = path or store_for_timestamp(timestamp)
    ds = dataset(store_path)
    da = ds[variable]
    if "time" in da.dims:
        da = da.sel(time=np.datetime64(timestamp))
    arr = da.sel(level=levels).values.astype(np.float32)  # one chunk read, (n_levels, 721, 1440)
    return {lvl: regrid_to_1deg(arr[i]) for i, lvl in enumerate(levels)}


def fetch_field_cached_all_levels(
    timestamp: str,
    variable: str,
    levels: List[int],
    cache_dir: str = DEFAULT_CACHE_DIR,
) -> Dict[int, np.ndarray]:
    """fetch_field_all_levels(), but persisted to per-level .npy files under
    `cache_dir` -- same on-disk layout as fetch_field_cached/_cache_path,
    so a later fetch_field_cached(ts, variable, one_level) call (what the
    rollout/EnKF/analogue code already does downstream, one level at a
    time) is a cache hit regardless of whether this function or
    fetch_field_cached originally populated it. If every requested level
    is already cached, this is `len(levels)` local disk reads and no
    network/chunk fetch at all; otherwise it fetches *all* `levels` in one
    chunk read and caches each one -- even already-cached levels, which is
    a cheap redundant disk write, never a redundant network fetch."""
    cache_paths = {lvl: _cache_path(cache_dir, variable, lvl, timestamp) for lvl in levels}
    if all(os.path.exists(p) for p in cache_paths.values()):
        return {lvl: np.load(p) for lvl, p in cache_paths.items()}
    fields = fetch_field_all_levels(timestamp, variable, levels)
    for lvl, field in fields.items():
        os.makedirs(os.path.dirname(cache_paths[lvl]), exist_ok=True)
        np.save(cache_paths[lvl], field)
    return fields


@log_usage
def fetch_levels_concurrent(
    timestamps: List[str],
    variable: str,
    levels: List[int],
    max_workers: int = DEFAULT_MAX_WORKERS,
    cache_dir: str = DEFAULT_CACHE_DIR,
) -> None:
    """fetch_fields_concurrent(), but warms the cache for every one of
    `levels` at once per timestamp instead of one fetch_fields_concurrent
    call per level -- see fetch_field_cached_all_levels for why that
    matters: a 13-level variable prefetched the old way (one
    fetch_fields_concurrent call per level, as bob_enkf_era5.py's
    _prefetch_window() used to) re-downloads and re-decompresses the same
    per-timestep chunk 13 times, since wb13/FULL_ARCO_ERA5_PATH already
    bundle every level of a timestep into one chunk. Calling this once per
    (variable, timestamps) with all 13 `levels` instead should cut that
    variable's prefetch time by roughly an order of magnitude for the same
    GCS egress as a single old per-level call.

    Returns nothing: this is a prefetch warmer, not a data-return API --
    callers read individual levels back out via fetch_field_cached, same
    as after fetch_fields_concurrent, since both populate the identical
    on-disk cache layout.

    Decorated with @log_usage like fetch_fields_concurrent, so its [usage]
    line is directly comparable to the old per-level call's: expect ~13x
    fewer (but individually ~as-long) log lines for the same variable, not
    13x more total time.

    Unlike fetch_fields_concurrent, discards each worker's returned arrays
    immediately rather than collecting them into a list: fetch_field_cached_all_levels
    returns all `levels` of a timestamp (even on a cache hit, via np.load),
    so a `list(ex.map(...))` here would hold every distinct timestamp's full
    13-level array set in memory at once for the whole call -- several GB
    for a few thousand timestamps, enough to exceed a Colab VM's RAM and
    get the process killed, for a return value no caller uses."""
    def _warm(ts):
        fetch_field_cached_all_levels(ts, variable, levels, cache_dir)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        list(ex.map(_warm, timestamps))


def estimate_fetch_seconds(
    n_timestamps: int,
    n_variables: int = 1,
    seconds_per_fetch: float = MEASURED_CONCURRENT_SECONDS_PER_FETCH,
    n_cached: int = 0,
) -> float:
    """Rough wall-clock estimate for prefetching `n_timestamps` x
    `n_variables` distinct (timestamp, variable, level) fields via
    `fetch_fields_concurrent`, cold (no cache), at a given measured
    concurrent rate (default: the real Colab number from the module
    docstring). `n_cached` is how many of those are already on disk (e.g.
    overlap with a previous query) and can be subtracted out, since a cache
    hit is ~free compared to a network fetch. This is a linear estimate
    from one measurement, not a model of network variance -- call
    `benchmark()` on the actual target machine/connection for a figure
    worth trusting, rather than relying on the shipped default across very
    different environments or worker counts."""
    n_to_fetch = max(0, n_timestamps * n_variables - n_cached)
    return n_to_fetch * seconds_per_fetch


@log_usage
def benchmark(
    variable: str = "mean_sea_level_pressure",
    level: Optional[int] = None,
    n_timestamps: int = 8,
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> float:
    """Measures this environment's own concurrent per-fetch rate (seconds),
    by cold-fetching `n_timestamps` distinct, sequential timestamps for one
    (variable, level) -- bypassing the on-disk cache so the number reflects
    real network cost. Pass the result as `seconds_per_fetch` to
    `estimate_fetch_seconds()` instead of trusting the shipped Colab-derived
    default, since this number is specific to wherever it's actually run
    (see the module docstring's performance note).

    Decorated with @log_usage: its own call is logged with hardware_info()
    too, so a later re-run's printed rate can be matched back to which
    machine produced it."""
    import tempfile

    time_vals = dataset().time.values[:n_timestamps]
    timestamps = [str(t)[:19] for t in time_vals]
    with tempfile.TemporaryDirectory() as scratch_cache_dir:
        t0 = time.time()
        fetch_fields_concurrent(timestamps, variable, level, max_workers=max_workers, cache_dir=scratch_cache_dir)
        elapsed = time.time() - t0
    return elapsed / len(timestamps)


def latlon_to_idx(lat: float, lon: float) -> Tuple[int, int]:
    """Nearest grid cell for (lat, lon) on the regridded 181x360, 1 deg,
    ascending-latitude grid (row 0 = 90S, columns wrap at the date line)."""
    row = int(round(lat + 90.0))
    col = int(round(lon % 360.0)) % GRID_SHAPE[1]
    return max(0, min(GRID_SHAPE[0] - 1, row)), col


def crop(field: np.ndarray, lat_idx: int, lon_idx: int, pad: int) -> np.ndarray:
    """Square patch of side (2*pad+1) centered on (lat_idx, lon_idx), from a
    (..., 181, 360) array (any number of leading dims, e.g. a stacked
    feature-channel axis). Latitude is clamped at the poles (no
    wraparound); longitude wraps around the date line."""
    h, w = field.shape[-2], field.shape[-1]
    rows = np.clip(np.arange(lat_idx - pad, lat_idx + pad + 1), 0, h - 1)
    cols = np.arange(lon_idx - pad, lon_idx + pad + 1) % w
    return field[..., rows, :][..., :, cols]
