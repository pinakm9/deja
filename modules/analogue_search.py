"""K-nearest-analogue search over ERA5 physical fields, read directly from
the public ARCO-ERA5 archive on GCS (modules/era5_source.py) -- this used to
search over VAEformer-decoded CRA5 latents in S3; that bucket is gone (see
git history), and the search now runs on a small, fixed set of physical
variables instead of a learned 256-channel compressed representation.

ANALOGUE_FEATURES (below) is the feature vector the k-NN distance is
computed on: Z500 (geopotential at 500 hPa) is the classical synoptic-
pattern analogue variable (Lorenz-style analogue forecasting); MSLP adds the
surface pressure/storm signature; U850/V850 add the low-level steering flow,
which matters most for the Bay-of-Bengal cyclone analogues this project
actually uses this for (modules/bob_experiment.py). Adjust the list below to
add/drop variables -- everything downstream (crop, anomalize, standardize,
the k-NN search itself) is agnostic to what's in it.

This does a brute-force scan over candidate timestamps and returns the k
closest to a query timestamp by Euclidean distance on the stacked feature
vector (optionally cropped to a small lat/lon patch first). There is no
prebuilt index yet -- that's a separate, deferred step. Brute force means
one GCS read per (candidate, feature) pair:
  - Searching a large candidate pool reads a correspondingly large amount of
    data from GCS. Running this from a GCE-hosted environment (e.g. Colab,
    which runs on GCP) avoids any cross-cloud egress; from elsewhere, GCS
    egress applies per Google's standard rates.
  - Restricting to `region=(lat, lon, pad_cells)` shrinks each read's
    *useful* payload, but `era5_source.fetch_field` still reads the full
    (181, 360) regridded field per candidate before cropping -- this does
    not reduce transfer volume by itself. Pass a smaller
    `candidate_timestamps` pool too if you want to actually cut cost/time
    (e.g. a pre-filtered year range).
"""

import heapq
from datetime import datetime, timedelta
from typing import List, Optional, Tuple

import numpy as np

from modules import era5_source
from modules.profiling import log_usage

# (ERA5 variable name, pressure level in hPa or None for a surface variable).
# See era5_source.fetch_field's docstring for which variables need a level.
ANALOGUE_FEATURES: List[Tuple[str, Optional[int]]] = [
    ("geopotential", 500),
    ("mean_sea_level_pressure", None),
    ("u_component_of_wind", 850),
    ("v_component_of_wind", 850),
]

FEATURE_SHAPE = (len(ANALOGUE_FEATURES),) + era5_source.GRID_SHAPE  # (channels, 181, 360)


def _load_fields(timestamp: str) -> np.ndarray:
    """One timestamp's ANALOGUE_FEATURES, stacked: (len(ANALOGUE_FEATURES), 181, 360) float32.
    Reads through era5_source's on-disk cache -- fast if _prefetch() already warmed it."""
    return np.stack([era5_source.fetch_field_cached(timestamp, var, level) for var, level in ANALOGUE_FEATURES])


def _prefetch(timestamps: List[str]) -> None:
    """Warm era5_source's on-disk cache for every (timestamp, feature) pair
    in ANALOGUE_FEATURES, fetching each feature's timestamps concurrently
    (era5_source.fetch_fields_concurrent) instead of one GCS chunk at a
    time -- see era5_source's module docstring for why this, not reading
    fewer bytes, is what actually cuts wall-clock time against this store.
    find_k_nearest_analogues calls this once up front so the per-candidate
    loop below only ever hits a warm local cache."""
    for var, level in ANALOGUE_FEATURES:
        era5_source.fetch_fields_concurrent(timestamps, var, level)


@log_usage
def prefetch_candidates(timestamps: List[str]) -> None:
    """Public one-time cache-warming step: fetch+cache every
    ANALOGUE_FEATURES field for every timestamp in `timestamps` (deduped),
    concurrently, through era5_source's on-disk cache.

    Call this once for the full set of distinct timestamps an experiment
    will ever query (its own phase, e.g. before a batch of
    find_k_nearest_analogues() calls that share an overlapping candidate
    universe -- see notebooks/analogue_search_demo.ipynb). Every
    find_k_nearest_analogues() call afterward only reads the now-warm local
    cache: measured ~0.007s for a small candidate pool, vs ~4.6s/field cold
    -- the fetch, not the search, is what costs real time against this
    store (see era5_source's module docstring).

    Decorated with @log_usage (modules/profiling.py): logs this call's
    wall time, process RSS before/after, and hardware_info() to
    profiling.USAGE_LOG -- the one-time cold-fetch phase estimate_
    prefetch_seconds() estimates ahead of time, measured for real."""
    _prefetch(sorted(set(timestamps)))


def estimate_prefetch_seconds(
    n_candidates: int,
    n_cached: int = 0,
    seconds_per_fetch: float = era5_source.MEASURED_CONCURRENT_SECONDS_PER_FETCH,
) -> float:
    """Estimated wall-clock seconds for prefetch_candidates()/
    find_k_nearest_analogues() to fetch `n_candidates` distinct timestamps
    (cold), across all of ANALOGUE_FEATURES -- i.e.
    era5_source.estimate_fetch_seconds() scaled by len(ANALOGUE_FEATURES).
    `seconds_per_fetch` defaults to the measured Colab rate (see
    era5_source's module docstring); pass era5_source.benchmark()'s result
    instead for an estimate calibrated to wherever this actually runs.

    Once prefetched, repeated find_k_nearest_analogues() calls over an
    already-warm candidate pool cost ~0.01-0.1s regardless of pool size
    (measured) -- this estimate is for the one-time cold fetch only."""
    return era5_source.estimate_fetch_seconds(
        n_candidates, n_variables=len(ANALOGUE_FEATURES), seconds_per_fetch=seconds_per_fetch, n_cached=n_cached
    )


def _crop(fields: np.ndarray, lat_idx: int, lon_idx: int, pad: int) -> np.ndarray:
    return era5_source.crop(fields, lat_idx, lon_idx, pad)


def _latlon_to_idx(lat: float, lon: float) -> Tuple[int, int]:
    return era5_source.latlon_to_idx(lat, lon)


def list_candidate_timestamps(step_hours: int = 6) -> List[str]:
    """Every `step_hours`-spaced timestamp the store actually covers
    (its `time` coordinate's own min/max -- not all ERA5 zarr stores carry
    dataset-level coverage attrs, so this reads the coordinate directly
    rather than relying on one), sorted.

    This project's data is always used 6-hourly (00/06/12/18Z), so the
    default matches that rather than ERA5's native hourly resolution --
    pass step_hours=1 for the full hourly set. Most callers (enkf.py,
    bob_experiment.py) pass their own `candidate_timestamps` pool instead of
    relying on this default."""
    time_vals = era5_source.dataset().time.values
    start = datetime.utcfromtimestamp(time_vals.min().astype("datetime64[s]").astype(int))
    stop = datetime.utcfromtimestamp(time_vals.max().astype("datetime64[s]").astype(int))
    out = []
    t = start
    while t <= stop:
        out.append(t.strftime("%Y-%m-%dT%H:%M:%S"))
        t += timedelta(hours=step_hours)
    return out


def anomalize(fields: np.ndarray, climatology_mean: np.ndarray) -> np.ndarray:
    """Subtract the per-cell climatological mean (deseasonalize).

    `climatology_mean` must already be shaped/cropped to match `fields`
    (same (channels, lat_cells, lon_cells) shape) -- callers crop both the
    same way before calling this.
    """
    if fields.shape != climatology_mean.shape:
        raise ValueError(f"shape mismatch: fields {fields.shape} vs climatology_mean {climatology_mean.shape}")
    return fields - climatology_mean


def standardize(anomaly: np.ndarray, climatology_std: np.ndarray) -> np.ndarray:
    """Divide an anomaly by the per-cell climatological std (z-score).

    `climatology_std` must already be shaped/cropped to match `anomaly`.
    Cells with zero std (e.g. a constant channel) are left at 0 anomaly
    rather than producing inf/nan.
    """
    if anomaly.shape != climatology_std.shape:
        raise ValueError(f"shape mismatch: anomaly {anomaly.shape} vs climatology_std {climatology_std.shape}")
    out = np.zeros_like(anomaly)
    nonzero = climatology_std > 0
    out[nonzero] = anomaly[nonzero] / climatology_std[nonzero]
    return out


def load_climatology(timestamp: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (mean, std), each FEATURE_SHAPE, for the calendar period
    `timestamp` falls in (e.g. day-of-year or month -- not yet decided).

    Not implemented: climatology (per-cell mean/std across the archive
    years) hasn't been computed yet. That's a separate pass over
    ANALOGUE_FEATURES read from ARCO-ERA5, deferred for now.
    `find_k_nearest_analogues` calls this lazily and only once per distinct
    calendar period actually needed, so wiring in a real implementation here
    is the only change required to switch the search over to standardized
    anomalies.
    """
    raise NotImplementedError(
        "load_climatology() is not implemented yet -- climatology stats "
        "(per-cell mean/std over the archive years) still need to be "
        "computed from ARCO-ERA5. Pass use_anomalies=False to "
        "find_k_nearest_analogues() to search on raw fields until then."
    )


def _feature_vector(
    timestamp: str,
    region: Optional[Tuple[float, float, int]],
    use_anomalies: bool,
    climatology_cache: dict,
) -> np.ndarray:
    """Load one timestamp's ANALOGUE_FEATURES and reduce it to the flat
    vector used for distance comparison: crop (if `region` given), then
    anomalize + standardize (if `use_anomalies`)."""
    fields = _load_fields(timestamp)

    if region is not None:
        lat, lon, pad = region
        lat_idx, lon_idx = _latlon_to_idx(lat, lon)
        fields = _crop(fields, lat_idx, lon_idx, pad)

    if use_anomalies:
        period_key = timestamp  # TODO: bucket by day-of-year/month once load_climatology is real
        if period_key not in climatology_cache:
            mean, std = load_climatology(timestamp)
            if region is not None:
                mean = _crop(mean, lat_idx, lon_idx, pad)
                std = _crop(std, lat_idx, lon_idx, pad)
            climatology_cache[period_key] = (mean, std)
        mean, std = climatology_cache[period_key]
        fields = standardize(anomalize(fields, mean), std)

    return fields.reshape(-1)


@log_usage
def find_k_nearest_analogues(
    query_timestamp: str,
    k: int = 10,
    candidate_timestamps: Optional[List[str]] = None,
    region: Optional[Tuple[float, float, int]] = None,
    exclude_self: bool = True,
    use_anomalies: bool = True,
) -> List[Tuple[str, float]]:
    """Find the k nearest analogues to `query_timestamp` by Euclidean distance.

    Decorated with @log_usage (modules/profiling.py): logs wall time,
    process RSS before/after, and hardware_info() to profiling.USAGE_LOG.
    This single call covers both the internal prefetch (cold: dominated by
    network) and the distance scan (warm: ~0.01-0.1s regardless of pool
    size, measured) -- split USAGE_LOG's own prefetch_candidates record out
    first if you need the two phases' costs separately.

    Parameters
    ----------
    query_timestamp : "YYYY-MM-DDTHH:MM:SS" -- must fall within ARCO-ERA5's
        covered range (1940-01-01 through its rolling recent cutoff).
    k : how many analogues to return.
    candidate_timestamps : pool to search within. Defaults to every
        6-hourly timestamp ARCO-ERA5 covers (list_candidate_timestamps())
        if not given -- pass a smaller pool explicitly to control cost/time.
    region : optional (lat, lon, pad_cells). If given, restricts the
        distance comparison to a square patch centered on that lat/lon
        (pad_cells=2 -> 5x5 patch) instead of the full global field.
    exclude_self : drop the query timestamp from its own results.
    use_anomalies : if True (default), compare standardized anomalies
        (anomalize() then standardize(), via load_climatology()) instead of
        raw fields. Currently requires load_climatology() to be
        implemented -- pass False to search on raw fields until then.

    Returns
    -------
    List of (timestamp, distance), sorted closest (smallest distance) first.
    """
    candidates = candidate_timestamps if candidate_timestamps is not None else list_candidate_timestamps()
    climatology_cache: dict = {}

    _prefetch(sorted({query_timestamp, *candidates}))
    query_vec = _feature_vector(query_timestamp, region, use_anomalies, climatology_cache)

    heap = []  # max-heap (via negated distance) of the k best seen so far
    for ts in candidates:
        if exclude_self and ts == query_timestamp:
            continue
        vec = _feature_vector(ts, region, use_anomalies, climatology_cache)
        dist = float(np.linalg.norm(query_vec - vec))

        if len(heap) < k:
            heapq.heappush(heap, (-dist, ts))
        elif -dist > heap[0][0]:
            heapq.heapreplace(heap, (-dist, ts))

    results = sorted(((-neg_dist, ts) for neg_dist, ts in heap))
    return [(ts, dist) for dist, ts in results]
