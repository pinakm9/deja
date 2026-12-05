"""K-nearest-analogue search over decoded CRA5 latents.

Each decoded latent lives in S3 as a (256, 72, 144) float32 array at

    s3://{BUCKET}/{LATENT_PREFIX}{year}/{timestamp}.npy

(256 channels, 72x144 spatial grid -- confirmed by directly decoding a
sample file, at 2.5 deg resolution since 180/72 == 360/144 == 2.5).

This does a brute-force scan over candidate timestamps and returns the k
closest to a query timestamp by Euclidean distance on the latent vectors
(optionally cropped to a small lat/lon patch first). There is no prebuilt
index yet -- that's a separate, deferred step. Brute force means one S3 GET
per candidate it looks at:
  - Searching the *whole* 65,744-timestamp dataset downloads ~650GB. Run it
    on an EC2 instance in ap-southeast-2 (same region as the bucket) for
    that, or you pay cross-region/egress transfer for every byte.
  - Restricting to `region=(lat, lon, pad_cells)` shrinks each download's
    *useful* payload, but each candidate's full (256, 72, 144) array is
    still downloaded and cropped locally -- this does not reduce transfer
    volume by itself. Pass a smaller `candidate_timestamps` pool too if you
    want to actually cut cost/time (e.g. a pre-filtered year range).
"""

import io
import heapq
from typing import List, Optional, Tuple

import numpy as np
import boto3

BUCKET = "deja-weather-385440008439"
LATENT_PREFIX = "processed/cra5_latents_full/"
LATENT_SHAPE = (256, 72, 144)  # (channels, lat, lon)
GRID_RES_DEG = 2.5


def _key_for(timestamp: str) -> str:
    year = timestamp[:4]
    return f"{LATENT_PREFIX}{year}/{timestamp}.npy"


def _load_latent(s3, timestamp: str) -> np.ndarray:
    """Download and parse one decoded latent: (256, 72, 144) float32."""
    buf = io.BytesIO()
    s3.download_fileobj(BUCKET, _key_for(timestamp), buf)
    buf.seek(0)
    arr = np.load(buf)
    if arr.shape != LATENT_SHAPE:
        raise ValueError(f"{timestamp}: expected shape {LATENT_SHAPE}, got {arr.shape}")
    return arr


def _latlon_to_idx(lat: float, lon: float) -> Tuple[int, int]:
    """Nearest grid cell for (lat, lon) on the 72x144, 2.5 deg grid.

    Row 0 = 90N (grid is stored north-to-south); column wraps at the
    date line. Derived directly from the confirmed (72, 144) shape, not
    copied from any prior pipeline.
    """
    row = int(round((90.0 - lat) / GRID_RES_DEG))
    col = int(round((lon % 360) / GRID_RES_DEG)) % LATENT_SHAPE[2]
    return max(0, min(LATENT_SHAPE[1] - 1, row)), col


def _crop(latent: np.ndarray, lat_idx: int, lon_idx: int, pad: int) -> np.ndarray:
    """Square patch of side (2*pad+1) centered on (lat_idx, lon_idx).

    Latitude is clamped at the poles (no wraparound); longitude wraps
    around the date line (the grid is a closed ring in that direction).
    """
    h, w = latent.shape[1], latent.shape[2]
    rows = np.clip(np.arange(lat_idx - pad, lat_idx + pad + 1), 0, h - 1)
    cols = np.arange(lon_idx - pad, lon_idx + pad + 1) % w
    return latent[:, rows][:, :, cols]


def list_candidate_timestamps(s3=None) -> List[str]:
    """List every decoded timestamp available in S3, sorted."""
    s3 = s3 or boto3.client("s3")
    out = []
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=BUCKET, Prefix=LATENT_PREFIX):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith(".npy"):
                out.append(key[len(LATENT_PREFIX):-4].split("/")[-1])
    return sorted(out)


def anomalize(latent: np.ndarray, climatology_mean: np.ndarray) -> np.ndarray:
    """Subtract the per-cell climatological mean (deseasonalize).

    `climatology_mean` must already be shaped/cropped to match `latent`
    (same (channels, lat_cells, lon_cells) shape) -- callers crop both the
    same way before calling this.
    """
    if latent.shape != climatology_mean.shape:
        raise ValueError(f"shape mismatch: latent {latent.shape} vs climatology_mean {climatology_mean.shape}")
    return latent - climatology_mean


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
    """Return (mean, std), each (256, 72, 144), for the calendar period
    `timestamp` falls in (e.g. day-of-year or month -- not yet decided).

    Not implemented: climatology (per-cell mean/std across the archive
    years) hasn't been computed yet. That's a separate pass over the
    decoded data, deferred for now. `find_k_nearest_analogues` calls this
    lazily and only once per distinct calendar period actually needed, so
    wiring in a real implementation here is the only change required to
    switch the search over to standardized anomalies.
    """
    raise NotImplementedError(
        "load_climatology() is not implemented yet -- climatology stats "
        "(per-cell mean/std over the archive years) still need to be "
        "computed from the decoded latents. Pass use_anomalies=False to "
        "find_k_nearest_analogues() to search on raw latents until then."
    )


def _feature_vector(
    s3,
    timestamp: str,
    region: Optional[Tuple[float, float, int]],
    use_anomalies: bool,
    climatology_cache: dict,
) -> np.ndarray:
    """Load one timestamp's latent and reduce it to the flat vector used
    for distance comparison: crop (if `region` given), then anomalize +
    standardize (if `use_anomalies`)."""
    latent = _load_latent(s3, timestamp)

    if region is not None:
        lat, lon, pad = region
        lat_idx, lon_idx = _latlon_to_idx(lat, lon)
        latent = _crop(latent, lat_idx, lon_idx, pad)

    if use_anomalies:
        period_key = timestamp  # TODO: bucket by day-of-year/month once load_climatology is real
        if period_key not in climatology_cache:
            mean, std = load_climatology(timestamp)
            if region is not None:
                mean = _crop(mean, lat_idx, lon_idx, pad)
                std = _crop(std, lat_idx, lon_idx, pad)
            climatology_cache[period_key] = (mean, std)
        mean, std = climatology_cache[period_key]
        latent = standardize(anomalize(latent, mean), std)

    return latent.reshape(-1)


def find_k_nearest_analogues(
    query_timestamp: str,
    k: int = 10,
    candidate_timestamps: Optional[List[str]] = None,
    region: Optional[Tuple[float, float, int]] = None,
    exclude_self: bool = True,
    use_anomalies: bool = True,
) -> List[Tuple[str, float]]:
    """Find the k nearest analogues to `query_timestamp` by Euclidean distance.

    Parameters
    ----------
    query_timestamp : "YYYY-MM-DDTHH:MM:SS" -- must already be decoded in S3.
    k : how many analogues to return.
    candidate_timestamps : pool to search within. Defaults to every decoded
        timestamp in the bucket (a fresh S3 listing) if not given -- pass a
        smaller pool explicitly to control cost/time.
    region : optional (lat, lon, pad_cells). If given, restricts the
        distance comparison to a square patch centered on that lat/lon
        (pad_cells=2 -> 5x5 patch) instead of the full global field.
    exclude_self : drop the query timestamp from its own results.
    use_anomalies : if True (default), compare standardized anomalies
        (anomalize() then standardize(), via load_climatology()) instead of
        raw latents. Currently requires load_climatology() to be
        implemented -- pass False to search on raw latents until then.

    Returns
    -------
    List of (timestamp, distance), sorted closest (smallest distance) first.
    """
    s3 = boto3.client("s3")
    candidates = candidate_timestamps if candidate_timestamps is not None else list_candidate_timestamps(s3)
    climatology_cache: dict = {}

    query_vec = _feature_vector(s3, query_timestamp, region, use_anomalies, climatology_cache)

    heap = []  # max-heap (via negated distance) of the k best seen so far
    for ts in candidates:
        if exclude_self and ts == query_timestamp:
            continue
        vec = _feature_vector(s3, ts, region, use_anomalies, climatology_cache)
        dist = float(np.linalg.norm(query_vec - vec))

        if len(heap) < k:
            heapq.heappush(heap, (-dist, ts))
        elif -dist > heap[0][0]:
            heapq.heapreplace(heap, (-dist, ts))

    results = sorted(((-neg_dist, ts) for neg_dist, ts in heap))
    return [(ts, dist) for dist, ts in results]
