"""Analogue-conditioned EnKF correction of GraphCast-small, with analogues
selected by genuine nearest-neighbour search over CRA5's VAEformer latent
archive (modules/analogue_search.py), instead of picking a fixed
same-calendar-date in several other years.

All of this repo's own files (selected analogues, decoded analogue states,
corrected forecast, results) are read/written under deja/data/ only.

This necessarily *reads* (never writes) a few things from the sibling
`graphcast` project, which is where the GraphCast-small checkpoint, its
normalization stats, and the existing single-case experiment's correction
math (`enkf_single_check.py`) already live:
  - model checkpoint + stats:  graphcast/data/params, graphcast/data/stats
  - the real forecast under test: graphcast/data/cra5_input.nc,
    graphcast/data/graphcast_small_prediction.nc (already built there by
    that project's own decode_cra5_for_graphcast.py / run_graphcast_small.py)
  - the correction math itself: graphcast/enkf_single_check.py, imported as
    a library and called, not edited.

No raw CRA5 .bin files are read and no entropy-decoding happens here: every
timestamp's VAEformer latent is already decoded and sitting in S3
(processed/cra5_latents_full/, computed once on AWS). Reconstructing
physical fields from an already-decoded latent only needs the remaining,
cheap step -- cra5_api.latent_to_reconstruction() (a single decoder-network
forward pass) + de_normalization() -- not the full decode_from_bin pipeline
(entropy-decode -> latent -> decoder network), which would needlessly redo
work already paid for on AWS and would require local .bin files we may not
even have for a given analogue year.

Same correction math as enkf_single_check.py (LOO-calibrated ridge Kalman
correction, see graphcast/ENKF_EXPERIMENT.md) -- this script only changes
*which* analogues feed it. ENKF_EXPERIMENT.md's own stated caveat is what
this addresses: with fixed same-calendar-date analogues, leave-one-out
pushed the ridge penalty to its max and the correction collapsed to a
seasonal-mean bias fix, not a flow-dependent one. Selecting analogues by
actual latent-space similarity (within a window of days around the
calendar date, across the same years) gives the method a real chance to
show state-dependent skill instead.

Two phases, matching the graphcast project's existing conda-env split:

  phase "select"  (run under the `cra5` env -- needs torch + the cra5 pkg):
      1. Pick the K nearest analogue t0 timestamps to TARGET_T0 by L2
         distance on decoded VAEformer latents (not physical fields) --
         find_k_nearest_analogues() -- searched over a candidate pool of
         every 6-hourly timestamp within +-WINDOW_DAYS days of the target's
         calendar date, across ANALOGUE_YEARS (the same 19 years
         enkf_single_check.py used, so this is a direct, comparable
         upgrade, not a different dataset).
      2. Reconstruct each selected timestamp's *physical* fields (the
         actual GraphCast-schema variables) from its already-decoded S3
         latent, for its 3-step window (t-6h, t0, t+6h), same schema as
         graphcast's own analogues.nc, and save to
         deja/data/analogues_latent_knn.nc.

  phase "enkf"  (run under the `graphcast` env -- needs jax/haiku/weathernext):
      Calls graphcast/enkf_single_check.py's main() with its analogue
      input swapped to deja/data/analogues_latent_knn.nc and its outputs
      redirected to deja/data/ -- the correction math is untouched.

Cost note: phase "select" downloads ~K_POOL decoded-latent files from S3
(each 10.12MB) to this Mac, outside ap-southeast-2. At the default
WINDOW_DAYS=5 that's up to 19 years x 11 days x 4 timesteps/day = 836
candidates, ~8.3GB (~$0.75 of cross-region/internet egress at AWS's
$0.09/GB rate). Raise WINDOW_DAYS for a more thorough search at
proportionally higher cost, or move the search step to an EC2 instance in
ap-southeast-2 (no egress there) and copy back just the small
deja/data/selected_analogues.json it produces.

Run:
    conda run -n cra5      python3 -I modules/enkf.py select
    conda run -n graphcast python3 -I modules/enkf.py enkf
"""
import argparse
import json
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import xarray as xr

DEJA_ROOT = "/Users/pinak/Documents/Github/deja"
DEJA_DATA_DIR = f"{DEJA_ROOT}/data"

# Read-only external dependencies (sibling project) -- never written to.
GRAPHCAST_ROOT = "/Users/pinak/Documents/graphcast"
GRAPHCAST_DATA_DIR = f"{GRAPHCAST_ROOT}/data"
CRA5_CODE_ROOT = "/Users/pinak/Documents/weather-latents/CRA5"  # the cra5 package's code only; no raw data read from here

TARGET_T0 = "2022-06-15T06:00:00"  # same reference time as enkf_single_check.py's case
# Same 19 years enkf_single_check.py used, excludes 2022 (the target year). This was
# originally also the set of years with local raw .bin files; now that reconstruction
# reads decoded latents from S3 instead, that constraint no longer applies -- widen this
# to the full 1979-2023 archive (minus 2022) for a less arbitrarily-restricted search.
ANALOGUE_YEARS = list(range(1979, 1989)) + list(range(2013, 2022))
WINDOW_DAYS = 5  # +-N days around the target's calendar date, searched in each analogue year
K = 19  # how many nearest analogues to keep (matches the original experiment's count)

ANALOGUES_OUT_NC = f"{DEJA_DATA_DIR}/analogues_latent_knn.nc"
SELECTED_JSON = f"{DEJA_DATA_DIR}/selected_analogues.json"
OUT_NC = f"{DEJA_DATA_DIR}/graphcast_small_prediction_enkf_latent.nc"
RESULTS_JSON = f"{DEJA_DATA_DIR}/enkf_latent_results.json"


def _candidate_pool():
    """Every 6-hourly timestamp within +-WINDOW_DAYS days of TARGET_T0's
    calendar date, across ANALOGUE_YEARS."""
    target_dt = datetime.fromisoformat(TARGET_T0)
    candidates = []
    for year in ANALOGUE_YEARS:
        try:
            center = target_dt.replace(year=year)
        except ValueError:
            # TARGET_T0 is Feb 29 and `year` isn't a leap year -- shift a day.
            center = target_dt.replace(year=year, day=28)
        for day_offset in range(-WINDOW_DAYS, WINDOW_DAYS + 1):
            day = center + timedelta(days=day_offset)
            for hour in (0, 6, 12, 18):
                ts = day.replace(hour=hour, minute=0, second=0)
                candidates.append(ts.strftime("%Y-%m-%dT%H:%M:%S"))
    return sorted(set(candidates))


def select_analogues():
    """Phase 'select': rank `_candidate_pool()` by latent L2 distance to
    TARGET_T0 and keep the K closest as this run's analogues."""
    sys.path.insert(0, DEJA_ROOT)
    from modules.analogue_search import find_k_nearest_analogues

    pool = _candidate_pool()
    print(f"Candidate pool: {len(pool)} timestamps across {len(ANALOGUE_YEARS)} years "
          f"(+-{WINDOW_DAYS}d around {TARGET_T0[5:10]})")

    results = find_k_nearest_analogues(
        query_timestamp=TARGET_T0,
        k=K,
        candidate_timestamps=pool,
        region=None,  # compare the full global latent, not a regional crop
        exclude_self=True,
        use_anomalies=False,  # climatology (load_climatology) isn't built yet
    )
    print(f"\nSelected {len(results)} analogues (closest first):")
    for ts, dist in results:
        print(f"  {ts}   dist={dist:.4f}")

    with open(SELECTED_JSON, "w") as f:
        json.dump([dict(timestamp=ts, distance=dist) for ts, dist in results], f, indent=2)
    print(f"\nSaved selection -> {SELECTED_JSON}")

    decode_selected_analogues([ts for ts, _ in results])


def decode_selected_analogues(timestamps):
    """Reconstruct each selected t0's 3-step window (t-6h, t0, t+6h) to
    physical GraphCast-schema fields from the already-decoded S3 latents
    (no raw .bin files, no entropy-decoding -- see module docstring) and
    save in the same schema as graphcast's own analogues.nc (reuses
    build_analogues.py's pure regrid helper, read-only import -- nothing
    in graphcast/ is modified)."""
    sys.path.insert(0, CRA5_CODE_ROOT)
    sys.path.insert(0, GRAPHCAST_ROOT)
    sys.path.insert(0, DEJA_ROOT)
    import torch
    from cra5.api import cra5_api
    from build_analogues import LEVEL_VAR_MAP, LEVELS, SAMPLE_NC, SURFACE_VAR_MAP, regrid_to_1deg
    from modules.analogue_search import _load_latent
    import boto3

    print("\nLoading CRA5 VAEformer decoder (decoder network only, no raw-data access needed) ...")
    api = cra5_api(device="cpu")
    s3 = boto3.client("s3")

    def reconstruct_physical(ts):
        """S3 latent (256, 72, 144) -> physical fields (268, 721, 1440),
        i.e. the remaining half of decode_from_bin(..., 'de_normalized')
        that doesn't need the raw .bin file."""
        latent = _load_latent(s3, ts)  # (256, 72, 144) float32, already decoded on AWS
        y_hat = torch.from_numpy(latent).unsqueeze(0).to(api.device)  # add back the batch dim
        with torch.no_grad():
            x_hat = api.latent_to_reconstruction(y_hat)
            x_hat = api.de_normalization(x_hat.squeeze(0))
        return x_hat.cpu().numpy()

    sample = xr.load_dataset(SAMPLE_NC, decode_timedelta=True)
    land_sea_mask = sample["land_sea_mask"].values.astype(np.float32)
    geopotential_at_surface = sample["geopotential_at_surface"].values.astype(np.float32)
    lat = sample["lat"].values.astype(np.float32)
    lon = sample["lon"].values.astype(np.float32)

    n_a, n_t = len(timestamps), 3
    level_data = {v: np.empty((n_a, n_t, len(LEVELS), 181, 360), dtype=np.float32) for v in LEVEL_VAR_MAP}
    surface_data = {v: np.empty((n_a, n_t, 181, 360), dtype=np.float32) for v in SURFACE_VAR_MAP}
    tp06 = np.empty((n_a, n_t, 181, 360), dtype=np.float32)
    datetimes = np.empty((n_a, n_t), dtype="datetime64[ns]")

    for ai, t0_ts in enumerate(timestamps):
        t0_dt = datetime.fromisoformat(t0_ts)
        window = [t0_dt - timedelta(hours=6), t0_dt, t0_dt + timedelta(hours=6)]
        print(f"\n=== Analogue {ai} (t0={t0_ts}) ===")
        for ti, dt in enumerate(window):
            ts = dt.strftime("%Y-%m-%dT%H:%M:%S")
            print(f"  Reconstructing {ts} from its S3 latent ...")
            x = reconstruct_physical(ts)
            for gc_name, cra5_prefix in LEVEL_VAR_MAP.items():
                for li, lvl in enumerate(LEVELS):
                    ch = api.vname_to_channels[f"{cra5_prefix}_{lvl}"]
                    level_data[gc_name][ai, ti, li] = regrid_to_1deg(x[ch])
            for gc_name, cra5_name in SURFACE_VAR_MAP.items():
                ch = api.vname_to_channels[cra5_name]
                surface_data[gc_name][ai, ti] = regrid_to_1deg(x[ch])
            ch_tp = api.vname_to_channels["tp"]
            tp_mm = regrid_to_1deg(x[ch_tp])
            tp06[ai, ti] = np.clip(tp_mm, 0, None) * 6.0 / 1000.0
            datetimes[ai, ti] = np.datetime64(pd.Timestamp(ts))

    time_deltas = np.array([np.timedelta64(0, "h"), np.timedelta64(6, "h"), np.timedelta64(12, "h")])

    data_vars = {
        "geopotential_at_surface": (("lat", "lon"), geopotential_at_surface),
        "land_sea_mask": (("lat", "lon"), land_sea_mask),
        "total_precipitation_6hr": (("analogue", "time", "lat", "lon"), tp06),
    }
    for gc_name in SURFACE_VAR_MAP:
        data_vars[gc_name] = (("analogue", "time", "lat", "lon"), surface_data[gc_name])
    for gc_name in LEVEL_VAR_MAP:
        data_vars[gc_name] = (("analogue", "time", "level", "lat", "lon"), level_data[gc_name])

    ds = xr.Dataset(
        data_vars=data_vars,
        coords={
            "lat": lat,
            "lon": lon,
            "level": np.array(LEVELS, dtype=np.int32),
            "time": time_deltas,
            "analogue": np.arange(n_a, dtype=np.int32),
            "analogue_t0": (("analogue",), np.array(timestamps)),  # the actual selected timestamp, for reference
            "datetime": (("analogue", "time"), datetimes),
        },
    )

    print(ds)
    ds.to_netcdf(ANALOGUES_OUT_NC)
    print(f"\nSaved -> {ANALOGUES_OUT_NC}  ({n_a} knn-selected analogues)")


def run_enkf():
    """Phase 'enkf': identical correction procedure to
    enkf_single_check.main() (imported read-only from graphcast/), but
    reading analogues_latent_knn.nc and writing to deja/data/ outputs."""
    sys.path.insert(0, GRAPHCAST_ROOT)
    import enkf_single_check as base

    base.ANALOGUES_NC = ANALOGUES_OUT_NC
    base.OUT_NC = OUT_NC
    base.RESULTS_JSON = RESULTS_JSON
    base.K_S = K - 1  # use the max PCA dims the K analogues can support, not enkf_single_check.py's fixed 8
    base.main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["select", "enkf"])
    args = parser.parse_args()
    if args.phase == "select":
        select_analogues()
    else:
        run_enkf()
