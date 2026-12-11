"""Analogue-conditioned EnKF correction of GraphCast-small, fed by the
ERA5/GCS analogue selections in data/bob_cyclone_analogues_era5/ (built by
bob_select_era5.py: 20 Bay-of-Bengal cyclones x 3 analogue-selection methods
-- "global", "bob", "sameday" -- 40 analogues each).

This is the ERA5/GCS equivalent of bob_experiment.py's "decode"+"rollout"+
"correct" phases. It needs no CRA5/S3/torch decode step at all: ERA5 fields
read via modules/era5_source.py are already physical, already in GraphCast's
variable vocabulary, already on the right 1deg/181x360 grid -- "decode" simply
doesn't exist here. It also uses *real* ERA5 observations at every lead time
in the 6-step window the old pipeline needed ([-6h, 0h, 6h, 12h, 18h, 24h]
relative to each timestamp), instead of that pipeline's workaround of
repeating the t0 state at 6h/12h/18h because CRA5 only had real data at
t-6h/t0/t+24h.

Two phases:
  "rollout" -- for every distinct timestamp referenced by the selection file
      (each cyclone's day0, plus every one of its analogues across all 3
      methods): fetch its 6-step ERA5 window, run GraphCast-small's 24h
      rollout, and cache (24h-lead prediction, 24h-lead truth, t0 embedding)
      to ROLLOUT_CACHE_DIR/{ts}.nc + {ts}_embed.npy. Resumable -- skips
      whatever's already cached, so a killed/interrupted run picks back up.
      Needs jax/haiku/weathernext (see module docstring of the sibling
      bob_experiment.py for the original design this follows) and the
      GraphCast-small checkpoint + stats, fetched once from DeepMind's
      public gs://dm_graphcast bucket (no local upload needed -- see
      _ensure_graphcast_assets()).
  "correct" -- for each (cyclone, method): assemble its 40 analogues'
      cached (pred, true, embed), run the same LOO-ridge-calibrated Kalman
      correction as enkf_single_check.py/bob_experiment.py (standardize the
      embedding per variable block, PCA-reduce jointly with the target,
      leave-one-out calibrate the ridge penalty, closed-form alpha), and
      score raw/EnKF/truth RMSE per variable over CORRECTION_BOX. Pure
      numpy/xarray -- no jax needed.

Run (pilot with a few cyclones first -- see the module's cost note):
    python3 -u -I modules/bob_enkf_era5.py rollout --n 2
    python3 -u -I modules/bob_enkf_era5.py correct --n 2
    python3 -u -I modules/bob_enkf_era5.py rollout
    python3 -u -I modules/bob_enkf_era5.py correct

Cost note: "rollout" is one GraphCast-small forward pass per distinct
timestamp (heavily deduplicated across cyclones/methods already, same as
bob_experiment.py's design) -- the actual per-pass wall-clock time (and
whether Colab gives you a GPU for it) is unmeasured as of this writing;
pilot with --n 1 or --n 2 first and read the printed seconds/timestamp
average before committing to the full ~20-cyclone set.
"""
import argparse
import collections
import dataclasses
import datetime
import functools
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
import xarray as xr

DEJA_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, DEJA_ROOT)

from modules import era5_source  # noqa: E402

DATA_DIR = os.path.join(DEJA_ROOT, "data")
SELECTION_JSON = os.path.join(DATA_DIR, "bob_cyclone_analogues_era5", "bob_selection_era5.json")

ENKF_DIR = os.path.join(DATA_DIR, "bob_cyclone_enkf_era5")
ROLLOUT_CACHE_DIR = os.path.join(ENKF_DIR, "rollout_cache")
RESULTS_JSON = os.path.join(ENKF_DIR, "bob_enkf_results.json")
SUMMARY_JSON = os.path.join(ENKF_DIR, "bob_enkf_summary.json")
TIMING_JSON = os.path.join(ENKF_DIR, "bob_enkf_timing.json")

# Public, anonymous-access GCS bucket DeepMind publishes GraphCast's
# checkpoints/stats to -- fetched once per machine, cached locally, never
# committed to git (GRAPHCAST_CACHE_DIR is .gitignore'd).
GRAPHCAST_GCS_BUCKET = "dm_graphcast"
GRAPHCAST_SMALL_CKPT_NAME = ("GraphCast_small - ERA5 1979-2015 - resolution 1.0 - "
                              "pressure levels 13 - mesh 2to5 - precipitation input and output.npz")
GRAPHCAST_CACHE_DIR = os.path.join(DATA_DIR, "graphcast_checkpoint_cache")

METHODS = [("global", "global_analogues"), ("bob", "bob_analogues"), ("sameday", "sameday_analogues"),
           ("universal", "universal_analogues")]
# NOTE: "universal_analogues" must already be in every cyclone's selection
# entry before rollout()/correct() can run -- that's modules/bob_select_
# universal_era5.py's job (run it first; see its own module docstring).

# Same schema bob_experiment.py/enkf_single_check.py used.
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

EMBED_BOX = dict(lat=slice(0, 25), lon=slice(75, 100))        # tight Bay-of-Bengal storm box
CORRECTION_BOX = dict(lat=slice(-5, 30), lon=slice(65, 105))  # wider box the correction is scored over

WINDOW_HOURS = [-6, 0, 6, 12, 18, 24]  # real ERA5 at every one of these, unlike the old CRA5 pipeline


def _ensure_graphcast_assets() -> tuple:
    """Downloads (once, cached locally) GraphCast-small's checkpoint +
    normalization stats from the public gs://dm_graphcast bucket. Returns
    (ckpt_path, stats_paths_dict)."""
    import gcsfs

    os.makedirs(GRAPHCAST_CACHE_DIR, exist_ok=True)
    fs = gcsfs.GCSFileSystem(token="anon")

    ckpt_path = os.path.join(GRAPHCAST_CACHE_DIR, "GraphCast_small.npz")
    if not os.path.exists(ckpt_path):
        print(f"Downloading GraphCast-small checkpoint (~137MB, one-time) from "
              f"gs://{GRAPHCAST_GCS_BUCKET}/params/ ...")
        fs.get(f"{GRAPHCAST_GCS_BUCKET}/params/{GRAPHCAST_SMALL_CKPT_NAME}", ckpt_path)

    stats_paths = {}
    for name in ["mean_by_level", "stddev_by_level", "diffs_stddev_by_level"]:
        local = os.path.join(GRAPHCAST_CACHE_DIR, f"{name}.nc")
        if not os.path.exists(local):
            fs.get(f"{GRAPHCAST_GCS_BUCKET}/stats/{name}.nc", local)
        stats_paths[name] = local

    return ckpt_path, stats_paths


def _timestamps_for(selection: dict, n=None):
    """Every cyclone (up to the first `n`) plus the distinct timestamps
    (day0 + all 3 methods' analogues) it needs rolled out."""
    names = list(selection.keys())[:n] if n is not None else list(selection.keys())
    ts = set()
    for name in names:
        e = selection[name]
        ts.add(e["day0"])
        for _, key in METHODS:
            ts.update(e[key])
    return names, sorted(ts)


def _build_window_ds(t0_str: str) -> xr.Dataset:
    """One timestamp's full GraphCast-schema input: every VAR_LIST field at
    its real 6-step window (WINDOW_HOURS) plus the 2 static fields, in the
    (time, [level], lat, lon) layout data_utils.extract_inputs_targets_forcings
    expects. Reads through era5_source's on-disk cache -- fast if the window
    was already prefetched (see rollout()'s own prefetch pass)."""
    t0_dt = datetime.datetime.fromisoformat(t0_str)
    window_ts = [(t0_dt + datetime.timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%S") for h in WINDOW_HOURS]

    data_vars = {}
    for var in VAR_LIST:
        if var in LEVEL_VARS:
            per_level = [np.stack([era5_source.fetch_field_cached(ts, var, lvl) for ts in window_ts])
                         for lvl in LEVELS]
            data_vars[var] = (("time", "level", "lat", "lon"), np.stack(per_level, axis=1))
        else:
            data_vars[var] = (("time", "lat", "lon"),
                               np.stack([era5_source.fetch_field_cached(ts, var) for ts in window_ts]))

    data_vars["geopotential_at_surface"] = (("lat", "lon"), era5_source.fetch_field_cached(window_ts[1], "geopotential_at_surface"))
    data_vars["land_sea_mask"] = (("lat", "lon"), era5_source.fetch_field_cached(window_ts[1], "land_sea_mask"))

    lat = (np.arange(era5_source.GRID_SHAPE[0]) - 90).astype(np.float32)
    lon = np.arange(era5_source.GRID_SHAPE[1]).astype(np.float32)
    time_deltas = np.array([np.timedelta64(h, "h") for h in WINDOW_HOURS])
    datetimes = np.array([np.datetime64(pd.Timestamp(ts)) for ts in window_ts])

    return xr.Dataset(
        data_vars=data_vars,
        coords=dict(lat=lat, lon=lon, level=np.array(LEVELS, dtype=np.int32),
                    time=time_deltas, datetime=("time", datetimes)),
    )


def _prefetch_window(timestamps):
    """Warm era5_source's on-disk cache for every distinct timestamp this
    rollout batch needs, across every VAR_LIST (variable, level) pair,
    concurrently -- same rationale as analogue_search._prefetch.

    Uses fetch_levels_concurrent (one chunk read per timestamp, every
    LEVELS value at once) for LEVEL_VARS rather than one
    fetch_fields_concurrent call per level: wb13/FULL_ARCO_ERA5_PATH
    already chunk a pressure-level variable as one chunk per timestep
    covering every level, so looping fetch_fields_concurrent per level (as
    this used to) re-downloaded and re-decompressed that same chunk once
    per level -- 13x more GCS reads than necessary. See era5_source's
    fetch_levels_concurrent docstring."""
    all_window_ts = sorted({
        (datetime.datetime.fromisoformat(ts) + datetime.timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%S")
        for ts in timestamps for h in WINDOW_HOURS
    })
    for var in VAR_LIST:
        if var in LEVEL_VARS:
            era5_source.fetch_levels_concurrent(all_window_ts, var, LEVELS)
        else:
            era5_source.fetch_fields_concurrent(all_window_ts, var)
    era5_source.fetch_fields_concurrent([all_window_ts[0]], "geopotential_at_surface")
    era5_source.fetch_fields_concurrent([all_window_ts[0]], "land_sea_mask")


def embed_vector(ds_t0) -> np.ndarray:
    """All-VAR_LIST-variable embedding over EMBED_BOX at one timestamp's
    state -- same construction as bob_experiment.py's embed_vector_no_ibtracs."""
    chunks = []
    for var in VAR_LIST:
        da = ds_t0[var].sel(**EMBED_BOX)
        chunks.append(np.asarray(da.values, dtype=np.float64).reshape(-1))
    return np.concatenate(chunks)


def rollout(n=None, shard=None, max_timestamps=None, timestamps=None):
    """Phase "rollout": GraphCast-small 24h forecast + t0 embedding, cached
    per distinct timestamp. `n`: only the first n cyclones' timestamps
    (smoke test) -- note even 1 cyclone's own distinct-timestamp set (its
    day0 plus up to 40*3 analogues, deduplicated) can be 100+ timestamps, so
    for a true quick pilot pass `max_timestamps` too (e.g. 2 or 3) to time a
    handful of forward passes before committing to a whole cyclone's worth.
    `shard`: (shard_index, shard_count) to split the work across parallel
    Colab sessions/instances, same scheme as bob_experiment.py's
    decode_all/rollout_all. `timestamps`: an explicit list of timestamps to
    roll out instead of deriving them from SELECTION_JSON's METHODS --
    lets a sibling script (e.g. bob_enkf_universal_cached.py) reuse this
    function's GraphCast setup + caching for a different method/subset of
    cyclones without touching METHODS or the main selection-derived set."""
    if platform.system() == "Darwin":
        os.environ.setdefault("JAX_PLATFORMS", "mps")
    import jax
    import haiku as hk
    from weathernext.utils import autoregressive, casting, checkpoint, data_utils, rollout as wn_rollout
    from weathernext.utils import normalization
    from weathernext.weathernext1_graph import graphcast

    if timestamps is None:
        with open(SELECTION_JSON) as f:
            selection = json.load(f)
        _, timestamps = _timestamps_for(selection, n=n)
    if shard is not None:
        shard_index, shard_count = shard
        timestamps = [ts for i, ts in enumerate(timestamps) if i % shard_count == shard_index]
        print(f"shard {shard_index}/{shard_count}: {len(timestamps)} timestamps assigned")

    os.makedirs(ROLLOUT_CACHE_DIR, exist_ok=True)
    todo = [ts for ts in timestamps if not os.path.exists(f"{ROLLOUT_CACHE_DIR}/{ts}.nc")]
    print(f"{len(timestamps)} distinct timestamps total, {len(todo)} not yet rolled out")
    if max_timestamps is not None:
        todo = todo[:max_timestamps]
        print(f"--max-timestamps {max_timestamps}: only rolling out {len(todo)} this call")
    if not todo:
        return

    ckpt_path, stats_paths = _ensure_graphcast_assets()
    print("JAX devices:", jax.devices())
    with open(ckpt_path, "rb") as f:
        ckpt = checkpoint.load(f, graphcast.CheckPoint)
    diffs_stddev_by_level = xr.load_dataset(stats_paths["diffs_stddev_by_level"]).compute()
    mean_by_level = xr.load_dataset(stats_paths["mean_by_level"]).compute()
    stddev_by_level = xr.load_dataset(stats_paths["stddev_by_level"]).compute()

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

    print(f"Prefetching ERA5 windows for {len(todo)} timestamps ...")
    t_prefetch = time.time()
    _prefetch_window(todo)
    print(f"Prefetch done in {time.time() - t_prefetch:.1f}s")

    item_seconds = []
    t_start = time.time()
    for i, t0_str in enumerate(todo):
        t_item = time.time()
        ds_i = _build_window_ds(t0_str)
        ds_batch = ds_i.expand_dims(batch=1)
        dt_vals = ds_i["datetime"].values
        ds_batch = ds_batch.assign_coords(datetime=(("batch", "time"), dt_vals[np.newaxis, :]))

        inputs, targets, forcings = data_utils.extract_inputs_targets_forcings(
            ds_batch, target_lead_times=["6h", "12h", "18h", "24h"], **task_config_kwargs)
        true_24h = targets.isel(time=-1)
        with jax.default_device(jax.devices()[0]):
            predictions = wn_rollout.chunked_prediction(
                run_forward_fn, rng=jax.random.PRNGKey(0), inputs=inputs,
                targets_template=targets * np.nan, forcings=forcings, num_steps_per_chunk=1)
        pred_24h = predictions.isel(time=-1)

        embed = embed_vector(ds_i.isel(time=1))
        out_ds = xr.Dataset({
            **{f"{v}_pred": pred_24h[v] for v in VAR_LIST},
            **{f"{v}_true": true_24h[v] for v in VAR_LIST},
        })
        out_ds.to_netcdf(f"{ROLLOUT_CACHE_DIR}/{t0_str}.nc")
        np.save(f"{ROLLOUT_CACHE_DIR}/{t0_str}_embed.npy", embed)

        elapsed = time.time() - t_item
        item_seconds.append(elapsed)
        print(f"[{i + 1}/{len(todo)}] {t0_str}: {elapsed:.1f}s")

    total_elapsed = time.time() - t_start
    os.makedirs(ENKF_DIR, exist_ok=True)
    avg = sum(item_seconds) / len(item_seconds)
    record = dict(phase="rollout", n_items=len(todo), total_elapsed_s=total_elapsed, avg_s_per_item=avg,
                   jax_devices=[str(d) for d in jax.devices()], item_seconds=item_seconds,
                   recorded_at=datetime.datetime.utcnow().isoformat())
    prior = []
    if os.path.exists(TIMING_JSON):
        with open(TIMING_JSON) as f:
            prior = json.load(f)
    prior.append(record)
    with open(TIMING_JSON, "w") as f:
        json.dump(prior, f, indent=2)
    print(f"\n{len(todo)} newly rolled out, {total_elapsed:.1f}s total, {avg:.1f}s/timestamp average")


def _flatten_vars(ds, var_names, box, suffix):
    chunks, schema = [], []
    for v in var_names:
        arr = np.asarray(ds[f"{v}_{suffix}"].sel(**box).values, dtype=np.float64)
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
    """Inverse-variance weights (GraphCast's own residual-normalization
    stats) so every variable/level contributes comparably to the LOO loss."""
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
    """LOO-ridge-calibrated Kalman correction, identical math to
    bob_experiment.py's _loo_ridge_correct/enkf_single_check.py: standardize
    each variable block, PCA to the max dims the ensemble supports,
    leave-one-out calibrate the ridge penalty, closed-form alpha from the
    LOO predictions, apply to the target's own embedding."""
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
    k = n_analogue - 1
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


def correct(n=None):
    """Phase "correct": for each (cyclone, method) pair, assemble its 40
    cached analogues, run the LOO-ridge correction, score RMSE over
    CORRECTION_BOX. Requires every timestamp it needs to already be rolled
    out (phase "rollout") -- raises a clear error naming the first missing
    one otherwise."""
    with open(SELECTION_JSON) as f:
        selection = json.load(f)
    names, _ = _timestamps_for(selection, n=n)
    diffs_stddev_by_level = xr.load_dataset(
        os.path.join(GRAPHCAST_CACHE_DIR, "diffs_stddev_by_level.nc")).compute()

    # LRU-bounded, not a plain dict: a loaded xr.Dataset is ~40MB (6 of
    # VAR_LIST's 11 variables carry all 13 LEVELS, pred+true both), and an
    # unbounded cache kept every distinct timestamp ever loaded alive for
    # the whole run -- with 20 cyclones x 3 methods x 40 analogues drawing
    # from a pool of 2000+ distinct timestamps, that grew past the Colab
    # VM's RAM and got the process killed a few cyclones in, identically to
    # the fetch_levels_concurrent bug this mirrors. 200 entries comfortably
    # covers one cyclone's worst case (day0 + 3*40 analogues, deduplicated)
    # while bounding memory to ~8GB.
    MAX_ROLLOUT_CACHE = 200
    cache = collections.OrderedDict()

    def load_rollout(ts):
        if ts in cache:
            cache.move_to_end(ts)
            return cache[ts]
        nc_path = f"{ROLLOUT_CACHE_DIR}/{ts}.nc"
        embed_path = f"{ROLLOUT_CACHE_DIR}/{ts}_embed.npy"
        if not os.path.exists(nc_path) or not os.path.exists(embed_path):
            raise FileNotFoundError(
                f"{ts} has not been rolled out yet -- run "
                f"'bob_enkf_era5.py rollout' first (missing {nc_path})")
        cache[ts] = (xr.load_dataset(nc_path, decode_timedelta=True), np.load(embed_path))
        if len(cache) > MAX_ROLLOUT_CACHE:
            cache.popitem(last=False)
        return cache[ts]

    t_start = time.time()
    results = []
    method_seconds = {method: [] for method, _ in METHODS}
    for i, name in enumerate(names):
        entry = selection[name]
        ds_t, embed_t = load_rollout(entry["day0"])
        schema = None
        print(f"[{i + 1}/{len(names)}] {name}")

        for method, key in METHODS:
            t_method = time.time()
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
            correction_vec = _unflatten_vec(ehat_t, schema)

            raw_pred = ds_t[[f"{v}_pred" for v in VAR_LIST]].rename({f"{v}_pred": v for v in VAR_LIST})
            truth = ds_t[[f"{v}_true" for v in VAR_LIST]].rename({f"{v}_true": v for v in VAR_LIST})
            corrected = raw_pred.copy(deep=True)
            for v, shape in schema:
                sub = (raw_pred[v].sel(**CORRECTION_BOX).values
                       + fit_info["alpha_star"] * correction_vec[v].reshape(shape))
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
            method_seconds[method].append(time.time() - t_method)

    total_elapsed = time.time() - t_start
    os.makedirs(ENKF_DIR, exist_ok=True)
    with open(RESULTS_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved per-cyclone-per-method results -> {RESULTS_JSON} ({total_elapsed:.1f}s)")

    record = dict(phase="correct", n_items=len(names), total_elapsed_s=total_elapsed,
                   method_seconds=method_seconds,
                   method_avg_s=({m: (sum(s) / len(s) if s else 0.0) for m, s in method_seconds.items()}),
                   recorded_at=datetime.datetime.utcnow().isoformat())
    prior = []
    if os.path.exists(TIMING_JSON):
        with open(TIMING_JSON) as f:
            prior = json.load(f)
    prior.append(record)
    with open(TIMING_JSON, "w") as f:
        json.dump(prior, f, indent=2)
    print(f"Saved correct-phase timing -> {TIMING_JSON}")

    summarize(results)


def summarize(results=None):
    if results is None:
        with open(RESULTS_JSON) as f:
            results = json.load(f)

    summary = {}
    for method, _ in METHODS:
        per_var = {}
        alphas, lambdas = [], []
        for r in results:
            if r["method"] != method:
                continue
            alphas.append(r["alpha_star"])
            lambdas.append(r["lambda_star"])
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
        alphas, lambdas = np.array(alphas), np.array(lambdas)
        alpha_lambda = dict(
            n=len(alphas),
            alpha_star_mean=float(alphas.mean()), alpha_star_std=float(alphas.std()),
            alpha_star_min=float(alphas.min()), alpha_star_max=float(alphas.max()),
            lambda_star_mean=float(lambdas.mean()), lambda_star_std=float(lambdas.std()),
            lambda_star_min=float(lambdas.min()), lambda_star_max=float(lambdas.max()),
        ) if len(alphas) else dict(n=0)
        summary[method] = dict(per_variable=method_summary, alpha_lambda=alpha_lambda)

    with open(SUMMARY_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary -> {SUMMARY_JSON}")
    for method, method_result in summary.items():
        per_var = method_result["per_variable"]
        al = method_result["alpha_lambda"]
        print(f"\n=== {method} ===")
        if al["n"]:
            print(f"alpha*: {al['alpha_star_mean']:.3f}+-{al['alpha_star_std']:.3f} "
                  f"(range {al['alpha_star_min']:.3f}-{al['alpha_star_max']:.3f})  "
                  f"lambda*: {al['lambda_star_mean']:.3g}+-{al['lambda_star_std']:.3g} "
                  f"(range {al['lambda_star_min']:.3g}-{al['lambda_star_max']:.3g})")
        print(f"{'variable':28s} {'raw RMSE':>18s} {'EnKF RMSE':>18s} {'% change':>18s}")
        for var, s in per_var.items():
            print(f"{var:28s} {s['rmse_raw_mean']:8.4f}+-{s['rmse_raw_std']:<7.4f} "
                  f"{s['rmse_enkf_mean']:8.4f}+-{s['rmse_enkf_std']:<7.4f} "
                  f"{s['pct_change_mean']:+7.2f}+-{s['pct_change_std']:<7.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("phase", choices=["rollout", "correct", "summarize"])
    parser.add_argument("--n", type=int, default=None, help="use only the first N cyclones (smoke testing)")
    parser.add_argument("--shard", type=str, default=None,
                         help="rollout only: split the distinct-timestamp list across N parallel "
                              "sessions, each given a distinct 'i/N' (0-indexed), e.g. --shard 0/4")
    parser.add_argument("--max-timestamps", type=int, default=None,
                         help="rollout only: cap how many distinct timestamps this call processes "
                              "(smoke testing a handful of forward passes; omit for a real run)")
    args = parser.parse_args()
    shard = None
    if args.shard is not None:
        shard = tuple(int(x) for x in args.shard.split("/"))

    if args.phase == "rollout":
        rollout(n=args.n, shard=shard, max_timestamps=args.max_timestamps)
    elif args.phase == "correct":
        correct(n=args.n)
    elif args.phase == "summarize":
        summarize()
