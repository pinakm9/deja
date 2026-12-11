"""Rollout + correct for the "universal_global"/"universal_bob" analogue
selections that modules/bob_select_universal_cached.py added to
data/bob_cyclone_analogues_era5/bob_selection_era5.json -- for whichever
cyclones actually got those keys (their day0+24h happened to already be in
the cached rollout pool; see that script's own docstring for why not every
cyclone qualifies).

This is deliberately a SEPARATE script from bob_enkf_era5.py, not an edit to
its METHODS list, for two reasons:
  - Only a subset of cyclones have universal_global_analogues/
    universal_bob_analogues (bob_enkf_era5.py's rollout()/correct() assume
    every cyclone has every method's key).
  - It must never overwrite the completed global/bob/sameday experiment's
    bob_enkf_results.json/bob_enkf_summary.json -- this writes to its own
    bob_enkf_results_universal.json/bob_enkf_summary_universal.json instead.

Unlike bob_select_universal_cached.py (zero-download, by design), THIS
script needs real network access: universal_global_analogues/
universal_bob_analogues are labeled by t0+24h (see that script's docstring),
which generally does NOT match any already-cached rollout_cache/{t0}.nc --
so most of these analogues need a fresh ERA5 fetch + fresh GraphCast-small
rollout, exactly like a brand-new cyclone's day0 would. Run the "rollout"
phase first (it skips whatever happens to already be cached) and only
proceed to "correct" once it finishes.

Run:
    python3 -u -I modules/bob_enkf_universal_cached.py rollout
    python3 -u -I modules/bob_enkf_universal_cached.py correct
"""
import argparse
import collections
import datetime
import json
import os
import sys
import time

import numpy as np
import xarray as xr

DEJA_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, DEJA_ROOT)

from modules import bob_enkf_era5 as base  # noqa: E402

METHODS_UNIVERSAL = [("universal_global", "universal_global_analogues"),
                      ("universal_bob", "universal_bob_analogues")]

RESULTS_JSON_UNIVERSAL = os.path.join(base.ENKF_DIR, "bob_enkf_results_universal.json")
SUMMARY_JSON_UNIVERSAL = os.path.join(base.ENKF_DIR, "bob_enkf_summary_universal.json")


def _eligible_selection() -> dict:
    """Only the cyclones that have BOTH universal_* keys -- everything else
    was skipped by bob_select_universal_cached.py and has nothing to roll
    out or correct here."""
    with open(base.SELECTION_JSON) as f:
        selection = json.load(f)
    return {name: e for name, e in selection.items()
            if all(key in e for _, key in METHODS_UNIVERSAL)}


def _timestamps_needed(selection: dict) -> list:
    ts = set()
    for e in selection.values():
        ts.add(e["day0"])
        for _, key in METHODS_UNIVERSAL:
            ts.update(e[key])
    return sorted(ts)


def do_rollout(max_timestamps=None):
    selection = _eligible_selection()
    print(f"{len(selection)} eligible cyclone(s): {sorted(selection)}")
    timestamps = _timestamps_needed(selection)
    print(f"{len(timestamps)} distinct timestamps needed (day0 + universal_global + universal_bob)")
    base.rollout(timestamps=timestamps, max_timestamps=max_timestamps)


def correct():
    """Same LOO-ridge correction math as bob_enkf_era5.correct(), scoped to
    METHODS_UNIVERSAL and the eligible cyclones only. Writes to its own
    RESULTS_JSON_UNIVERSAL/SUMMARY_JSON_UNIVERSAL -- never touches the
    original bob_enkf_results.json/bob_enkf_summary.json."""
    selection = _eligible_selection()
    names = sorted(selection)
    diffs_stddev_by_level = xr.load_dataset(
        os.path.join(base.GRAPHCAST_CACHE_DIR, "diffs_stddev_by_level.nc")).compute()

    MAX_ROLLOUT_CACHE = 200
    cache = collections.OrderedDict()

    def load_rollout(ts):
        if ts in cache:
            cache.move_to_end(ts)
            return cache[ts]
        nc_path = f"{base.ROLLOUT_CACHE_DIR}/{ts}.nc"
        embed_path = f"{base.ROLLOUT_CACHE_DIR}/{ts}_embed.npy"
        if not os.path.exists(nc_path) or not os.path.exists(embed_path):
            raise FileNotFoundError(
                f"{ts} has not been rolled out yet -- run "
                f"'bob_enkf_universal_cached.py rollout' first (missing {nc_path})")
        cache[ts] = (xr.load_dataset(nc_path, decode_timedelta=True), np.load(embed_path))
        if len(cache) > MAX_ROLLOUT_CACHE:
            cache.popitem(last=False)
        return cache[ts]

    t_start = time.time()
    results = []
    method_seconds = {method: [] for method, _ in METHODS_UNIVERSAL}
    for i, name in enumerate(names):
        entry = selection[name]
        ds_t, embed_t = load_rollout(entry["day0"])
        schema = None
        print(f"[{i + 1}/{len(names)}] {name}")

        for method, key in METHODS_UNIVERSAL:
            t_method = time.time()
            analogue_ts = entry[key]
            error_vecs, embed_vecs = [], []
            for ts in analogue_ts:
                ds_a, embed_a = load_rollout(ts)
                diff = {v: (ds_a[f"{v}_true"].sel(**base.CORRECTION_BOX).values
                            - ds_a[f"{v}_pred"].sel(**base.CORRECTION_BOX).values) for v in base.VAR_LIST}
                if schema is None:
                    _, schema = base._flatten_vars(ds_a, base.VAR_LIST, base.CORRECTION_BOX, "true")
                error_vecs.append(np.concatenate([diff[v].reshape(-1) for v in base.VAR_LIST]))
                embed_vecs.append(embed_a)

            E = np.stack(error_vecs, axis=0)
            S_an = np.stack(embed_vecs, axis=0)
            w = base._build_weight_vector(schema, diffs_stddev_by_level)

            ehat_t, fit_info = base._loo_ridge_correct(E, S_an, embed_t, w)
            correction_vec = base._unflatten_vec(ehat_t, schema)

            raw_pred = ds_t[[f"{v}_pred" for v in base.VAR_LIST]].rename({f"{v}_pred": v for v in base.VAR_LIST})
            truth = ds_t[[f"{v}_true" for v in base.VAR_LIST]].rename({f"{v}_true": v for v in base.VAR_LIST})
            corrected = raw_pred.copy(deep=True)
            for v, shape in schema:
                sub = (raw_pred[v].sel(**base.CORRECTION_BOX).values
                       + fit_info["alpha_star"] * correction_vec[v].reshape(shape))
                corrected[v].loc[dict(**base.CORRECTION_BOX)] = sub

            rmse_table = []
            for v, shape in schema:
                true_v = truth[v].sel(**base.CORRECTION_BOX).values
                raw_v = raw_pred[v].sel(**base.CORRECTION_BOX).values
                enkf_v = corrected[v].sel(**base.CORRECTION_BOX).values
                rmse_raw = float(np.sqrt(np.nanmean((raw_v - true_v) ** 2)))
                rmse_enkf = float(np.sqrt(np.nanmean((enkf_v - true_v) ** 2)))
                pct = 100 * (rmse_enkf - rmse_raw) / rmse_raw if rmse_raw > 0 else 0.0
                rmse_table.append(dict(variable=v, rmse_raw=rmse_raw, rmse_enkf=rmse_enkf, pct_change=pct))

            results.append(dict(cyclone=name, method=method, analogue_timestamps=analogue_ts,
                                 **fit_info, rmse_table=rmse_table))
            method_seconds[method].append(time.time() - t_method)

    total_elapsed = time.time() - t_start
    os.makedirs(base.ENKF_DIR, exist_ok=True)
    with open(RESULTS_JSON_UNIVERSAL, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved per-cyclone-per-method results -> {RESULTS_JSON_UNIVERSAL} ({total_elapsed:.1f}s)")

    summarize(results)


def summarize(results=None):
    if results is None:
        with open(RESULTS_JSON_UNIVERSAL) as f:
            results = json.load(f)

    summary = {}
    for method, _ in METHODS_UNIVERSAL:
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

    with open(SUMMARY_JSON_UNIVERSAL, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary -> {SUMMARY_JSON_UNIVERSAL}")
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
    parser.add_argument("--max-timestamps", type=int, default=None,
                         help="rollout only: cap how many distinct timestamps this call processes")
    args = parser.parse_args()

    if args.phase == "rollout":
        do_rollout(max_timestamps=args.max_timestamps)
    elif args.phase == "correct":
        correct()
    elif args.phase == "summarize":
        summarize()
