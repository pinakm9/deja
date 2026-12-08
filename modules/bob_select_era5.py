"""Find k-nearest analogues for the 100 Bay-of-Bengal cyclone days
(data/bob_100_cyclones.json) three ways -- "global", "bob" (BoB-cropped),
"sameday" -- against the public ARCO-ERA5 archive on GCS. This is the
ERA5/GCS equivalent of bob_experiment.py's old "select" phase (which
needed boto3 + the now-deleted S3 latent archive); the physical-field k-NN
search itself lives in modules/analogue_search.py.

Only analogue *selection* happens here -- no EnKF correction, no GraphCast
rollout (bob_experiment.py's later phases). Output is saved incrementally,
one cyclone at a time, to OUT_SELECTION_JSON/OUT_TIMESTAMPS_JSON, so a
killed/interrupted run resumes from whatever's already there instead of
restarting from scratch.

Cost warning (read before a full run): the "global"/"bob" search is brute
force -- it reads every candidate in the pool, not just the k chosen. With
the defaults below (WINDOW_DAYS=5, every other archive year as a candidate
year, ~44 years), that's roughly (2*5+1)*4*44 ~= 1936 candidate timestamps
per cyclone, times 4 ANALOGUE_FEATURES = ~7744 fetches/cyclone. At the
measured Colab rate (era5_source.MEASURED_CONCURRENT_SECONDS_PER_FETCH,
~0.135s/fetch effective), that's ~17min/cyclone, ~29 hours for all 100 --
run `python3 -I modules/bob_select_era5.py pilot --n 3` first and read its
printed extrapolate-to-100 estimate before committing to a full run; shrink
WINDOW_DAYS or pass --max-years to cut cost roughly linearly if needed.

Run:
    python3 -I modules/bob_select_era5.py pilot --n 3
    python3 -I modules/bob_select_era5.py run [--n N] [--window-days D] [--max-years Y]
"""
import argparse
import datetime
import json
import os
import sys
import time

DEJA_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, DEJA_ROOT)

from modules import analogue_search as asearch  # noqa: E402
from modules import era5_source  # noqa: E402

DATA_DIR = os.path.join(DEJA_ROOT, "data")
CYCLONES_JSON = os.path.join(DATA_DIR, "bob_100_cyclones.json")
# Named for the experiment (not "bob_results"/"deja_results" -- this project
# runs several distinct BoB-cyclone experiments; a generic name would collide.
OUT_DIR = os.path.join(DATA_DIR, "bob_cyclone_analogues_era5")
OUT_SELECTION_JSON = os.path.join(OUT_DIR, "bob_selection_era5.json")
OUT_TIMESTAMPS_JSON = os.path.join(OUT_DIR, "bob_all_timestamps_era5.json")
OUT_TIMING_JSON = os.path.join(OUT_DIR, "bob_select_era5_timing.json")

# Matches bob_experiment.py's original (S3/VAEformer-latent) experiment design,
# so the two are directly comparable method-for-method, cyclone-for-cyclone.
K_ANALOGUES = 40
WINDOW_DAYS = 5
ARCHIVE_YEAR_MIN, ARCHIVE_YEAR_MAX = 1979, 2023
BOB_REGION = (15.0, 87.5, 5)  # (lat, lon, pad_cells) -- era5_source.find_k_nearest_analogues's `region` tuple


def _candidate_pool(day0_dt: datetime.datetime, years, window_days: int):
    """Every synoptic (00/06/12/18Z) timestamp within +-window_days days of
    day0_dt's calendar date, across `years` -- shared by "global" and "bob"
    (same pool; they differ only in `region`)."""
    out = []
    for year in years:
        try:
            center = day0_dt.replace(year=year)
        except ValueError:
            center = day0_dt.replace(year=year, day=28)  # Feb 29 in a non-leap year
        for day_offset in range(-window_days, window_days + 1):
            day = center + datetime.timedelta(days=day_offset)
            for hour in (0, 6, 12, 18):
                out.append(day.replace(hour=hour, minute=0, second=0).strftime("%Y-%m-%dT%H:%M:%S"))
    return sorted(set(out))


def _sameday_analogues(day0_dt: datetime.datetime, years, k: int):
    """k nearest-in-calendar-year other years, same month/day/hour as day0_dt
    -- no distance computation, just a calendar lookup."""
    nearest_years = sorted(years, key=lambda y: abs(y - day0_dt.year))[:k]
    out = []
    for year in sorted(nearest_years):
        try:
            out.append(day0_dt.replace(year=year).strftime("%Y-%m-%dT%H:%M:%S"))
        except ValueError:
            out.append(day0_dt.replace(year=year, day=28).strftime("%Y-%m-%dT%H:%M:%S"))
    return out


def estimate_cost(window_days: int = WINDOW_DAYS, max_years=None,
                   seconds_per_fetch: float = era5_source.MEASURED_CONCURRENT_SECONDS_PER_FETCH) -> dict:
    """Rough candidates-per-cyclone / seconds-per-cyclone / total-for-100
    estimate, purely from pool-size arithmetic (no network) -- see module
    docstring's cost warning."""
    n_years = (max_years if max_years is not None else ARCHIVE_YEAR_MAX - ARCHIVE_YEAR_MIN)  # one year excluded (target's own)
    candidates_per_cyclone = n_years * (2 * window_days + 1) * 4
    fetches_per_cyclone = candidates_per_cyclone * len(asearch.ANALOGUE_FEATURES)
    seconds_per_cyclone = fetches_per_cyclone * seconds_per_fetch
    return dict(
        candidates_per_cyclone=candidates_per_cyclone,
        fetches_per_cyclone=fetches_per_cyclone,
        seconds_per_cyclone=seconds_per_cyclone,
        seconds_per_100=seconds_per_cyclone * 100,
    )


def _load_existing() -> dict:
    if os.path.exists(OUT_SELECTION_JSON):
        with open(OUT_SELECTION_JSON) as f:
            return json.load(f)
    return {}


def _save(selection: dict) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT_SELECTION_JSON, "w") as f:
        json.dump(selection, f, indent=2)
    all_ts = sorted({ts for entry in selection.values()
                      for ts in [entry["day0"], *entry["global_analogues"], *entry["bob_analogues"], *entry["sameday_analogues"]]})
    with open(OUT_TIMESTAMPS_JSON, "w") as f:
        json.dump(all_ts, f, indent=2)


def select_one(cyclone: dict, k: int = K_ANALOGUES, window_days: int = WINDOW_DAYS, max_years=None) -> dict:
    """Runs all three methods for one cyclone; returns its selection entry."""
    day0_str = cyclone["day0"]
    day0_dt = datetime.datetime.fromisoformat(day0_str)
    target_year = day0_dt.year
    other_years = sorted((y for y in range(ARCHIVE_YEAR_MIN, ARCHIVE_YEAR_MAX + 1) if y != target_year),
                         key=lambda y: abs(y - target_year))
    search_years = other_years[:max_years] if max_years is not None else other_years
    sameday_years = other_years[:k]

    pool = _candidate_pool(day0_dt, search_years, window_days)

    global_res = asearch.find_k_nearest_analogues(day0_str, k=k, candidate_timestamps=pool, region=None)
    bob_res = asearch.find_k_nearest_analogues(day0_str, k=k, candidate_timestamps=pool, region=BOB_REGION)
    sameday_res = _sameday_analogues(day0_dt, sameday_years, k)

    return dict(
        day0=day0_str,
        candidate_pool_size=len(pool),
        global_analogues=[ts for ts, _ in global_res],
        global_distances=[d for _, d in global_res],
        bob_analogues=[ts for ts, _ in bob_res],
        bob_distances=[d for _, d in bob_res],
        sameday_analogues=sameday_res,
    )


def run(n=None, k=K_ANALOGUES, window_days=WINDOW_DAYS, max_years=None, label="run"):
    with open(CYCLONES_JSON) as f:
        cyclones = json.load(f)
    if n is not None:
        cyclones = cyclones[:n]

    selection = _load_existing()
    timing = []
    t_start = time.time()
    for i, c in enumerate(cyclones):
        name = f'{c["name"]}_{c["sid"]}'  # IBTrACS names repeat (many "UNNAMED"); sid disambiguates
        if name in selection:
            print(f"[{i + 1}/{len(cyclones)}] {name}: already done, skipping")
            continue
        t0 = time.time()
        entry = select_one(c, k=k, window_days=window_days, max_years=max_years)
        elapsed = time.time() - t0
        selection[name] = entry
        _save(selection)  # incremental -- survives an interruption
        timing.append(dict(name=name, elapsed_s=elapsed, candidate_pool_size=entry["candidate_pool_size"]))
        print(f"[{i + 1}/{len(cyclones)}] {name} ({c['day0']}): "
              f"{entry['candidate_pool_size']} candidates, {elapsed:.1f}s")

    total_elapsed = time.time() - t_start
    os.makedirs(OUT_DIR, exist_ok=True)
    from modules.profiling import hardware_info
    timing_record = dict(label=label, n_cyclones=len(cyclones), total_elapsed_s=total_elapsed,
                          timing=timing, hardware=hardware_info())
    prior = []
    if os.path.exists(OUT_TIMING_JSON):
        with open(OUT_TIMING_JSON) as f:
            prior = json.load(f)
    prior.append(timing_record)
    with open(OUT_TIMING_JSON, "w") as f:
        json.dump(prior, f, indent=2)

    if timing:
        avg = sum(t["elapsed_s"] for t in timing) / len(timing)
        print(f"\n{len(timing)} newly processed (of {len(cyclones)} requested), "
              f"{total_elapsed:.1f}s total, {avg:.1f}s/cyclone average")
        print(f"Extrapolated to 100 cyclones at this rate: {avg * 100 / 60:.1f} min ({avg * 100 / 3600:.2f} hours)")
    return selection


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_estimate = sub.add_parser("estimate", help="pool-size arithmetic only, no network")
    p_estimate.add_argument("--window-days", type=int, default=WINDOW_DAYS)
    p_estimate.add_argument("--max-years", type=int, default=None)

    p_pilot = sub.add_parser("pilot", help="real small-n run to measure actual rate + extrapolate")
    p_pilot.add_argument("--n", type=int, default=3)
    p_pilot.add_argument("--window-days", type=int, default=WINDOW_DAYS)
    p_pilot.add_argument("--max-years", type=int, default=None)

    p_run = sub.add_parser("run", help="full (or partial, resumable) run")
    p_run.add_argument("--n", type=int, default=None)
    p_run.add_argument("--window-days", type=int, default=WINDOW_DAYS)
    p_run.add_argument("--max-years", type=int, default=None)

    args = parser.parse_args()

    if args.cmd == "estimate":
        est = estimate_cost(window_days=args.window_days, max_years=args.max_years)
        print(json.dumps(est, indent=2))
        print(f"-> ~{est['seconds_per_100'] / 3600:.1f} hours for all 100 cyclones at the measured Colab rate")
    elif args.cmd == "pilot":
        run(n=args.n, window_days=args.window_days, max_years=args.max_years, label="pilot")
    elif args.cmd == "run":
        run(n=args.n, window_days=args.window_days, max_years=args.max_years, label="run")
