"""Adds a 4th analogue-selection method, "universal", to each of the 20
Bay-of-Bengal cyclones already in data/bob_cyclone_analogues_era5/
bob_selection_era5.json (produced by bob_select_era5.py's "global"/"bob"/
"sameday" methods).

Same k=K_ANALOGUES, same Euclidean-distance-on-anomalies search as "global"
(region=None -- this isolates exactly one change: removing the +-WINDOW_DAYS
restriction bob_select_era5.py's "global"/"bob" both impose, nothing else).
The candidate pool is every day of every other archive year (ARCHIVE_YEAR_MIN
..ARCHIVE_YEAR_MAX, same range "global"/"bob" already use), not just the +-5
days around each cyclone's own calendar anniversary.

Cost control: a literal "every synoptic hour, every day, every year" pool
is ~45 years * 365 days * 4 hours = ~65,700 timestamps -- at the measured
Colab fetch rate (era5_source.MEASURED_CONCURRENT_SECONDS_PER_FETCH) and
6 ANALOGUE_FEATURES, that's ~14.8 hours just to prefetch, before even
starting rollout/correct. HOURS_PER_DAY below defaults to 1 (noon UTC only)
to cut that ~4x, to ~16,425 timestamps / ~3.7 hours -- this does NOT narrow
which *days* are searched (every single day of every year is still in the
pool, which is the whole point of this experiment), it only coarsens which
*hour* of each day is a candidate. Pass --hours-per-day 4 for the literal
no-shortcuts version if you have the Colab time to spare.

Efficiency note this script relies on: unlike bob_select_era5.py (where
each cyclone's +-5-day window is centered on ITS OWN day0, so the 20
cyclones' candidate pools barely overlap), here every cyclone searches the
exact same shared pool (nobody's search is "centered" on anything anymore --
there is no window). So the pool is prefetched ONCE up front
(analogue_search.prefetch_candidates), not once per cyclone; every
find_k_nearest_analogues() call after that only reads the already-warm
on-disk cache (era5_source.DEFAULT_CACHE_DIR), fast regardless of pool size.

Writes universal_analogues/universal_distances into the EXISTING
bob_selection_era5.json in place (day0/global/bob/sameday keys untouched).
Incremental per-cyclone save -- a killed/interrupted run resumes from
whatever's already there. Does NOT touch bob_enkf_era5.py's METHODS list
(add ("universal", "universal_analogues") there yourself once this has run,
then rollout()/correct() will pick the new method up automatically).

Run:
    python3 -I modules/bob_select_universal_era5.py estimate
    python3 -I modules/bob_select_universal_era5.py run [--hours-per-day H]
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
from modules.bob_select_era5 import (  # noqa: E402
    ARCHIVE_YEAR_MIN, ARCHIVE_YEAR_MAX, K_ANALOGUES, OUT_SELECTION_JSON,
)

HOURS_PER_DAY = 1  # see module docstring's cost note; 1 = noon UTC only
OUT_TIMING_JSON = os.path.join(DEJA_ROOT, "data", "bob_cyclone_analogues_era5",
                                "bob_select_universal_era5_timing.json")


def _shared_pool(years, hours_per_day: int = HOURS_PER_DAY) -> list:
    """Every day of every year in `years`, at `hours_per_day` evenly-spaced
    synoptic hours (1 -> noon only; 2 -> 00/12; 4 -> 00/06/12/18)."""
    step = 24 // hours_per_day
    hours = list(range(12 % 24, 24, step)) if hours_per_day == 1 else list(range(0, 24, step))
    out = []
    for year in years:
        d = datetime.date(year, 1, 1)
        end = datetime.date(year, 12, 31)
        while d <= end:
            for hour in hours:
                out.append(datetime.datetime(d.year, d.month, d.day, hour).strftime("%Y-%m-%dT%H:%M:%S"))
            d += datetime.timedelta(days=1)
    return sorted(set(out))


def estimate_cost(hours_per_day: int = HOURS_PER_DAY,
                   seconds_per_fetch: float = era5_source.MEASURED_CONCURRENT_SECONDS_PER_FETCH) -> dict:
    """Pool-size arithmetic only, no network -- see module docstring's cost note."""
    n_years = ARCHIVE_YEAR_MAX - ARCHIVE_YEAR_MIN + 1
    pool_size = n_years * 365 * hours_per_day
    fetches = pool_size * len(asearch.ANALOGUE_FEATURES)
    seconds = fetches * seconds_per_fetch
    return dict(pool_size=pool_size, fetches=fetches, seconds=seconds, hours=seconds / 3600)


def select_universal_for(day0_str: str, pool: list, k: int = K_ANALOGUES) -> dict:
    """One cyclone's universal analogues: k-NN over `pool` minus day0's own
    year (same year-exclusion bob_select_era5.py's select_one applies),
    region=None (matches "global" -- the only axis being tested here is
    removing the +-WINDOW_DAYS restriction, not the region crop "bob" uses)."""
    target_year = datetime.datetime.fromisoformat(day0_str).year
    candidates = [ts for ts in pool if datetime.datetime.fromisoformat(ts).year != target_year]
    res = asearch.find_k_nearest_analogues(day0_str, k=k, candidate_timestamps=candidates, region=None)
    return dict(universal_analogues=[ts for ts, _ in res], universal_distances=[d for _, d in res])


def run(k: int = K_ANALOGUES, hours_per_day: int = HOURS_PER_DAY):
    with open(OUT_SELECTION_JSON) as f:
        selection = json.load(f)

    years = list(range(ARCHIVE_YEAR_MIN, ARCHIVE_YEAR_MAX + 1))
    pool = _shared_pool(years, hours_per_day)
    print(f"Shared candidate pool: {len(pool)} timestamps across {len(years)} years "
          f"({hours_per_day} hour(s)/day) -- prefetching once...")
    t_prefetch = time.time()
    asearch.prefetch_candidates(pool)
    prefetch_elapsed = time.time() - t_prefetch
    print(f"Prefetch done in {prefetch_elapsed:.1f}s")

    timing = []
    t_start = time.time()
    names = list(selection.keys())
    for i, name in enumerate(names):
        entry = selection[name]
        if "universal_analogues" in entry:
            print(f"[{i + 1}/{len(names)}] {name}: already done, skipping")
            continue
        t0 = time.time()
        res = select_universal_for(entry["day0"], pool, k=k)
        entry.update(res)
        with open(OUT_SELECTION_JSON, "w") as f:
            json.dump(selection, f, indent=2)  # incremental -- survives an interruption
        elapsed = time.time() - t0
        timing.append(dict(name=name, elapsed_s=elapsed))
        print(f"[{i + 1}/{len(names)}] {name} ({entry['day0']}): {elapsed:.1f}s")

    total_elapsed = time.time() - t_start
    from modules.profiling import hardware_info
    record = dict(hours_per_day=hours_per_day, pool_size=len(pool), prefetch_elapsed_s=prefetch_elapsed,
                  n_cyclones=len(names), total_elapsed_s=total_elapsed, timing=timing,
                  hardware=hardware_info())
    prior = []
    if os.path.exists(OUT_TIMING_JSON):
        with open(OUT_TIMING_JSON) as f:
            prior = json.load(f)
    prior.append(record)
    with open(OUT_TIMING_JSON, "w") as f:
        json.dump(prior, f, indent=2)

    print(f"\nDone -- universal_analogues written for all {len(names)} cyclones in {OUT_SELECTION_JSON}")
    print("Next: add (\"universal\", \"universal_analogues\") to bob_enkf_era5.py's METHODS, "
          "then run rollout + correct as usual.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_estimate = sub.add_parser("estimate", help="pool-size arithmetic only, no network")
    p_estimate.add_argument("--hours-per-day", type=int, default=HOURS_PER_DAY)

    p_run = sub.add_parser("run", help="full (or resumed) run")
    p_run.add_argument("--hours-per-day", type=int, default=HOURS_PER_DAY)
    p_run.add_argument("--k", type=int, default=K_ANALOGUES)

    args = parser.parse_args()

    if args.cmd == "estimate":
        est = estimate_cost(hours_per_day=args.hours_per_day)
        print(json.dumps(est, indent=2))
        print(f"-> ~{est['hours']:.1f} hours one-time prefetch at the measured Colab rate")
    elif args.cmd == "run":
        run(k=args.k, hours_per_day=args.hours_per_day)
