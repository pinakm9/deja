"""Lightweight decorator + helpers for recording wall time, memory and
hardware context around era5_source.py / analogue_search.py's I/O-heavy
calls (fetch_fields_concurrent, prefetch_candidates,
find_k_nearest_analogues, benchmark, ...).

Why hardware matters as much as the number: this project's dev-Mac vs.
Colab measurements already differ by ~35-70x for the same call (see
era5_source.py's module docstring) -- a time/memory number quoted without
which machine it came from is close to meaningless for this codebase.
Every record here carries hardware_info() alongside the measurement so
that comparison stays possible later, instead of relying on prose/chat
history to remember which number came from where.

Memory uses psutil (process RSS) when available -- Colab ships it
preinstalled -- falling back to the stdlib `resource` module (POSIX only:
fine for Colab/Mac/Linux, not Windows) when psutil isn't installed.
"""
import functools
import os
import platform
import time
from typing import Any, Callable, Dict, List, Optional, TypeVar

try:
    import psutil

    _HAVE_PSUTIL = True
except ImportError:
    import resource

    _HAVE_PSUTIL = False

F = TypeVar("F", bound=Callable[..., Any])

# Every log_usage()-decorated call appends one record here, in call order.
# Inspect/clear this directly (e.g. `profiling.USAGE_LOG.clear()`) when
# comparing a fresh batch of calls against an earlier one.
USAGE_LOG: List[Dict[str, Any]] = []

_hw_info_cache: Optional[Dict[str, Any]] = None


def hardware_info() -> Dict[str, Any]:
    """Static facts about the machine/process this is running in, cached
    after the first call (these don't change mid-process). `on_colab` is
    detected via the `COLAB_RELEASE_TAG` env var Colab sets on every
    runtime -- no network call or `google.colab` import needed."""
    global _hw_info_cache
    if _hw_info_cache is not None:
        return _hw_info_cache
    info: Dict[str, Any] = {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "on_colab": "COLAB_RELEASE_TAG" in os.environ,
        "total_ram_gb": round(psutil.virtual_memory().total / 1024**3, 1) if _HAVE_PSUTIL else None,
    }
    _hw_info_cache = info
    return info


def _rss_mb() -> Optional[float]:
    """Current process resident set size, in MB. None if neither psutil nor
    the stdlib `resource` module can report it on this platform."""
    if _HAVE_PSUTIL:
        return psutil.Process(os.getpid()).memory_info().rss / 1024**2
    try:
        ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # ru_maxrss is KB on Linux, bytes on macOS -- normalize by platform.
        return ru_maxrss / 1024 if platform.system() == "Linux" else ru_maxrss / 1024**2
    except Exception:
        return None


def log_usage(func: Optional[F] = None, *, label: Optional[str] = None, verbose: bool = True) -> Any:
    """Decorator: records wall time, process RSS before/after, and this
    machine's hardware_info() for every call, appending one record to
    USAGE_LOG and (if verbose) printing a one-line summary. Works both as
    `@log_usage` and `@log_usage(label=..., verbose=...)`.

    Put this on a function whose cost is worth tracking *across
    environments* -- fetch_fields_concurrent, prefetch_candidates,
    find_k_nearest_analogues, benchmark -- not on something called in a
    tight per-item loop (e.g. fetch_field_cached), which would just produce
    one noisy print per item instead of one meaningful one per batch.

    Memory is this *process's* RSS before/after the call, not memory
    attributable only to it -- concurrent work elsewhere in the same
    process (e.g. another thread's fetch) shows up in the delta too. Treat
    it as a coarse signal (did this call grow the process by tens of MB or
    by gigabytes), not a precise per-call allocation profile.
    """

    def decorator(f: F) -> F:
        name = label or f.__name__

        @functools.wraps(f)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            rss_before = _rss_mb()
            t0 = time.time()
            result = f(*args, **kwargs)
            elapsed = time.time() - t0
            rss_after = _rss_mb()
            rss_delta = rss_after - rss_before if (rss_before is not None and rss_after is not None) else None
            record = {
                "name": name,
                "elapsed_s": elapsed,
                "rss_before_mb": rss_before,
                "rss_after_mb": rss_after,
                "rss_delta_mb": rss_delta,
                "hardware": hardware_info(),
            }
            USAGE_LOG.append(record)
            if verbose:
                delta_str = f"{rss_delta:+.1f}MB" if rss_delta is not None else "n/a"
                after_str = f"{rss_after:.0f}MB" if rss_after is not None else "n/a"
                hw = record["hardware"]
                where = "Colab" if hw["on_colab"] else hw["platform"]
                print(f"[usage] {name}: {elapsed:.3f}s  RSS {delta_str} (now {after_str})  [{where}]")
            return result

        return wrapper  # type: ignore[return-value]

    if func is not None:
        return decorator(func)
    return decorator
