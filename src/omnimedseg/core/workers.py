"""How many parallel workers the converters use.

Converters process several images or volumes at once, and each worker holds its data in memory.
One worker per CPU core runs out of memory on large CT/MRI datasets, so the default is limited
by memory as well as by cores. It uses the memory that is free when the workers start (on Linux,
MemAvailable), not the total: on a desktop, other programs often hold a third of it or more.

Order of precedence:
  1. ``set_workers(n)`` (the ``--workers`` command-line option)
  2. the ``OMNIMEDSEG_WORKERS`` environment variable
  3. min(CPU cores, free memory / GB_PER_WORKER), at least 1
"""

import os
from typing import Optional

ENV_VAR = "OMNIMEDSEG_WORKERS"

# Rough peak memory of one worker converting a large CT volume (image + labels, as float arrays).
GB_PER_WORKER = 4

_workers: Optional[int] = None


def set_workers(n: Optional[int]) -> None:
    """Fix the number of workers (None restores the default)."""
    global _workers
    if n is not None and n < 1:
        raise ValueError(f"number of workers must be at least 1, got {n}")
    _workers = n


def _total_memory_gb() -> Optional[float]:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3
    except (AttributeError, ValueError, OSError):
        return None


def _available_memory_gb() -> Optional[float]:
    """Memory free for new work (Linux MemAvailable); total memory where that is not known."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024 ** 2  # kB
    except (OSError, ValueError, IndexError):
        pass
    return _total_memory_gb()


def default_workers() -> int:
    cpus = os.cpu_count() or 1
    mem = _available_memory_gb()
    if mem is None:
        return cpus
    return max(1, min(cpus, int(mem // GB_PER_WORKER)))


def worker_count() -> int:
    """Number of parallel workers converters should use."""
    if _workers is not None:
        return _workers
    env = os.environ.get(ENV_VAR)
    if env:
        try:
            n = int(env)
        except ValueError:
            raise ValueError(f"{ENV_VAR} must be a whole number, got {env!r}") from None
        if n < 1:
            raise ValueError(f"{ENV_VAR} must be at least 1, got {n}")
        return n
    return default_workers()
