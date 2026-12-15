"""Default thread count of the CPU libraries (LightGBM), DEC-055.

LightGBM's OpenMP threads busy-wait for each other: on a machine with efficiency cores (Apple
silicon: 18 logical cores, 6 performance cores here) using every core made training 2.3× slower
than 4 threads, with identical predictions. The default is therefore the number of performance
cores on macOS and the CPUs available to the process elsewhere (the T4 container, the
organisers' machine). A model may still set ``num_threads`` explicitly in its YAML.

The environment variable ``LEAFWET_NUM_THREADS`` overrides the default for every CPU library
(LightGBM and CatBoost) of a process, e.g. to leave cores to a GPU job running in parallel
(DEC-058). Thread counts never change the predictions, so they are not part of a run's
configuration or identity.
"""

import os
import platform
import subprocess
from functools import cache

MACOS_PERFORMANCE_CORES = "hw.perflevel0.physicalcpu"
"""sysctl key of the number of performance cores on Apple silicon."""

SYSCTL_TIMEOUT_S = 5
"""Maximum time allowed for the sysctl call."""

MIN_THREADS = 1
"""Lower bound of the thread count."""

THREADS_ENV_VARIABLE = "LEAFWET_NUM_THREADS"
"""Environment variable overriding the thread count of the CPU libraries."""


def env_num_threads() -> int | None:
    """Thread count requested through :data:`THREADS_ENV_VARIABLE`.

    Returns:
        The positive count, or None when the variable is unset or invalid.
    """
    value = os.environ.get(THREADS_ENV_VARIABLE, "").strip()
    return int(value) if value.isdigit() and int(value) >= MIN_THREADS else None


def _macos_performance_cores() -> int | None:
    """Number of performance cores on macOS, if the system reports it.

    Returns:
        The count, or None when unavailable (Intel Macs, sandboxed calls).
    """
    try:
        output = subprocess.run(
            ["sysctl", "-n", MACOS_PERFORMANCE_CORES],
            capture_output=True,
            text=True,
            timeout=SYSCTL_TIMEOUT_S,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return int(output) if output.isdigit() and int(output) > 0 else None


@cache
def default_num_threads() -> int:
    """Threads to give LightGBM when the model config does not set ``num_threads``.

    Returns:
        ``LEAFWET_NUM_THREADS`` if set; else performance cores on macOS; otherwise the CPUs
        usable by this process.
    """
    requested = env_num_threads()
    if requested is not None:
        return requested
    if platform.system() == "Darwin":
        cores = _macos_performance_cores()
        if cores is not None:
            return cores
    if hasattr(os, "sched_getaffinity"):
        return max(len(os.sched_getaffinity(0)), MIN_THREADS)
    return max(os.cpu_count() or MIN_THREADS, MIN_THREADS)
