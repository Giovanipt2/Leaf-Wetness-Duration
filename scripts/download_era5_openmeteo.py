"""Download hourly ERA5 reanalysis at the station coordinates from the Open-Meteo archive API.

External source of the ERA5 experiment (DEC-062): night cloud cover, low cloud / fog, boundary-
layer height, total column water vapour, 10 m wind, top-soil moisture, 2 m temperature and dew
point, i.e. the drivers of radiative cooling and dew that the station inputs do not measure.

* Source: Open-Meteo Historical Weather API (``https://archive-api.open-meteo.com/v1/archive``),
  model ``era5`` (ECMWF ERA5, 0.25°), licence CC BY 4.0; no account or key.
* One CSV per (station, period), saved **exactly as served** (the kit reads raw files), with a
  deterministic URL (coordinates and altitude from ``stations.csv``; mainland stations in GMT,
  which is their hourly clock; overseas stations ``97…`` in their local time, ``timezone=auto``).
* Periods: training stations over 2019–2023, 2025, then 2017–2018; the 14 test stations over
  their test years only (2024, 2026 to the last test day). 2015–2016 are left out to stay within
  the free daily quota (10,000 weighted calls; one call = 10 variables × 2 weeks of a location).
  Test-station files only ever feed ``predict``.
* Rate limits: :data:`WORKERS` parallel requests, each paced for the per-minute limit; on HTTP
  429 the script waits and retries (hourly limit), and stops on the daily limit. Re-running
  skips complete files, so the script can be resumed at any time.
* ``manifest.csv`` records the exact URL, the download time (UTC) and the row count of every file
  (for ``external_data.md``).

Usage::

    uv run python scripts/download_era5_openmeteo.py [--dry-run]
"""

import argparse
import csv
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from leafwet.data.constants import TEST_STATION_IDS
from leafwet.utils.paths import resolve_repo_path

API_URL = "https://archive-api.open-meteo.com/v1/archive"
"""Open-Meteo historical (reanalysis) endpoint."""

HOURLY_VARIABLES = (
    "temperature_2m",
    "dew_point_2m",
    "cloud_cover",
    "cloud_cover_low",
    "boundary_layer_height",
    "total_column_integrated_water_vapour",
    "wind_speed_10m",
    "soil_moisture_0_to_7cm",
)
"""Hourly ERA5 variables (at most 10, so a request costs one call per 2 weeks)."""

OUTPUT_DIR = Path("data/external/era5_openmeteo")
"""Folder of the raw files (git-ignored)."""

MANIFEST_NAME = "manifest.csv"
"""Manifest file name inside :data:`OUTPUT_DIR`."""

TRAIN_PERIODS = (
    (date(2019, 1, 1), date(2023, 12, 31)),
    (date(2025, 1, 1), date(2025, 12, 31)),
    (date(2017, 1, 1), date(2018, 12, 31)),
)
"""Periods of the training stations, in download priority order (main-metric years first)."""

TEST_PERIODS = (
    (date(2024, 1, 1), date(2024, 12, 31)),
    (date(2026, 1, 1), date(2026, 12, 7)),
)
"""Test years of the 14 test stations (prediction only)."""

DAYS_PER_CALL = 14
"""Days of one location that count as one API call."""

CALLS_PER_MINUTE = 600
"""Free per-minute limit (weighted calls)."""

PACING_MARGIN = 1.1
"""Safety factor on the pacing delay."""

MINUTE_WAIT_S = 65
"""Wait after a per-minute 429."""

HOUR_WAIT_S = 300
"""Wait between retries after an hourly 429."""

TIMEOUT_S = 120
"""HTTP timeout."""

WORKERS = 3
"""Parallel requests (3 five-year requests per ~75 s stay far below the per-minute limit)."""

MANIFEST_LOCK = threading.Lock()
"""Serialises the manifest appends of the workers."""

LOCAL_CLOCK_PREFIX = "97"
"""Station-id prefix of the overseas stations, whose hourly clock is local time."""


@dataclass(frozen=True)
class Job:
    """One file to download.

    Attributes:
        station_id: Station identifier.
        latitude: Station latitude (WGS84).
        longitude: Station longitude (WGS84).
        altitude: Station altitude (m), used for Open-Meteo's statistical downscaling.
        start: First day.
        end: Last day.
    """

    station_id: str
    latitude: float
    longitude: float
    altitude: float
    start: date
    end: date

    @property
    def file_name(self) -> str:
        """Name of the raw file."""
        return f"{self.station_id}_{self.start:%Y%m%d}_{self.end:%Y%m%d}.csv"

    @property
    def weight(self) -> float:
        """Weighted API calls of the request."""
        return ((self.end - self.start).days + 1) / DAYS_PER_CALL

    @property
    def expected_rows(self) -> int:
        """Hourly rows of a complete file."""
        return ((self.end - self.start).days + 1) * 24

    def url(self) -> str:
        """Deterministic request URL."""
        timezone = "auto" if self.station_id.startswith(LOCAL_CLOCK_PREFIX) else "GMT"
        query = {
            "latitude": f"{self.latitude:.5f}",
            "longitude": f"{self.longitude:.5f}",
            "elevation": f"{self.altitude:.0f}",
            "start_date": f"{self.start:%Y-%m-%d}",
            "end_date": f"{self.end:%Y-%m-%d}",
            "hourly": ",".join(HOURLY_VARIABLES),
            "models": "era5",
            "timezone": timezone,
            "wind_speed_unit": "ms",
            "format": "csv",
        }
        return f"{API_URL}?{urllib.parse.urlencode(query, safe=',')}"


class DailyLimitError(RuntimeError):
    """The free daily quota is exhausted."""


def _stations(path: Path) -> pd.DataFrame:
    """Read a ``stations.csv`` with string identifiers."""
    return pd.read_csv(path, dtype={"station_id": str})


def build_jobs(raw_dir: Path) -> list[Job]:
    """All files to download, in priority order.

    Args:
        raw_dir: Competition folder (``train/stations.csv``, ``test/stations.csv``).

    Returns:
        The jobs: training stations per training period, then the test stations.
    """
    train = _stations(raw_dir / "train" / "stations.csv")
    test = _stations(raw_dir / "test" / "stations.csv")
    test = test[test["station_id"].isin(TEST_STATION_IDS)]

    def jobs_of(frame: pd.DataFrame, periods: tuple[tuple[date, date], ...]) -> list[Job]:
        return [
            Job(row.station_id, row.latitude, row.longitude, row.altitude, start, end)
            for start, end in periods
            for row in frame.sort_values("station_id").itertuples()
        ]

    main, recent, early = ([period] for period in TRAIN_PERIODS)
    return (
        jobs_of(train, tuple(main))
        + jobs_of(train, tuple(recent))
        + jobs_of(test, TEST_PERIODS)
        + jobs_of(train, tuple(early))
    )


def data_rows(path: Path) -> int:
    """Hourly rows of a downloaded file (0 if it is absent or malformed).

    Args:
        path: Raw Open-Meteo CSV (metadata block, blank line, hourly table).

    Returns:
        Number of data rows of the hourly table.
    """
    if not path.exists():
        return 0
    lines = path.read_text(encoding="utf-8").splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("time,")]
    return len(lines) - starts[0] - 1 if starts else 0


def fetch(url: str) -> bytes:
    """GET a URL, waiting and retrying on the per-minute and hourly limits.

    Args:
        url: Request URL.

    Returns:
        The response body.

    Raises:
        DailyLimitError: On the daily limit.
        urllib.error.HTTPError: On any other HTTP error.
    """
    while True:
        try:
            with urllib.request.urlopen(url, timeout=TIMEOUT_S) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code != 429:
                raise
            reason = json.loads(error.read() or b"{}").get("reason", "")
            if "Daily" in reason:
                raise DailyLimitError(reason) from error
            wait = MINUTE_WAIT_S if "Minutely" in reason else HOUR_WAIT_S
            print(f"  429 ({reason!r}); waiting {wait} s", flush=True)
            time.sleep(wait)


def download(job: Job, folder: Path, manifest: Path) -> None:
    """Download one file atomically and append it to the manifest.

    Args:
        job: File to download.
        folder: Output folder.
        manifest: Manifest CSV.

    Raises:
        ValueError: If the file does not have the expected number of hourly rows.
    """
    url = job.url()
    body = fetch(url)
    partial = folder / f"{job.file_name}.part"
    partial.write_bytes(body)
    rows = data_rows(partial)
    if rows != job.expected_rows:
        raise ValueError(f"{job.file_name}: {rows} rows, expected {job.expected_rows}")
    partial.replace(folder / job.file_name)
    with MANIFEST_LOCK, manifest.open("a", newline="", encoding="utf-8") as handle:
        new = handle.tell() == 0
        writer = csv.writer(handle)
        if new:
            writer.writerow(["station_id", "start", "end", "file", "rows", "downloaded_utc", "url"])
        stamp = datetime.now(UTC).isoformat(timespec="seconds")
        writer.writerow([job.station_id, job.start, job.end, job.file_name, rows, stamp, url])


def main() -> None:
    """Download every missing file, in priority order."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", default="data/raw", help="competition folder")
    parser.add_argument("--dry-run", action="store_true", help="list the jobs and their cost")
    args = parser.parse_args()
    folder = resolve_repo_path(OUTPUT_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs(resolve_repo_path(args.raw_dir))
    todo = [job for job in jobs if data_rows(folder / job.file_name) != job.expected_rows]
    cost = sum(job.weight for job in todo)
    print(f"{len(jobs)} files, {len(todo)} to download, {cost:.0f} weighted calls", flush=True)
    if args.dry_run:
        return
    stop = threading.Event()

    def worker(job: Job) -> None:
        """Download one job unless the daily limit was reached, then pace."""
        if stop.is_set():
            return
        try:
            download(job, folder, folder / MANIFEST_NAME)
        except DailyLimitError as error:
            stop.set()
            print(f"daily limit reached ({error}); re-run tomorrow to resume", flush=True)
            return
        print(f"done {job.file_name}", flush=True)
        time.sleep(job.weight * 60 / CALLS_PER_MINUTE * PACING_MARGIN * WORKERS)

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for future in [pool.submit(worker, job) for job in todo]:
            future.result()
    print("finished", flush=True)


if __name__ == "__main__":
    main()
