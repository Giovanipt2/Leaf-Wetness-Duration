"""Derive the climate type of every training station and write ``configs/stations_climate.yaml``.

The subject gives the climate type (Joly et al., 2010) of the 14 test stations only. The folds
and the climate-balanced metric also need the type of the 39 training stations, so this script
reads it from the typology raster published with the article (DEC-021):

* source: annex "TYPO" of Joly et al. (2010), Cybergeo 501, https://doi.org/10.4000/cybergeo.23155;
  file ``typologie_des_climats_francais.zip`` (250 m ASCII grid, Lambert II étendu, EPSG:27572);
* method: the raster cell at the station's coordinates (WGS84 → EPSG:27572). If that cell is
  empty (coastal station falling on the sea), the majority type of the 5×5 cells around it is
  used. Stations outside the raster (overseas, Corsica) are "outside" the typology;
* check: the same lookup applied to the 14 test stations reproduces the subject's types for
  13 of them (Montreuil-Bellay lies on the border between types 3 and 4).

Note: the grid header's ``yllcorner`` is in fact the *top* edge of the grid (the data rows only
fit France that way), so rows are counted downward from it.

Usage (pyproj is needed only by this one-off script, so it is not a project dependency)::

    uv run --with pyproj==3.8.0 python scripts/derive_station_climate.py

The raster is downloaded once into ``data/external/joly2010/`` (git-ignored) and checked against
its SHA-256. The output file is generated: never edit it by hand.
"""

import argparse
import hashlib
import io
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from pyproj import Transformer

RASTER_URL = "https://journals.openedition.org/cybergeo/26885?file=1"
"""Download URL of the typology raster (annex of the article)."""

RASTER_SHA256 = "10ca74e0e246fbedc3ceeee613ce095ade77a2578f9384a4aa961eaee24f7d3b"
"""SHA-256 of ``typologie_des_climats_francais.zip`` (file dated 2015-06-17)."""

RASTER_FILE = Path("data/external/joly2010/typologie_des_climats_francais.zip")
"""Local copy of the raster archive (git-ignored)."""

TRAIN_STATIONS = Path("data/raw/train/stations.csv")
"""Training stations (id, name, altitude, longitude, latitude)."""

TEST_STATIONS = Path("data/raw/test/stations.csv")
"""Station metadata of the test folder, used only to check the lookup on the 14 test stations."""

OUTPUT = Path("configs/stations_climate.yaml")
"""Generated mapping station → climate type."""

SOURCE_CRS = "EPSG:4326"
"""Coordinates of ``stations.csv`` (WGS84 longitude/latitude)."""

RASTER_CRS = "EPSG:27572"
"""Lambert II étendu, the projection of the raster."""

HEADER_LINES = 6
"""Number of header lines of an ESRI ASCII grid."""

NEIGHBOURHOOD_RADIUS = 2
"""Half-size of the window used when the station cell is empty (2 → 5×5 cells)."""

SUBJECT_TEST_TYPES = {
    "39130003": 1,
    "63189002": 1,
    "68028003": 2,
    "88304005": 2,
    "61328003": 3,
    "80557001": 3,
    "35240002": 4,
    "49215002": 4,
    "29179002": 5,
    "17353002": 5,
    "31035002": 7,
    "24340001": 7,
    "84007004": 8,
    "11170004": 8,
}
"""Climate types of the test stations given by the subject (Figure 1)."""


def ensure_raster(path: Path) -> Path:
    """Download the raster archive if needed and check its hash.

    Args:
        path: Local archive path.

    Returns:
        The archive path.

    Raises:
        RuntimeError: If the file does not have the expected SHA-256.
    """
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(RASTER_URL) as response:  # noqa: S310 - fixed https URL
            path.write_bytes(response.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != RASTER_SHA256:
        raise RuntimeError(f"{path}: unexpected SHA-256 {digest} (expected {RASTER_SHA256})")
    return path


def read_grid(archive: Path) -> tuple[np.ndarray, dict[str, float]]:
    """Read the single ASCII grid of the archive.

    Args:
        archive: Raster archive.

    Returns:
        The grid (rows from north to south) and its header values (lower-case keys).
    """
    with zipfile.ZipFile(archive) as bundle:
        (member,) = [name for name in bundle.namelist() if name.lower().endswith(".asc")]
        text = io.TextIOWrapper(bundle.open(member), encoding="ascii")
        header = {}
        for _ in range(HEADER_LINES):
            key, value = text.readline().split()
            header[key.lower()] = float(value)
        grid = np.loadtxt(text, dtype=np.int16)
    return grid, header


def lookup_type(
    grid: np.ndarray, header: dict[str, float], transformer: Transformer, lon: float, lat: float
) -> tuple[int | None, str]:
    """Climate type at a point.

    Args:
        grid: Raster values.
        header: Raster header.
        transformer: WGS84 → Lambert II étendu transformer.
        lon: Longitude (degrees).
        lat: Latitude (degrees).

    Returns:
        The type (None outside the typology) and the method used (``cell``,
        ``neighbourhood`` or ``outside``).
    """
    x, y = transformer.transform(lon, lat)
    cell = header["cellsize"]
    nodata = int(header["nodata_value"])
    col = int((x - header["xllcorner"]) // cell)
    row = int((header["yllcorner"] - y) // cell)  # 'yllcorner' is the top edge (see module doc)
    n_rows, n_cols = grid.shape
    if not (0 <= row < n_rows and 0 <= col < n_cols):
        return None, "outside"
    if grid[row, col] != nodata:
        return int(grid[row, col]), "cell"
    r = NEIGHBOURHOOD_RADIUS
    window = grid[max(row - r, 0) : row + r + 1, max(col - r, 0) : col + r + 1].ravel()
    counts = Counter(int(value) for value in window if value != nodata)
    if not counts:
        return None, "outside"
    return counts.most_common(1)[0][0], "neighbourhood"


def main() -> None:
    """Generate the station climate file and print the check on the test stations."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raster", type=Path, default=RASTER_FILE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    grid, header = read_grid(ensure_raster(args.raster))
    transformer = Transformer.from_crs(SOURCE_CRS, RASTER_CRS, always_xy=True)

    test = pd.read_csv(TEST_STATIONS, dtype={"station_id": str})
    test = test[test["station_id"].isin(SUBJECT_TEST_TYPES)]
    mismatches = []
    for row in test.itertuples():
        found, _ = lookup_type(grid, header, transformer, row.longitude, row.latitude)
        if found != SUBJECT_TEST_TYPES[row.station_id]:
            mismatches.append(
                f"{row.name}: raster {found}, subject {SUBJECT_TEST_TYPES[row.station_id]}"
            )
    matched = len(SUBJECT_TEST_TYPES) - len(mismatches)
    print(f"check on test stations: {matched}/{len(SUBJECT_TEST_TYPES)} match the subject")

    train = pd.read_csv(TRAIN_STATIONS, dtype={"station_id": str})
    stations = {}
    for row in train.sort_values("station_id").itertuples():
        climate, method = lookup_type(grid, header, transformer, row.longitude, row.latitude)
        stations[row.station_id] = {"name": row.name, "climate_type": climate, "method": method}

    payload = {
        "source": {
            "reference": (
                "Joly D. et al. (2010), Les types de climats en France, une construction "
                "spatiale, Cybergeo 501, https://doi.org/10.4000/cybergeo.23155"
            ),
            "file": f"{RASTER_URL} (typologie_des_climats_francais.zip, sha256 {RASTER_SHA256})",
            "method": (
                "raster cell (250 m, EPSG:27572) at the station coordinates; empty cell -> "
                "majority of the 5x5 window; outside the raster (overseas, Corsica) -> null"
            ),
            "check": f"{matched}/{len(SUBJECT_TEST_TYPES)} test stations match the subject; "
            + ("; ".join(mismatches) or "no mismatch"),
            "generated_by": "scripts/derive_station_climate.py (do not edit by hand)",
        },
        "stations": stations,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True, width=100), encoding="utf-8"
    )
    counts = Counter(entry["climate_type"] for entry in stations.values())
    summary = sorted(counts.items(), key=lambda item: (item[0] is None, item[0] or 0))
    print(f"wrote {args.output}: {dict(summary)}")


if __name__ == "__main__":
    main()
