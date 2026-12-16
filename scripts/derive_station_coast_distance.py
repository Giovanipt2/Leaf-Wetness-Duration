"""Derive fixed station-to-coast distances from Natural Earth 10m coastline data.

This utility uses only the Python standard library. It is an offline, deterministic feature
generation step; the training and prediction code consumes the resulting small station table and
does not download or parse the coastline file at runtime.
"""

import argparse
import csv
import math
import struct
import zipfile
from pathlib import Path

EARTH_RADIUS_KM = 6371.0088
SEARCH_RADIUS_DEGREES = 5.0


def read_lines(path: Path) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Read polyline segments from a Natural Earth ESRI Shapefile."""
    raw = path.read_bytes()
    segments = []
    offset = 100
    while offset < len(raw):
        _, content_words = struct.unpack_from(">2i", raw, offset)
        offset += 8
        end = offset + content_words * 2
        shape_type = struct.unpack_from("<i", raw, offset)[0]
        if shape_type == 3:  # PolyLine
            part_count, point_count = struct.unpack_from("<2i", raw, offset + 36)
            parts_offset = offset + 44
            parts = list(struct.unpack_from(f"<{part_count}i", raw, parts_offset))
            points_offset = parts_offset + 4 * part_count
            points = list(
                struct.iter_unpack(
                    "<2d", raw[points_offset : points_offset + 16 * point_count]
                )
            )
            parts.append(point_count)
            for start, stop in zip(parts[:-1], parts[1:], strict=True):
                segments.extend(zip(points[start : stop - 1], points[start + 1 : stop]))
        offset = end
    if not segments:
        raise ValueError(f"no polyline features found in {path}")
    return segments


def nearest_distance_km(
    latitude: float,
    longitude: float,
    segments: list[tuple[tuple[float, float], tuple[float, float]]],
) -> float:
    """Approximate nearest great-circle distance using a local equirectangular projection."""
    cosine_latitude = math.cos(math.radians(latitude))
    nearest_squared = math.inf
    for (lon_a, lat_a), (lon_b, lat_b) in segments:
        if max(abs(lat_a - latitude), abs(lat_b - latitude)) > SEARCH_RADIUS_DEGREES:
            continue
        if max(abs(lon_a - longitude), abs(lon_b - longitude)) > SEARCH_RADIUS_DEGREES:
            continue

        ax = EARTH_RADIUS_KM * math.radians(lon_a - longitude) * cosine_latitude
        ay = EARTH_RADIUS_KM * math.radians(lat_a - latitude)
        bx = EARTH_RADIUS_KM * math.radians(lon_b - longitude) * cosine_latitude
        by = EARTH_RADIUS_KM * math.radians(lat_b - latitude)
        dx, dy = bx - ax, by - ay
        denominator = dx * dx + dy * dy
        fraction = 0.0 if denominator == 0 else max(
            0.0, min(1.0, -(ax * dx + ay * dy) / denominator)
        )
        distance_squared = (ax + fraction * dx) ** 2 + (ay + fraction * dy) ** 2
        nearest_squared = min(nearest_squared, distance_squared)

    if not math.isfinite(nearest_squared):
        raise ValueError(
            f"no coastline segment within {SEARCH_RADIUS_DEGREES} degrees of "
            f"({latitude}, {longitude})"
        )
    return math.sqrt(nearest_squared)


def stations_from_files(paths: list[Path]) -> dict[str, tuple[float, float]]:
    """Load and merge station coordinates, rejecting duplicate identifiers."""
    stations: dict[str, tuple[float, float]] = {}
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                station_id = str(row["station_id"])
                coordinates = (float(row["latitude"]), float(row["longitude"]))
                previous = stations.get(station_id)
                if previous is not None and previous != coordinates:
                    raise ValueError(f"conflicting coordinates for station_id {station_id}")
                stations[station_id] = coordinates
    if not stations:
        raise ValueError("no stations found")
    return stations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coastline", type=Path, required=True, help="Natural Earth .zip or .shp")
    parser.add_argument("--stations", type=Path, nargs="+", required=True, help="station CSVs")
    parser.add_argument("--output", type=Path, required=True, help="output CSV path")
    args = parser.parse_args()

    if args.coastline.suffix.lower() == ".zip":
        with zipfile.ZipFile(args.coastline) as archive:
            shp_name = next(name for name in archive.namelist() if name.endswith(".shp"))
            shp_path = args.output.with_suffix(".coastline.tmp.shp")
            shp_path.write_bytes(archive.read(shp_name))
        try:
            segments = read_lines(shp_path)
        finally:
            shp_path.unlink(missing_ok=True)
    else:
        segments = read_lines(args.coastline)

    stations = stations_from_files(args.stations)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("station_id", "distance_to_coast_km"))
        for station_id, (latitude, longitude) in sorted(stations.items()):
            distance = nearest_distance_km(latitude, longitude, segments)
            writer.writerow((station_id, f"{distance:.2f}"))


if __name__ == "__main__":
    main()
