"""Fixed facts of the competition: data source, file layout, test stations and years.

These values come from the subject (PROJECT_DEFINITION §1–2) and were checked against the
downloaded data: the 14 test stations are exactly the stations present in ``test/`` but not in
``train/``, and they are the stations of ``sample_submission.csv``.
"""

from pathlib import Path

COMPETITION_SLUG = "hackathon-2-ia-2026"
"""Kaggle competition handle used by kagglehub."""

DEFAULT_RAW_DIR = Path("data/raw")
"""Folder (relative to the repository root) where the competition files are copied."""

MANIFEST_PATH = Path("configs/data_manifest.json")
"""Committed manifest of the expected competition files (path, size, SHA-256)."""

TRAIN_SUBDIR = "train"
"""Sub-folder of the raw data with the training stations and years."""

TEST_SUBDIR = "test"
"""Sub-folder of the raw data with the inputs of every station for the test years."""

STATIONS_FILE = "stations.csv"
"""Station metadata file inside ``train/`` and ``test/``."""

DAILY_SUBDIR = "daily"
"""Folder with one daily CSV per station."""

HOURLY_SUBDIR = "hourly"
"""Folder with one hourly CSV per station."""

STATION_COLUMN = "station_id"
"""Station identifier column (kept as a string)."""

RAW_DATE_COLUMN = "date_j"
"""Day column in the raw files."""

DATE_COLUMN = "date"
"""Day column in loaded frames (``datetime64``), renamed from :data:`RAW_DATE_COLUMN`."""

HOUR_COLUMN = "heure"
"""Hour column of the hourly files: 1..24, each value covering the previous hour of the day."""

HOUR_START_COLUMN = "hour_start"
"""Start timestamp of the hour covered by a row, added by the loader (``heure`` 24 → 23:00)."""

DAILY_TARGET = "dh"
"""Daily leaf wetness duration (hours, 0–24)."""

HOURLY_TARGET = "h"
"""Hourly leaf wetness (fraction of the hour)."""

FLAGGED_COLUMN = "flagged"
"""OOF column: True for a sensor-failure or corrupted day (excluded from the clean metrics)."""

MAIN_METRIC_MIN_YEAR = 2019
"""First year of the main ranking subset: clean days of years ≥ 2019 (DEC-040)."""

TRAIN_YEARS = frozenset({2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2025})
"""Years whose data may be used for training, tuning and statistics."""

TEST_YEARS = frozenset({2024, 2026})
"""Years reserved for evaluation: their inputs only feed ``predict``."""

TEST_STATIONS: dict[str, str] = {
    "39130003": "CHAUX-DES-PRÉS",  # 1 Montagne
    "63189002": "LAQUEUILLE",  # 1 Montagne
    "68028003": "BERGHEIM",  # 2 Semi-continental
    "88304005": "MIRECOURT",  # 2 Semi-continental
    "61328003": "LE PIN-AU-HARAS",  # 3 Océanique dégradé
    "80557001": "MONS-EN-CHAUSSÉE",  # 3 Océanique dégradé
    "35240002": "LE RHEU",  # 4 Océanique altéré
    "49215002": "MONTREUIL-BELLAY",  # 4 Océanique altéré
    "29179002": "PLOUDANIEL",  # 5 Océanique franc
    "17353002": "SAINT-LAURENT-DE-LA-PRÉE",  # 5 Océanique franc
    "31035002": "AUZEVILLE-TOLOSANE",  # 7 Bassin du Sud-Ouest
    "24340001": "PRIGONRIEUX",  # 7 Bassin du Sud-Ouest
    "84007004": "AVIGNON",  # 8 Méditerranéen franc
    "11170004": "GRUISSAN",  # 8 Méditerranéen franc
}
"""The 14 test stations (id → name, climate type in comment). Never used for training."""

TEST_STATION_IDS = frozenset(TEST_STATIONS)
"""Identifiers of the 14 test stations."""
