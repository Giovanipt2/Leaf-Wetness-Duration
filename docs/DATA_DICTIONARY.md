# Data dictionary

Meaning, unit and time window of every column of the competition data. Source: the Kaggle "Data"
page (descriptions and units), completed by the checks of the EDA (`notebooks/01_eda.ipynb`,
decision D-loader in `docs/EDA_FINDINGS.md`). Confidence of what the Kaggle page does not state:
**certain** (the data show it unambiguously) · **strong** (well supported, cause inferred) ·
**weak** (slight evidence) · **unknown** (cannot be tested).

The loader (`leafwet.data.loaders`) returns the values exactly as in the files (it only parses
types and adds `hour_start`); cleaning and encoding happen in later layers (D-loader).

## Files

| File | Content |
|---|---|
| `stations.csv` | `station_id`, `name`, `altitude` (m), `longitude`, `latitude` (decimal degrees) |
| `daily/<station_id>.csv` | one row per station-day |
| `hourly/<station_id>.csv` | one row per station-hour |

`train/`: the 39 training stations, years 2015–2023 and 2025, with leaf wetness. `test/`: all 53
stations (39 training + 14 test), years 2024 and 2026 (to 7 December), inputs only (`dh`, `h`
empty). Daily data were filtered by INRAE for the main outliers; **hourly data are not filtered**.

## Time conventions

- **Time reference**: **mainland and Corsica in UTC** (June global radiation starts in hour 5 and
  peaks in hour 12, solar noon in UTC; French summer time would put it in hour 14). **Overseas
  stations (97xxxxxx) in local time**: the peak is in hour 12 at Guadeloupe, where solar noon is
  ~16 h UTC, and in hour 14 at Sinnamary. All test stations are mainland.
- **Hourly rows**: `heure` = 1…24; row `heure = k` covers the interval ((k−1) h, k h] of `date_j`
  (`hour_start` = date + (k−1) h). Accumulated variables (`h`, `rr`, `rg`, `par_h`, `vt`) are
  totals over that hour; `t` and `u` are instantaneous at k:00.
- **Target day**: `dh` is the sum of the hourly `h` over the civil day (UTC on the mainland), hours 1–24
  (certain: |Σh − dh| = 0 on 90 % of complete days).
- **Windows of the daily inputs** (which 24-hour window of hourly values reproduces the daily value):

| Window | Columns | Confidence |
|---|---|---|
| civil day 0 h → 24 h | `dh`, `tm`, `um`, `ux`, `u4`, `u8`, `u9`, `vx` | certain |
| 18 h of D−1 → 18 h of D | `tn`, `i5n` | certain |
| 06 h of D → 06 h of D+1 | `rr` (Kaggle page: "cumulated 6 h–6 h") | certain |
| 06 h of D → 06 h of D+1 | `tx` | weak |
| not determined | `un`, `i5x`, `i1n`, `i1x`, `s1n`, `s1x`, `s5m`, `rg`, `par`, `etpp`, `rrx`, `v`, `gvx`, wind runs | unknown |

This is the Météo-France convention (minimum 18 h–18 h, maximum and rain 06 h–06 h). All inputs of
a test day are available in `predict`, so using a window that reaches into D+1 is not leakage; the
windows matter when daily and hourly values are combined.

## Daily columns

| Column | Unit | Description |
|---|---|---|
| `station_id`, `date_j` | | station and day (YYYY-MM-DD); `date_j` is loaded as `date` |
| **`dh`** | h | **target**: leaf wetness duration over the day (0–24) |
| `tm`, `tn`, `tx` | °C | mean, minimum, maximum air temperature under shelter |
| `um`, `un`, `ux` | % | mean, minimum, maximum relative humidity |
| `u4`, `u8`, `u9` | h | duration with humidity below 40 %, above 80 %, above 90 % |
| `rr` | mm | daily precipitation, cumulated 06 h of D → 06 h of D+1 |
| `rrx` | mm | maximum rainfall intensity |
| `rg`, `par` | J/cm² | global radiation, photosynthetically active radiation |
| `v`, `vx` | m/s | mean and maximum wind speed (at 2 m) |
| `gvx` | degrees | direction of the strongest wind (circular, 0–360) |
| `vnt`, `vnet`, `vet`, `vset`, `vst`, `vswt`, `vwt`, `vnwt` | km | daily wind run from each of the 8 directions (N, NE, E, SE, S, SW, W, NW) |
| `i1n`, `i1x` | °C | minimum, maximum air temperature at 10 cm above ground, without shelter (`i1x` up to 60 °C in full sun) |
| `i5m`, `i5n`, `i5x` | °C | mean, minimum, maximum air temperature at 50 cm above ground, without shelter |
| `s1n`, `s1x` | °C | minimum, maximum soil temperature at 10 cm depth |
| `s5m` | °C | mean soil temperature at 50 cm depth |
| `itn`, `itx`, `iun`, `iux`, `ivx`, `irrx` | h | time of day (decimal hours, 0.1 h resolution; UTC on the mainland, local time overseas) of the minimum / maximum temperature, minimum / maximum humidity, maximum wind, heaviest rainfall. **`irrx` = 0 means no rain** (0 on 99.7 % of dry days, 0.4 % of rainy days) |
| `etpp` | mm | potential evapotranspiration (Penman) |

## Hourly columns

| Column | Unit | Description |
|---|---|---|
| `station_id`, `date_j`, `heure` | | station, day, hour (1 to 24) |
| **`h`** | h | leaf wetness duration over the previous hour (0–1); training data only |
| `t` | °C | instantaneous air temperature under shelter, at the round hour |
| `u` | % | instantaneous relative humidity, at the round hour |
| `u8`, `u9` | h | duration within the hour with humidity **between 80 and 90 %**, **above 90 %** (so daily `u8` = Σ hourly `u8` + `u9`) |
| `rr` | mm | precipitation over the previous hour |
| `rg`, `par_h` | J/cm² | global radiation and PAR over the previous hour |
| `vx` | m/s | maximum wind speed |
| `vt` | km | wind run over the previous hour (numerically the mean speed in km/h; ≈ 3.6 × daily `v`) |
| `i5` | °C | air temperature at 50 cm above ground |

## Known anomalies (see D-clean-inputs, D-clean-sensor)

- 14 hourly `h` > 1 (1.5 and 5.9–20.4, apparently another unit), in 3 stations.
- 17 daily `u9` in 24.1–24.7 and one `dh` = 24.1 (rounding).
- A few dozen extreme hourly `rr` (> 100 mm) and `rg` (> 400 J/cm²).
- 23 daily `v` > 15 m/s (mostly 12232002 in 2015) and one daily `rg` above the physical maximum.
- Two corrupted days at 97015001 (2018-05-29, 2018-06-26): hourly `rr` 140–218 mm, `h` 13–20.
- Sensor failures of the leaf wetness sensor: weeks of `dh` = 0 in wet winters, months stuck wet.
- A network-wide change of the `dh`–weather relation during 2018 (D-years).
