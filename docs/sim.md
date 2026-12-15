# Leaf wetness simulator

How the deterministic physical simulator works (first version, 2026-12-15, DEC-055).
Code: `src/leafwet/data/simulation.py`. Tests: `tests/test_data_simulation.py`.

**Status**: standalone. No model uses its features yet, so its gain inside a model is not measured.

## Idea

Wetness has a memory: a leaf wet at 23 h is usually still wet at 1 h, and it dries at a speed set by
the sun, the wind and the humidity. Counting humid hours misses this. The simulator follows the
water on one leaf hour by hour and returns how long it was wet. It is meant as a **feature**: the
model sees what simple physics expects, and learns the corrections from the data.

It is deterministic: fixed constants, no training, and the target (`dh`, `h`) is never read. The
same call therefore serves training stations and unseen test stations.

## Inputs (hourly, after cleaning)

| Column | Use | If missing |
|---|---|---|
| `t` (°C) | air temperature under shelter | hour not simulated |
| `u` (%) | relative humidity → vapour in the air | hour not simulated |
| `rr` (mm) | rain | hour not simulated |
| `vt` (km over the hour) | wind, divided by 3.6 to get m/s | hour not simulated |
| `i5` (°C) | air temperature at 50 cm without shelter → leaf temperature | `t` is used |

## The four steps of each hour

The state is `S`, the water film on the leaf (mm).

**1. Leaf temperature.** `T_leaf = i5`, with the difference `i5 − t` limited to [−6, +15] °C against
sensor errors. An unsheltered sensor cools at night (median about 0.6 °C below `t`) and heats in the
sun (about 3 °C above at midday), as a leaf does. It replaces the night longwave radiation, which is
not measured. It remains a proxy: `i5` is an air temperature, not a measured leaf temperature.

**2. Vapour flux** (mm/h), one formula for drying and dew:

```
flux = k · √wind · (a · es(T_leaf) − ea)

es(T) = 0.6108 · exp(17.27 T / (T + 237.3))     saturation vapour pressure (kPa)
ea    = u/100 · es(t)                           vapour pressure of the air (kPa)
```

- `flux > 0`: evaporation. Faster with a warm leaf, dry air or wind.
- `flux < 0`: condensation, i.e. dew. Happens when the leaf is cold enough.

**3. Water balance.** `S_new = S + rain − flux`, kept between 0 (dry) and `capacity` (the excess
drips off).

**4. Wet time.** The leaf is wet while `S > wet_film`. Rain and flux are constant inside the hour, so
`S` follows a straight line and the wet fraction of the hour is computed exactly.

`S` passes to the next hour, including across midnight. It restarts at 0 after a gap, an hour with a
missing input, or a change of station (DEC-012).

## Constants (`LeafParams`)

| Constant | Value | Meaning and origin |
|---|---|---|
| `capacity` | 0.2 mm | largest film held; assumed order of magnitude |
| `wet_film` | 0.005 mm | film above which the leaf is wet; assumed |
| `conductance` (`k`) | 0.42 mm h⁻¹ kPa⁻¹ at 1 m/s | boundary layer of a 5 cm leaf (Campbell & Norman 1998) |
| `min_wind` | 0.1 m/s | air is never perfectly still; also covers the anemometer's starting speed |
| `surface_activity` (`a`) | 0.95 | dew starts slightly before saturation (dust, salts, more humid air near the leaf); **compared on real data**, see below |
| `max_cooling`, `max_heating` | 6 °C, 15 °C | limits on `i5 − t` |

## Example

Selected hours of an invented night and morning, run through the code in sequence (hours 3–7 are
skipped to keep it short: the film stays full).

| Hour | `t` | `i5` | `u` | Rain | Wind | Flux (mm/h) | Film after (mm) | Wet fraction | What happens |
|---|---|---|---|---|---|---|---|---|---|
| 22 | 10.0 | 9.0 | 95 | 0 | 1 m/s | −0.032 | 0.032 | 0.84 | dew starts |
| 23 | 9.5 | 8.5 | 97 | 0 | 1 m/s | −0.041 | 0.073 | 1 | dew builds up |
| 24 | 9.0 | 8.0 | 97 | 0 | 1 m/s | −0.040 | 0.112 | 1 | dew builds up |
| 1 | 9.0 | 8.5 | 96 | 1 mm | 1 m/s | −0.020 | 0.200 | 1 | rain fills the leaf, the rest drips |
| 2 | 9.0 | 8.5 | 96 | 0 | 1 m/s | −0.020 | 0.200 | 1 | stays full |
| 8 | 11.0 | 12.0 | 88 | 0 | 2 m/s | +0.105 | 0.095 | 1 | the sun starts drying it |
| 9 | 14.0 | 17.0 | 75 | 0 | 2 m/s | +0.381 | 0 | 0.24 | dry after about 14 minutes |
| 10 | 17.0 | 20.0 | 62 | 0 | 2 m/s | +0.606 | 0 | 0 | dry |

## Daily features

`simulation_features(hourly)` returns one row per station-day. All are NaN when fewer than 20 hours
of the day could be simulated.

| Feature | Meaning |
|---|---|
| `sim_wet_hours` | simulated wet hours of the civil day, directly comparable to `dh` |
| `sim_wet_hours_am` | part of it in hours 1–12 (end of the previous night, morning drying) |
| `sim_wet_hours_pm` | part of it in hours 13–24 (evening dew, afternoon rain) |
| `sim_dew_mm` | total condensation **potential** (mm); can exceed what the leaf holds |
| `sim_start_water` | film at 0 h (mm), inherited from the previous evening |

```python
from leafwet.data.simulation import simulate_hourly, simulation_features

daily = simulation_features(bundle.hourly)  # one row per station-day
hourly = simulate_hourly(bundle.hourly)  # sim_start, sim_water, sim_flux, sim_wet per hour
```

The whole training set takes about 6 s.

## First results

`sim_wet_hours` used directly as the prediction of `dh`, without any model. Clean days of years
≥ 2019, climate-balanced MAE (hours). Bias = simulated − observed, over all scored days.

| Prediction | MAE | Bias | Spearman ρ |
|---|---|---|---|
| Hours with `u` ≥ 90 % | 3.685 | +0.32 | 0.708 |
| **Simulator (default, `a` = 0.95)** | **3.135** | +0.80 | 0.769 |
| Simulator without `i5` (`a` = 0.95) | 3.148 | −0.90 | 0.749 |
| Simulator, `a` = 1.00 | 3.223 | −1.43 | 0.748 |
| Simulator, `a` = 0.90 | 4.095 | +2.75 | 0.743 |

How to read it:

- The simulator alone beats the humidity rule by about 0.55 h.
- `i5` hardly changes the MAE (0.013 h, within noise) but ranks days slightly better.
- `surface_activity` is the sensitive constant. The three values were compared on these same days, so
  3.135 is slightly optimistic. It is not a cross-validated score.
- The simulated leaf is too wet on average (+0.80 h).
- The numbers come from a one-off script that is not in the repository.

## Limits

- One generic leaf: no crop, leaf angle, canopy shade or sensor-specific behaviour.
- `t` and `u` are readings at the round hour, treated as constant over the hour.
- Evaporation does not slow down as the film thins or breaks into drops.
- Fog counts only through humidity and leaf temperature; snow and frost are treated as liquid water.
- The evening of D−1 is unknown after a gap, so the first night starts dry.

## Next steps

1. Compare LightGBM with and without the simulator features on the common folds.
2. If it helps, fit the sensitive constants on the training stations of each fold (DEC-049).
3. Optional: wet hours per aligned night, or the residual `dh − sim_wet_hours` as the target.
