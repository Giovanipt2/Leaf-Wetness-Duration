# EDA findings and decisions

One section per decision of PROJECT_DEFINITION §7, from `notebooks/01_eda.ipynb` (figures in
`report/figures/eda/`); every number below is printed by the notebook. Each section gives the
evidence, a confidence level and the decision.

Confidence: **certain** (the data show it unambiguously) · **strong** (well supported, cause
inferred) · **hypothesis** (plausible, to be tested). CV numbers are single-seed with LightGBM
early-stopped on the validation fold (DEC-025): differences below ~0.03 h are treated as noise.

> **Status (2026-12-15):** all decisions closed with the team lead. "Clean days" follow
> D-clean-sensor (`eda.USED_FLAGS`: `wet_dry_day` not used; dry rainy days on the civil-day rain).

## Part A — Structure and data quality

### D-loader (step 1) — Closed
- Evidence:
  - No duplicated station-day(-hour); 139,813 daily and 3,355,512 hourly training rows; median
    station completeness 100 % (91272001 starts 2019-12, 63113002 starts 2017-03).
  - The test folder lists 53 stations in 2024 and 2026 = the 39 training stations + the 14 test
    stations (keys only, DEC-030).
  - Units match the Kaggle "Data" page: Σ hourly `h` ≈ `dh`; Σ hourly `u9` ≈ daily `u9`; daily
    `u8` = Σ hourly (`u8` + `u9`) (MAE 0.034 h; hourly `u8` is the 80–90 % band); hourly `vt` (km
    per hour) / daily `v` (m/s) = 3.593 ≈ 3.6.
  - Time reference (from the hour of the radiation peak): **mainland and Corsica in UTC**
    (June `rg` starts in hour 4–6 and peaks in hour 12, 13 west of ~0° E, as solar noon in UTC;
    French summer time would put it in hour 14); **overseas stations in local time** (peak in hour 12 at Guadeloupe,
    where solar noon is ~16 h UTC; hour 14 at Sinnamary). All test stations are mainland.
  - Windows of the daily inputs (best-matching 24-hour window of hourly values): civil day for
    `dh`, `tm`, `um`, `ux`, `u8`, `u9`, `vx` (certain); **18 h of D−1 → 18 h of D for `tn`, `i5n`**
    (certain: MAE 0.24 °C vs 0.64 °C on the civil day); 06 h → 06 h for `rr` (certain) and `tx`
    (weak: 0.40 vs 0.42 °C); not determined for the others.
  - `itn`, `itx`, `iun`, `iux`, `ivx`, `irrx` are decimal hours UTC (tenths uniformly
    distributed; local time overseas); `irrx` = 0 means no rain (0 on 99.7 % of dry days, 0.4 % of rainy days).
- Decision:
  - The Kaggle variable table, completed by these checks, is the reference:
    **`docs/DATA_DICTIONARY.md`** (units, time reference, windows, known anomalies). Clock-based
    hourly features must remember that overseas stations are in local time; the night definition
    used so far (`rg` = 0) does not depend on it.
  - The loader keeps returning raw values; cleaning (D-clean-inputs, D-clean-sensor) and encoding
    (cyclic hours, `irrx` = 0 → no rain) live in separate layers, the encoding per model family
    being set in the model-planning session (DEC-030).
  - Leakage guards unchanged (39 stations, years 2015–2023 and 2025; test folder keys only).

### D-coverage (step 2) — Closed
- Evidence:
  - Missing share < 1 % for every input, 1.76 % for `dh`.
  - 399 runs of missing `dh`, of which 36 are the held-out year 2024 (structural, not a gap):
    **363 real gaps** (test years excluded), median 1 day, 75 % ≤ 3 days, 2,471 days in total.
    Long gaps: 78615002 (375 days from 2020-12), 97117001 (160 days from 2023-07, 134 from
    2018-06, 111 from 2019-08), 20303002 (157 days from 2022-09), 97119001 (94 days from 2025-07).
  - Hourly completeness (share of days with 24 / 20–23 / < 20 valid hours): `u` 99.2 / 0.17 /
    0.63 %, `h` 98.0 / 0.38 / 1.59 %, other inputs similar. 2,457 days lack `dh`, of which 415
    have ≥ 20 valid hourly `h`.
    Hourly 2023 has the most missing `h` (3.2 %).
  - Only 3 days have a known `dh` with all of `um`, `tn`, `rr` missing.
- Decision:
  1. Missing target: the day is left out of training and evaluation (never imputed); in hourly
     models a missing `h` is masked out of the loss.
  2. Missing inputs: GBDT keeps NaN (native); networks impute the training median plus a 0/1
     missing indicator, both learned in `fit`; hourly sequences use the same imputation plus a
     mask.
  3. Hourly-derived counts (e.g. humid night hours) are set to NaN when a day has **fewer than 20
     valid hours of the variables the feature uses** (counted per variable, after input cleaning),
     instead of counting only the hours present.
  4. Lags and smoothing never cross gaps (DEC-012); 2024 is a gap for them.
  5. `predict` never fails and never returns NaN: final fallback = **training median of `dh` per
     calendar month × climate type** of the station.
  6. No variable is dropped for missingness.

### D-clean-inputs (step 3) — Closed
- Evidence (certain): rare impossible values — 14 hourly `h` > 1 (1.5 and 5.9–20.4, another
  unit?) in 3 stations (51242002, 78615002, 97015001); 17 daily `u9` in 24.1–24.7; one `dh` = 24.1;
  20 hourly `rr` > 100 mm; 29 hourly `rg` > 400 J/cm²; 15 daily `par` > 2,500 (max 4,160); 3 daily
  `etpp` > 15 mm; 2 hourly `vt` > 200 km; 23 daily `v` > 15 m/s (mostly 12232002 in 2015, up to
  29.9 m/s); one daily `rg` = 4,068 J/cm² (above the physical maximum, ~3,600). All 20 hourly
  `rr` > 100 mm come from 97015001 on 2018-05-29 and 2018-06-26 (repeated values 218.4, 140.0, …,
  same days as its `h` of 13–20): corrupted days, not storms. Hour-to-hour jumps: 544 `t` jumps > 8 °C (0.016 %), 447
  `u` jumps > 40 % (0.013 %). Bumps of `tn`/`i1n` near 22 °C are the tropical stations.
- Decision:
  1. Clip rounding overshoots: daily `dh`, `u4`, `u8`, `u9` to [0, 24]; hourly `h`, `u8`, `u9`
     to [0, 1], and hourly `u8` + `u9` ≤ 1 (`u8` is the 80–90 % band).
  2. Set to NaN values without explanation: hourly `h` > 1 (unknown unit, clipping would invent
     a value), hourly `rr` > 100 mm, hourly `rg` > 400 J/cm², daily `par` > 2,500 J/cm², daily
     `etpp` > 15 mm, hourly `vt` > 200 km, daily `v` > 15 m/s, daily `rg` > 3,600 J/cm².
  3. A station-day with impossible values in several variables is corrupted as a whole: it is
     left out of training (all its inputs and target), not only the bad values.
  4. No hour-to-hour jump rule (negligible share, could remove real fronts).
  5. The same rules run in `fit` and `predict` (test years are unfiltered hourly data too); the
     limits are constants in `configs/data.yaml`.
  - Expected impact: small (hygiene, not performance).

## Part B — Target

### D-loss (step 4) — Closed
- Evidence (certain): 26.7 % of days at 0 h, 2.6 % at 24 h; mean 6.77 h, median 5.2 h. By climate:
  type 8 37 % zeros (median 2.3 h), type 5 13 % zeros (median 10.6 h). By month: July driest
  (mean 4.5 h), November–December wettest (9.4–9.5 h). Types 2, 5, 7 show a spike at 24 h, part of
  it possibly stuck sensors.
- Decision:
  1. Default loss **L1**: the metric is MAE, whose optimum is the conditional **median** (L2
     targets the mean; e.g. a day with 60 % chance of 0 h and 40 % of 2–10 h → median 0 h, mean
     ≈ 2.4 h).
  2. Output always clipped to [0, 24] (clipping never increases the absolute error); networks may
     bound it by construction (e.g. 24·sigmoid), set in the model-planning session.
  3. The loss is a hyperparameter: L1 / Huber / L2 are compared in each family's tuning and the
     CV decides (covers the risk that L1 trains worse, mainly for networks).
  4. Two-part or quantile models: optional experiments only (the median already gives exact 0 h
     when the chance of a dry day exceeds 50 %).
  5. Hourly models — per-hour losses alone do not target the daily median:
     - per-hour L1 predicts the median of each hour (0 or 1, since `h` is almost binary: ~66 % at
       0, ~25 % at 1). Summed, it underestimates when the hours of a night are not wet together
       (10 independent hours at 40 % → 0 h vs a median of ~4 h); when a night is wet or dry as a
       block, it is right. The size of the bias depends on that dependence (unknown);
     - a per-hour mean loss (L2, or cross-entropy with a soft target in [0, 1], which also targets
       the mean and trains better with a sigmoid output) sums to the daily **mean**, above the
       median on uncertain days (60 % dry / 40 % 10 h → 4 h, expected MAE 4.8 vs 4.0 at 0 h);
     - so the per-hour loss teaches the within-day behaviour and the final `dh` goes through an
       **L1 step at the daily level**: networks — L1 on the daily sum as main loss, per-hour mean
       loss as auxiliary (weight a hyperparameter); hourly GBDT — per-hour mean loss, its daily
       sum (out-of-fold within each training fold) becomes a feature of a daily L1 model.
       Per-hour L1 stays a testable variant, not the default.
  6. Sample weights are a hyperparameter. The metric weights each day by 1 / (7 × stations of its
     climate type × days of its station): a day of the single type-1 station counts 10× a day of a
     type-8 station (10 stations), and outside stations count 0; plain training weighs all days
     equally, so the model compromises in favour of the climates with many days where the
     `dh`–weather relation differs (intercepts of `dh ~ u9` 0.55–3.53 h by type). Options:
     (a) none, (b) metric weights (risk: 1/7 of the loss on one type-1 station, whose sensor
     quirks the model could learn), (c) intermediate (per station, or square-rooted); outside
     stations possibly down-weighted. Early stopping and model selection already use the
     climate-balanced metric.
  7. Loss candidates (3–5 per family, tuned like any hyperparameter, default weights first, then
     the weights of item 6 on the best loss):
     - daily models (GBDT, daily networks): L1 (default), Huber δ = 1 h, Huber δ = 3 h, L2
       (control);
     - hourly GBDT: per-hour cross-entropy (soft target), per-hour L2, per-hour L1 — each followed
       by the daily L1 step;
     - hourly / sequence networks: L1 on the daily sum only; L1 on the daily sum + per-hour
       cross-entropy with weight 0.1 and 1; per-hour cross-entropy only (control).

### D-hourly-target (step 5) — Closed
- Evidence (certain): `dh` = Σ`h` over the civil day (shift 0: MAE 0.024 h; 98 % of days have 24
  hourly `h`; |Σh − dh| = 0 on 90 % and ≤ 0.1 on 99 % of complete days). Daily `rr` covers 06 h of
  D → 06 h of D+1 (MAE 0.025 mm vs 1.009 mm on the civil day): 6 h misaligned with the target.
- Decision:
  1. An hourly model summed to `dh` is valid.
  2. Hourly target: `h` clipped to [0, 1], `h` > 1 → NaN (D-clean-inputs), hours without `h`
     masked out of the loss (D-coverage).
  3. The `dh` prediction is always the sum of the 24 predicted hours (inputs exist in every hour;
     only the target is missing in training; in the test years `h` is empty everywhere).
  4. Hourly models are evaluated with the same daily metric and folds as daily models.
  5. Civil-day rain comes from the hourly `rr` (as in `rain_hours`); the 06–06 daily `rr` stays
     available as a feature (it carries the next morning's rain).
  6. Daily models also compute hourly-derived features on the civil day.
  7. Hourly models train only on days whose `dh` is valid and not flagged (D-clean-sensor): 415
     days have `dh` missing — possibly removed by INRAE's daily filter — but ≥ 20 hourly `h`;
     their hours are not used.

### D-clean-sensor (step 6) — Closed
- Evidence:
  - 3.6 % of days flagged (non-zero constant runs ≥ 7 days 0.29 %, zero runs ≥ 30 days 2.37 %,
    dry rainy days on the civil-day rain 0.81 %, |Σh − dh| > 2 h 0.48 %, `h` out of range
    0.004 %); wet dry days (0.55 %) shown but not used.
  - Zero runs ≥ 30 days are **winter** events, not dry summers (type 8: 0 days June–October, 82
    in January), with mean `u9` 6.9 h vs 3.0 h on the other `dh` = 0 days: dead
    sensors (strong). 97117001 (Le Moule): 1,200 days (a third of its days); 56144001: 569 days.
  - Stuck-wet sensors: a 5,248 h wet spell at 47038002 (~7 months), 1,855 h at 34337004 (strong).
  - Dry rainy days (`dh` = 0, ≥ 5 mm): 1,304 with the 06–06 daily `rr`, 1,137 with the civil-day
    hourly rain; 880 in both, 424 only with the 06–06 rain (rain outside the civil day → artefact
    of the window), 257 only with the civil-day rain. The rule uses the civil-day rain.
  - Wet dry days (≥ 12 h wet, no rain, min humidity < 40 %) are weak evidence: night dew with a
    dry afternoon is physical (hypothesis).
  - Flagged days have an OOF MAE of 8.2 h vs 3.0 h on clean days (LightGBM (c)), bias
    (pred − true) +3.9 h — mostly dead sensors reading 0 h: 3.7 % of the days, 9.4 % of the
    absolute error.
  - The three longest stuck-wet spells are caught by the non-zero constant-run rule (217 of 218
    days at 47038002, 70 of 78 at 34337004, 20 of 24 at 33533002; the misses are edge days).
  - Zero-run threshold: ≥ 30 days 2.4 % of days (`u9` 6.9 h), ≥ 20 days 3.0 % (`u9` 7.0 h),
    ≥ 14 days 4.0 % (`u9` 6.6 h); about 21–22 % of the run days fall in June–August whatever the
    threshold. Runs of 14–29 days (1.6 % of days) are more ambiguous.
- Decision:
  1. Removed from training **and** from CV evaluation (high confidence): zero runs of
     **≥ 30 days** (conservative threshold); runs of ≥ 7 days with the same non-zero `dh` (stuck
     wet); days with an hourly `h` out of range; complete days with |Σh − dh| > 2 h (daily and
     hourly disagree, the true one is unknown).
  2. Also removed (medium confidence): **dry rainy days recomputed on the civil day** — `dh` = 0
     with ≥ 5 mm of hourly rain summed over the civil day (removes the 06–06 window artefact).
  3. Wet dry days are not used (night dew with a dry afternoon is physical).
  4. Applies to daily and hourly models (D-hourly-target item 7).
  5. Main CV metric on clean days (as Kaggle excludes obvious sensor-failure days); CV on all
     days reported next to it.
  6. Flags use `dh`, so they exist only for training and evaluation; `predict` is unchanged
     (every test day is predicted).
  7. Rules and thresholds live in `configs/data.yaml`, implemented in a tested module; nothing is
     removed by hand.

## Part C — Space

### D-folds, D-overseas (step 7) — Closed
- Evidence: climate types are geographically coherent (8 on the Mediterranean coast, 4/5 on the
  Atlantic, 3 in the Paris basin/north-east) and ordered physically (type 5 mean 10.4 h, type 8
  5.1 h); large spread inside types (type 8: 3.85–7.9 h; type 7: 4.6–8.4 h). Type 1 has a single
  station (fold 1): 1/7 of the metric rests on one station (noisy, unavoidable). Outside stations
  follow a similar `dh`–`u9` relation (2.61 + 0.56·u9; mainland groups 0.55–3.53 + 0.49–0.75·u9);
  removing them from training changes the CV from 3.250 to 3.259 h (main subset 2.848 → 2.851 h:
  no measurable effect).
- Decision:
  1. Climate types (DEC-021, Joly raster pixel) and folds kept: `configs/folds.yaml` unchanged
     (fingerprint `d9b3bb0a57e4`), nothing to regenerate.
  2. The type-1 noise is documented: small differences of the climate-balanced metric can come
     from that single station; read the per-type table of `lw aggregate` when comparing models.
  3. Outside stations stay in training (after sensor cleaning), reported separately, out of the
     metric; a reduced weight for them is an option of the sample weights (D-loss item 6).
  4. Corsica (San-Giuliano) stays outside the typology (not mapped), even if its climate is
     Mediterranean-like; it only affects training.
  5. The spatio-temporal validation years (2023, 2025) are both in the post-2018 regime, like the
     test years (D-years).

### D-station-bias (step 8) — Closed
- Evidence: on the mainland, station mean `dh` vs longitude ρ = −0.71 (west wetter), altitude
  −0.11, latitude 0.17 (n = 34). Station means explain 8.7 % of the daily `dh` variance (climate
  type 4.6 %): most of the signal is day-to-day weather. Yet the model error has a station part:
  LightGBM OOF mean residual per station sd 1.0 h, from −2.1 to +3.7 h; 34150002 (Marseillan Plage,
  2 m, seaside) is +3.1 h wetter than its humidity predicts, 51242002 −2.0 h. Cause (coast,
  sensor exposure, calibration) not separable (hypothesis).
  - The bias has little spatial structure: station bias (vs `dh ~ u9`) against its nearest
    neighbour's (median distance 32 km) ρ = 0.21, against the inverse-distance mean of all others
    ρ = 0.31 (34 mainland stations): mostly station-specific (sensor, installation,
    microclimate), e.g. Marseillan Plage +3.1 h vs its Mediterranean neighbours +0.1 to +0.6 h.
- Decision:
  1. The station bias is treated as largely irreducible: it cannot be corrected on unseen
     stations; the defence is robustness (L1, per-station sample weights, D-loss item 6).
  2. Latitude, longitude and altitude are features by default (permutation importance 0.02–0.04
     h); the spatial CV measures whether they generalise; "without descriptors" is an ablation.
  3. `station_id` is never a feature (meaningless for a new station), like the climate type
     (DEC-011).
  4. Phase 3 candidates: **distance to the sea** (public coastline, external data documented with
     URL and version; kept only if the CV shows a gain); same-day inputs of neighbouring stations
     (raw test-year inputs available in `predict`, low priority). Interpolating the neighbours'
     bias is dropped (weak spatial correlation).
  - Guiding principle (2026-12-15): much of the error is irreducible or unknowable in advance,
    so uncertain choices become candidates tested on CV, the promising ones confirmed on the
    public LB (DEC-025).

## Part D — Time

### D-years (step 9) — Closed
- Evidence:
  - Network `dh` anomaly −1.56 / −1.40 / −1.38 h in 2015 / 2016 / 2017 while `u9`, `u8`, `um`
    anomalies are positive.
  - Residual of `dh ~ u9 + um + rr` (clean days, station-demeaned) per year: 2015 −1.6, 2016 −2.2,
    2017 −1.4, 2018 +0.1, 2019–2025 +0.4 to +1.5. Residual after − before 2018-07-01 positive in
    **37 of 38 stations** (median +2.2 h), all climate types.
  - The shift happens **during 2018** (quarterly residual, figure `D9_regime_residual`).
  - Hourly `h` resolution unchanged (9 distinct fractional values every year), but the share of
    fully wet hours (`h` = 1) rises from 18–19 % (2015–2017) to 24–29 % (2018 on).
  - Certain: the `dh`–weather relation changed network-wide in 2018, not explained by weather.
    Hypothesis: the cause (sensor replacement, recalibration, processing).
  - LightGBM (c) OOF residual (true − pred, clean days) by year: −0.9 to −1.5 h in 2015–2017,
    +0.4 to +1.5 h from 2018. On the main subset (clean days ≥ 2019) CB-MAE 2.848 h, bias
    −0.75 h. Regime variants on the same subset: (a) `post_2018` indicator (date ≥ 2018-07-01)
    2.753 h, bias −0.11 h; (b) trained on 2018-07+ only 2.779 h, bias −0.08 h; (c) without 2018,
    indicator from 2019 2.764 h, bias −0.14 h.
  - No trend after the shift (LightGBM (c) + `post_2018`, clean days, OOF residual by year):
    2019 +0.80, 2020 +0.14, 2021 −0.33, 2022 −0.29, 2023 +0.01, 2025 +0.32 h; per-station slopes
    of the yearly residual from 2019: median −0.04 h/year, 17 of 39 positive. A one-off step with
    a stable new level and ±0.3–0.8 h year-to-year fluctuation (weather not captured, or noise).
    A continuous "years since 2018" feature would have to extrapolate to 2026 — not used.
  - Cut-off date: with the indicator, 2018 Q1–Q2 (still "before") keep a residual of +1.3 h vs
    +0.4–0.5 h in Q3–Q4: some stations seem to have changed early in 2018 (confounded with season
    and the general offset; imprecise).
- Decision:
  1. The regime must be corrected (otherwise ~−0.7 h bias in the test years).
  2. Data option tested on CV for each model, three variants: **(a)** `post_2018` indicator (0
     before 2018-07-01, 1 from then on and in every test year); **(b)** drop data before
     2018-07-01; **(c)** drop the transition year 2018, indicator = 1 from 2019. Measured on the
     main subset: 2.753 / 2.779 / 2.764 h — within noise.
  3. Binary regime only (no trend feature, see evidence).
  4. **Main ranking metric: spatial CV on clean days of years ≥ 2019** (test regime; identical
     days for all variants; ~35 % fewer evaluation days, slightly noisier); all years and the
     spatio-temporal CV (2023/2025) reported next to it.
  5. Critical hypothesis kept in view: the test stations changed too (network-wide change,
     likely, not verifiable; the public LB is the only check).

### D-calendar (step 10) — Closed
- Evidence (certain): strong seasonality, minimum in July, maximum in November–December; amplitude
  depends on climate (type 8: 2.5 → 7.4 h; type 5: 7.5 → 14.2 h; type 2: 3.3 → 11.3 h); weak cycle
  overseas. STL trend of 44026001 jumps from ~5.5 to ~9.5 h in 2018 (the 2024 segment of the STL is
  a linear interpolation artefact).
  - Permutation importance: `day_length` 0.06 h (5th), day-of-year sine/cosine lower: most of the
    seasonality already comes through the weather inputs.
- Decision:
  1. Calendar features: day-of-year sine/cosine (period 365.25 days) and astronomical day length
     (season × latitude), as in `leafwet.data.engineered`.
  2. No month category (redundant), no weekday (no physical meaning).
  3. No year feature: the year enters only through the regime (D-years); a continuous year would
     extrapolate to 2026.
  4. Season × climate interactions: learnt by trees; networks get latitude, longitude and altitude
     with the calendar; the climate type stays out of the features (DEC-011).
  5. Ablation "without calendar" as a candidate (how much the calendar adds beyond the weather).

### D-day-boundary (step 11) — Closed
- Evidence (certain): wetness is nocturnal (hours 1–8 and 20–24, minimum at midday); it ends
  ~7–8 h in summer, ~10 h in winter (UTC). **39.1 % of wet spells cross midnight** (type 5 49.6 %,
  type 8 44.3 %, outside 45.9 %). `dh` of D sums the end of the night D−1→D and the start of the
  night D→D+1.
  - Current daily features use 0–24 h of D: they see the humid early morning of D but not the
    evening of D−1 when its dew formed (cooling, rising humidity, calm wind). Daily `tn` (18 h of
    D−1 → 18 h of D) already partly describes the previous night.
- Decision:
  1. Candidate "physically aligned night" features for daily models, computed from the hourly
     `t`, `u`, `rr`, `vt`, `rg` with the same physics as the civil-day ones (humid hours ≥ 90 %,
     mean dew-point depression, rain, calm hours, cooling from the start of the window to its
     minimum), in two windows:
     - previous night: sunset of D−1 → sunrise of D + ~4 h of drying;
     - next night: sunset of D → 24 h of D (the part of night D→D+1 that counts in `dh` of D).
  2. Window limits: **astronomical sunset / sunrise by default** (solar noon ≈ 12 h − longitude/15
     in UTC, ± day length / 2, from the same formula as `day_length`), so a window means the same
     physical night in every season and latitude; overseas stations need their local-time offset
     (out of the metric). **Variant: fixed clock windows** (18 h of D−1 → 12 h of D; 18 h → 24 h
     of D), simpler but seasonally biased (in Paris sunset is ~16 h UTC in winter, ~20 h in
     summer).
  3. Gain is a hypothesis: ablation daily without / with windows, and astronomical vs fixed.
  4. Hourly and sequence models do not need them (their window already covers the hours before
     midnight).
  5. Data edges: previous-night features read D−1; if D−1 is in a gap or not available (first day,
     2024-01-01 and 2026-01-01 of test stations, whose D−1 is not in the test folder) they are
     NaN (DEC-012); `predict` never reads data outside what it receives.

### D-window (step 12) — Closed
- Evidence: the raw lagged correlation is dominated by the diurnal cycle (peaks at 24/48/72 h).
  After removing the station × month × hour mean, the correlation of `h` with `u` k hours earlier
  is 0.43 (0 h), 0.22 (12 h), 0.15 (24 h), 0.07 (48 h), 0.03 (72 h), ≈ 0 (120 h); rain 0.13 → 0.03
  at 24 h. Daily anomalies: `dh` vs `u9` of D, D−1, D−2, D−3 = 0.54, 0.28, 0.10, 0.04; vs `rr`
  0.29, 0.21, 0.08, 0.06; ≈ 0 from D−5 (marginal correlations).
  - Current lags matter a little: permutation importance `rr_lag1` 0.05 h, `u9_lag1` and
    `um_ewm_prev` 0.03 h.
- Decision:
  1. Daily lags D−1 and D−2 of the variables with memory (`u9`, `um`, `rr`, civil-day rain
     hours); depth is a candidate (1, 2, 3 days), default 2.
  2. Exponential smoothing of the previous days kept; α candidate 0.3 / 0.5 / 0.7 (default 0.5).
  3. Nothing beyond 3 days (correlation ≈ 0 from 5 days: noise and collinearity).
  4. Hourly sequence window: 48–72 h before the day + its 24 h (72–96 steps), length a
     hyperparameter.
  5. Lags and smoothing never cross gaps (DEC-012); first days of 2024 and 2026 of test stations
     have none.
  6. Previous-night windows (D-day-boundary: the night hours feeding the morning of D) and D−1 lags
     (the whole day D−1) are complementary; the CV shows whether both add.

### Persistence (step 13)
- Evidence (certain): ACF of `dh` 0.62 at 1 day, decaying slowly (~0.2 at 30 days: season and
  level); PACF ≈ 0.07 after lag 1 (AR(1) plus a slow component). The test target is unknown, so
  persistence can only enter through lagged inputs.

## Part E — Relationships and features

### D-features, D-redundancy (steps 13–15) — Closed
- Evidence:
  - Humidity dominates: `u9` ρ 0.61 / MI 0.31; `u8`, `um`, `rh90_longest_run`, `u_h_mean` ≈ 0.58.
    Engineered features near the top: `rh90_longest_run`, `rh90_hours_night`, `dpd_night_mean`
    (−0.57), `dpd_min`, `rain_hours`, `hours_since_rain`.
  - Shapes: `u9` almost linear; `um` ≈ 0 until ~60 % then rising; `dpd_night_mean` > ~4.5 °C →
    dry. With `u9` = 24 h the median `dh` is ~17.7 h (IQR 7–24): saturated air does not
    guarantee a wet leaf.
  - Same sign of every relation in every climate type (stronger in types 2 and 8, weaker in
    type 1 and outside).
  - Redundancy (Spearman, complete linkage: every pair of a cluster has |ρ| ≥ 0.95): 12 clusters —
    minimum temperatures (`tn`, `i1n`, `i5n`, `t_h_min`, `i5_h_min`); maximum temperatures;
    mean temperatures; `par`/`rg`/`rg_h_mean`; `s1n`/`s1x`/`s5m`; `u8`/`um`/`u_h_mean`;
    `ux`/`u_h_max`/`dpd_min`; `v`/`vt_h_mean`; `night_hours`/`day_length`; `u9`/`rh90_hours_night`;
    `un`/`u_h_min`; `rr`/`rrx`. The 0.95 threshold is a convention.
  - Persistence (step 13) enters only through lagged inputs (test target unknown).
- Decision:
  1. All candidate physics features kept (set (c), −0.23 h): humid night/day hours, longest humid
     run, dew point and depression, VPD, civil-day rain and hours since rain, calm hours,
     dew-favourable hours, radiative cooling, calendar, lags and smoothing.
  2. Redundancy: **nothing removed by default**, networks included; the reduced set (one per
     cluster) is an option tested in each family's CV; the 0.95 threshold is a documented
     convention.
  3. Physical differences as explicit features (the information hidden inside clusters). New
     candidates: `tx − tn` (daily temperature range, clear-sky proxy → stronger night cooling),
     `ux − un` (humidity range), clearness index `rg` / extraterrestrial radiation (cloudiness
     proxy; the extraterrestrial radiation comes from the same astronomical formula as
     `day_length`, no external data); `tn − i1n` already exists.
  4. Encoding from D-loader: `itn`, `itx`, `iun`, `iux`, `ivx`, `irrx` and `gvx` are cyclic (sine /
     cosine for networks), `irrx` = 0 → "no rain" indicator; trees may use raw values.
  5. No target autoregression in the main line (test target empty; errors would propagate).
  6. Notebook: fix the step-14 ranking table (done: aligned and sorted by |ρ|).

### D-hourly-features, D-feature-set, D-sequence, D-normalisation (step 16) — Closed
- Evidence (spatial CV, climate-balanced MAE, all days / main subset = clean days ≥ 2019):

  | Set | LightGBM | Lasso |
  |---|---|---|
  | (a) raw daily | 3.481 / 3.075 | 3.949 / 3.663 |
  | (b) + generic hourly aggregates | 3.467 / 3.060 | 3.946 / 3.660 |
  | (c) + engineered physics features | **3.250 / 2.848** | 3.791 / 3.506 |

  - Ablation: (b) + only `rain_hours`, `hours_since_rain` → 3.329 / 2.910; (c) without them →
    3.329 / 2.928: about half of the gain is the civil-day rain timing, half the other physics
    features (overlapping).
  - Lasso ~0.5 h worse everywhere (non-linearity, interactions); 70 of 83 coefficients non-zero,
    signs not interpretable (collinearity).
  - Permutation importance: `u9` 1.18 h, `hours_since_rain` 0.40, `rain_hours` 0.28, all others
    < 0.08 (underrates correlated features); lat/lon/altitude 0.02–0.04.
  - OOF residual ACF exceeds the ACF of `dh` from lag 2 (0.33 vs 0.26 at 14 days). Station means
    explain 4.3 % of the residual variance (clean days), station-year means 18.5 % (16.6 % with
    the regime indicator): the remaining error is
    mostly a **level** error (station, period), not short-term dynamics.
- Decision:
  1. **D-hourly-features:** the generic hourly aggregates (daily mean / min / max of each hourly
     input, set (b)) are **dropped for good**: tested, −0.014 h. The value of the hourly data is
     carried by the physics features and by the hourly models.
  2. **D-feature-set:** the default daily set is the daily inputs (D-loader encoding) + latitude,
     longitude, altitude + the physics features of set (c) (with the per-variable hour rule of
     D-coverage) + lags and smoothing (D-window) + the regime option (D-years), all after the input
     cleaning of D-clean-inputs.
     - Candidates tested on CV: aligned-night windows (D-day-boundary), `tx − tn`, `ux − un`,
       clearness index (D-features), distance to the sea (D-station-bias).
     - Ablations (the "physics features" contribution of the report): raw inputs only; raw +
       physics (default); without calendar; without site descriptors; redundancy-reduced set.
  3. **D-sequence:** no long multi-day sequence (input memory 2–3 days, already covered by the
     lags; the level error is not fixed by a sequence). An hourly / short-sequence model (72–96 h)
     is a justified experiment (39 % of wet spells cross midnight; timing matters), in the plan
     order: GRU first, small Transformer second, with the D-loss losses.
  4. **D-normalisation:**

     | Family | Treatment |
     |---|---|
     | GBDT | none |
     | Networks | global standardisation (training mean / sd, learned in each fold's `fit`) |
     | Networks, skewed inputs | `log1p` on rain (`rr`, `rrx`, hourly `rr`) before standardising |
     | Networks, cyclic inputs | sine / cosine (hours, day of year, wind direction) |

     No per-station normalisation: test stations have no training history and their test years
     are forbidden for statistics. Extreme values are handled by D-clean-inputs.

## Implementation follow-ups (from closed decisions)

| From | Action |
|---|---|
| D-loader | Link `docs/DATA_DICTIONARY.md` from `docs/TEAM_GUIDE.md` and the README |
| D-coverage | `engineered.hourly_to_daily`: hourly-derived features → NaN when the day has < 20 valid hours of each variable used (after cleaning) |
| D-coverage | Fallback prediction = training median of `dh` per month × climate type (base model / submission) |
| D-loss | Loss and sample weights as hyperparameters of every model (candidates in item 7) |
| D-hourly-target | Hourly training mask: valid, unflagged `dh` days only |
| D-clean-sensor | Sensor-failure flags (rules 1–2, thresholds in `configs/data.yaml`) applied to training and CV evaluation; `lw evaluate`/`aggregate` report clean-day and all-day metrics |
| D-years | Regime option (a/b/c) in the data config; `lw evaluate`/`aggregate`: main metric on clean days ≥ 2019, plus all years and spatio-temporal |
| D-clean-inputs | Input-cleaning layer (clip / NaN rules above) with limits in `configs/data.yaml`, used by `fit` and `predict` |
