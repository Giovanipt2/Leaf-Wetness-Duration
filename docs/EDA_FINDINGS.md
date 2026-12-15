# EDA findings and decisions

One section per decision of PROJECT_DEFINITION §7, filled after running `notebooks/01_eda.ipynb`
(figures in `report/figures/eda/`). Each decision states the evidence (numbers, figure), the
decision, and the setting it puts in `configs/data.yaml` when there is one.

> **Status (2026-12-14):** notebook implemented and executed once end-to-end (≈ 4 min). The bullets
> marked *preliminary* come from that first run; they are to be reviewed together before any
> decision is taken.

## Part A — Structure and data quality
### D-loader (step 1)
- *Preliminary:* no duplicated station-day(-hour); 39 training stations, 5 outside the typology;
  Σ hourly `h` = `dh` and Σ hourly `u9` = daily `u9`. Codes `itn, itx, iun, iux, ivx, irrx` look like
  hours of the day of the daily extremes (to confirm).
- Decision: …

### D-coverage (step 2)
- *Preliminary:* 399 gaps in `dh`, median 1 day, longest 526 days.
- Decision: …

### D-clean-inputs (step 3)
- *Preliminary:* 14 hourly `h` values > 1 (max 20.4); ~0.02 % hourly temperature / humidity spikes.
- Decision: …

## Part B — Target
### D-loss (step 4)
- *Preliminary:* 26.7 % of days at 0 h, 2.6 % at ≥ 24 h; mean 6.77 h, median 5.2 h.
- Decision: …

### D-hourly-target (step 5)
- *Preliminary:* `dh` is exactly the sum of the hourly `h` of the same day (MAE 0.024 h at shift 0).
  Daily `rr` covers **06:00 of day D to 06:00 of day D+1** (MAE 0.025 mm with a +6 h window vs
  1.01 mm for the calendar day), i.e. it includes rain of the next morning.
- Decision: …

### D-clean-sensor (step 6)
- *Preliminary:* 4.2 % of training days carry a candidate flag (non-zero constant runs 0.3 %,
  ≥ 30-day zero runs 2.4 %, wet dry days 0.6 %, dry rainy days 0.9 %, Σh ≠ dh 0.5 %); one wet spell
  lasts 5,248 h (stuck sensor).
- Decision: …

## Part C — Space
### D-folds, D-overseas (step 7)
- Decision: …

### D-station-bias (step 8)
- Decision: …

## Part D — Time
### D-years (step 9)
- *Preliminary:* network mean `dh` is 1.4–1.6 h **below** the station means in 2015–2017 while the
  humid hours `u9` are **above** theirs: a measurement change rather than weather. Likely source of
  the −1.09 h bias of the spatio-temporal baseline.
- Decision: …

### D-calendar (step 10)
- Decision: …

### D-day-boundary (step 11)
- *Preliminary:* 39 % of wet spells (h ≥ 0.5) cross midnight (50 % in Océanique franc).
- Decision: …

### D-window (step 12)
- Decision: …

### Persistence (step 13)
- *Preliminary:* ACF of `dh` 0.62 at 1 day, PACF ≈ 0.07 at 2 days (AR(1)-like).

## Part E — Relationships and features
### D-features, D-redundancy (steps 14–15)
- Decision: …

### D-hourly-features, D-feature-set, D-sequence, D-normalisation (step 16)
- *Preliminary (spatial CV, climate-balanced MAE):* LightGBM (a) raw 3.48 h, (b) + hourly aggregates
  3.47 h, (c) + engineered physics features **3.25 h**; Lasso 3.95 → 3.79 h. OOF residuals of
  LightGBM (c) stay autocorrelated (0.62 at 1 day, 0.33 at 14 days): slow, station/year-level error
  rather than short-term dynamics.
- Decision: …
