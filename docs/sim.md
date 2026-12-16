# Leaf wetness simulator (SMLW, Dhakar et al. 2025)

Code: `src/leafwet/data/simulation.py`. Tests: `tests/test_data_simulation.py`. Decision: DEC-056.

**Reference**: R. Dhakar, B. R. Amogi, G. S. Kothawade, L. R. Khot, *Simplified mechanistic model
for estimating leaf wetness*, Agricultural and Forest Meteorology 363 (2025) 110399,
[doi:10.1016/j.agrformet.2025.110399](https://doi.org/10.1016/j.agrformet.2025.110399). We implement
its recommended variant M2 (SMLW_DPD); `critical_dpd=None` gives M1. It replaces the first simulator
(DEC-055), whose equations were our own.

The simulator is deterministic and never reads the target (`dh`, `h`).

## Model

Every 15 minutes, for `T_air` > 0 °C:

| Eq. | Formula |
|---|---|
| 2 | `LW = Df + Ri − E`; the leaf is wet when `LW > 0` |
| 3, 6 | `Df = [4εσT³ + ρa·Cp/rB + ρa·Cp·Δ/(γ(rB + rS))] · DPD · 900 / λ`, `DPD = T_air − T_dew` |
| 4 | `rB = d / (0.72 · (WS·d/υ)^0.6 · κ)` |
| 5 | `rS = 4 (Lp + πDp/8) / (π n Dp² Dwv)` = 30.6 s/m |
| 7, 10 | `E = Wf·Wmax · Δ/((γ + Δ)λ) · [ρa·Cp · (c·Uc^0.5/Δ) · (SVP − AVP)] · 900` |
| 8 | `c = Wmax·Cf + (1 − Wmax)·Cd` |
| 9 | `Uc = Uz · ln((Zc − Zd)/Z0)/ln((Zref − Zd)/Z0) · (1 + α(1 − Zc/Zref))^−2` |
| 11 | `Df = 0` when `DPD > DPDc` |

`Ri` is the measured rain, `LW` being limited to 0.6 mm. Parameters are the optimised values of
Table 2, unchanged (a test checks them).

## Where the article cannot be followed to the letter

Rule: the printed text is applied as is, unless it is incomplete or its units are inconsistent.
Appendix A (dewfall details) is in the online supplement, which we could not read: **check these
points against it**.

| Point | Article | Here |
|---|---|---|
| Time step | 15 min data | our data are hourly: values held constant over 4 steps, rain divided by 4 |
| Eq. 6 | gives J/m², called mm | divided by λ (1 kg/m² = 1 mm) |
| λ, ε | not given | 2.45 MJ/kg; 0.97 |
| γ | "2.4567 × 10⁻¹ Pa K⁻¹" | 0.24567 **kPa**/K, the unit of Δ in Table 3 (in Pa, dew would be over 100 times larger). The usual value is ≈ 0.066 kPa/K |
| Eq. 9, logarithms | `ln(Zc − Zd/Z0)`, undefined for these heights | `ln((Zc − Zd)/Z0)` |
| Eq. 9, last factor | `(1 − Zc)/Zref`, not dimensionless | `1 − Zc/Zref`; `printed_wind_profile=True` for the printed form |
| Zd, Z0 | not given | 2/3 Zc and 0.123 Zc (usual values) |
| DPDc | 2.2 °C in §2.3.1.6, 1.85 °C in Table 2 | 1.85 °C (optimised, like the other parameters) |
| `T_air` ≤ 0 °C | outside the model | `LW` = 0 |
| SVP, T_dew | formula not given; T_dew measured | Tetens; T_dew from `t` and `u` |
| Wind | Zref fixed at 0.2 m | `vt` (measured at 2 m) used as `Uz` without correction |

## Results on our data

`sim_wet_hours` used directly as the prediction of `dh`, no learning. Clean days of years ≥ 2019,
climate-balanced MAE (hours); bias = simulated − observed.

| Prediction | MAE | Bias | Spearman ρ |
|---|---|---|---|
| Previous simulator (DEC-055) | 3.135 | +0.80 | 0.769 |
| **Article, M2 as printed (default)** | **3.491** | −0.12 | 0.721 |
| M2 with DPDc = 2.2 °C | 3.698 | +0.70 | 0.710 |
| M2 + water carried over (`accumulate=True`) | 9.681 | +9.03 | 0.614 |
| M1 as printed | 15.571 | +15.14 | −0.174 |
| Article's M3 (DPD < 2.2 °C) | 4.027 | +1.76 | 0.704 |
| Article's M4 (RH > 95 %) | 4.601 | −3.17 | 0.607 |

The numbers come from a one-off script that is not in the repository.

## Limits of the published model

- **As printed, M2 is a threshold rule.** On every hour of our training data it gives exactly
  "rain, or 0 < DPD ≤ 1.85 °C, with T > 0 °C": below DPDc dewfall always exceeds evaporation, and
  above it only rain counts. The energy balance changes the amount of water (`sim_water`,
  `sim_flux`), not the wet hours, so ε, λ, γ, Zd and Z0 have no effect on `sim_wet`.
- **No memory**: a leaf is dry as soon as rain stops if DPD > DPDc.
- **Dewfall grows with DPD** (Eq. 3), so it is zero in saturated air. On our data 5 % of hours are
  saturated without rain: simulated dry, observed wet 68 % of the time.
- The article reports a daily MAE of 0.2–0.9 h for M1. With our reading of its equations M1 is wet
  92 % of the time (observed: 28 %), so that result cannot be reproduced from the printed text.

## Outputs

`simulate_hourly(hourly)`: `sim_start`, `sim_water` (LW, mm), `sim_flux` (E − Df, mm/h), `sim_wet`
(share of the hour) and `sim_dew` (Df, mm/h). Hours with a missing input are NaN.

`simulation_features(hourly)`, one row per station-day, NaN with fewer than 20 simulated hours:
`sim_wet_hours`, `sim_wet_hours_am`, `sim_wet_hours_pm`, `sim_dew_mm` (total dewfall) and
`sim_start_water` (LW before the first hour).
