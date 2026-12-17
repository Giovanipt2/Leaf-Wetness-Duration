# Ensembles on the spatial view (night of 16-17/12/2026)

Members: TCN = `dhruv_tcn_spatial_v1` + `dhruv_tcn_spatial_seeds12` (3 seeds); TFT = `yanis_tft_spatial`
(3 seeds); TCN-BiGRU = `yanis_hybrid_spatial` (seeds 0 and 1); GRU = Giovani's `giovani_seq_gru` (10 seeds).
Errors are `cb_mae_main` in hours. "Cross-fitted": the weights of each fold are learned on the other folds
(steps of 5 %). "Best weights": chosen on the same days, so slightly optimistic.

| Members | Cross-fitted | Best weights |
|---|---|---|
| TCN + TFT + TCN-BiGRU | 2.3924 | 2.3916 (20/50/30) |
| GRU + TCN + TFT + TCN-BiGRU | 2.3928 | 2.3897 (10/15/50/25) |
| GRU + TFT + TCN-BiGRU | 2.3935 | 2.3912 (10/60/30) |
| TFT + TCN-BiGRU | 2.3938 | 2.3936 (65/35) |
| GRU + TCN + TFT | 2.3979 | 2.3945 (10/30/60) |
| TCN + TFT | 2.3985 | 2.3977 (35/65) |
| GRU + TFT | 2.4028 | 2.4004 (15/85) |
| TFT | 2.4070 | |
| TCN-BiGRU | 2.4309 | |
| TCN | 2.4339 | |
| GRU | 2.5385 | |
| `giovani_ens_e8_pp_map` (reference) | 2.4210 | |

Chosen: 20 % TCN + 55 % TFT + 25 % TCN-BiGRU, 2.3916 h: -0.029 h against the reference, 90 % interval
[-0.038, -0.021].

## Kaggle (public score)

| Submission | Public score (h) |
|---|---|
| TCN 20 % + TFT 55 % + TCN-BiGRU 25 % (3 + 2 + 2 seeds, trained on every station) | 2.37724 |
| `giovani_ens_e8_pp_map` | 2.39848 |
| TCN, 3 seeds | 2.41622 |

## More copies of each network (17/12/2026)

Same members and weights (20 / 55 / 25), with more seeds: TCN 6 (`yanis_tcn_spatial_seeds345` added), TFT 5
(`yanis_tft_spatial_seeds34` added), TCN-BiGRU 3 (seed 2 of `yanis_hybrid_spatial` added).

| Ensemble | `cb_mae_main` (h) | Difference, 90 % interval |
|---|---|---|
| **6 TCN + 5 TFT + 3 TCN-BiGRU (chosen)** | **2.3769** | |
| Same, weights cross-fitted | 2.3784 | |
| Without the TFT | 2.3914 | +0.0145 [+0.006, +0.024] |
| Without the TCN-BiGRU | 2.3824 | +0.0055 [+0.001, +0.010] |
| Without the TCN | 2.3778 | +0.0009 [-0.002, +0.004] |
| 3 TCN + 3 TFT + 2 TCN-BiGRU (previous) | 2.3916 | +0.0147 [+0.006, +0.026] |

With `paired_comparison` (the bootstrap of `lw compare`), the intervals of the two member ablations are
[+0.0093, +0.0200] (without the TFT) and [+0.0024, +0.0085] (without the TCN-BiGRU); the report uses these
(DEC-066).

Bagging by station (each copy trained without about 5 stations), TCN-BiGRU, 3 copies: 2.3983 against 2.4088
for 3 normal copies, difference -0.0105 [-0.043, +0.013]; 2.3743 against 2.3769 in the ensemble. Not kept: no
proven gain.

The previous ensemble (8 networks) trains in 1771 s on the T4 with the code of `submission/`, and
predicts the test folder in 53 s.
