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
