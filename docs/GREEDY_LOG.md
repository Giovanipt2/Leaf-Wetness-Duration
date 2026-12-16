# Greedy log — family B (daily GBDT on our feature engineering)

Step 3.2 of PROJECT_DEFINITION §9. Order of the stages: DEC-046. Decision rule (DEC-055): a
candidate replaces the current default only if the whole 90 % interval of
`lw compare --a <default> --b <candidate>` (station bootstrap stratified by climate type, main
subset = clean days ≥ 2019) is below 0; otherwise the default, or the simpler option, is kept.

Numbers are copied from the outputs of `lw train` / `lw compare` / `lw tune`; every run is in
`runs/<experiment>/` (configs, metrics; OOF files are local). Metric: `cb_mae_main` (hours).
Winners accumulate in the `overrides` of the next stage's experiments; the model YAMLs are never
edited.

## Stage 0a — noise floor (default configuration, 3 seeds)

| Model | Seed 0 | Seed 1 | Seed 2 | Spread |
|---|---|---|---|---|
| LightGBM default | 2.7509 | 2.7486 | 2.7542 | 0.006 |
| CatBoost default (patience 100) | 2.7577 | 2.7695 | 2.8004 | 0.043 |
| CatBoost, patience 300 | 2.7494 | 2.7564 | 2.7597 | 0.010 |

- `lw compare` seed × seed: LightGBM intervals all contain 0 (largest difference 0.0056 h).
  CatBoost (patience 100): seed 2 − seed 0 = +0.043 h, interval [+0.026, +0.061] — training
  noise passes the rule. Cause: one fold of seed 2 stopped at 181 trees (others ~1,970).
- Patience 300 cuts the CatBoost spread to 0.010 h and improves every seed, but several folds
  then stop at the 3,000-tree cap, and two of three seed pairs still give intervals just above 0
  (+0.007 [+0.001, +0.013], +0.010 [+0.000, +0.020]).
- Conclusion: the station bootstrap measures station sampling with fixed predictions, not the
  training randomness; single-seed comparisons can accept seed noise (≈ 0.01 h LightGBM-like
  differences for CatBoost). Decision (DEC-056): every candidate runs 3 seeds and `lw compare` uses the mean of the
  seeds' predictions; CatBoost anchor = patience 300, cap 6,000 trees.

## Stage 0b — coarse tuning

| Model | Study | Best trial (seed 0) | 3-seed mean vs default (mean of 3 seeds) | Decision |
|---|---|---|---|---|
| LightGBM | 25 trials | 2.7115 | 2.7451 → **2.7103**, −0.035 [−0.042, −0.027] | **adopted** (`giovani_gbdt_lgbm_s0_best`) |
| CatBoost | 20 trials, anchor patience 300 / cap 6,000 | 2.7430 (anchor seed 0: 2.7477) | not run: gain ≈ 0.005, within seed noise | **kept the anchor** (`giovani_gbdt_catboost_s0_anchor`, 3-seed mean ≈ 2.754) |

LightGBM best parameters: `learning_rate` 0.0378, `num_leaves` 114, `min_data_in_leaf` 307,
`feature_fraction` 0.682, `bagging_fraction` 0.823, `lambda_l2` 0.0439.

## Kaggle calibration (public leaderboard, 7 stations)

| Submission | CV `cb_mae_main` | Public LB | Gap |
|---|---|---|---|
| `giovani_gbdt_lgbm_s0_best` (3 seeds) | 2.710 | **2.690** | −0.020 |

The CV tracks the public leaderboard closely (gap within the noise of 7 stations), which also
supports the post-2018 regime hypothesis for the test stations (DEC-040 item 5).

## Submission candidates (frozen, ready to submit)

Each candidate's test file was produced by final models trained on **all** training stations
(training length = CV median, `lw predict`); the CV value is the cross-validated estimate of the
same configuration. Files are git-ignored; the SHA-256 identifies the exact file. Submitting needs
no retraining, only the command below (after the validator and Giovani's approval).

| Date | Candidate | Composition | CV `cb_mae_main` | File (read-only copy) | SHA-256 |
|---|---|---|---|---|---|
| 2026-12-16 | `giovani_ens_e4_pp_map` | weights 0.775 GRU (10 seeds: `giovani_seq_gru_tune`, `_seeds12`, `_seeds34`, `_seeds59`) / 0.195 `giovani_gbdt_lgbm_s5_combined` / 0.030 Transformer (5 seeds) + median map | 2.5191 | `submissions/candidate_2026-12-16_ens_e4_pp_map.csv` | `34e638c6…eee76260c` |

| 2026-12-16 | **`giovani_ens_e5_pp_map`** (preferred) | weights 0.795 GRU (the same 10 seeds) / 0.205 `giovani_gbdt_lgbm_s5_combined` + median map; the Transformer is dropped: −0.0019 [−0.0032, −0.0005] vs e4 (its nested weights were noise, 0–0.085), and 5 fewer models in the kit | 2.5172 | `submissions/candidate_2026-12-16_ens_e5_pp_map.csv` | `c082fc5e…350951a3` |

```bash
uv run lw submit --file submissions/candidate_2026-12-16_ens_e5_pp_map.csv \
  --message "Ensemble e5 (GRU 10 seeds + LightGBM) + median map, CV 2.5172" --confirm
uv run lw submit --file submissions/candidate_2026-12-16_ens_e4_pp_map.csv \
  --message "Ensemble e4 (GRU 10 seeds + LightGBM + Transformer) + median map, CV 2.5191" --confirm
```

The 10-seed GRU test file is the mean of the two 5-seed files (`…seeds34.csv`, `giovani_seq_gru_seeds59.csv`),
which equals the 10-seed mean exactly (each seed's prediction already lies in [0, 24]).
