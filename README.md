# Leaf wetness duration at unseen weather stations

**Estimating how many hours a day leaves stay wet, at stations that have no wetness sensor, with an
ensemble of 14 hourly neural networks.**

One-week team hackathon, Advanced Machine Learning course, IMT Mines Alès with INRAE (AgroClim unit),
December 2026.

[Report (PDF, 5 pages)](report/main.pdf) · [Exploratory analysis](notebooks/01_eda.ipynb) ·
[Final model](submission/) · [Decision log](docs/DECISIONS.md)

## Highlights

- **Error of 2.38 h per day at stations never seen in training**, about 20 % below LightGBM on the
  raw inputs (2.99 h). Public Kaggle leaderboard: 2.37 h.
- **Model built from a finding in the data.** The daily target is the sum of hours that are almost
  always fully dry or fully wet, so the networks predict each hour and add them up.
- **Three original contributions, each measured by an ablation**: physics-informed inputs, an adapted
  Temporal Fusion Transformer, and a TCN-BiGRU that also reads the dawn of the next day.
- **Strict validation.** Whole stations are held out, and a change is adopted only if a paired
  bootstrap over stations shows a gain.
- **Reproducible.** Over 100 tracked runs, code-level guards against data leakage, a pytest suite, and
  a hand-in that trains in 51 minutes on one NVIDIA T4.

## The problem

Many crop diseases develop only when leaves stay wet long enough, yet few weather stations measure
leaf wetness because the sensors are delicate. The goal is to estimate the daily leaf wetness duration
`dh` (0 to 24 h) from standard weather variables such as temperature, humidity, rain, wind and
radiation.

| | Stations | Years | Target |
|---|---|---|---|
| Training | 39 | 2015–2023 and 2025 | Daily `dh` and hourly wetness |
| Test | 14 others, two per climate type | 2024 and 2026 | Hidden |

The metric is the mean absolute error (MAE), in hours per day. This is nowcasting at new places, not
forecasting: the weather of the day is known, the wetness is not.

## What the data showed

| Finding | What we did with it |
|---|---|
| 66 % of the hours are fully dry and 25 % fully wet, mostly at night. 39 % of the wet spells cross midnight | Predict hour by hour, with the hours before the day and the first hours after it |
| Saturated air does not guarantee a wet leaf: with 24 humid hours, the median duration is only 17.7 h | Add physics: dew point, dew-point depression, vapour-pressure deficit |
| Some stations have a systematic offset that the weather does not explain | Validate on whole stations, never use the station identity |
| The sensors of 37 of 38 stations read wetter after mid-2018 | Train on the data after the change only |
| 3.6 % of the days come from faulty sensors | Detect them and hide their targets |

![Share of wet hours by hour of the day, season and climate type](docs/figures/D11_diurnal_cycle.png)

*Leaf wetness by hour of the day and season, for each climate type. Leaves are wet mostly at night and
in the early morning.*

![Change of the wetness signal in mid-2018](docs/figures/D9_regime_residual.png)

*Wetness not explained by the weather. Left: it rises across the network in mid-2018. Right: the change
at each station.*

The full analysis is in the [notebook](notebooks/01_eda.ipynb) and in
[`docs/EDA_FINDINGS.md`](docs/EDA_FINDINGS.md).

## The model

Every network follows the same idea. For each hour of the day it predicts the probability that the hour
is wet and the fraction of the hour that is wet, multiplies them, and sums the 24 hours. A bounded
correction computed from the daily variables then adjusts the total. Three encoders read the weather in
different ways:

| Member | Encoder | Hours read | Seeds | Weight | Error alone |
|---|---|---|---|---|---|
| TCN | Inception stem and dilated convolutions | 24 h before + the day | 6 | 0.20 | 2.411 h |
| TFT | Variable selection, BiLSTM and self-attention | 24 h before + the day | 5 | 0.55 | 2.388 h |
| TCN-BiGRU | Dilated convolutions and a bidirectional GRU | 36 h before + the day + 6 h after | 3 | 0.25 | 2.409 h |

### Final ensemble

![Architecture of the final ensemble](docs/diagrams/arch_4_ensemble.png)

### Members

<details>
<summary><b>TCN</b>: temporal convolutional network</summary>

![Architecture of the TCN member](docs/diagrams/arch_1_tcn.png)

Code: [`dhruv_tcn.py`](src/leafwet/models/dhruv_tcn.py)
</details>

<details>
<summary><b>TFT</b>: adapted Temporal Fusion Transformer</summary>

![Architecture of the TFT member](docs/diagrams/arch_2_tft.png)

Code: [`yanis_tft.py`](src/leafwet/models/yanis_tft.py)
</details>

<details>
<summary><b>TCN-BiGRU</b>: convolutions, recurrence and the dawn of the next day</summary>

![Architecture of the TCN-BiGRU member](docs/diagrams/arch_3_tcn_bigru.png)

Code: [`dhruv_tcn_hybrid.py`](src/leafwet/models/dhruv_tcn_hybrid.py)
</details>

## Results

![Error from the first baseline to the final model](docs/figures/model_progression.png)

The cross-validation holds out whole stations (5 folds) and gives each climate type the same weight.

### Ablation

Each contribution is a switch of the final model.

| Model | Cross-validation | Public leaderboard |
|---|---|---|
| **Full model** | **2.377 h** | **2.369 h** |
| Without the physics inputs | +0.070 h, measured on one TFT | +0.096 h |
| Without the TFT | +0.015 h | −0.011 h |
| Without the TCN-BiGRU | +0.006 h | +0.018 h |

- The physics inputs matter most, in cross-validation and on the leaderboard.
- The two disagree on the TFT. The public leaderboard has only 7 stations, and training the same model
  twice already moves its score by 0.010 h. We had decided beforehand to trust the cross-validation.
- The weights of the full model were chosen on the same predictions that give 2.377 h. With weights
  learned on the other folds, the error is 2.378 h.

### Where the model is wrong

![Calibration, error by month and error by station](docs/figures/error_analysis.png)

The error is largest in winter, and the worst stations are those with a systematic offset. Measuring
the micro-climate around the sensor is the most promising next step.

### What did not help

ERA5 reanalysis data, a physical simulation of water on the leaf, CatBoost, nearest-neighbour analogues,
post-processing of the final ensemble and a short hyperparameter search of the TCN brought no proven
gain. The numbers are in the [report](report/main.pdf) and in the [decision log](docs/DECISIONS.md).

## Getting started

Requires [uv](https://docs.astral.sh/uv/) and access to the Kaggle competition for the data.

```bash
git clone https://github.com/Giovanipt2/Leaf-Wetness-Duration.git && cd Leaf-Wetness-Duration
uv sync                                          # Python 3.12 and pinned dependencies
cp .env.example .env                             # then add your Kaggle token
uv run lw download-data                          # competition data -> data/raw/
uv run lw train --experiment quickstart_lightgbm # cross-validate the LightGBM baseline
```

The last command takes about a minute on a laptop and gives the 2.99 h of the first LightGBM baseline.
Without the data, `uv run pytest` runs the tests on synthetic data and `uv run lw aggregate` shows the
scores of every saved run.

[`submission/`](submission/) holds the final model as handed in, with its own README and the commands to
train it and to run the ablation. All other commands are in
[`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md).

## Tech stack

Python 3.12 · PyTorch · LightGBM · CatBoost · Optuna · pandas · NumPy · scikit-learn · statsmodels ·
Matplotlib · uv · pytest · Ruff · LaTeX

## Repository structure

```
src/leafwet/     Python package and command-line tool `lw`: data, models, training, evaluation
submission/      final model in the format of the organisers' code kit
configs/         data, folds, models and experiments (YAML)
runs/            configuration, scores and cost of every experiment
notebooks/       exploratory data analysis
report/          report (LaTeX, PDF) and its figures
results/         notes on the ensemble comparison
submissions/     log of the Kaggle submissions
scripts/         build and check the hand-in, generate figures, run experiment queues
tests/           test suite, on synthetic data
docs/            findings, decisions, guides, figures and diagrams
```

| Document | Content |
|---|---|
| [`EDA_FINDINGS.md`](docs/EDA_FINDINGS.md) | Evidence and decision for each question about the data |
| [`DECISIONS.md`](docs/DECISIONS.md) | Every design decision, with its reason |
| [`DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md) | Variables, units and time windows |
| [`DEVELOPMENT.md`](docs/DEVELOPMENT.md) | Commands, hand-in and figures |
| [`TEAM_GUIDE.md`](docs/TEAM_GUIDE.md) | How to add and compare a model |
| [`PROJECT_DEFINITION.md`](docs/PROJECT_DEFINITION.md) | Rules of the hackathon and initial plan |

## Authors and acknowledgements

Team Janaqi Fan Club: Giovani Mambrim Leme, Dhruv Gupta, Yanis Blot and Abdelbasset el Hamrit.

This is coursework for the hackathon organised by IMT Mines Alès and INRAE. The subject, the data and the
evaluation script come from the organisers. The measurements belong to the INRAE AgroClim network
(Etalab 2.0 licence) and are not redistributed here.

Generative AI assistants wrote most of the code under the team's specifications and helped to run the
experiments and to draft the report. The [report](report/main.pdf) details their use.
