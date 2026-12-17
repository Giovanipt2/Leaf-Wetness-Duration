# Leaf wetness duration: hand-in of team Janaqi Fan Club

Giovani Mambrim Leme, Dhruv Gupta, Yanis Blot, Abdelbasset el Hamrit.
Hackathon 2026, IMT Mines Alès / INRAE.

`model.py` defines `Model` with the interface of the code kit. The model is a weighted average of
14 hourly neural networks: a temporal convolutional network (TCN, 6 seeds, weight 0.20), a
Temporal Fusion Transformer (TFT, 5 seeds, 0.55) and a TCN followed by a bidirectional GRU
(TCN-BiGRU, 3 seeds, 0.25).

## Run

Python 3.12. From the folder of the code kit, with this folder as `janaqi_fan_club`:

```bash
python -m venv env && env/bin/pip install -r janaqi_fan_club/requirements.txt
env/bin/python run.py --team janaqi_fan_club --train <train> --test <test>
```

## Original contributions (ablation)

Each one is a boolean parameter of the constructor, `True` by default.

| Parameter | Contribution | When disabled |
|---|---|---|
| `physics_features` | C1: physics-informed inputs (dew point, vapour-pressure deficit, night and humidity features) | Every network reads the raw inputs, the site, the calendar and the lags |
| `attention_model` | C2: adapted Temporal Fusion Transformer | TCN and TCN-BiGRU only, weights rescaled |
| `recurrent_model` | C3: TCN-BiGRU, which also reads the first 6 hours of the next day | TCN and TFT only, weights rescaled |

```bash
env/bin/python run.py --team janaqi_fan_club --train <train> --test <test> --params '{"physics_features": false}'
env/bin/python run.py --team janaqi_fan_club --train <train> --test <test> --params '{"attention_model": false}'
env/bin/python run.py --team janaqi_fan_club --train <train> --test <test> --params '{"recurrent_model": false}'
```

## Hardware and training time

On the full data, `fit` takes 51 minutes on an NVIDIA T4 and `predict` 1.5 minutes. The device is
chosen automatically (CUDA, then Apple MPS, then CPU). Please use a GPU: the training time on a
CPU alone was not measured.

The seeds are fixed, but some GPU operations are not deterministic. Two trainings of this model
differed by 0.11 h per day on average and by 0.010 h on the public leaderboard.

## Data

- No external data: `external_dir` is ignored.
- `fit` reads `train_dir` only. Normalisation and imputation are learned there.
- `predict` reads the inputs of `test_dir` only, never its leaf wetness columns.
- The number of epochs of each network and the ensemble weights are fixed hyperparameters, selected
  by cross-validation on the training stations and years.

## Files

| Path | Content |
|---|---|
| `model.py` | Class `Model` (interface of the kit) |
| `final_config.json` | Configuration of the 14 networks and ensemble weights |
| `configs/` | Data-cleaning settings and climate type of the stations |
| `leafwet/` | Our Python package. Start with `kit.py`, then `models/dhruv_tcn.py`, `models/yanis_tft.py` and `models/dhruv_tcn_hybrid.py` |
| `requirements.txt` | Exact package versions |

`leafwet/` is the whole package of the project, so it also contains earlier models and tools that
the final model does not use. Cross-validation, experiments and decisions are in the repository:
<https://github.com/Giovanipt2/Leaf-Wetness-Duration>.
