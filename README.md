# Leaf Wetness Duration at Unseen Weather Stations

Estimating how many hours a day leaves stay wet, at weather stations that have no wetness sensor, with an ensemble of 14 hourly neural networks. The model comes out of a detailed study of ten years of sensor data, which this page tells from the first histogram to the final architecture.

*One-week hackathon, Advanced Machine Learning module, IMT Mines Alès with INRAE (AgroClim unit) · December 2026 · Team Janaqi Fan Club*

**📄 [Report (PDF)](report/main.pdf)** · **🖥 [Slides (PDF)](slides/Daily_Leaf_Wetness_Duration.pdf)**

| | |
|---|---|
| **Result** | Mean error of **2.38 h per day** at stations never seen in training, 20 % below LightGBM on the raw inputs (2.99 h); **2.37 h** on the public Kaggle leaderboard |
| **Key idea** | A day of wetness is a sum of hours that are almost always fully dry or fully wet, so the networks predict every hour and add them up |
| **Original contributions** | Physics-informed inputs, an adapted Temporal Fusion Transformer, and a TCN-BiGRU that reads the dawn of the next day; each one measured by an ablation |
| **Method** | Whole stations held out, and no change adopted without a statistically clear gain; more than 100 tracked experiments |

## Table of contents

- [1. The problem](#1-the-problem)
- [2. How we worked](#2-how-we-worked)
- [3. Exploring the data](#3-exploring-the-data)
  - [3.1 The dataset](#31-the-dataset)
  - [3.2 What is being predicted](#32-what-is-being-predicted)
  - [3.3 When and where leaves are wet](#33-when-and-where-leaves-are-wet)
  - [3.4 What makes a leaf wet](#34-what-makes-a-leaf-wet)
  - [3.5 Clocks that do not agree](#35-clocks-that-do-not-agree)
  - [3.6 Sensors that fail](#36-sensors-that-fail)
  - [3.7 A network that changed in 2018](#37-a-network-that-changed-in-2018)
  - [3.8 Stations with their own offset](#38-stations-with-their-own-offset)
  - [3.9 Hypotheses tested](#39-hypotheses-tested)
  - [3.10 Limits of the analysis](#310-limits-of-the-analysis)
- [4. Validation](#4-validation)
- [5. Building the model](#5-building-the-model)
  - [5.1 Starting point: one row per day](#51-starting-point-one-row-per-day)
  - [5.2 From days to hours: the shared design](#52-from-days-to-hours-the-shared-design)
  - [5.3 TCN: local patterns at several scales](#53-tcn-local-patterns-at-several-scales)
  - [5.4 TFT: relating distant hours](#54-tft-relating-distant-hours)
  - [5.5 TCN-BiGRU: the night does not stop at midnight](#55-tcn-bigru-the-night-does-not-stop-at-midnight)
  - [5.6 Final ensemble](#56-final-ensemble)
- [6. Results](#6-results)
  - [6.1 From the baseline to the final model](#61-from-the-baseline-to-the-final-model)
  - [6.2 Ablation study](#62-ablation-study)
  - [6.3 Does the validation hold?](#63-does-the-validation-hold)
  - [6.4 Where the model is right and wrong](#64-where-the-model-is-right-and-wrong)
  - [6.5 Cost](#65-cost)
- [7. What did not work](#7-what-did-not-work)
- [8. Limitations and future work](#8-limitations-and-future-work)
- [9. Installation](#9-installation)
- [10. Usage](#10-usage)
- [11. Repository structure](#11-repository-structure)
- [12. Tech stack and engineering](#12-tech-stack-and-engineering)
- [13. AI usage](#13-ai-usage)
- [14. Authors and acknowledgements](#14-authors-and-acknowledgements)

## 1. The problem

**Why it matters.** Many crop diseases develop only if leaves stay wet for long enough, whether the water comes from rain, dew or fog. Leaf wetness duration is therefore a key input for deciding when to treat a crop.

**Why it is hard to get.** The sensors are delicate to maintain, and most weather stations, including those of the French national service, do not have them. INRAE equipped about fifty stations of its network. The question is whether these measurements can teach a model to estimate leaf wetness anywhere a standard weather station exists.

**The task.** For each day and station, predict `dh`, the number of hours (0 to 24) during which leaves were wet, from standard weather variables: temperature, humidity, rain, wind and radiation.

| | Stations | Years | Target |
|---|---|---|---|
| Training | 39 | 2015–2023 and 2025 | Daily and hourly wetness |
| Test | 14 others, two per climate type | 2024 and 2026 | Hidden |

The metric is the mean absolute error (MAE), in hours per day. Two things shape the whole project:

- **New places, not the future.** The weather of the day is known and the wetness is not. At a test station there is no past wetness to lean on, so classical forecasting methods do not apply.
- **Strict data rules.** No measurement from a test station and no data from a test year may be used for training or tuning, whatever the variable. Loaders enforce this in code: they raise an error instead of returning forbidden rows.

## 2. How we worked

1. **Turn the rules into code**, with guards against data leakage.
2. **Explore the data** and close every question with evidence, a confidence level and a decision.
3. **Fix the validation and the adoption rule before training any model**, so that results could not influence them.
4. **Start simple** (median, gradient boosting), then move to hourly networks.
5. **Combine** the models that survived, and measure each contribution by removing it.

## 3. Exploring the data

We spent a good part of the week here, and it paid off: every important choice of the final model answers something found in this section.

### 3.1 The dataset

The training data hold 137,356 station-days with a known target and 3.4 million hourly rows. Each day comes with about 40 daily variables, and each hour with about 10.

![Training stations by climate type, and mean wetness by month](docs/figures/stations_and_seasons.png)

The 34 mainland stations in a mapped climate type cover seven types, very unevenly: ten stations are Mediterranean and only one is in the mountains. The five others are overseas or in Corsica. The test set has exactly two stations per climate type, so a plain average over our stations would not measure what matters. This is why our metric gives each climate type the same weight ([section 4](#4-validation)).

The data are almost complete: less than 1 % of any input is missing, and 1.8 % of the targets. Gaps in the target are short (a median of one day), but a few last for months. We never fill in a missing target, and lagged features look back by date, so they never jump over a gap.

### 3.2 What is being predicted

![Distribution of the daily and hourly target](docs/figures/target_distribution.png)

Seen by day, the target is awkward: 27 % of the days are exactly at 0 h, 3 % at 24 h, and the rest spreads over the whole range. Seen by hour, it becomes simple. About two thirds of the hours are fully dry, a quarter are fully wet, and few fall in between.

The two views are consistent: adding up the 24 hourly values gives the daily target exactly on 90 % of the days, and within 0.1 h on 99 %. **A model may therefore predict hours and add them up.**

Here is what this looks like over five days at one station:

![Five days of humidity, rain and leaf wetness at Champenoux](docs/figures/hourly_example.png)

Leaves get wet on nights without a drop of rain (dew, 16 and 17 September), stay wet after a shower and through the following night (18 to 19 September), and stay dry on 20 September although humidity comes close to 90 % before dawn.

> **What it changed.** The final networks predict a wetness probability and a wet fraction for each hour. Their main loss is the absolute error of the daily sum, because the MAE rewards the median of the day, which the sum of hourly medians does not give.

### 3.3 When and where leaves are wet

![Mean wetness by hour of the day, season and climate type](docs/figures/diurnal_cycle.png)

Leaf wetness is a night phenomenon. It builds up in the evening, peaks before sunrise, and ends around 7 or 8 h UTC in summer and 10 h in winter. It is lowest in July and highest in November and December, and the Atlantic coast is about twice as wet as the Mediterranean.

One detail has large consequences: **39 % of the wet spells cross midnight**. The wetness of a day is made of the end of one night and the beginning of the next, and neither can be understood from the 24 hours of the day alone.

> **What it changed.** Every network reads the 24 to 36 hours before the day. One of them also reads the first hours of the next day ([section 5.5](#55-tcn-bigru-the-night-does-not-stop-at-midnight)).

### 3.4 What makes a leaf wet

![Wetness against humid hours, dew-point depression and time since rain](docs/figures/physics_drivers.png)

Humidity is the strongest single driver, but panel (a) also shows its limit: on days with 24 humid hours, the median wetness is 17.7 h and the middle half of the days spans 7 to 24 h. **Saturated air does not guarantee a wet leaf.** Condensation depends on how close the leaf is to the dew point, and drying depends on sun, wind and vapour-pressure deficit. These quantities are not measured directly but can be derived:

| Physical question | Features built from the raw inputs |
|---|---|
| How close is the air to saturation? | Dew point, dew-point depression, vapour-pressure deficit |
| How long did favourable conditions last? | Humid hours by night and by day, longest humid run |
| Could dew form? | Night hours that are calm, and those that also have nearly saturated air; cooling near the ground |
| Is there water left from rain? | Hours of rain, hours since the last rain |
| Where are we in the year? | Day length, day of the year |
| What happened before? | Values of the previous days, smoothed |

We tested whether these features bring information or only complexity, with the same LightGBM on three sets of inputs:

| Inputs | Error |
|---|---|
| Raw daily variables | 3.08 h |
| + daily mean, minimum and maximum of each hourly variable | 3.06 h |
| + physics features | **2.85 h** |

Generic statistics of the hourly data added almost nothing, while physically meaningful ones removed 0.23 h. About half of that gain comes from the timing of rain alone, for a reason explained in the next section. A linear model was about 0.6 h worse in every case, so the relation is not linear.

We also measured how far back the weather matters. Once the daily cycle is removed, the correlation between wetness and past humidity fades within two to three days. **Long histories are not needed**; what matters is the right hours.

### 3.5 Clocks that do not agree

By shifting the hourly data until they matched the daily values, we found that the daily variables do not all describe the same 24 hours:

| Variable | Period it covers |
|---|---|
| Leaf wetness, humidity, mean temperature | Midnight to midnight |
| Rain | 6 h to 6 h the next day |
| Minimum temperature | 18 h the day before to 18 h |

Daily rain is thus shifted by 6 hours from the target: a shower at 3 h is counted on the previous day. We rebuilt rain on the civil day from the hourly data, which explains why rain timing helped so much. The position of the radiation peak also showed that mainland stations record in UTC and overseas stations in local time.

### 3.6 Sensors that fail

![A dead sensor and a sensor stuck wet, with flagged days in red](docs/figures/sensor_failures.png)

Long runs of days at 0 h look like dry summers. They are the opposite: they happen in winter, with humid air. These are dead sensors. Others stay stuck at 24 h, one of them for seven months.

We wrote five detection rules:

- at least 30 days in a row at 0 h;
- at least 7 days in a row at the same non-zero value;
- a dry leaf on a day with at least 5 mm of rain;
- daily and hourly values that disagree by more than 2 h;
- hourly values outside the possible range.

They flag 3.6 % of the days. In our first models, these days alone carried more than 9 % of the total error. Their targets are hidden from training and evaluation, while their weather is kept, so that the days around them stay usable. We deliberately left out a sixth rule (a long wet period on a day with a dry afternoon), because night dew explains such days physically.

Impossible inputs are treated separately, with the same limits in training and prediction: rounding overshoots are clipped, and values beyond physical limits become missing.

### 3.7 A network that changed in 2018

![Wetness not explained by the weather, before and after July 2018](docs/figures/regime_2018.png)

Once the effect of humidity and rain is removed, something remains. From mid-2018 on, leaves appear wetter for the same weather, at **37 of 38 stations**, by a median of 2.2 h per day. It is a single step and not a trend: the level has been stable since. The weather does not explain it. A change of sensors, calibration or processing is the likely cause, but the data cannot tell which.

This matters because the test years come after the change. A model trained on all the years without knowing about it is about 0.7 h too low on recent ones.

> **What it changed.** The final networks learn only from targets after 1 July 2018, and models are ranked on days from 2019 on, the period that resembles the test.

### 3.8 Stations with their own offset

![Offset of each station](docs/figures/station_offset.png)

Some stations are systematically wetter or drier than their humidity suggests. Marseillan Plage, on the seashore, is 3 h above, while its Mediterranean neighbours are within 0.6 h. We hoped to borrow this offset from nearby stations, but the correlation with the nearest one is only 0.21. The offset belongs to the sensor and its immediate surroundings.

> **What it changed.** The station identifier is never an input, since it means nothing at a new station. Models are validated on whole stations left out, and no correction by station is attempted.

### 3.9 Hypotheses tested

| Hypothesis | Verdict | Evidence |
|---|---|---|
| The daily target is the sum of the hourly values | ✅ Confirmed | Equal on 90 % of the days, within 0.1 h on 99 % |
| Long dry runs are dry summers | ❌ Rejected | They occur in winter, with humid air: dead sensors |
| The wetness–weather relation is stable over the years | ❌ Rejected | One step in mid-2018, at 37 of 38 stations |
| The test stations changed in 2018 too | ❔ Plausible | Cannot be checked; the leaderboard agrees with it |
| The weather of many past days matters | ❌ Rejected | Correlation fades within two to three days |
| Any summary of the hourly data helps | ❌ Rejected | Generic statistics: −0.01 h; physics features: −0.23 h |
| Neighbouring stations reveal a station's offset | ❌ Rejected | Correlation of 0.21 with the nearest station |
| Overseas stations harm the mainland model | ❌ Rejected | No measurable effect when they are removed |
| A linear model is enough | ❌ Rejected | About 0.6 h worse |

### 3.10 Limits of the analysis

- **The cause of two main findings is unknown.** We observe the 2018 step and the station offsets, but only the network's maintenance records could explain them.
- **Some climates rest on very few stations.** One mountain station carries a seventh of the metric, so small differences between models can come from it alone.
- **The detection rules need the target.** They clean training and evaluation, but cannot warn about a failing sensor where none exists. The 30-day threshold is a cautious choice: shorter dry runs are ambiguous and were kept.
- **The test regime is an assumption.** If a test station did not change in 2018, the model will overestimate it.

The complete analysis, with every figure, is in [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb).

## 4. Validation

With only 39 stations and dozens of ideas to compare, it is easy to mistake noise for progress. The protocol was fixed before the first model:

- **Five folds of whole stations**, balanced by climate type. Each prediction is made at a station that the model has never seen, as in the test.
- **One ranking metric:** the MAE averaged over the seven climate types, on days with a working sensor from 2019 on.
- **One adoption rule:** a change is kept only if the whole 90 % interval of the difference is below zero. The interval comes from a paired bootstrap that redraws the stations 2,000 times within each climate type.
- **Several seeds.** The bootstrap measures the choice of stations, not the randomness of training. We found this out when two runs of the same model, differing only by the seed, passed the rule. Since then we have compared averages over seeds, and checked tuned models on seeds that the tuning had not used.
- **The public leaderboard only confirms.** It covers 7 stations, and training the same model twice moves its score by 0.01 h.

## 5. Building the model

### 5.1 Starting point: one row per day

Gradient boosting on daily variables is the natural baseline. LightGBM on the raw inputs reaches 2.99 h, and 2.71 h with the features of [section 3.4](#34-what-makes-a-leaf-wet) and tuning. Further features and losses brought at most 0.04 h more. The limit is the format: one row per day describes how humid a night was, but not in which order things happened.

### 5.2 From days to hours: the shared design

A first hourly network, a plain bidirectional GRU, went down to 2.54 h. The three networks of the final model push the idea further and share the same output, built to match what the data showed.

For each hour $t$ of the day, the network estimates the probability $p_t$ that the hour is wet and the fraction $d_t$ of the hour that is wet. The day is then assembled as:

```math
\widehat{dh} = q \cdot \mathrm{clip}\left(\sum_{t=1}^{24} p_t \, d_t + \delta,\; 0,\; 24\right)
```

| Term | Role | Finding behind it |
|---|---|---|
| $p_t d_t$ | Wet or dry first, then how much: a *hurdle* model | Hours are almost binary ([3.2](#32-what-is-being-predicted)) |
| $\delta$ | Correction of at most 6 h, from the daily variables | Daily variables carry extra information ([3.4](#34-what-makes-a-leaf-wet)) |
| $q$ | Probability that the day is wet at all (TCN and TFT only) | More than a quarter of the days are at 0 h ([3.2](#32-what-is-being-predicted)) |

All three networks also share their inputs and their training:

- **Hourly inputs:** temperature (under shelter and 50 cm above ground), humidity, rain, radiation and wind, plus the physics channels: dew point, dew-point depression, vapour-pressure deficit, hourly changes, and indicators of night, calm wind and dew-favourable conditions.
- **Daily context:** the daily variables and the engineered features.
- **Site and season:** coordinates, altitude, day of the year and day length. They adjust how the network reads the hours.
- **Loss:** the absolute error of the day, plus small hourly terms that teach *when* leaves are wet.

What differs is the encoder, the part that turns the hours into a representation. Each of the next three sections starts from a limit of the previous model.

### 5.3 TCN: local patterns at several scales

**Idea.** A night of dew builds up over many hours, while a shower can last one. A temporal convolutional network can look for patterns of several lengths at once.

![Architecture of the TCN member](docs/diagrams/arch_1_tcn.png)

**How it works.**

1. It reads 48 hours: the day and the 24 hours before it.
2. An *Inception* stem applies four convolutions in parallel, over 1, 3, 7 and 15 hours.
3. Four residual blocks follow, with gaps of 1, 2, 4 and 8 hours between the points they read, so the view widens at each block.
4. In each block, site and season rescale the channels (FiLM layers): the same humid evening does not mean the same thing in July on the Mediterranean coast and in November in Brittany.

**Result.** 2.41 h with 6 seeds, 0.13 h better than the GRU. It became our reference.

**What it leaves open.** A convolution relates nearby hours directly, but distant ones only through several layers. Yet rain in the afternoon and dew the next morning belong to the same story.

Code: [`dhruv_tcn.py`](src/leafwet/models/dhruv_tcn.py)

### 5.4 TFT: relating distant hours

**Idea.** Keep the inputs, the output and the training of the TCN, and replace the encoder with attention, which compares any two hours directly. Since nothing else changes, the comparison measures the encoder alone.

![Architecture of the TFT member](docs/diagrams/arch_2_tft.png)

**How it works.**

1. **Variable selection** gives each input its own representation and decides, for every hour, how much each one counts.
2. A **bidirectional LSTM** reads the 48 hours in both directions.
3. **Static enrichment** adds site and season to every hour.
4. **Self-attention** with 4 heads compares every hour with all the others.
5. A **gate** after each step lets the network skip what it does not need.

**What we adapted.** The original Temporal Fusion Transformer forecasts the future, so it hides later hours and predicts quantiles. Here the weather of the whole day is known: nothing is hidden, the LSTM reads both ways, and the loss is the absolute error.

**Result.** 2.39 h with 5 seeds, the best single model: 0.02 h better than the TCN, with a 90 % interval of 0.01 to 0.04 h.

**What it leaves open.** Like the TCN, it stops at midnight, in the middle of the night.

Code: [`yanis_tft.py`](src/leafwet/models/yanis_tft.py)

### 5.5 TCN-BiGRU: the night does not stop at midnight

**Idea.** Since 39 % of the wet spells cross midnight, show the network how the night ends. The weather of the next morning is known when the estimate is made the day after.

![Architecture of the TCN-BiGRU member](docs/diagrams/arch_3_tcn_bigru.png)

**How it works.**

1. It reads 66 hours: 36 before the day, the day itself, and the first 6 hours of the next day. Only weather is read ahead, never wetness.
2. Dilated convolutions extract local patterns as in the TCN. *Squeeze-and-excitation* layers then weigh the channels according to the whole window.
3. A **bidirectional GRU** runs over the sequence, so information from the next dawn can flow back to the evening.
4. The daily context also includes five variables of the day before.

**Result.** 2.41 h with 3 seeds, level with the TCN. Its value is in the ensemble: removing it makes the final model worse, in cross-validation and on the leaderboard.

**A nuance.** Giving the next day to LightGBM, or its first 12 hours to the GRU, had not helped. We did not test the 6 hours separately from the rest of this architecture, so its contribution is measured as a whole.

Code: [`dhruv_tcn_hybrid.py`](src/leafwet/models/dhruv_tcn_hybrid.py)

### 5.6 Final ensemble

**Idea.** Average networks that read the weather differently, and average several trainings of each.

![Architecture of the final ensemble](docs/diagrams/arch_4_ensemble.png)

| Member | Hours read | Seeds | Weight | Error alone |
|---|---|---|---|---|
| TCN | 24 + 24 | 6 | 0.20 | 2.411 h |
| TFT | 24 + 24 | 5 | 0.55 | 2.388 h |
| TCN-BiGRU | 36 + 24 + 6 | 3 | 0.25 | 2.409 h |
| **Ensemble** | | **14** | | **2.378 h** |

The weights minimise the error on predictions made at held-out stations. The score of 2.378 h is measured with weights learned on the other folds, so the ensemble is not judged on the data that chose them.

![Effect of averaging seeds, and validation against the leaderboard](docs/figures/averaging_and_leaderboard.png)

Panel (a) shows where the gain comes from. **Averaging several trainings of the same network removes 0.06 to 0.07 h, three times the gap between the three architectures.** Combining them adds only 0.01 h over the best one, because their errors are almost the same (correlation above 0.97). We also tried to add the GRU and LightGBM, whose errors differ more, but they are too weak to help.

This also tells us something about the problem: networks built differently fail on the same days, which suggests that the missing information is in the data, not in the model.

## 6. Results

### 6.1 From the baseline to the final model

![Error from the first baseline to the final model](docs/figures/model_progression.png)

The two largest steps after the first LightGBM are the engineered features (−0.28 h with tuning) and the move from days to hours (−0.17 h with the GRU, then −0.13 h with the TCN). Half of the final predictions are within 1.1 h of the measurement, and 64 % within 2 h.

### 6.2 Ablation study

Each contribution is a switch of the final model. Positive values mean that the error grows without it.

| Removed | Cross-validation, 90 % interval | Public leaderboard |
|---|---|---|
| Nothing (full model) | 2.377 h | 2.369 h |
| Physics-informed inputs | **+0.070 h** [+0.041, +0.099], measured on one TFT | **+0.096 h** |
| TFT | +0.015 h [+0.009, +0.020] | −0.011 h |
| TCN-BiGRU | +0.006 h [+0.002, +0.009] | +0.018 h |

- **The physics inputs matter most**, even for networks that could in principle learn them from temperature and humidity.
- **The TCN-BiGRU** brings a small gain, confirmed by both measures.
- **The TFT** helps in cross-validation, over 39 stations, but not on the 7 public ones, where the difference is as small as the noise between two trainings. We kept it, as the rule fixed beforehand required.

### 6.3 Does the validation hold?

Yes, as far as we can check. In panel (b) of the figure in [section 5.6](#56-final-ensemble), our successive submissions rank in the same order in cross-validation and on the leaderboard, with a gap of about 0.02 h. The leaderboard uses other stations and other years, so this also fits the choice to train on the period after 2018.

### 6.4 Where the model is right and wrong

![Predicted and measured wetness at Champenoux](docs/figures/prediction_example.png)

This station was left out of training. It is the one whose error is closest to the median of the network, so it is neither a success story nor a failure. The model follows the alternation of dry and wet days, but underestimates the longest wet periods: by 3 to 5 h on days wet for more than 12 h.

![Error by climate type](docs/figures/error_by_climate.png)

The improvement is general: the final model beats both LightGBM versions in every climate type. It is most accurate in the south and least in the mountains, where only one station is available.

![Calibration, error by month and error by station](docs/figures/error_analysis.png)

- **Extremes are softened.** Days wet for 24 h are underestimated by 3.7 h on average, and dry days overestimated by 1.0 h.
- **Winter is harder than summer:** about 3 h of error against 1.8 h. Nights are longer and the air often close to saturation, where humidity says little ([section 3.4](#34-what-makes-a-leaf-wet)).
- **The worst stations are those with a systematic offset** ([section 3.8](#38-stations-with-their-own-offset)). Yet correcting the median offset of every station perfectly would gain only 0.02 h overall: most of the remaining error varies from day to day.

### 6.5 Cost

| Model | Parameters | Training | Error |
|---|---|---|---|
| LightGBM, tuned | 0.26 M tree nodes | 1.4 min (laptop) | 2.71 h |
| GRU, one seed | 0.21 M | 19 min (Apple GPU) | 2.60 h |
| TCN, one seed | 0.39 M | 21 min (Apple GPU) | 2.48 h |
| TCN-BiGRU, one seed | 0.35 M | 21 min (NVIDIA T4) | 2.47 h |
| TFT, one seed | 0.32 M | 22 min (NVIDIA T4) | 2.46 h |
| **Final ensemble** | 5.0 M | 51 min (NVIDIA T4) | **2.38 h** |

Training times are those of a 5-fold cross-validation, except for the ensemble: 51 minutes is the final training of the 14 networks on all the stations. The limit set by the organisers was 6 hours. The networks are small, and a single TFT already brings most of the gain for a fraction of the cost.

## 7. What did not work

Each idea below had a reason to work and was tested on the same held-out stations. Negative values are improvements.

| Idea | Why we tried it | What happened |
|---|---|---|
| ERA5 reanalysis (clouds, soil moisture, humidity aloft) | Clear skies cool leaves at night, and stations do not measure clouds at night | LightGBM −0.002 h [−0.014, +0.008], GRU +0.003 h: no gain, so the model uses no external data |
| Physical simulation of water on a leaf | Condensation and evaporation follow known equations | Realistic (daily correlation with the measurements up to 0.74), but almost unrelated to the remaining errors (0.11 at most) |
| Nearest neighbours in weather space | Similar nights should give similar wetness | 2.96 h alone, weight of 0 in the ensemble |
| CatBoost | Alternative to LightGBM | 0.04 h worse |
| A small Transformer | Attention without the structure of the TFT | Near-zero weight in the first ensembles, then dropped |
| Next day as input of the earlier models | The night continues after midnight | LightGBM with the whole day: +0.003 h; GRU with 12 hours: +0.012 h |
| Longer tuning of the TCN | Default parameters were never optimised | Better on the tuning seed, not on new ones: −0.006 h [−0.023, +0.012] |
| Training the TCN on the years before 2018 too, with an indicator | More training data | −0.011 h [−0.028, +0.005]: not proven |
| Correcting predictions towards the median | Helped our earlier ensembles | No longer useful on the final one: +0.002 h |

One source was excluded on principle: the public archives of Météo-France contain leaf wetness measurements, which the rules forbid.

## 8. Limitations and future work

- **New stations are validated, new years are not.** Only the public leaderboard tests both at once.
- **Many variants were compared on the same folds**, so the score of the selected model is slightly optimistic.
- **The estimate comes the next morning.** The TCN-BiGRU needs the weather until 6 h the next day. Without it, the model runs at midnight for a small loss.
- **No uncertainty is given.** A range would be more useful than a single number to decide on a treatment, especially near saturation.
- **The physics ablation covers one network** in cross-validation; only the leaderboard measures it on the full ensemble.

What we would suggest to INRAE, in order of expected benefit:

1. **Measure the surroundings of the sensor** (leaf temperature, exposure). Reanalysis data, simulation and more complex networks all failed to reduce the remaining error, which points to information that the stations do not record.
2. **Document sensor and processing changes**, such as the one of 2018.
3. **Turn the detection rules of [section 3.6](#36-sensors-that-fail) into automatic alerts**, to repair a dead sensor in weeks rather than months.

## 9. Installation

Requirements: [uv](https://docs.astral.sh/uv/), and a Kaggle account that has joined the competition for the data. Developed on macOS and Linux.

```bash
git clone https://github.com/Giovanipt2/Leaf-Wetness-Duration.git && cd Leaf-Wetness-Duration
uv sync                                          # Python 3.12 and pinned dependencies
cp .env.example .env                             # then paste your Kaggle token
uv run lw download-data                          # competition data -> data/raw/
uv run lw train --experiment quickstart_lightgbm # cross-validate the first LightGBM baseline
```

The last command takes less than a minute on a laptop and prints the 2.99 h of the baseline. Without the data, `uv run pytest` still runs (on synthetic data) and `uv run lw aggregate` shows the scores of all the saved experiments.

## 10. Usage

**Experiments.** The package installs a command-line tool, `lw`:

```bash
uv run lw models                          # available models
uv run lw train --experiment <name>       # cross-validate configs/experiments/<name>.yaml -> runs/<name>/
uv run lw tune --experiment <name>        # hyperparameter search, then train the best configuration
uv run lw aggregate                       # leaderboard of every experiment
uv run lw compare --a <run> --b <run>     # is B better than A? (bootstrap over stations)
uv run lw ensemble --name <name> --members <run> <run>   # optimal weights, learned on the other folds
```

An interrupted training resumes where it stopped, and a finished one is never overwritten: to train again, give the experiment a new name.

**Final model.** [`submission/`](submission/) is self-contained and follows the interface of the organisers. `run.py` is their script, downloaded with the data:

```bash
cd data/raw/code_kit
uv run python run.py --team ../../../submission --train ../train --test ../test     # train and predict (GPU advised)
uv run python run.py --team ../../../submission --train ../train --test ../test --params '{"physics_features": false}'
```

**Figures.** `uv run python scripts/readme_figures.py` redraws the figures of this page from the data and the saved predictions.

Adding a model, building the hand-in and the other commands are described in [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) and [`docs/TEAM_GUIDE.md`](docs/TEAM_GUIDE.md).

## 11. Repository structure

```
├── src/leafwet/                    Python package and command-line tool `lw`
│   ├── cli.py, config.py           commands; strict YAML configurations with a stable hash
│   ├── data/
│   │   ├── download.py, loaders.py download and checks; CSV loaders with leakage guards
│   │   ├── cleaning.py, sensor.py  impossible values; detection of failing sensors
│   │   ├── engineered.py, build.py physics features; daily feature table
│   │   ├── sequences.py            hourly windows for the GRU and the Transformer
│   │   ├── climate.py, splits.py   climate types; folds of whole stations
│   │   └── era5.py, wetness_sim.py reanalysis data and leaf-water simulation (section 7)
│   ├── models/
│   │   ├── dhruv_tcn.py            TCN, and the output shared with the TFT
│   │   ├── yanis_tft.py            Temporal Fusion Transformer
│   │   ├── dhruv_tcn_hybrid.py     TCN-BiGRU
│   │   ├── giovani_*.py            LightGBM, CatBoost, GRU, Transformer, nearest neighbours
│   │   ├── dhruv_lstm.py           early LSTM, and helpers shared by the networks
│   │   └── baseline_*.py           median, LightGBM and MLP baselines
│   ├── training/, tuning/          cross-validation runner, checkpoints, Optuna search
│   ├── evaluation/                 metric, paired bootstrap, ensemble weights, cost
│   ├── registry/                   run folders: start, skip, resume or refuse
│   ├── kit.py                      final ensemble and its switches
│   ├── eda.py, viz/                computations and style of the analysis
│   └── utils/                      seeds, devices, atomic writes
├── submission/                     the final model as handed in
│   ├── model.py                    class `Model` with `fit`, `predict` and the three switches
│   ├── final_config.json           configuration of the 14 networks and ensemble weights
│   └── leafwet/, configs/          copy of the package and of the settings it reads
├── configs/
│   ├── data.yaml, folds.yaml       cleaning limits; cross-validation folds
│   ├── stations_climate.yaml       climate type of each training station
│   ├── models/, experiments/       default parameters; one file per experiment
│   └── final_ensemble.json         members and weights of the final model
├── runs/                           one folder per experiment: configuration, scores, cost
├── notebooks/01_eda.ipynb          exploratory data analysis, executed
├── report/                         report (LaTeX and PDF) and its figures
├── slides/                         slides of the defence (PDF)
├── docs/
│   ├── diagrams/, figures/         images of this page
│   ├── EDA_FINDINGS.md             evidence and decision for each question of the analysis
│   ├── DATA_DICTIONARY.md          variables, units and time windows
│   ├── DEVELOPMENT.md              commands for development and hand-in
│   ├── TEAM_GUIDE.md               how to add and compare a model
│   └── PROJECT_DEFINITION.md, DECISIONS.md, GREEDY_LOG.md   rules, plan and working notes
├── results/                        notes on the comparison of ensembles
├── submissions/log.csv             predictions sent to Kaggle
├── scripts/                        hand-in build and checks, figures, overnight queues
├── tests/                          test suite, on synthetic data
└── pyproject.toml, uv.lock         dependencies, pinned
```

Data, trained weights and predictions are not in the repository.

## 12. Tech stack and engineering

| Layer | Tools |
|---|---|
| Deep learning | PyTorch (CUDA, Apple MPS or CPU, chosen automatically) |
| Machine learning | LightGBM, CatBoost, scikit-learn, Optuna |
| Data and statistics | pandas, NumPy, SciPy, statsmodels |
| Figures and report | Matplotlib, LaTeX |
| Quality | uv, pytest, Ruff, type hints and docstrings throughout |

Some practices made a week of parallel work by four people possible:

- **Leakage guards in the loaders**, tested like any other code.
- **One contract for every model.** Cleaning, hidden targets and folds are applied by the runner, so all results are comparable whoever trained the model.
- **Traceable runs.** Each one stores its configuration, data version, commit, hardware and cost.
- **Hand-in tested as the organisers would run it:** outside the repository, in a fresh environment, with and without each contribution.

## 13. AI usage

We used Claude Code (Anthropic) and Antigravity (Google). They wrote most of the code under our specifications, ran and monitored experiments, and helped to draft the report and this page. The team framed the problem, set the validation and the adoption rule, chose the ideas to test and the contributions to keep, and reviewed the code and the results. No generative model produces the predictions. The full declaration is in the [report](report/main.pdf).

## 14. Authors and acknowledgements

**Team Janaqi Fan Club:** Giovani Mambrim Leme, Dhruv Gupta, Yanis Blot and Abdelbasset el Hamrit.

This is coursework for a hackathon organised by IMT Mines Alès and INRAE. The subject, the data and the evaluation script come from the organisers. The measurements belong to the INRAE AgroClim network (Etalab 2.0 licence) and are not redistributed here. Climate types follow Joly et al. (2010), and the TFT is adapted from Lim et al. (2021).
