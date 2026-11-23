# Retail sales forecasting on the M5 (Walmart) data

Daily unit sales forecasts, 28 days ahead, for 30,490 item-store series in 10 Walmart stores across California, Texas and Wisconsin. Forecasts are made per item and store and summed up the product and store hierarchy.

**Interactive results:** https://ryminhsu.github.io/retail-demand-forecast/

![Error by aggregation level](figures/error_by_level.png)

## The task

On the last day of known sales, forecast each of the next 28 days of unit sales for every item in every store. Prices and the calendar (events, SNAP days) for the forecast window are treated as known, as they were in the competition.

| Period | M5 days | Dates | Used for |
|---|---|---|---|
| Train | up to d_1885 | to 27 Mar 2016 | fitting (LightGBM: last 600 days, from Aug 2014; GRU: forecast origins from Apr 2013) |
| Validation | d_1886 to d_1913 | 28 Mar to 24 Apr 2016 | early stopping, choosing the headline model |
| Test | d_1914 to d_1941 | 25 Apr to 22 May 2016 | final scores, used once |

All models are fitted on data up to d_1885. The test forecast uses the same fitted models, with observed sales up to d_1913 as input. Refitting on the validation weeks before the test forecast would likely help a little; it was not done, so that the validation and test scores come from the same models.

The test window is the competition's public-leaderboard period, whose actuals are included in `sales_train_evaluation.csv`. Scores are therefore not comparable one-to-one with the final M5 leaderboard, which used the following 28 days.

## Results (test period)

<!--RESULTS-->
**WRMSSE** (lower is better; 1.0 is roughly the error of a one-step naive forecast in-sample). Per-level values use the competition weights; the last row is the mean over all 12 M5 levels. Bold marks the best model in each row. GRU scores are for the mean of 5 seeds; the seed SD column is the spread of single-seed scores.

| Level | Series | Last week | 28-day avg | LightGBM | GRU | Average | GRU seed SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| Total | 1 | 0.751 | 1.157 | **0.413** | 0.509 | 0.452 | ± 0.040 |
| State | 3 | 0.754 | 1.131 | **0.451** | 0.517 | 0.471 | ± 0.036 |
| Store | 10 | 0.799 | 1.122 | **0.536** | 0.578 | 0.542 | ± 0.029 |
| Category | 3 | 0.762 | 1.153 | **0.459** | 0.517 | 0.475 | ± 0.027 |
| Department | 7 | 0.817 | 1.211 | 0.537 | 0.565 | **0.534** | ± 0.033 |
| Store × department | 70 | 0.892 | 1.114 | 0.671 | 0.669 | **0.655** | ± 0.021 |
| Item × store | 30,490 | 1.100 | 0.868 | 0.831 | **0.822** | 0.822 | ± 0.000 |
| **All 12 levels (official WRMSSE)** | 42,840 | 0.870 | 1.082 | **0.606** | 0.631 | 0.606 | ± 0.021 |

**WAPE, %** (total absolute daily error over total units, same test period):

| Level | Last week | 28-day avg | LightGBM | GRU | Average |
|---|---:|---:|---:|---:|---:|
| Total | 8.6 | 11.8 | **4.4** | 5.5 | 4.8 |
| State | 8.8 | 12.9 | **5.0** | 5.9 | 5.3 |
| Store | 9.7 | 13.8 | **6.3** | 7.1 | 6.4 |
| Category | 8.9 | 12.5 | **5.0** | 6.1 | 5.4 |
| Department | 9.4 | 13.7 | **6.0** | 6.5 | 6.0 |
| Store × department | 13.2 | 16.7 | 9.8 | 9.8 | **9.6** |
| Item × store | 86.2 | 73.9 | 71.8 | **70.9** | 71.1 |

Validation WRMSSE (d_1886 to d_1913): Last week 0.923, 28-day avg 1.097, LightGBM 0.550, GRU 0.538, Average 0.528. LightGBM + GRU average had the lowest validation score and is the headline model. On the test period its WRMSSE is 30% below the same-weekday-last-week reference.

Planner view: summed to weekly store-department totals (70 series x 4 weeks, close to the level at which replenishment is planned), WAPE is 6.9% for Average and 9.0% for last week's sales. For the 300 top-selling item-store series (15% of dollar sales), the median 28-day WAPE is 37% (interquartile range 27 to 46%). 150 item-days across 50 of these series had zero sales while the forecast was 5 units or more; for steady sellers this pattern usually means the shelf was empty, not that demand disappeared.
<!--/RESULTS-->

![Total sales and forecast](figures/total_forecast.png)

![Store-level error](figures/store_map.png)

![Top sellers](figures/top_items.png)

## Models

- **Same weekday last week.** Repeats the last observed week four times. The main reference.
- **28-day average.** Flat forecast at the mean of the last 28 days.
- **LightGBM.** A single model across all 30,490 series, with a Tweedie objective (suits counts with many zeros). Direct strategy: four models, one per forecast week. The model for days 22 to 28 only uses sales at least 28 days old, the one for days 1 to 7 uses sales at least 7 days old, so no forecast feeds back into another. Features: 7 recent lags and up to 4 same-weekday lags, rolling means over 7, 28, 56, 112 and 364 days, 28-day standard deviation and share of zero days, days since the last sale, item age, price, price relative to the item's maximum and changes over 7 and 28 days, weekday, day of month, month, event name and type, SNAP day for the store's state, and item, department, category, store and state ids. Training rows are the days on which the item had a price (was on the shelf). Tree settings are common values for M5 (learning rate 0.05, 255 leaves). The number of trees was chosen by the validation WRMSSE of the full 28-day forecast, from 100 to 800 trees. Early stopping on validation RMSE was tried first; it stopped after 60 to 100 trees and gave a worse validation WRMSSE (0.567).
- **GRU (DeepAR-style).** One encoder-decoder network for all series. The encoder reads the last 112 days of sales (divided by a per-window scale) with calendar, price and SNAP inputs; the decoder reads the same known inputs for the next 28 days and outputs the mean and dispersion of a negative-binomial distribution for each day. Learned embeddings for item, department, category, store and state. Trained on randomly drawn 140-day windows with forecast origins between d_801 and d_1857 (so every target day is at or before d_1885) with the negative-binomial log-likelihood; early stopping on validation WRMSSE. The point forecast is the distribution mean, averaged over five seeds.
- **Average of LightGBM and GRU.**

Higher levels (store, department, state, total) are plain bottom-up sums of the item-store forecasts. No reconciliation method (such as MinT) was tried.

**Metrics.** WRMSSE is the official M5 metric: for each series, the RMSE over the 28 days divided by the RMSE of a one-day naive forecast on that series' own history, then weighted by dollar sales over the last 28 days before the forecast. It is computed at 12 aggregation levels and averaged. The weights here match the official `weights_validation.csv` file. WAPE (sum of absolute daily errors over total units) is added because it is easier to read: 10% WAPE means the daily forecast is off by 10% of the units sold.

## Limitations

- One 28-day test window. Results for other months, especially around holidays, may differ.
- Zero sales are taken at face value. Some are stock-outs, where demand existed but could not be met; the models learn to predict these as low demand.
- Prices for the forecast window are assumed known. In practice that holds for planned prices but not for unplanned markdowns.
- Point forecasts only. The GRU produces a full distribution, but quantiles were not evaluated.
- No refit on the validation weeks before the test forecast (see above).

## Run it

Needs about 10 GB of free memory for the LightGBM step.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python src/fetch_data.py      # ~50 MB download
.venv/bin/python src/prepare.py
.venv/bin/python src/make_map.py
.venv/bin/python src/train.py base
.venv/bin/python src/train.py lgb       # about 1.5 h on a 10-core laptop
.venv/bin/python src/train.py nn 5      # 5 GRU seeds, about 2 h on Apple MPS
.venv/bin/python src/train.py merge
.venv/bin/python src/evaluate.py
.venv/bin/python src/build_dashboard.py # writes docs/index.html
```

LightGBM and PyTorch run in separate processes because their OpenMP runtimes conflict on macOS.

## Data

- Sales, prices and calendar: [M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy), data provided by Walmart, downloaded from the [Nixtla mirror](https://github.com/Nixtla/m5-forecasts). The data is released for research and education under the competition's terms; check them before any commercial use.
- Reference: Makridakis, S., Spiliotis, E. and Assimakopoulos, V. (2022). M5 accuracy competition: Results, findings, and conclusions. *International Journal of Forecasting*, 38(4), 1346-1364. https://doi.org/10.1016/j.ijforecast.2021.11.013
- State boundaries: [Natural Earth](https://www.naturalearthdata.com/), public domain.

Raw data is not stored in this repository; `fetch_data.py` downloads it.
