# Retail sales forecasting on the M5 (Walmart) data

28-day daily sales forecasts for 30,490 item-store series in 10 Walmart stores (California, Texas, Wisconsin), summed up the product and store hierarchy.

Results page: https://ryminhsu.github.io/retail-demand-forecast/

![Error by aggregation level](figures/error_by_level.png)

## Setup

Forecast the next 28 days of unit sales for every item in every store. Prices and the calendar for those days are known, as in the competition.

| Period | Dates | Used for |
|---|---|---|
| Train | to 27 Mar 2016 | fitting |
| Validation | 28 Mar to 24 Apr 2016 | early stopping, model choice |
| Test | 25 Apr to 22 May 2016 | final scores |

The test window is the M5 public-leaderboard period, so scores don't compare directly with the final leaderboard.

## Results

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

## Models

- **Same weekday last week** and **28-day average**: references.
- **LightGBM**: one Tweedie model across all series, one model per forecast week so no forecast feeds into another. Lag, rolling, price and calendar features.
- **GRU (DeepAR-style)**: encoder-decoder for all series with a negative-binomial output. Averaged over 5 seeds.
- **Average** of LightGBM and GRU.

Higher levels are bottom-up sums. WRMSSE is the official M5 metric; WAPE is added because it is easier to read.

## Limitations

- One 28-day test window.
- Zero sales are taken at face value, though some are stock-outs.
- Point forecasts only; the GRU's quantiles were not evaluated.

## Run it

Needs about 10 GB of free memory for LightGBM.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python src/fetch_data.py      # ~50 MB
.venv/bin/python src/prepare.py
.venv/bin/python src/make_map.py
.venv/bin/python src/train.py base
.venv/bin/python src/train.py lgb       # about 1.5 h on a laptop
.venv/bin/python src/train.py nn 5      # about 2 h on Apple MPS
.venv/bin/python src/train.py merge
.venv/bin/python src/evaluate.py
.venv/bin/python src/build_dashboard.py
```

## Data

- [M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy), data from Walmart via the [Nixtla mirror](https://github.com/Nixtla/m5-forecasts). Research and education use under the competition terms.
- Makridakis, Spiliotis and Assimakopoulos (2022). M5 accuracy competition: Results, findings, and conclusions. *International Journal of Forecasting* 38(4). https://doi.org/10.1016/j.ijforecast.2021.11.013
- Boundaries: [Natural Earth](https://www.naturalearthdata.com/)

Raw data is not stored here; `fetch_data.py` downloads it.
