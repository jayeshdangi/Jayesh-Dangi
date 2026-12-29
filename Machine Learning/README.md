# Cryptocurrency Price Sequence Analysis

**Research and education only. Not financial advice. Results are highly uncertain;
do not trade or invest on them.**

## Question
Can a small recurrent network (GRU) tell from the past 30 days whether Bitcoin will
close up or down the next day?

## Method
- Data: Coin Metrics daily `PriceUSD`, 2015-01-01 to 2026-05-23
  (https://github.com/coinmetrics/data, CC BY-NC 4.0: non-commercial use).
- Inputs: six features computed from past prices only (returns, volatility,
  distance from moving averages).
- Walk-forward: one test period per year, 2019-2026. Training uses only earlier data,
  with the 180 days before each test year held out for early stopping and a 1-day gap.
  The scaler is fit on training data only. Five random seeds are averaged.
- Baselines: training-period base rate, logistic regression, "repeat today's direction".

## Results (2,699 out-of-sample days)
| Model | Accuracy | AUC (within year) | Log loss |
|---|---|---|---|
| GRU | 51.5% | 0.524 | 0.6922 |
| Logistic regression | 50.8% | 0.507 | 0.7009 |
| Base rate | 51.8% | 0.500 | 0.6937 |
| Persistence | 47.0% | 0.473 | 0.7042 |

**No demonstrated, usable edge.**
- The GRU is slightly less accurate than always guessing the majority class
  (difference -0.3 points, 95% interval -1.4 to +0.9).
- Its log loss improvement over the base rate is tiny and the interval includes zero.
- AUC is marginally above 0.5 (95% interval about 0.500 to 0.546). This is borderline,
  one of several metrics examined, and not evidence of a profitable signal.
- It predicts "up" on most days (75% to nearly 100%, depending on the year).

**Sanity check:** on synthetic data with a planted momentum signal, the same pipeline
reaches 62% accuracy against a 52% base rate. It can find a strong signal; logistic
regression does about as well there.

## Limits
One asset, daily prices only, one small architecture, no tuning search. No trading
costs, slippage or profit simulation. The bootstrap intervals cover sampling noise in
the test days, not changes in market regime or choices made in designing the study.
Trying many variants on these same test years would inflate apparent skill.

## Run
    pip install numpy pandas scikit-learn matplotlib torch
    curl -LO https://raw.githubusercontent.com/coinmetrics/data/master/csv/btc.csv
    python rnn_direction.py btc.csv --control

Newer data or different library versions can shift the numbers.
