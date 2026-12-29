#!/usr/bin/env python3
"""Cryptocurrency Price Sequence Analysis

GRU (RNN) classifier for next-day price direction, evaluated walk-forward.

RESEARCH / EDUCATION ONLY. NOT FINANCIAL ADVICE. Outputs are highly uncertain
and must not be used to make trading or investment decisions.

Usage:
    python rnn_direction.py btc.csv              # CSV with 'time' and 'PriceUSD'
    python rnn_direction.py btc.csv --control    # also run the synthetic sanity check
Data used: https://github.com/coinmetrics/data  (csv/btc.csv)
Requires: numpy pandas scikit-learn matplotlib torch
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             brier_score_loss, log_loss, roc_auc_score)
from torch import nn

SEQ_LEN = 30      # days of history the RNN sees
VAL_DAYS = 180    # most recent slice before each test year, for early stopping
EMBARGO = 1       # rows dropped between splits (label horizon is 1 day)
SEEDS = (0, 1, 2, 3, 4)
DISCLAIMER = "Research/education only - NOT financial advice. Highly uncertain."


def load_prices(path, start="2015-01-01"):
    df = pd.read_csv(path, usecols=["time", "PriceUSD"], parse_dates=["time"])
    s = df.set_index("time")["PriceUSD"].loc[start:]
    s = s.loc[s.first_valid_index():s.last_valid_index()]
    if s.isna().any() or (s <= 0).any():
        raise ValueError("Missing or non-positive prices inside the series")
    if not (s.index.to_series().diff().dropna() == pd.Timedelta("1D")).all():
        raise ValueError("Dates must be consecutive days")
    return s


def make_features(price):
    """Every feature at date t uses prices up to and including t only."""
    logp = np.log(price)
    r = logp.diff()
    return pd.DataFrame({
        "ret_1d": r,
        "ret_7d": logp.diff(7),
        "vol_7d": r.rolling(7).std(),
        "vol_30d": r.rolling(30).std(),
        "gap_ma7": logp - logp.rolling(7).mean(),
        "gap_ma30": logp - logp.rolling(30).mean(),
    }).dropna()


def make_dataset(price):
    feats = make_features(price)
    nxt = np.log(price).diff().shift(-1).reindex(feats.index)
    keep = nxt.notna()  # the last day has no known outcome
    feats, nxt = feats[keep], nxt[keep]
    return feats, (nxt > 0).astype(int).to_numpy()


def windows(x, idx):
    return np.stack([x[i - SEQ_LEN + 1:i + 1] for i in idx]).astype(np.float32)


def splits(dates, first_test_year):
    """Expanding-window folds: train < validation < test, never shuffled in time."""
    for year in range(first_test_year, dates[-1].year + 1):
        test = np.where(dates.year == year)[0]
        val_end = test[0] - EMBARGO
        val = np.arange(val_end - VAL_DAYS, val_end)
        train = np.arange(SEQ_LEN - 1, val[0] - EMBARGO)
        yield year, train, val, test


class GRUClassifier(nn.Module):
    def __init__(self, n_features, hidden=16):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, batch_first=True)
        self.drop = nn.Dropout(0.3)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        _, h = self.gru(x)
        return self.out(self.drop(h[-1])).squeeze(-1)


def train_gru(xtr, ytr, xva, yva, seed, max_epochs=60, patience=8):
    torch.manual_seed(seed)
    model = GRUClassifier(xtr.shape[2])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()
    xtr, ytr = torch.from_numpy(xtr), torch.from_numpy(ytr).float()
    xva, yva = torch.from_numpy(xva), torch.from_numpy(yva).float()
    best, best_state, bad = np.inf, None, 0
    for _ in range(max_epochs):
        model.train()
        for b in torch.randperm(len(xtr)).split(128):  # shuffles within training only
            opt.zero_grad()
            loss_fn(model(xtr[b]), ytr[b]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            v = loss_fn(model(xva), yva).item()
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model.eval()


def walk_forward(price, first_test_year=2019, verbose=True):
    feats, y = make_dataset(price)
    raw, dates = feats.to_numpy(), feats.index
    rows = []
    for year, tr, va, te in splits(dates, first_test_year):
        assert tr.max() < va.min() and va.max() < te.min()
        fit_rows = raw[:tr.max() + 1]  # scaler sees training period only
        x = np.clip((raw - fit_rows.mean(0)) / fit_rows.std(0), -5, 5)
        xtr, xva, xte = windows(x, tr), windows(x, va), windows(x, te)

        probs = []
        for seed in SEEDS:
            m = train_gru(xtr, y[tr], xva, y[va], seed)
            with torch.no_grad():
                probs.append(torch.sigmoid(m(torch.from_numpy(xte))).numpy())

        logit = LogisticRegression(C=0.01, max_iter=2000)
        logit.fit(xtr.reshape(len(tr), -1), y[tr])

        rows.append(pd.DataFrame({
            "date": dates[te], "fold": year, "y": y[te],
            "GRU": np.mean(probs, axis=0),
            "Logistic": logit.predict_proba(xte.reshape(len(te), -1))[:, 1],
            "Base rate": y[tr].mean(),
            # repeats today's direction; 0.55/0.45 is an arbitrary confidence
            "Persistence": np.where(raw[te, 0] > 0, 0.55, 0.45),
        }))
        if verbose:
            print(f"  fold {year}: train {dates[tr[0]].date()}..{dates[tr[-1]].date()} "
                  f"| val ..{dates[va[-1]].date()} | test {len(te)} days", flush=True)
    return pd.concat(rows, ignore_index=True)


def block_bootstrap(pred, stat, block=30, n=2000, seed=0):
    """95% interval from resampling contiguous blocks (keeps short-run dependence)."""
    rng = np.random.default_rng(seed)
    size = len(pred)
    vals = []
    for _ in range(n):
        starts = rng.integers(0, size - block + 1, size=size // block + 1)
        idx = (starts[:, None] + np.arange(block)).ravel()[:size]
        vals.append(stat(pred.iloc[idx]))
    return np.percentile(vals, [2.5, 97.5])


def summarise(pred):
    out = {}
    for name in ["GRU", "Logistic", "Base rate", "Persistence"]:
        p, y = pred[name], pred["y"]
        out[name] = {
            "accuracy": accuracy_score(y, p > 0.5),
            "balanced_acc": balanced_accuracy_score(y, p > 0.5),
            # AUC within each year, then averaged, so yearly base-rate shifts don't count
            "auc": np.mean([roc_auc_score(g["y"], g[name]) if g[name].nunique() > 1
                            else 0.5 for _, g in pred.groupby("fold")]),
            "log_loss": log_loss(y, p),
            "brier": brier_score_loss(y, p),
        }
    return pd.DataFrame(out).T


def plot(pred, path):
    fig, ax = plt.subplots(2, 1, figsize=(9, 7))
    by_year = pred.groupby("fold")
    for name in ["GRU", "Logistic", "Base rate", "Persistence"]:
        acc = by_year.apply(lambda g: ((g[name] > 0.5) == g["y"]).mean())
        ax[0].plot(acc.index, acc.values, marker="o", label=name)
    ax[0].axhline(0.5, color="grey", ls="--", lw=1)
    ax[0].set(title="Out-of-sample accuracy by test year (last year may be partial)",
              ylabel="accuracy")
    ax[0].legend(ncol=4, fontsize=8)
    ax[1].hist(pred["GRU"], bins=40)
    ax[1].axvline(0.5, color="grey", ls="--", lw=1)
    ax[1].set(title="GRU predicted probability of an up day", xlabel="P(up)", ylabel="days")
    fig.suptitle("Cryptocurrency Price Sequence Analysis (BTC, next-day direction)\n" + DISCLAIMER,
                 color="darkred")
    fig.tight_layout()
    fig.savefig(path, dpi=140)


def leakage_check(price):
    """Scrambling prices after a cut-off must not change any feature before it."""
    cut = len(price) // 2
    changed = price.copy()
    changed.iloc[cut:] *= np.random.default_rng(1).uniform(0.5, 2, len(price) - cut)
    a, b = make_features(price), make_features(changed)
    end = price.index[cut - 1]
    pd.testing.assert_frame_equal(a.loc[:end], b.loc[:end])
    print("Leakage check passed: features never use future prices.")


def positive_control(n=3000):
    """Synthetic series with a planted signal: the pipeline should find it."""
    rng = np.random.default_rng(7)
    r = np.zeros(n)
    for t in range(1, n):
        r[t] = 0.35 * r[t - 1] + rng.normal(0, 0.03)
    idx = pd.date_range("2015-01-01", periods=n, freq="D")
    pred = walk_forward(pd.Series(100 * np.exp(r.cumsum()), index=idx), 2021, verbose=False)
    print("\nPositive control (synthetic, planted momentum):")
    print(summarise(pred).round(3).to_string())


def main():
    ap = argparse.ArgumentParser(description="Cryptocurrency Price Sequence Analysis")
    ap.add_argument("csv")
    ap.add_argument("--control", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(2)

    print(DISCLAIMER)
    price = load_prices(args.csv)
    print(f"{len(price)} daily prices, {price.index[0].date()} to {price.index[-1].date()}")
    leakage_check(price)
    pred = walk_forward(price)

    print(f"\nPooled out-of-sample results ({len(pred)} days; lower log_loss/brier is better)")
    print(summarise(pred).round(4).to_string())

    print("\n95% block-bootstrap intervals:")
    hit = lambda d, c: ((d[c] > 0.5) == d["y"]).mean()
    yearly_auc = lambda d: np.mean([roc_auc_score(g["y"], g["GRU"])
                                    for _, g in d.groupby("fold") if g["y"].nunique() > 1])
    for label, stat in {
        "GRU within-year AUC (0.5 = no skill)": yearly_auc,
        "GRU accuracy": lambda d: hit(d, "GRU"),
        "GRU minus Base rate accuracy": lambda d: hit(d, "GRU") - hit(d, "Base rate"),
        "GRU minus Logistic accuracy": lambda d: hit(d, "GRU") - hit(d, "Logistic"),
        "Base rate minus GRU log loss (>0 favours GRU)":
            lambda d: log_loss(d["y"], d["Base rate"]) - log_loss(d["y"], d["GRU"]),
    }.items():
        lo, hi = block_bootstrap(pred, stat)
        print(f"  {label}: {stat(pred):+.4f}  [{lo:+.4f}, {hi:+.4f}]")

    pred.to_csv("predictions.csv", index=False)
    plot(pred, "results.png")
    if args.control:
        positive_control()
    print("\n" + DISCLAIMER)


if __name__ == "__main__":
    main()
