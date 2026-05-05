# Strategy Plan: Cross-Sectional ML Equity Strategy for S&P 500

## Overview

Long-only, no-leverage, cross-sectional stock selection strategy using a CatBoost ranker.
Rebalances every 21 trading days. Includes a market regime filter based on SPY 200DMA.
Target: beat S&P 500 Sharpe ratio on the 2022–2025 backtest period.

---

## Architecture: What Changes vs. Baseline

| Component | Baseline | New Strategy |
|---|---|---|
| Features | 10 features: dev/mom/vol | 17 features: + short-term reversal, beta/corr to SPY, liquidity proxy |
| Target | Triple-barrier 3-class | Binary: top-quintile 21-day forward return |
| Model | CatBoostClassifier MultiClass | CatBoostClassifier Binary + walk-forward CV |
| Rebalancing | Daily (every bar) | Every 21 trading days |
| Weights | Rank-proportional, all positive signals | Inverse-vol, top-N names, max weight cap |
| Regime filter | None | SPY vs 200DMA: go to cash if SPY below 200DMA |
| Transaction costs | 0.1% per trade | 0.1% per trade (same) |

---

## 1. Feature Engineering — `get_data.py`

### Keep from baseline
- `dev5`, `dev22`, `dev252` — price deviation from MAs (mean-reversion signal)
- `ma200vs50` — MA crossover (trend signal)
- `mom5`, `mom22`, `mom252` — cross-sectional momentum ranks
- `vol5`, `vol22`, `vol252` — normalized realized volatility

### Add new features

#### Short-term reversal
```
rev1 = -pct_change(1)   # 1-day reversal (ranked cross-sectionally)
rev5 = -pct_change(5)   # 5-day reversal (ranked cross-sectionally)
```
Rationale: well-documented short-term mean-reversion factor in equities.

#### Beta / correlation to SPY
```
# Download SPY separately (or use one of the tickers if present)
beta_63  = rolling 63-day OLS beta of stock returns vs SPY returns
corr_63  = rolling 63-day correlation of stock returns vs SPY returns
```
Rationale: low-beta stocks tend to outperform on risk-adjusted basis (low-beta anomaly).

#### Liquidity proxy
```
amihud = abs(daily_return) / dollar_volume   # Amihud illiquidity ratio, rolling 22-day mean
```
Rationale: liquidity premium — less liquid stocks earn higher returns, but we want to avoid
illiquid names that are hard to trade. This feature lets the model learn the tradeoff.

### Anti-look-ahead
All features are shifted by 1 day (`X = X.shift(1)`) — same as baseline. ✓

### SPY data
SPY OHLC is downloaded alongside the universe tickers (just add "SPY" to the ticker list).
SPY is used only for feature computation, not as a tradeable asset.

---

## 2. Target Labeling — `get_data.py`

### Replace triple-barrier with top-quintile binary label

```python
def get_label(data, forward_period=21, top_quantile=0.2):
    """
    Binary label: 1 if stock's 21-day forward return is in the top 20%
    of the cross-section on that date, else 0.
    
    This directly aligns the model objective with the portfolio construction goal:
    select stocks that will be in the top quintile of future returns.
    """
    fwd_returns = data.Close.pct_change(forward_period).shift(-forward_period)
    # cross-sectional rank -> binary top-quintile label
    label = (fwd_returns.rank(axis=1, pct=True) >= (1 - top_quantile)).astype(int)
    return label
```

**Why this is better than triple-barrier:**
- Directly optimizes for what the portfolio construction does (select top performers)
- No hardcoded barrier levels (5% was arbitrary)
- Balanced classes by construction (~20% positive, ~80% negative) — no need for `auto_class_weights`
- Simpler and more defensible

**Look-ahead check:** `shift(-forward_period)` is applied to the raw label before stacking.
Features are `shift(+1)`. The model sees features at time `t` and predicts whether the stock
will be in the top quintile over `[t+1, t+22]`. No look-ahead. ✓

---

## 3. ML Model — `train.py`

### Model: CatBoostClassifier (binary)

```python
model = CatBoostClassifier(
    iterations=1000,
    learning_rate=0.05,
    depth=6,
    loss_function="Logloss",          # binary classification
    eval_metric="AUC",                # AUC is better for ranking tasks
    use_best_model=True,
    early_stopping_rounds=50,
    random_seed=42,
    verbose=100,
)
```

**Why AUC as eval metric:** We care about ranking stocks correctly (is stock A better than B?),
not about calibrated probabilities. AUC directly measures ranking quality.

### Validation: Walk-forward (Purged Time-Series CV)

The baseline uses a simple 70/30 split. This is fine but we can do better with a single
expanding-window walk-forward split that respects the time structure:

```
Train:      2017-01-01 → 2019-12-31  (3 years)
Validation: 2020-01-01 → 2021-12-31  (2 years, used for early stopping)
```

This is a single split (not k-fold) to keep it simple and fast, but it's a proper
out-of-time validation. The 2020–2021 period includes COVID crash — good stress test.

**Purging:** Because the target is 21-day forward return, there is a 21-day overlap between
the last training samples and the first validation samples. We drop the last 21 days of
training data to avoid leakage:

```python
PURGE_DAYS = 21
X_train = X[X.index.get_level_values("Date") <= train_end - pd.Timedelta(days=PURGE_DAYS)]
```

### Feature importance logging
After training, log top-20 feature importances to `artifacts/metrics/feature_importance.json`.

---

## 4. Portfolio Construction — `run_backtest.py`

### Step 1: Market Regime Filter

```python
def compute_regime_filter(backtest_data, ma_window=200):
    """
    Returns a boolean Series indexed by date.
    True  = risk-on  (SPY Close > SPY 200DMA)
    False = risk-off (SPY Close <= SPY 200DMA)
    """
    spy_close = backtest_data["Close"]["SPY"]
    spy_ma200 = spy_close.rolling(ma_window).mean()
    regime = spy_close > spy_ma200
    return regime
```

When `regime == False`: set all weights to 0 (go to cash). This avoids large drawdowns
during bear markets (2022 was a major down year — this filter is critical).

### Step 2: 21-Day Rebalancing

```python
def get_rebalance_dates(index, freq=21):
    """
    Returns every 21st trading day from the start of the backtest.
    On non-rebalance days, weights carry forward (no trading).
    """
    all_dates = index.get_level_values("Date").unique().sort_values()
    rebalance_dates = all_dates[::freq]
    return set(rebalance_dates)
```

On non-rebalance days, `size` DataFrame is filled with NaN → vectorbt carries forward
the previous allocation (no orders placed, no transaction costs).

### Step 3: Stock Selection — Top N

```python
TOP_N = 50   # top 50 names from ~500 universe ≈ top decile
```

On each rebalance date:
1. Get model predicted probability (score) for each stock
2. Apply regime filter — if risk-off, skip
3. Select top-N stocks by score
4. Compute weights

### Step 4: Inverse-Vol Weighting with Max Cap

```python
def compute_weights(scores, vol_22, top_n=50, max_weight=0.05):
    """
    1. Select top_n stocks by ML score
    2. Weight = 1 / realized_vol_22
    3. Normalize to sum = 1
    4. Cap each weight at max_weight (5%)
    5. Re-normalize after capping
    """
    top_stocks = scores.nlargest(top_n).index
    inv_vol = 1.0 / vol_22[top_stocks]
    weights = inv_vol / inv_vol.sum()
    # apply cap
    weights = weights.clip(upper=max_weight)
    weights = weights / weights.sum()
    return weights
```

**Why inverse-vol:**
- Equalizes risk contribution across positions (poor man's risk parity)
- Avoids over-concentration in high-vol names
- Simple and defensible

**Why 5% max cap:**
- Prevents single-name concentration
- With 50 names, equal weight = 2%, so 5% cap allows some tilt but limits blow-up risk

### Step 5: vectorbt Integration

```python
# Build full weight matrix (dates x tickers), NaN on non-rebalance days
weights_df = pd.DataFrame(0.0, index=all_dates, columns=all_tickers)

for date in rebalance_dates:
    if regime[date]:  # risk-on
        w = compute_weights(scores.loc[date], vol_22.loc[date], TOP_N, MAX_WEIGHT)
        weights_df.loc[date] = w
    else:             # risk-off: go to cash
        weights_df.loc[date] = 0.0

# Forward-fill between rebalance dates (hold positions)
# But vectorbt handles this natively with targetpercent + NaN = no order
# So we set NaN on non-rebalance days:
weights_df.loc[~weights_df.index.isin(rebalance_dates)] = np.nan

pf = vbt.Portfolio.from_orders(
    close=close,
    price=price,          # next-day open (same as baseline)
    size=weights_df,
    size_type="targetpercent",
    group_by=True,
    cash_sharing=True,
    freq="1d",
    init_cash=cfg["init_cash"],
    fees=cfg["fees"],
)
```

---

## 5. Data Flow Diagram

```
S&P 500 Historical Components CSV
        |
        v
get_raw_data()  ──── yfinance download (OHLC + SPY)
        |
        v
generate_features()
  ├── dev5, dev22, dev252, ma200vs50   (MA deviation)
  ├── mom5, mom22, mom252              (cross-sectional momentum ranks)
  ├── vol5, vol22, vol252              (normalized volatility)
  ├── rev1, rev5                       (short-term reversal ranks)  [NEW]
  ├── beta_63, corr_63                 (beta/corr to SPY)           [NEW]
  └── amihud_22                        (Amihud illiquidity)         [NEW]
        |
        v
get_label()  →  binary top-quintile 21-day forward return          [CHANGED]
        |
        v
  ┌─────────────────────────────────────────┐
  │  X_train / y_train  (2017–2021)         │
  │  X_backtest / y_backtest (2022–2025)    │
  └─────────────────────────────────────────┘
        |
        v
train()
  ├── Walk-forward split (train 2017–2019, val 2020–2021)
  ├── Purge last 21 days of train
  ├── CatBoostClassifier(Logloss, AUC, early_stopping=50)
  └── Save model.joblib + feature_importance.json
        |
        v
run_backtest()
  ├── Predict scores on X_backtest
  ├── compute_regime_filter()  (SPY 200DMA)
  ├── get_rebalance_dates()    (every 21 trading days)
  ├── compute_weights()        (top-50, inverse-vol, 5% cap)
  └── vbt.Portfolio.from_orders()
        |
        v
  artifacts/
  ├── plots/pnl.png
  └── metrics/backtest_metrics.json
```

---

## 6. Files to Modify

### `equity_project/src/get_data.py`
- Add SPY to ticker download list
- Add `rev1`, `rev5`, `beta_63`, `corr_63`, `amihud_22` features in `generate_features()`
- Replace `get_label()` with top-quintile binary labeling
- Add docstrings to all functions

### `equity_project/src/train.py`
- Change model to binary CatBoostClassifier with Logloss + AUC
- Replace random split with walk-forward split + purging
- Add feature importance logging
- Add docstrings

### `equity_project/src/run_backtest.py`
- Add `compute_regime_filter()` function
- Add `get_rebalance_dates()` function
- Replace `generate_weights()` with `compute_weights()` (inverse-vol, top-N, cap)
- Wire regime filter and rebalancing into `run_backtest()`
- Add docstrings

### `equity_project/src/utils.py`
- Keep `load_config()`, `save_dict()`
- `three_barrier()` and `applyPtSlOnT1()` can be kept but are no longer used
- Add docstring to `save_dict()`

### `config.yaml`
- Add new parameters: `top_n`, `max_weight`, `rebalance_freq`, `regime_ma_window`

---

## 7. Config Changes

```yaml
train_start_date: "2017-01-01"
train_end_date: "2021-12-31"
backtest_start_date: "2022-01-01"
backtest_end_date: "2025-12-31"

init_cash: 20000000
fees: 0.001

# New parameters
top_n: 50                  # number of stocks to hold
max_weight: 0.05           # max weight per stock (5%)
rebalance_freq: 21         # rebalance every N trading days
regime_ma_window: 200      # SPY moving average window for regime filter
forward_period: 21         # forward return period for labeling
top_quantile: 0.2          # top 20% = label 1
```

---

## 8. Key Design Decisions & Rationale

| Decision | Rationale |
|---|---|
| Binary target instead of triple-barrier | Directly aligns with portfolio goal; simpler; no arbitrary barrier levels |
| Top-quintile (20%) threshold | ~100 stocks labeled 1 per day from ~500 universe; balanced enough for training |
| Walk-forward CV with purging | Prevents leakage from 21-day forward return overlap; more realistic OOS estimate |
| AUC eval metric | Ranking metric — we care about ordering stocks, not calibrated probabilities |
| 21-day rebalancing | Reduces transaction costs; matches the prediction horizon |
| Inverse-vol weighting | Risk-equalizes positions; simple; well-known to improve Sharpe |
| Top-50 names | ~10% of universe; concentrated enough to add alpha, diversified enough to reduce idiosyncratic risk |
| 5% max weight cap | Prevents single-name blow-up; standard institutional constraint |
| SPY 200DMA regime filter | 2022 was a bear market; this filter would have kept us in cash for much of it, dramatically improving Sharpe |
| Long-only, no leverage | Per assignment requirements; also reduces complexity |

---

## 9. Expected Improvements vs. Baseline

- **Sharpe ratio**: Regime filter alone should significantly improve Sharpe by avoiding 2022 drawdown
- **Max drawdown**: Regime filter + inverse-vol weighting should reduce max drawdown
- **Turnover**: 21-day rebalancing vs daily → ~21x fewer trades → lower transaction costs
- **Interpretability**: Binary target is easier to explain; feature importances are logged

---

## 10. Potential Risks & Mitigations

| Risk | Mitigation |
|---|---|
| SPY data not available in yfinance | SPY is one of the most liquid ETFs; yfinance reliably provides it |
| Beta/corr features require SPY returns aligned with stock returns | Careful index alignment in pandas; SPY downloaded with same date range |
| Amihud ratio requires Volume data | Volume is already in the OHLC download |
| 21-day rebalancing means stale signals | Acceptable for mid-frequency strategy; signals are slow-moving factors |
| Regime filter may cause whipsawing | 200DMA is slow enough to avoid excessive whipsawing |
| Top-50 may be too concentrated | 5% cap + inverse-vol ensures diversification |
