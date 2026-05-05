import os
from pathlib import Path

import joblib
<<<<<<< HEAD
=======
import numpy as np
>>>>>>> experimental
import pandas as pd
import vectorbt as vbt

from equity_project.src.utils import load_config, save_dict

project_path = Path(__file__).parent.parent


<<<<<<< HEAD
def generate_weights(preds):
    """Превращаем скоры ML модели в веса бумаг в портфеле

    Args:
        preds (pd.DataFrame): Датафрейм скоров ML модели

    Returns:
        pd.DataFrame: Веса бумаг в портфеле
    """
    preds_unstack = preds.unstack(level=1)

    # считаем разницу между вероятностью сигнала на лонг и вероятностью шорт сигнала
    long_prob_minus_short_prob = preds_unstack[2] - preds_unstack[0]

    # считаем ранги данного фактора. У бумаги с наибольшим фактором самый большой ранг
    signals_rank = long_prob_minus_short_prob.rank(axis=1, ascending=False, pct=False)

    # конструируем веса на основе рангов
    weights = signals_rank

    # отсеиваем бумаги, у которых вероятность падения больше вероятности роста
    weights[long_prob_minus_short_prob < 0] = 0

    # делим ранг на сумму рангов бумаг, таким образом в портфеле дается больше веса тем бумагам, которые имеют бОльшую вероятность роста (пропорционально рангу)
    weights = (weights.T / weights.sum(axis=1)).T
    weights = weights.fillna(0)
    return weights


def run_backtest():
    """
    Запускает бэктест на бэктестовых данных
    Сохраняет:
        - Основные бэктестовые метрики в /artifacts/backtest_metrics.json
        - График PnL стратегии в /artifacts/pnl.png
    """

=======
def compute_regime_filter(spy_close, ma_window=200, hysteresis=0.02):
    """Risk-on/risk-off на основе SPY vs его 200DMA с гистерезисом.

    переключаемся в risk-off только когда SPY ниже moving average
    и обратно в risk-on когда SPY выше MA

    """
    ma = spy_close.rolling(ma_window).mean()
    pct_diff = (spy_close - ma) / ma

    regime = pd.Series(1.0, index=spy_close.index)
    is_risk_on = True

    for i in range(len(spy_close)):
        if pd.isna(pct_diff.iloc[i]):
            regime.iloc[i] = 1.0
            continue

        if is_risk_on and pct_diff.iloc[i] < -hysteresis:
            is_risk_on = False
        elif not is_risk_on and pct_diff.iloc[i] > hysteresis:
            is_risk_on = True

        regime.iloc[i] = 1.0 if is_risk_on else 0.0

    return regime


def get_rebalance_dates(dates, freq=21):
    sorted_dates = sorted(dates)
    return set(sorted_dates[::freq])


def compute_weights_sector_neutral(scores, vol_22, sectors, top_n=15,
                                   max_weight=0.20, sector_max_weight=0.25,
                                   sector_min_stocks=1):
    #в каждого сектора выбираем top-K акций и ограничиваем вес каждого сектора и каждой акции
    valid_scores = scores.dropna()
    if len(valid_scores) == 0:
        return pd.Series(dtype=float)

    ticker_sectors = sectors.reindex(valid_scores.index).fillna("Unknown")
    unique_sectors = ticker_sectors.unique()
    n_sectors = len([s for s in unique_sectors if s != "Unknown"])

    if n_sectors == 0:
        return _compute_weights_simple(valid_scores, vol_22, top_n, max_weight)

    sector_counts = ticker_sectors.value_counts()
    total_stocks = sector_counts.sum()

    selected_tickers = []
    for sector in unique_sectors:
        sector_tickers = ticker_sectors[ticker_sectors == sector].index
        sector_scores = valid_scores[sector_tickers].dropna()

        if len(sector_scores) == 0:
            continue

        n_from_sector = max(
            sector_min_stocks,
            int(round(top_n * len(sector_tickers) / total_stocks))
        )
        n_from_sector = min(n_from_sector, len(sector_scores))

        top_in_sector = sector_scores.nlargest(n_from_sector).index.tolist()
        selected_tickers.extend(top_in_sector)

    if len(selected_tickers) > top_n:
        all_selected_scores = valid_scores[selected_tickers]
        selected_tickers = all_selected_scores.nlargest(top_n).index.tolist()

    if len(selected_tickers) == 0:
        return pd.Series(dtype=float)

    v = vol_22.reindex(selected_tickers).replace(0, np.nan).dropna()
    if len(v) == 0:
        n = len(selected_tickers)
        w = pd.Series(1.0 / n, index=selected_tickers)
    else:
        missing = set(selected_tickers) - set(v.index)
        if missing:
            median_vol = v.median()
            for t in missing:
                v[t] = median_vol

        inv_vol = 1.0 / v
        w = inv_vol / inv_vol.sum()

    w = w.clip(upper=max_weight)
    w = w / w.sum()

    ticker_sectors_selected = sectors.reindex(w.index).fillna("Unknown")
    for sector in ticker_sectors_selected.unique():
        sector_mask = ticker_sectors_selected == sector
        sector_weight = w[sector_mask].sum()
        if sector_weight > sector_max_weight:
            scale = sector_max_weight / sector_weight
            w[sector_mask] *= scale

    if w.sum() > 0:
        w = w / w.sum()

    return w


def _compute_weights_simple(scores, vol_22, top_n=15, max_weight=0.20):
    """Простые веса без секторной нейтральности"""
    valid_scores = scores.dropna()
    if len(valid_scores) == 0:
        return pd.Series(dtype=float)

    n = min(top_n, len(valid_scores))
    top_stocks = valid_scores.nlargest(n).index

    v = vol_22.reindex(top_stocks).replace(0, np.nan).dropna()
    if len(v) == 0:
        w = pd.Series(1.0 / n, index=top_stocks)
        return w

    inv_vol = 1.0 / v
    w = inv_vol / inv_vol.sum()

    w = w.clip(upper=max_weight)
    w = w / w.sum()

    return w


def apply_turnover_control(new_weights, prev_weights, max_turnover=0.3):
    """
    Если суммарное изменение весов > max_turnover, масштабируем изменения
    чтобы уложиться в лимит. Это снижает транзакционные издержки.
    """
    if prev_weights is None or prev_weights.sum() == 0:
        return new_weights

    # Выравниваем индексы
    all_tickers = new_weights.index.union(prev_weights.index)
    new_w = new_weights.reindex(all_tickers, fill_value=0.0)
    prev_w = prev_weights.reindex(all_tickers, fill_value=0.0)

    delta = new_w - prev_w
    turnover = delta.abs().sum() / 2  # /2 потому что сумма покупок = сумме продаж

    if turnover <= max_turnover:
        return new_w

    scale = max_turnover / turnover
    adjusted = prev_w + delta * scale

    adjusted = adjusted.clip(lower=0)

    if adjusted.sum() > 0:
        adjusted = adjusted / adjusted.sum()

    return adjusted


def compute_vol_target_scale(close, target_vol=0.15, lookback=22, min_scale=0.3, max_scale=1.0):
    """
    Когда vol ниже целевого (target) — увеличиваем экспозицию (до max_scale).
    Когда vol выше целевого  — уменьшаем (до min_scale).
    """
    # Средний дневной return по всем акциям (прокси на портфельный return)
    daily_rets = close.pct_change().mean(axis=1)
    realized_vol = daily_rets.rolling(lookback).std() * np.sqrt(252)

    target_daily_vol = target_vol
    scale = target_daily_vol / realized_vol.replace(0, np.nan)
    scale = scale.clip(lower=min_scale, upper=max_scale)
    scale = scale.fillna(max_scale)  # если нет данных — полная экспозиция

    return scale


def run_backtest():
>>>>>>> experimental
    os.makedirs(project_path.as_posix() + "/artifacts/plots", exist_ok=True)
    os.makedirs(project_path.as_posix() + "/artifacts/metrics", exist_ok=True)

    cfg = load_config(project_path.parent.as_posix() + "/config.yaml")

<<<<<<< HEAD
    # считываем бэктестовые данные и ML модель
    X_backtest = pd.read_parquet(
        project_path.as_posix() + "/data/processed/X_backtest.parquet"
    )
=======
    top_n = cfg.get("top_n", 15)
    max_weight = cfg.get("max_weight", 0.20)
    rebalance_freq = cfg.get("rebalance_freq", 7)
    regime_ma_window = cfg.get("regime_ma_window", 200)
    regime_hysteresis = cfg.get("regime_hysteresis", 0.02)
    regime_bear_equity = cfg.get("regime_bear_equity", 0.3)
    max_turnover = cfg.get("max_turnover", 0.3)
    sector_max_weight = cfg.get("sector_max_weight", 0.25)
    sector_min_stocks = cfg.get("sector_min_stocks", 1)
    target_vol = cfg.get("target_vol", 0.15)
>>>>>>> experimental

    backtest_data = pd.read_parquet(
        project_path.as_posix() + "/data/raw/backtest_data.parquet", engine="pyarrow"
    )

<<<<<<< HEAD
    # производим инференс модели
    model = joblib.load(project_path.as_posix() + "/models/model.joblib")
    preds = model.predict_proba(X_backtest)
    preds = pd.DataFrame(preds, index=X_backtest.index)

    # избавляемся от полностью пустых колонок котировок
    close = backtest_data.Close.dropna(axis=1, how="all")
    size = generate_weights(preds)
    price = backtest_data.shift(-1).Open[list(set(close.columns) & set(size.columns))]
    close = close[price.columns]
    size = size[price.columns]

    # формируем портфель на основе сигналов
=======
    spy_close = pd.read_parquet(
        project_path.as_posix() + "/data/raw/spy_close.parquet"
    )["SPY"]

    bt_start = cfg["backtest_start_date"]
    bt_end = cfg["backtest_end_date"]
    spy_bt = spy_close[(spy_close.index >= bt_start) & (spy_close.index <= bt_end)]

    regime = compute_regime_filter(spy_bt, regime_ma_window, regime_hysteresis)

    wf_scores_path = project_path.as_posix() + "/data/processed/wf_scores.parquet"
    try:
        scores_df = pd.read_parquet(wf_scores_path)
        scores = scores_df["score"]
    except FileNotFoundError:
        X_backtest = pd.read_parquet(
            project_path.as_posix() + "/data/processed/X_backtest.parquet"
        )
        model = joblib.load(project_path.as_posix() + "/models/model.joblib")
        preds = model.predict_proba(X_backtest)
        if preds.ndim == 2:
            scores = pd.Series(preds[:, 1], index=X_backtest.index)
        else:
            scores = pd.Series(preds, index=X_backtest.index)

    scores_unstacked = scores.unstack(level="Ticker")

    X_backtest = pd.read_parquet(
        project_path.as_posix() + "/data/processed/X_backtest.parquet"
    )
    if "vol22" in (X_backtest.columns.get_level_values(0)
                   if isinstance(X_backtest.columns, pd.MultiIndex)
                   else X_backtest.columns):
        vol_22 = X_backtest["vol22"].unstack(level="Ticker")
    else:
        vol_22 = backtest_data.Close.pct_change().rolling(22).std()

    sector_path = project_path.as_posix() + "/data/raw/sectors.parquet"
    try:
        sectors = pd.read_parquet(sector_path)["sector"]
    except FileNotFoundError:
        sectors = None

    close = backtest_data.Close.dropna(axis=1, how="all")
    all_dates = close.index.sort_values()
    all_tickers = close.columns

    vol_scale = compute_vol_target_scale(close, target_vol=target_vol)

    rebalance_dates = get_rebalance_dates(all_dates, rebalance_freq)

    weights_df = pd.DataFrame(np.nan, index=all_dates, columns=all_tickers)
    prev_weights = None  # для turnover control

    risk_off_count = 0
    risk_on_count = 0

    for dt in all_dates:
        if dt not in rebalance_dates:
            continue

        # Regime check с гистерезисом
        if dt in regime.index:
            regime_val = regime.loc[dt]
        else:
            regime_val = 1.0

        if regime_val < 1.0:
            risk_off_count += 1
            if regime_bear_equity <= 0:
                weights_df.loc[dt] = 0.0
                prev_weights = pd.Series(0.0, index=all_tickers)
                continue
            equity_fraction = regime_bear_equity
        else:
            risk_on_count += 1
            equity_fraction = 1.0

        if dt not in scores_unstacked.index:
            weights_df.loc[dt] = 0.0
            prev_weights = pd.Series(0.0, index=all_tickers)
            continue

        day_scores = scores_unstacked.loc[dt]

        if dt in vol_22.index:
            day_vol = vol_22.loc[dt]
        else:
            day_vol = pd.Series(1.0, index=day_scores.index)

        if sectors is not None:
            w = compute_weights_sector_neutral(
                day_scores, day_vol, sectors,
                top_n=top_n, max_weight=max_weight,
                sector_max_weight=sector_max_weight,
                sector_min_stocks=sector_min_stocks,
            )
        else:
            w = _compute_weights_simple(day_scores, day_vol, top_n, max_weight)

        if len(w) == 0:
            weights_df.loc[dt] = 0.0
            prev_weights = pd.Series(0.0, index=all_tickers)
            continue

        vol_s = vol_scale.loc[dt] if dt in vol_scale.index else 1.0
        w = w * equity_fraction * vol_s

        w_full = pd.Series(0.0, index=all_tickers)
        for t in w.index:
            if t in w_full.index:
                w_full[t] = w[t]

        w_full = apply_turnover_control(w_full, prev_weights, max_turnover)

        weights_df.loc[dt] = w_full
        prev_weights = w_full.copy()

    # Цена исполнения: open следующего дня
    price = backtest_data.shift(-1).Open
    common_tickers = list(
        set(close.columns) & set(weights_df.columns) & set(price.columns)
    )
    common_tickers.sort()

    close = close[common_tickers]
    price = price[common_tickers]
    size = weights_df[common_tickers]

>>>>>>> experimental
    init_cash = cfg["init_cash"]
    fees = cfg["fees"]

    pf = vbt.Portfolio.from_orders(
        close=close,
        price=price,
        size=size,
        size_type="targetpercent",
        group_by=True,
        cash_sharing=True,
        freq="1d",
        init_cash=init_cash,
        fees=fees,
    )

<<<<<<< HEAD
    # сохраняем PnL график
    pf.plot().write_image(project_path.as_posix() + "/artifacts/plots/pnl.png")

    # сохраняем метрики бэктеста
=======
    fig = pf.plot()
    fig.write_html(project_path.as_posix() + "/artifacts/plots/pnl.html")
    fig.write_image(project_path.as_posix() + "/artifacts/plots/pnl.png")

>>>>>>> experimental
    backtest_metrics = pf.stats().to_dict()
    save_dict(
        backtest_metrics,
        project_path.as_posix() + "/artifacts/metrics/backtest_metrics.json",
    )

<<<<<<< HEAD
=======
    print("BACKTEST RESULTS")
    for key in ["Total Return [%]", "Sharpe Ratio", "Max Drawdown [%]",
                "Total Fees Paid", "Total Trades", "Win Rate [%]",
                "Sortino Ratio", "Calmar Ratio"]:
        if key in backtest_metrics:
            print(f"  {key}: {backtest_metrics[key]:.4f}" if isinstance(backtest_metrics[key], float)
                  else f"  {key}: {backtest_metrics[key]}")

>>>>>>> experimental

if __name__ == "__main__":
    run_backtest()
