import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from equity_project.src.utils import load_config

warnings.filterwarnings("ignore")

project_path = Path(__file__).parent.parent


def generate_features(data, spy_close, sectors=None):
    """
    sectors нужен, чтобы включать inductry-related momentum
    (идея такая, чтобы брать не моментум всего индекса, а отдельной индустрии)
    """
    close = data["Close"]
    volume = data["Volume"]
    tickers = close.columns

    spy_rets = spy_close.reindex(close.index).pct_change()
    stock_rets = close.pct_change()

    frames = []

    def add(name, df):
        df = df.copy()
        df.columns = pd.MultiIndex.from_tuples([(name, t) for t in tickers])
        frames.append(df)

    add("dev5",      (close - close.rolling(5).mean())   / close)
    add("dev22",     (close - close.rolling(22).mean())  / close)
    add("dev252",    (close - close.rolling(252).mean()) / close)
    add("ma200vs50", (close.rolling(200).mean() - close.rolling(50).mean()) / close)

    mom5_raw = close.pct_change(5)
    mom22_raw = close.pct_change(22)
    mom252_raw = close.pct_change(252)

    add("mom5",   mom5_raw.rank(axis=1))
    add("mom22",  mom22_raw.rank(axis=1))
    add("mom252", mom252_raw.rank(axis=1))

    add("vol5",   close.rolling(5).std()   / close.rolling(5).mean())
    add("vol22",  close.rolling(22).std()  / close.rolling(22).mean())
    add("vol252", close.rolling(252).std() / close.rolling(252).mean())

    add("rev1", (-stock_rets).rank(axis=1))
    add("rev5", (-close.pct_change(5)).rank(axis=1))

    roll_w = 63
    spy_var = spy_rets.rolling(roll_w).var()
    add("beta63", stock_rets.rolling(roll_w).cov(spy_rets).div(spy_var, axis=0))
    add("corr63", stock_rets.rolling(roll_w).corr(spy_rets))

    dollar_vol = close * volume
    add("amihud22", (stock_rets.abs() / dollar_vol.replace(0, np.nan)).rolling(22).mean())

    X = pd.concat(frames, axis=1)

    # сдвигаем на 1 день чтобы не было look-ahead
    X = X.shift(1)

    # первые 260 строк пропускаем (cold start для длинных MA)
    X = X.iloc[260:, :]

    return X


def get_label(data, forward_period=21, top_quantile=0.2):
    """
    просто лэйбл - попала акция в верхний квантиль или нет
    """
    fwd_ret = data.Close.pct_change(forward_period).shift(-forward_period)
    ranks = fwd_ret.rank(axis=1, pct=True)
    label = (ranks >= (1 - top_quantile)).astype(float)
    # NaN там где нет данных
    label[fwd_ret.isna()] = np.nan
    return label


def get_multi_horizon_labels(data, top_quantile=0.2):
    horizons = {"5d": 5, "21d": 21, "63d": 63}
    labels = {}
    for name, period in horizons.items():
        labels[name] = get_label(data, forward_period=period, top_quantile=top_quantile)
    return labels


def download_sector_data(tickers):
    """Скачиваем сектора для каждого тикера через yfinance.
    """
    sectors = {}
    for i, t in enumerate(tickers):
        try:
            info = yf.Ticker(t).info
            sector = info.get("sector", "Unknown")
            sectors[t] = sector
        except Exception:
            sectors[t] = "Unknown"
    return pd.Series(sectors, name="sector")


def get_raw_data():
    """
    скачиваем OHLC
    определяем дату первого вхождения для каждого тикера
    """
    
    cfg = load_config(project_path.parent.as_posix() + "/config.yaml")
    TRAIN_START_DATE = cfg["train_start_date"]
    BACKTEST_END_DATE = cfg["backtest_end_date"]

    historical_components = pd.read_csv(
        project_path.as_posix() + "/data/pony/S&P_500_Historical_Components.csv",
        index_col=0,
    )

    historical_components[
        (historical_components.index >= TRAIN_START_DATE)
        & (historical_components.index <= BACKTEST_END_DATE)
    ]

    first_appearance_dict = {}
    for index, row in historical_components.iterrows():
        for ticker in row[0].split(","):
            if ticker not in first_appearance_dict:
                first_appearance_dict[ticker] = index

    first_appearance_dict["BF-B"] = first_appearance_dict.pop("BF.B")
    first_appearance_dict["BRK-B"] = first_appearance_dict.pop("BRK.B")

    for trash_ticker in ("DEC", "USBC", "CPWR", "TNB", "APP", "BMC", "SBNY"):
        first_appearance_dict.pop(trash_ticker)

    TICKERS = list(first_appearance_dict.keys())

    if "SPY" not in TICKERS:
        TICKERS.append("SPY")

    data = yf.download(
        TICKERS,
        TRAIN_START_DATE,
        BACKTEST_END_DATE,
        group_by="column",
        auto_adjust=True,
    )

    if "Adj Close" in data.columns:
        data.drop(columns="Adj Close", inplace=True)

    data.index = pd.to_datetime(data.index)
    data = data.astype(float)

    return data, first_appearance_dict


def get_data():
    """Основная функция: скачиваем данные, готовим фичи"""
    cfg = load_config(project_path.parent.as_posix() + "/config.yaml")

    data, first_appearance_dict = get_raw_data()

    spy_close = data["Close"]["SPY"].copy()
    spy_close.to_frame("SPY").to_parquet(
        project_path.as_posix() + "/data/raw/spy_close.parquet"
    )

    idx = pd.IndexSlice
    tradeable_tickers = [t for t in data["Close"].columns if t != "SPY"]
    data_no_spy = data.loc[:, idx[:, tradeable_tickers]]

    sector_path = project_path.as_posix() + "/data/raw/sectors.parquet"
    try:
        sectors = pd.read_parquet(sector_path)["sector"]
    except FileNotFoundError:
        sectors = download_sector_data(tradeable_tickers)
        sectors.to_frame("sector").to_parquet(sector_path)

    X = generate_features(data_no_spy, spy_close, sectors=sectors)

    top_quantile = cfg.get("top_quantile", 0.2)

    multi_labels = get_multi_horizon_labels(data_no_spy, top_quantile)

    X = X.stack(level=1, dropna=True)
    X.index.names = ["Date", "Ticker"]

    TRAIN_START_DATE = cfg["train_start_date"]
    TRAIN_END_DATE = cfg["train_end_date"]
    BACKTEST_START_DATE = cfg["backtest_start_date"]
    BACKTEST_END_DATE = cfg["backtest_end_date"]

    for ticker, first_appearance_dt in first_appearance_dict.items():
        if ticker == "SPY":
            continue
        condition_to_drop = (X.index.get_level_values("Date") < first_appearance_dt) & (
            X.index.get_level_values("Ticker") == ticker
        )
        X = X[~condition_to_drop]

    y_horizons = {}
    for horizon_name, label_df in multi_labels.items():
        y_stacked = label_df.stack(level=0, dropna=True)
        y_stacked.index.names = ["Date", "Ticker"]
        y_stacked.name = "target"
        y_horizons[horizon_name] = y_stacked

    # Общий индекс: пересечение X и всех горизонтов y
    common_idx = X.index
    for horizon_name, y_h in y_horizons.items():
        common_idx = common_idx.intersection(y_h.index)

    X = X.loc[common_idx]
    for horizon_name in y_horizons:
        y_horizons[horizon_name] = y_horizons[horizon_name].loc[common_idx]

    y = y_horizons["21d"]

    valid_tickers = X.index.get_level_values("Ticker").unique()
    data_tickers = data_no_spy["Close"].columns
    valid_tickers = valid_tickers.intersection(data_tickers)
    data_no_spy = data_no_spy.loc[:, idx[:, valid_tickers]]

    train_data = data_no_spy[
        (data_no_spy.index.get_level_values("Date") <= TRAIN_END_DATE)
        & (data_no_spy.index.get_level_values("Date") >= TRAIN_START_DATE)
    ]
    train_data.to_parquet(project_path.as_posix() + "/data/raw/train_data.parquet")

    backtest_data = data_no_spy[
        (data_no_spy.index.get_level_values("Date") <= BACKTEST_END_DATE)
        & (data_no_spy.index.get_level_values("Date") >= BACKTEST_START_DATE)
    ]
    backtest_data.to_parquet(
        project_path.as_posix() + "/data/raw/backtest_data.parquet", engine="pyarrow"
    )

    X.to_parquet(project_path.as_posix() + "/data/processed/X_all.parquet")
    y.to_frame().to_parquet(project_path.as_posix() + "/data/processed/y_all.parquet")

    for horizon_name, y_h in y_horizons.items():
        y_h.to_frame().to_parquet(
            project_path.as_posix() + f"/data/processed/y_all_{horizon_name}.parquet"
        )

    X_train = X[
        (X.index.get_level_values("Date") <= TRAIN_END_DATE)
        & (X.index.get_level_values("Date") >= TRAIN_START_DATE)
    ]
    X_train.to_parquet(project_path.as_posix() + "/data/processed/X_train.parquet")

    y_train = y.to_frame()[
        (y.index.get_level_values("Date") <= TRAIN_END_DATE)
        & (y.index.get_level_values("Date") >= TRAIN_START_DATE)
    ]
    y_train.to_parquet(project_path.as_posix() + "/data/processed/y_train.parquet")

    X_backtest = X[
        (X.index.get_level_values("Date") <= BACKTEST_END_DATE)
        & (X.index.get_level_values("Date") >= BACKTEST_START_DATE)
    ]
    X_backtest.to_parquet(
        project_path.as_posix() + "/data/processed/X_backtest.parquet"
    )

    y_backtest = y.to_frame()[
        (y.index.get_level_values("Date") <= BACKTEST_END_DATE)
        & (y.index.get_level_values("Date") >= BACKTEST_START_DATE)
    ]
    y_backtest.to_parquet(
        project_path.as_posix() + "/data/processed/y_backtest.parquet"
    )


if __name__ == "__main__":
    get_data()
