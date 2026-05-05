import os
from pathlib import Path

import joblib
<<<<<<< HEAD
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split

project_path = Path(__file__).parent.parent


def instantiate_model():
    """Задаем параметры модели для обучения

    Returns:
        CatBoostClassifier: Инициированная ML модель
    """
    model = CatBoostClassifier(
        auto_class_weights="Balanced",
        loss_function="MultiClass",
        use_best_model=True,
        eval_metric="MultiClass",
        early_stopping_rounds=50,
=======
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from equity_project.src.utils import load_config, save_dict

project_path = Path(__file__).parent.parent

# Горизонты для ансамбля и их веса в финальном скоре
HORIZONS = {
    "5d":  {"forward_period": 5,  "weight": 0.25},
    "21d": {"forward_period": 21, "weight": 0.50},
    "63d": {"forward_period": 63, "weight": 0.25},
}


def instantiate_model():
    model = CatBoostClassifier(
        iterations=2000,
        learning_rate=0.03,
        depth=6,
        loss_function="Logloss",
        eval_metric="AUC",
        use_best_model=True,
        early_stopping_rounds=100,
        l2_leaf_reg=3.0,
        subsample=0.8,
        colsample_bylevel=0.8,
        auto_class_weights="Balanced",
        random_seed=42,
        verbose=200,
>>>>>>> experimental
    )
    return model


<<<<<<< HEAD
def train():
    """
    Запускаем обучении стратегии и сохраняем обученную модель
    """
    os.makedirs(project_path.as_posix() + "/models", exist_ok=True)

    # считываем обучающие данные
    X = pd.read_parquet(project_path.as_posix() + "/data/processed/X_train.parquet")
    y = pd.read_parquet(project_path.as_posix() + "/data/processed/y_train.parquet")

    # в этом моменте уместно прописать более хитрую схему валидации
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, shuffle=False, test_size=0.3
    )

    model = instantiate_model()

    # Обучаем модель с оптимальным подбором числа деревьев исходя из качества на валидации
    model.fit(y=y_train, X=X_train, eval_set=(X_val, y_val))

    # сохраняем обученную модель
    joblib.dump(model, project_path.as_posix() + "/models/model.joblib")
=======
def walk_forward_train_single(X_all, y_all, backtest_start, backtest_end,
                               retrain_months=6, forward_period=21, horizon_name="21d"):
    
    dates = X_all.index.get_level_values("Date")

    bt_start = pd.Timestamp(backtest_start)
    bt_end = pd.Timestamp(backtest_end)

    retrain_dates = pd.date_range(bt_start, bt_end, freq=f"{retrain_months}MS")
    window_boundaries = list(retrain_dates) + [bt_end + pd.Timedelta(days=1)]

    all_scores = []
    last_model = None
    feature_importance = {}

    purge_days = forward_period + 5

    for i in range(len(window_boundaries) - 1):
        window_start = window_boundaries[i]
        window_end = window_boundaries[i + 1]

        print(f"  [{horizon_name}] Window {i+1}/{len(window_boundaries)-1}: "
              f"{window_start.date()} -> {window_end.date()}")

        train_cutoff = window_start - pd.Timedelta(days=purge_days)
        val_start = train_cutoff - pd.DateOffset(months=6)

        X_train = X_all[dates < train_cutoff]
        y_train = y_all.loc[X_train.index]

        mask = y_train["target"].notna()
        X_train = X_train[mask]
        y_train = y_train[mask]

        if len(X_train) < 1000:
            print(f"    [SKIP] Too few training samples: {len(X_train)}")
            continue

        train_dates_vals = X_train.index.get_level_values("Date")
        X_val = X_train[train_dates_vals >= val_start]
        y_val = y_train.loc[X_val.index]
        X_tr = X_train[train_dates_vals < val_start]
        y_tr = y_train.loc[X_tr.index]

        if len(X_val) < 100 or len(X_tr) < 100:
            X_tr = X_train
            y_tr = y_train
            X_val = None
            y_val = None

        model = instantiate_model()
        if X_val is not None and len(X_val) > 0:
            model.fit(X=X_tr, y=y_tr, eval_set=(X_val, y_val))
        else:
            model.fit(X=X_tr, y=y_tr)

        X_window = X_all[(dates >= window_start) & (dates < window_end)]
        if len(X_window) == 0:
            continue

        preds = model.predict_proba(X_window)
        if preds.ndim == 2:
            window_scores = pd.Series(preds[:, 1], index=X_window.index)
        else:
            window_scores = pd.Series(preds, index=X_window.index)

        all_scores.append(window_scores)
        last_model = model
        fi = dict(zip(X_tr.columns.tolist(), model.get_feature_importance().tolist()))
        feature_importance = fi

    if not all_scores:
        raise ValueError(f"No walk-forward windows produced predictions for {horizon_name}!")

    scores = pd.concat(all_scores)
    return scores, last_model, feature_importance


def walk_forward_ensemble(X_all, y_horizons, backtest_start, backtest_end,
                          retrain_months=6):

    all_horizon_scores = {}
    last_model = None
    feature_importance = {}

    for horizon_name, horizon_cfg in HORIZONS.items():
        forward_period = horizon_cfg["forward_period"]

        y_path = project_path.as_posix() + f"/data/processed/y_all_{horizon_name}.parquet"
        try:
            y_h = pd.read_parquet(y_path)
        except FileNotFoundError:
            # Fallback: используем основной таргет если горизонт не найден
            if horizon_name in y_horizons:
                y_h = y_horizons[horizon_name].to_frame()
            else:
                continue

        # Выравниваем индексы
        common_idx = X_all.index.intersection(y_h.index)
        X_h = X_all.loc[common_idx]
        y_h = y_h.loc[common_idx]

        scores, model, fi = walk_forward_train_single(
            X_h, y_h,
            backtest_start=backtest_start,
            backtest_end=backtest_end,
            retrain_months=retrain_months,
            forward_period=forward_period,
            horizon_name=horizon_name,
        )

        all_horizon_scores[horizon_name] = scores

        if horizon_name == "21d":
            last_model = model
            feature_importance = fi

    # Усредняем скоры с весами
    if not all_horizon_scores:
        raise ValueError("No horizon models produced predictions!")

    # Выравниваем индексы
    common_idx = None
    for h_scores in all_horizon_scores.values():
        if common_idx is None:
            common_idx = h_scores.index
        else:
            common_idx = common_idx.intersection(h_scores.index)

    ensemble_scores = pd.Series(0.0, index=common_idx)
    total_weight = 0.0
    for horizon_name, h_scores in all_horizon_scores.items():
        w = HORIZONS[horizon_name]["weight"]
        ensemble_scores += w * h_scores.loc[common_idx]
        total_weight += w

    ensemble_scores /= total_weight

    return ensemble_scores, all_horizon_scores, last_model, feature_importance


def train():
    os.makedirs(project_path.as_posix() + "/models", exist_ok=True)
    os.makedirs(project_path.as_posix() + "/artifacts/metrics", exist_ok=True)

    cfg = load_config(project_path.parent.as_posix() + "/config.yaml")
    retrain_months = cfg.get("retrain_months", 6)

    x_all_path = project_path.as_posix() + "/data/processed/X_all.parquet"
    y_all_path = project_path.as_posix() + "/data/processed/y_all.parquet"

    try:
        X_all = pd.read_parquet(x_all_path)
        y_all = pd.read_parquet(y_all_path)
    except FileNotFoundError:
        X_train = pd.read_parquet(project_path.as_posix() + "/data/processed/X_train.parquet")
        X_backtest = pd.read_parquet(project_path.as_posix() + "/data/processed/X_backtest.parquet")
        X_all = pd.concat([X_train, X_backtest])
        X_all = X_all[~X_all.index.duplicated(keep='first')]

        y_train = pd.read_parquet(project_path.as_posix() + "/data/processed/y_train.parquet")
        y_backtest = pd.read_parquet(project_path.as_posix() + "/data/processed/y_backtest.parquet")
        y_all = pd.concat([y_train, y_backtest])
        y_all = y_all[~y_all.index.duplicated(keep='first')]

    backtest_start = cfg["backtest_start_date"]
    backtest_end = cfg["backtest_end_date"]

    y_horizons = {}
    for horizon_name in HORIZONS:
        y_path = project_path.as_posix() + f"/data/processed/y_all_{horizon_name}.parquet"
        y_horizons[horizon_name] = pd.read_parquet(y_path)

    if len(y_horizons) >= 2:
        # Ансамбль
        ensemble_scores, all_horizon_scores, last_model, feature_importance = \
            walk_forward_ensemble(
                X_all, y_horizons,
                backtest_start=backtest_start,
                backtest_end=backtest_end,
                retrain_months=retrain_months,
            )
        scores = ensemble_scores

        for h_name, h_scores in all_horizon_scores.items():
            h_scores.to_frame("score").to_parquet(
                project_path.as_posix() + f"/data/processed/wf_scores_{h_name}.parquet"
            )
    else:
        forward_period = cfg.get("forward_period", 21)
        scores, last_model, feature_importance = walk_forward_train_single(
            X_all, y_all,
            backtest_start=backtest_start,
            backtest_end=backtest_end,
            retrain_months=retrain_months,
            forward_period=forward_period,
            horizon_name="21d",
        )

    # Сохраняем последнюю модель
    joblib.dump(last_model, project_path.as_posix() + "/models/model.joblib")

    # Сохраняем скоры
    scores.to_frame("score").to_parquet(
        project_path.as_posix() + "/data/processed/wf_scores.parquet"
    )
    # Сохраняем feature importance последней модели
    fi_sorted = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:20])
    save_dict(fi_sorted, project_path.as_posix() + "/artifacts/metrics/feature_importance.json")
>>>>>>> experimental


if __name__ == "__main__":
    train()
