"""Подготовка данных и модели для пункта 2.4.

Цель: прогнозировать число поездок Yellow Taxi в Taxi Zone в следующий час.
Все признаки в момент t построены только из данных, доступных не позднее t.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


FACT_FILE = "fact_taxi_zone_hour_2025-01.parquet"


def load_fact_table(project_dir: Path) -> pd.DataFrame:
    """Читает объединённую витрину, созданную в пункте 2.3."""
    path = project_dir / "data" / "processed" / FACT_FILE
    if not path.exists():
        raise FileNotFoundError(f"Не найдена итоговая витрина: {path}")
    frame = pd.read_parquet(path)
    frame["event_date"] = pd.to_datetime(frame["event_date"], errors="coerce")
    frame["event_datetime"] = frame["event_date"] + pd.to_timedelta(frame["event_hour"], unit="h")
    return frame


def make_model_dataset(fact: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Строит обучающую выборку для прогноза спроса на следующий час.

    Не создаются искусственные строки для часов без поездок: итоговая витрина
    пункта 2.3 содержит только наблюдаемые сочетания zone-дата-час. Поэтому
    модель прогнозирует спрос в активных зонах/часах; это ограничение явно
    фиксируется в отчёте.
    """
    data = fact.copy().sort_values(["taxi_zone_id", "event_datetime"])
    data["day_of_week"] = data["event_datetime"].dt.dayofweek.astype("int8")
    data["day_of_month"] = data["event_datetime"].dt.day.astype("int8")
    data["is_weekend"] = (data["day_of_week"] >= 5).astype("int8")
    data["hour_sin"] = np.sin(2 * np.pi * data["event_hour"] / 24)
    data["hour_cos"] = np.cos(2 * np.pi * data["event_hour"] / 24)

    grouped = data.groupby("taxi_zone_id", sort=False)["trip_count"]
    data["trip_count_lag_1h"] = grouped.shift(1)
    data["trip_count_lag_24h"] = grouped.shift(24)
    data["trip_count_rolling_mean_3h"] = grouped.transform(
        lambda series: series.shift(1).rolling(3, min_periods=1).mean()
    )

    # Следующая строка в той же зоне должна наступать ровно через час.
    next_time = data.groupby("taxi_zone_id", sort=False)["event_datetime"].shift(-1)
    next_demand = grouped.shift(-1)
    data["target_trip_count_next_hour"] = next_demand.where(
        (next_time - data["event_datetime"]).eq(pd.Timedelta(hours=1))
    )

    # Временно разреженный resolution_hours_median не включается в модель:
    # в январской XML-выборке он известен только для малой доли строк.
    numeric_features = [
        "event_hour", "day_of_week", "day_of_month", "is_weekend", "hour_sin", "hour_cos",
        "trip_count_lag_1h", "trip_count_lag_24h", "trip_count_rolling_mean_3h",
        "collision_count", "persons_injured_sum", "service311_sample_count",
        "dot_release_count", "dot_transport_word_count",
    ]
    categorical_features = ["taxi_zone_id", "borough"]
    keep = numeric_features + categorical_features + ["event_datetime", "target_trip_count_next_hour"]
    model_data = data[keep].dropna(subset=["target_trip_count_next_hour", "trip_count_lag_1h"]).copy()
    return model_data, numeric_features, categorical_features


def split_by_time(data: pd.DataFrame, test_days: int = 3) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Разделяет наблюдения по времени: последние дни оставляет для проверки."""
    cutoff = data["event_datetime"].max().normalize() - pd.Timedelta(days=test_days - 1)
    train = data[data["event_datetime"] < cutoff].copy()
    test = data[data["event_datetime"] >= cutoff].copy()
    return train, test, cutoff


def make_linear_model(numeric_features: list[str], categorical_features: list[str]) -> Pipeline:
    """Линейная регуляризованная модель — интерпретируемая ML-база."""
    from sklearn.linear_model import Ridge

    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_features),
        ("category", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ])
    return Pipeline([("preprocessor", preprocessor), ("model", Ridge(alpha=10.0))])


def make_random_forest_model(numeric_features: list[str], categorical_features: list[str]) -> Pipeline:
    """Нелинейная ансамблевая модель деревьев для сравнения с Ridge."""
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_features),
        ("category", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ])
    model = RandomForestRegressor(
        # Ограниченная конфигурация нужна для воспроизводимого запуска на
        # обычном учебном компьютере при ~95 тыс. наблюдений.
        n_estimators=30, max_depth=14, min_samples_leaf=4, max_features=0.7,
        n_jobs=-1, random_state=42
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray, method: str) -> dict[str, float | str]:
    """Возвращает одинаковые метрики для любого метода."""
    y_pred = np.clip(np.asarray(y_pred), 0, None)
    return {
        "method": method,
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


def run_models(project_dir: Path) -> dict[str, object]:
    """Полный эксперимент 2.4: подготовка, временное разделение, обучение и оценка."""
    fact = load_fact_table(project_dir)
    data, numeric_features, categorical_features = make_model_dataset(fact)
    train, test, cutoff = split_by_time(data)
    features = numeric_features + categorical_features
    y_train = train["target_trip_count_next_hour"]
    y_test = test["target_trip_count_next_hour"]

    # Наивная база: спрос в следующий час равен спросу в текущий час.
    baseline_prediction = test["trip_count_lag_1h"].to_numpy()
    rows = [evaluate_predictions(y_test, baseline_prediction, "Наивный: спрос предыдущего часа")]
    fitted_models: dict[str, Pipeline] = {}
    predictions: dict[str, np.ndarray] = {"Наивный: спрос предыдущего часа": baseline_prediction}

    for name, model in {
        "Ridge regression": make_linear_model(numeric_features, categorical_features),
        "Random Forest": make_random_forest_model(numeric_features, categorical_features),
    }.items():
        model.fit(train[features], y_train)
        prediction = model.predict(test[features])
        rows.append(evaluate_predictions(y_test, prediction, name))
        fitted_models[name] = model
        predictions[name] = prediction

    metrics = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
    prediction_frame = test[["event_datetime", "taxi_zone_id", "borough", "target_trip_count_next_hour"]].copy()
    for name, prediction in predictions.items():
        prediction_frame[name] = np.clip(prediction, 0, None)
    return {
        "fact": fact, "data": data, "train": train, "test": test, "cutoff": cutoff,
        "numeric_features": numeric_features, "categorical_features": categorical_features,
        "metrics": metrics, "predictions": prediction_frame, "models": fitted_models,
    }
