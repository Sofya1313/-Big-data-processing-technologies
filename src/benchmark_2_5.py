"""Сравнительные замеры времени этапов обработки для пункта 2.5."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import pandas as pd

from src.analysis_2_4 import (
    load_fact_table, make_model_dataset, split_by_time,
    make_linear_model, make_random_forest_model,
)
from src.pipeline_2_3 import clean_taxi, read_taxi, read_zones


def timed(label: str, function, block: str, role: str):
    start = perf_counter()
    value = function()
    return value, {
        "block": block,
        "stage": label,
        "role": role,
        "seconds": perf_counter() - start,
    }


def run_benchmark(project_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Замеряет загрузку, подготовку, слияние и анализ на фактических данных."""
    raw_dir = project_dir / "data" / "raw"
    processed_dir = project_dir / "data" / "processed"
    fact_path = processed_dir / "fact_taxi_zone_hour_2025-01.parquet"
    csv_path = processed_dir / "benchmark_fact_taxi_zone_hour_2025-01.csv"
    results: list[dict[str, float | str]] = []

    # Загрузка: сравнение итоговой витрины в Parquet и CSV.
    fact, result = timed(
        "Parquet", lambda: pd.read_parquet(fact_path),
        "1. Формат хранения", "сравниваемый метод"
    )
    results.append(result)
    if not csv_path.exists():
        fact.to_csv(csv_path, index=False)
    _, result = timed(
        "CSV", lambda: pd.read_csv(csv_path),
        "1. Формат хранения", "сравниваемый метод"
    )
    results.append(result)

    # Подготовка: очистка полного Parquet с поездками и создание ML-признаков.
    taxi, result = timed(
        "Загрузка 3,5 млн исходных поездок", lambda: read_taxi(raw_dir, "2025-01"),
        "3. Конвейер обработки", "этап конвейера"
    )
    results.append(result)
    _, result = timed(
        "Очистка 3,5 млн поездок", lambda: clean_taxi(taxi, "2025-01"),
        "3. Конвейер обработки", "этап конвейера"
    )
    results.append(result)
    fact = load_fact_table(project_dir)
    dataset_output, result = timed(
        "Создание ML-признаков", lambda: make_model_dataset(fact),
        "3. Конвейер обработки", "этап конвейера"
    )
    results.append(result)
    model_data, numeric, categorical = dataset_output

    # Слияние: два эквивалентных способа присоединить справочник зон к факт-таблице.
    zones = read_zones(raw_dir)[["LocationID", "zone", "borough"]]
    base = fact.drop(columns=["zone", "borough"])
    _, result = timed(
        "pandas.merge", lambda: base.merge(zones, left_on="taxi_zone_id", right_on="LocationID", how="left"),
        "2. Способ слияния", "сравниваемый метод"
    )
    results.append(result)
    zone_index = zones.set_index("LocationID")[["zone", "borough"]]
    _, result = timed(
        "pandas.join", lambda: base.join(zone_index, on="taxi_zone_id"),
        "2. Способ слияния", "сравниваемый метод"
    )
    results.append(result)

    # Анализ: groupby для часового профиля.
    _, result = timed(
        "Агрегация groupby по часу", lambda: fact.groupby("event_hour")["trip_count"].agg(["count", "mean", "median", "sum"]),
        "3. Конвейер обработки", "этап конвейера"
    )
    results.append(result)
    train, test, _ = split_by_time(model_data)
    # ML: сравниваем все три подхода из пункта 2.4.
    # У наивной базы нет обучения: она сразу берёт спрос предыдущего часа.
    features = numeric + categorical
    _, result = timed(
        "Наивный прогноз: без обучения", lambda: test["trip_count_lag_1h"].to_numpy(),
        "4. Время ML-моделей", "прогноз"
    )
    results.append(result)

    ridge = make_linear_model(numeric, categorical)
    _, result = timed(
        "Ridge: обучение", lambda: ridge.fit(train[features], train["target_trip_count_next_hour"]),
        "4. Время ML-моделей", "обучение"
    )
    results.append(result)
    _, result = timed(
        "Ridge: прогноз", lambda: ridge.predict(test[features]),
        "4. Время ML-моделей", "прогноз"
    )
    results.append(result)

    forest = make_random_forest_model(numeric, categorical)
    _, result = timed(
        "Random Forest: обучение", lambda: forest.fit(train[features], train["target_trip_count_next_hour"]),
        "4. Время ML-моделей", "обучение"
    )
    results.append(result)
    _, result = timed(
        "Random Forest: прогноз", lambda: forest.predict(test[features]),
        "4. Время ML-моделей", "прогноз"
    )
    results.append(result)

    table = pd.DataFrame(results)
    table["milliseconds"] = (table["seconds"] * 1000).round(2)
    table.to_csv(processed_dir / "benchmark_2_5.csv", index=False, encoding="utf-8-sig")
    return table, fact
