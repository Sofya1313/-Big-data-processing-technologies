"""Интерактивный дашборд пункта 2.6. После копирования: streamlit run dashboard/app.py"""
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data" / "processed"
FACT = DATA / "fact_taxi_zone_hour_2025-01.parquet"
METRICS = DATA / "ml_metrics_2_4.csv"
PREDICTIONS = DATA / "ml_predictions_2_4.parquet"
DOT_TEXT = DATA / "dot_text_annotated_2025-01.parquet"

@st.cache_data(show_spinner="Загружается объединённая витрина…")
def fact_table():
    d = pd.read_parquet(FACT)
    d["event_date"] = pd.to_datetime(d["event_date"])
    d["event_datetime"] = d["event_date"] + pd.to_timedelta(d["event_hour"], unit="h")
    return d

@st.cache_data(show_spinner=False)
def ml_results():
    m = pd.read_csv(METRICS) if METRICS.exists() else None
    p = pd.read_parquet(PREDICTIONS) if PREDICTIONS.exists() else None
    if p is not None:
        p["event_datetime"] = pd.to_datetime(p["event_datetime"])
    return m, p

@st.cache_data(show_spinner=False)
def dot_materials():
    """Загружает уже размеченные тексты DOT для отдельного смыслового среза."""
    if not DOT_TEXT.exists():
        return None
    text = pd.read_parquet(DOT_TEXT)
    text["published_date"] = pd.to_datetime(text["published_date"], errors="coerce")
    return text

def top_tfidf_terms(texts, limit=15):
    """Возвращает наиболее значимые слова после TF-IDF-векторизации текстов DOT."""
    extra_stop_words = {
        "nyc", "dot", "york", "new", "city", "said", "will", "also", "one",
        "today", "department", "commissioner", "project", "projects", "street",
    }
    # Передаём объединение со стандартным английским стоп-листом, а не заменяем его.
    # Иначе на график попадали бы бессодержательные слова: of, in, for, and.
    stop_words = sorted(ENGLISH_STOP_WORDS | extra_stop_words)
    vectorizer = TfidfVectorizer(stop_words=stop_words, ngram_range=(1, 2), min_df=1)
    matrix = vectorizer.fit_transform(texts)
    weights = matrix.sum(axis=0).A1
    terms = vectorizer.get_feature_names_out()
    return (pd.DataFrame({"term": terms, "tfidf_weight": weights})
            .nlargest(limit, "tfidf_weight")
            .sort_values("tfidf_weight"))

def fmt(v, n=0):
    return f"{v:,.{n}f}".replace(",", " ").replace(".", ",")

st.set_page_config(page_title="NYC Yellow Taxi", page_icon="🚕", layout="wide")
# HTML-заголовок не создаёт якорную ссылку Streamlit, которая выглядит как скрепка.
st.markdown("<h1>🚕 NYC Yellow Taxi</h1>", unsafe_allow_html=True)
if not FACT.exists():
    st.error("Не найдена итоговая витрина. Сначала выполните ноутбук 02.")
    st.stop()

d = fact_table()
metrics, pred = ml_results()
dates = sorted(d.event_date.dt.date.unique())
st.sidebar.header("Фильтры")
chosen_dates = st.sidebar.date_input("Диапазон дат", (dates[0], dates[-1]), dates[0], dates[-1])
if not isinstance(chosen_dates, tuple) or len(chosen_dates) != 2:
    chosen_dates = (dates[0], dates[-1])
all_boroughs = sorted(d.borough.dropna().unique())
boroughs = st.sidebar.multiselect("Borough", all_boroughs, all_boroughs)
zones = sorted(d[d.borough.isin(boroughs)].zone.dropna().unique())
chosen_zones = st.sidebar.multiselect("Taxi Zone (необязательно)", zones)
hours = st.sidebar.slider("Часы суток", 0, 23, (0, 23))

f = d[d.event_date.dt.date.between(*chosen_dates) & d.borough.isin(boroughs) & d.event_hour.between(*hours)].copy()
if chosen_zones:
    f = f[f.zone.isin(chosen_zones)]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Всего поездок", fmt(f.trip_count.sum()))
c2.metric("Средний спрос за зона-час", fmt(f.trip_count.mean(), 1))
c3.metric("Зафиксировано ДТП", fmt(f.collision_count.sum()))
c4.metric("Активных Taxi Zone", fmt(f.taxi_zone_id.nunique()))

t_time, t_space, t_context, t_model, t_data = st.tabs(["Время", "Территория", "Контекст", "Модель", "Данные и вывод"])
with t_time:
    st.subheader("1. Суточный профиль спроса")
    hourly = f.groupby("event_hour", as_index=False).trip_count.sum()
    chart = px.line(hourly, x="event_hour", y="trip_count", markers=True, labels={"event_hour": "Час суток", "trip_count": "Всего поездок"})
    chart.update_xaxes(dtick=1); st.plotly_chart(chart, use_container_width=True)
    st.caption("Линия показывает временную динамику и часы пик.")
    st.subheader("2. Тепловая карта: дата × час")
    heat = f.pivot_table(index=f.event_date.dt.date, columns="event_hour", values="trip_count", aggfunc="sum", fill_value=0)
    st.plotly_chart(px.imshow(heat, aspect="auto", color_continuous_scale="YlOrRd", labels={"x": "Час", "y": "Дата", "color": "Поездки"}), use_container_width=True)
    st.caption("Тепловая карта кодирует интенсивность спроса цветом одновременно для двух временных измерений.")
with t_space:
    st.subheader("3. Спрос по borough")
    b = f.groupby("borough", as_index=False).trip_count.sum().sort_values("trip_count", ascending=False)
    st.plotly_chart(px.bar(b, x="borough", y="trip_count", color="borough", labels={"borough": "Borough", "trip_count": "Всего поездок"}), use_container_width=True)
    st.caption("Столбцы сравнивают конечный набор borough по объёму спроса.")
    st.subheader("4. Наиболее активные Taxi Zone")
    z = f.groupby(["zone", "borough"], as_index=False).trip_count.sum().nlargest(15, "trip_count").sort_values("trip_count")
    st.plotly_chart(px.bar(z, x="trip_count", y="zone", color="borough", orientation="h", labels={"trip_count": "Всего поездок", "zone": "Taxi Zone"}), use_container_width=True)
    st.caption("Горизонтальный рейтинг сохраняет читаемость длинных названий зон.")
with t_context:
    st.subheader("5. ДТП и интенсивность спроса")
    crash = f.assign(collision_category=pd.cut(
        f["collision_count"], bins=[-1, 0, 1, float("inf")],
        labels=["Нет ДТП", "1 ДТП", "2 и более ДТП"]
    )).groupby("collision_category", observed=False, as_index=False).agg(
        mean_demand=("trip_count", "mean"), observations=("trip_count", "size")
    )
    crash["observations_label"] = crash["observations"].map(lambda x: f"{x:,}".replace(",", " "))
    chart = px.bar(
        crash, x="collision_category", y="mean_demand", text="observations_label",
        color="collision_category",
        color_discrete_sequence=["#4C78A8", "#F2A541", "#E45756"],
        hover_data={"observations": True, "observations_label": False},
        labels={"collision_category": "Число ДТП в зоне за час", "mean_demand": "Среднее число поездок", "observations": "Число наблюдений"},
    )
    chart.update_traces(texttemplate="n = %{text}", textposition="outside")
    st.plotly_chart(chart, use_container_width=True)
    st.caption("Высота столбца — среднее число поездок в одном наблюдении «зона–час». Подпись n показывает, сколько таких наблюдений вошло в группу. Это описательная связь, а не доказательство причинности.")
    st.subheader("6. Ключевые термины в текстах NYC DOT")
    dot_text = dot_materials()
    if dot_text is None or dot_text.empty:
        st.info("Не найден файл размеченных текстов DOT. Выполните ноутбук 02, чтобы получить этот срез.")
    else:
        dot_text = dot_text[dot_text["published_date"].dt.date.between(*chosen_dates)].copy()
        if boroughs:
            dot_text = dot_text[dot_text["borough_mentioned"].isin(boroughs) | dot_text["borough_mentioned"].eq("not_specified")]
        text_column = "text" if "text" in dot_text.columns else "title"
        texts = dot_text[text_column].dropna().astype(str)
        if texts.empty:
            st.info("Для выбранных фильтров нет текстовых материалов DOT.")
        else:
            terms = top_tfidf_terms(texts)
            chart = px.bar(
                terms, x="tfidf_weight", y="term", orientation="h", text="tfidf_weight",
                color_discrete_sequence=["#B565D9"],
                labels={"term": "Термин или словосочетание", "tfidf_weight": "Суммарный вес TF-IDF"},
            )
            chart.update_traces(texttemplate="%{text:.2f}", textposition="outside")
            st.plotly_chart(chart, use_container_width=True)
            st.caption("TF-IDF-векторизация переводит тексты в числовые признаки. Чем выше вес термина, тем он характернее для выбранных материалов DOT относительно остальных слов корпуса. График показывает содержательный транспортный контекст, но не доказывает причинного влияния публикаций на спрос такси.")
with t_model:
    st.subheader("7. Проверка гипотезы: факт против прогноза")
    if metrics is None or pred is None:
        st.info("Выполните ноутбук 03, чтобы сохранить метрики и прогнозы модели.")
    else:
        st.dataframe(metrics.style.format({"MAE": "{:.3f}", "RMSE": "{:.3f}", "R2": "{:.3f}"}), use_container_width=True)
        best = metrics.sort_values("MAE").iloc[0]
        naive = metrics[metrics.method.str.contains("Наивный", na=False)].MAE.iloc[0]
        st.success(f"Лучшая модель: {best.method}; MAE = {best.MAE:.2f}; ошибка ниже наивной базы на {(1 - best.MAE / naive) * 100:.1f}%.")
        p = pred[pred.borough.isin(boroughs) & pred.event_datetime.dt.date.between(*chosen_dates)].copy()
        zone_options = f[["taxi_zone_id", "zone", "borough"]].drop_duplicates().sort_values("zone")
        if chosen_zones:
            zone_options = zone_options[zone_options["zone"].isin(chosen_zones)]
        if zone_options.empty:
            st.info("Для выбранных фильтров нет тестовых прогнозов модели.")
            st.stop()
        zone_options["label"] = zone_options["zone"] + " (" + zone_options["borough"] + ")"
        selected_label = st.selectbox("Taxi Zone для временного графика прогноза", zone_options["label"])
        selected_id = zone_options.loc[zone_options["label"] == selected_label, "taxi_zone_id"].iloc[0]
        sample = p[p["taxi_zone_id"] == selected_id].sort_values("event_datetime").copy()
        # Цель — спрос следующего часа, поэтому по оси X показываем именно прогнозируемый час t+1.
        sample["forecast_hour"] = sample["event_datetime"] + pd.Timedelta(hours=1)
        chart = go.Figure()
        chart.add_scatter(x=sample.forecast_hour, y=sample.target_trip_count_next_hour, mode="lines+markers", name="Фактический спрос")
        chart.add_scatter(x=sample.forecast_hour, y=sample[best.method], mode="lines+markers", name="Прогноз лучшей модели")
        chart.update_layout(xaxis_title="Час прогнозируемого спроса", yaxis_title="Количество поездок в этой Taxi Zone")
        st.plotly_chart(chart, use_container_width=True)
        st.caption("Каждая точка — один прогнозируемый час выбранной Taxi Zone. Синяя линия — фактический спрос, вторая линия — прогноз лучшей модели.")
with t_data:
    st.subheader("Данные и вывод")
    st.write("Одна строка витрины — агрегированное состояние Taxi Zone в конкретные дату и час, а не отдельная поездка.")
    st.dataframe(f.head(30), use_container_width=True)
    st.markdown("**Вывод:** превосходство Random Forest над наивной базой поддерживает гипотезу о предсказуемости спроса по территории, времени и прошлой динамике.")
