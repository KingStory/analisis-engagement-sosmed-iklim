from __future__ import annotations

import io

import pandas as pd
import plotly.express as px
import streamlit as st

from data_utils import (
    engagement_metrics,
    load_uploaded_file,
    normalize_engagement_data,
)


st.set_page_config(
    page_title="Analisis Engagement Iklim",
    page_icon="🌱",
    layout="wide",
)

st.title("Analisis Engagement Media Sosial")
st.caption("Analisis likes, komentar, dan jumlah followers dari data campaign iklim")

uploaded_file = st.sidebar.file_uploader(
    "Unggah data CSV atau Excel",
    type=["csv", "xlsx", "xls"],
)

if uploaded_file is None:
    st.info("Unggah file CSV atau Excel untuk memulai analisis.")
    st.markdown(
        """
        Kolom yang dikenali (nama bahasa Inggris atau Indonesia):

        | Metrik | Nama kolom |
        |---|---|
        | Tanggal | `date`, `tanggal` |
        | Likes | `likes`, `like` |
        | Komentar | `comments`, `comment`, `komentar` |
        | Followers | `followers`, `pengikut` |

        Kolom opsional: `platform`, `account`, `category`, `post_title`, `caption`.
        """
    )
    st.stop()

try:
    raw_data = load_uploaded_file(uploaded_file, uploaded_file.name)
except (ValueError, pd.errors.ParserError) as exc:
    st.error(str(exc))
    st.stop()

st.sidebar.caption(f"Baris dalam file: {len(raw_data):,}")

try:
    data = normalize_engagement_data(raw_data)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

st.sidebar.subheader("Filter")

if "date" in data.columns:
    min_date = data["date"].min().date()
    max_date = data["date"].max().date()
    date_range = st.sidebar.date_input(
        "Rentang tanggal",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
        data = data[
            (data["date"].dt.date >= start_date)
            & (data["date"].dt.date <= end_date)
        ]

for column, label in (
    ("platform", "Platform"),
    ("account", "Account"),
    ("category", "Kategori"),
):
    if column in data.columns:
        choices = sorted(data[column].dropna().astype(str).unique().tolist())
        selected = st.sidebar.multiselect(label, choices, default=[])
        if selected:
            data = data[data[column].astype(str).isin(selected)]

if data.empty:
    st.warning("Tidak ada data yang cocok dengan filter saat ini.")
    st.stop()

metrics = engagement_metrics(data)

kpi_columns = st.columns(5)
kpis = (
    ("Jumlah Post", f"{metrics['posts']:,.0f}", ""),
    ("Likes", f"{metrics['likes']:,.0f}", ""),
    ("Komentar", f"{metrics['comments']:,.0f}", ""),
    ("Followers", f"{metrics['followers']:,.0f}", ""),
    ("Engagement Rate", f"{metrics['engagement_rate']:.2f}%", ""),
)
for column, (label, value, suffix) in zip(kpi_columns, kpis):
    column.metric(label, value)

st.divider()

left_chart, right_chart = st.columns((2, 1))

with left_chart:
    st.subheader("Tren Engagement")
    if "date" in data.columns:
        trend = (
            data.groupby(data["date"].dt.to_period("D").dt.to_timestamp(), as_index=False)[
                ["likes", "comments"]
            ]
            .sum()
            .rename(columns={"date": "Tanggal"})
        )
        if "date" not in trend.columns:
            trend = trend.rename(columns={trend.columns[0]: "Tanggal"})
        trend_long = trend.melt(
            id_vars="Tanggal",
            value_vars=["likes", "comments"],
            var_name="Metric",
            value_name="Jumlah",
        )
        trend_long["Metric"] = trend_long["Metric"].replace(
            {"likes": "Likes", "comments": "Komentar"}
        )
        fig = px.line(
            trend_long,
            x="Tanggal",
            y="Jumlah",
            color="Metric",
            markers=True,
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Tambahkan kolom tanggal untuk melihat tren harian.")

with right_chart:
    st.subheader("Likes vs Komentar")
    totals = pd.DataFrame(
        {
            "Metric": ["Likes", "Komentar"],
            "Jumlah": [metrics["likes"], metrics["comments"]],
        }
    )
    fig = px.bar(totals, x="Metric", y="Jumlah", text_auto=True)
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

compare_column = next(
    (
        column
        for column in ("category", "platform", "account")
        if column in data.columns
    ),
    None,
)

if compare_column:
    st.subheader(f"Perbandingan berdasarkan {compare_column}")
    comparison = (
        data.groupby(compare_column, as_index=False)[["likes", "comments"]]
        .sum()
        .sort_values("likes", ascending=False)
    )
    comparison_long = comparison.melt(
        id_vars=compare_column,
        value_vars=["likes", "comments"],
        var_name="Metric",
        value_name="Jumlah",
    )
    comparison_long["Metric"] = comparison_long["Metric"].replace(
        {"likes": "Likes", "comments": "Komentar"}
    )
    fig = px.bar(
        comparison_long,
        x=compare_column,
        y="Jumlah",
        color="Metric",
        barmode="group",
    )
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Data Engagement")
st.dataframe(data, use_container_width=True)

csv_buffer = io.StringIO()
data.to_csv(csv_buffer, index=False)
st.download_button(
    "Unduh data terfilter",
    data=csv_buffer.getvalue(),
    file_name="engagement_iklim_terfilter.csv",
    mime="text/csv",
)
