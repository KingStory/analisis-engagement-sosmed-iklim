from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from analysis_utils import (
    add_engagement_label,
    benchmark_high_low_models,
    benchmark_likes_regression,
    calculate_association_rules,
    fit_high_low_model,
    fit_likes_diagnostics,
    run_clustering,
)
from data_utils import (
    LEAKAGE_EXCLUDED_COLUMNS,
    NOTEBOOK_COLUMNS,
    load_uploaded_file,
    normalize_notebook_data,
)


st.set_page_config(
    page_title="Notebook Analisis Engagement Iklim",
    page_icon="🌱",
    layout="wide",
)

st.title("Analisis Engagement Konten Iklim")
st.caption(
    "Replikasi ter-deploy dari notebook: EDA, clustering, modeling, tren mingguan, "
    "aturan asosiasi, dan diagnostik regresi"
)

uploaded_file = st.sidebar.file_uploader(
    "Unggah data CSV atau Excel",
    type=["csv", "xlsx", "xls"],
)

default_dataset = Path(__file__).resolve().parent / "data" / "sustainability_social_media_posts.csv"

try:
    if uploaded_file is not None:
        raw_data = load_uploaded_file(uploaded_file, uploaded_file.name)
        st.sidebar.success("Menggunakan file upload")
    else:
        if not default_dataset.exists():
            st.error("Dataset bawaan tidak ditemukan.")
            st.stop()
        raw_data = pd.read_csv(default_dataset)
        st.sidebar.success("Menggunakan dataset bawaan")
    data = normalize_notebook_data(raw_data)
except (ValueError, pd.errors.ParserError) as exc:
    st.error(str(exc))
    st.stop()

st.sidebar.caption(f"Baris valid setelah validasi: {len(data):,}")

st.sidebar.subheader("Filter")
if data["post_date"].notna().any():
    valid_dates = data["post_date"].dropna()
    date_range = st.sidebar.date_input(
        "Rentang tanggal",
        value=(valid_dates.min().date(), valid_dates.max().date()),
        min_value=valid_dates.min().date(),
        max_value=valid_dates.max().date(),
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
        data = data[
            (data["post_date"].dt.date >= start_date)
            & (data["post_date"].dt.date <= end_date)
        ]

for column, label in (
    ("platform", "Platform"),
    ("climate_topic", "Topik iklim"),
    ("post_sentiment", "Sentimen"),
    ("call_to_action", "Call to action"),
):
    choices = sorted(data[column].dropna().astype(str).unique().tolist())
    selected = st.sidebar.multiselect(label, choices, default=[])
    if selected:
        data = data[data[column].astype(str).isin(selected)]

if data.empty:
    st.warning("Tidak ada data yang cocok dengan filter.")
    st.stop()

data = add_engagement_label(data)

overview, eda, clustering, models, trends, rules_tab, diagnostics, benchmark = st.tabs([
    "Overview",
    "Descriptive EDA",
    "Clustering",
    "Sentiment & Modeling",
    "Weekly Trends",
    "Association Rules",
    "Regression Diagnostics",
    "Model Benchmark",
])

with overview:
    st.subheader("Ringkasan data saat ini")
    kpis = st.columns(5)
    kpis[0].metric("Posts", f"{len(data):,.0f}")
    kpis[1].metric("Median likes", f"{data['engagement_likes'].median():,.0f}")
    kpis[2].metric("Median shares", f"{data['engagement_shares'].median():,.0f}")
    kpis[3].metric("Median comments", f"{data['engagement_comments'].median():,.0f}")
    kpis[4].metric("Median followers", f"{data['user_followers'].median():,.0f}")

    st.markdown(
        """
        **Temuan deskriptif (hasil upload saat ini):**
        - Nilai di bawah dihitung langsung dari subset/filter yang aktif.
        - Tidak ada klaim kausal; visualisasi dan model hanya menjelaskan pola pada data sampel.
        - Aplikasi ini tidak memiliki notebook/file sumber asli, sehingga ringkasan key findings
          bukan reproduksi statistik yang dapat diaudit dari notebook tanpa data yang sama.

        **Batasan dan caveats:**
        - Data temporal dapat bersifat observasional dan tidak independen.
        - Clustering bersifat eksploratif dan sensitif terhadap skala/outlier.
        - Modeling high/low engagement mengeluarkan likes, shares, dan comments sebagai fitur
          untuk menghindari target leakage.
        - Tren mingguan bukan forecast probabilistik; pergerakan sangat bergantung pada volume posting.
        - Aturan asosiasi bersifat deskriptif; uji permutasi menggambarkan kebetulan, bukan kausalitas.
        """
    )

    c1, c2 = st.columns(2)
    with c1:
        st.write("Distribusi platform")
        st.dataframe(data["platform"].value_counts().rename_axis("platform").to_frame("posts"))
    with c2:
        st.write("Distribusi topik iklim")
        st.dataframe(data["climate_topic"].value_counts().rename_axis("climate_topic").to_frame("posts"))

with eda:
    st.subheader("Distribusi dan perbandingan")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(data, x="engagement_likes", nbins=30, title="Distribusi likes")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.box(data, x="climate_topic", y="total_engagement", title="Engagement per topik")
        st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(data, x="post_sentiment", title="Distribusi sentimen")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.scatter(
            data,
            x="user_followers",
            y="engagement_likes",
            color="platform",
            hover_data=["post_id", "climate_topic", "post_sentiment"],
            title="Followers vs likes",
        )
        st.plotly_chart(fig, use_container_width=True)

with clustering:
    st.subheader("Clustering engagement")
    cluster_count = st.slider("Jumlah cluster", 2, min(6, max(2, len(data))), 3)
    clustered, model = run_clustering(data, cluster_count)
    if model is None:
        st.warning("Data terlalu sedikit untuk clustering.")
    else:
        summary = (
            clustered.groupby("cluster", as_index=False)
            .agg(
                posts=("post_id", "count"),
                avg_likes=("engagement_likes", "mean"),
                avg_shares=("engagement_shares", "mean"),
                avg_comments=("engagement_comments", "mean"),
                avg_followers=("user_followers", "mean"),
            )
        )
        st.dataframe(summary, use_container_width=True)
        fig = px.scatter(
            clustered,
            x="engagement_likes",
            y="engagement_comments",
            color=clustered["cluster"].astype(str),
            size="user_followers",
            hover_data=["post_id", "platform", "climate_topic"],
            title="Cluster likes vs comments",
        )
        st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Caveat: K-Means menggunakan likes, shares, comments, dan followers yang distandardisasi. "
        "Cluster tidak memiliki makna sosial otomatis dan sensitif terhadap skala/outlier."
    )

with models:
    st.subheader("High/low engagement classification")
    st.info(
        "Target dibentuk dari median total_engagement. Fitur target tersebut "
        "dihapus untuk menghindari leakage: "
        + ", ".join(LEAKAGE_EXCLUDED_COLUMNS)
    )
    try:
        classification_benchmark = benchmark_high_low_models(data)
        classification_table = classification_benchmark["benchmark"]
        best_row = classification_table.iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Model terbaik", classification_benchmark["best_name"])
        c2.metric("ROC-AUC held-out", f"{best_row['roc_auc']:.3f}")
        c3.metric("Accuracy held-out", f"{best_row['accuracy']:.3f}")
        st.dataframe(classification_table, use_container_width=True)
        st.caption(
            f"Split temporal 80/20; train={classification_benchmark['train_rows']:,}, "
            f"test={classification_benchmark['test_rows']:,}. "
            "TF-IDF dipakai untuk post_text, sementara engagement components tetap dikeluarkan."
        )
    except ValueError as exc:
        st.warning(str(exc))

    st.subheader("Ringkasan sentimen")
    sentiment_summary = (
        data.groupby("post_sentiment", as_index=False)
        .agg(
            posts=("post_id", "count"),
            median_likes=("engagement_likes", "median"),
            median_total_engagement=("total_engagement", "median"),
        )
    )
    st.dataframe(sentiment_summary, use_container_width=True)

with trends:
    st.subheader("Tren mingguan")
    _, weekly = calculate_association_rules(data)
    if weekly.empty:
        st.info("Kolom tanggal tidak memiliki nilai yang valid.")
    else:
        fig = px.line(
            weekly,
            x="week",
            y=["likes", "shares", "comments"],
            title="Likes, shares, dan comments per minggu",
        )
        st.plotly_chart(fig, use_container_width=True)
        fig = px.bar(weekly, x="week", y="posts", title="Volume posting per minggu")
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Caveat: Grafik menunjukkan tren deskriptif, bukan forecast. "
            "Tidak ada interval ketidakpastian, data masa depan, atau validasi out-of-time."
        )

with rules_tab:
    st.subheader("Aturan asosiasi deskriptif")
    rules_data, weekly = calculate_association_rules(data, permutations=100)
    if rules_data.empty:
        st.info("Tidak cukup co-occurrence untuk aturan dengan support minimal 5%.")
    else:
        st.dataframe(
            rules_data.head(30),
            use_container_width=True,
        )
    st.caption(
        "Caveat: Rules dibentuk dari platform, sentimen, topik iklim, dan call-to-action. "
        "Permutation p-value 100 shuffle menguji pola kebetulan pada data saat ini; "
        "bukan bukti kausal dan harus dihitung ulang pada data independen."
    )

with diagnostics:
    st.subheader("Regresi likes")
    try:
        regression_benchmark = benchmark_likes_regression(data)
        regression_table = regression_benchmark["benchmark"]
        best_row = regression_table.iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Model terbaik", regression_benchmark["best_name"])
        c2.metric("Test R-squared", f"{best_row['r2']:.3f}")
        c3.metric("Test RMSE", f"{best_row['rmse']:,.2f}")
        st.dataframe(regression_table, use_container_width=True)
        st.caption(
            f"Split temporal 80/20; train={regression_benchmark['train_rows']:,}, "
            f"test={regression_benchmark['test_rows']:,}. "
            "Shares dan comments dikeluarkan sebagai prediktor."
        )
        st.info(
            "R-squared negatif atau mendekati nol berarti model tidak lebih baik daripada "
            "baseline rata-rata pada held-out time period. Nilai tersebut harus dilaporkan "
            "dengan jujur dan bukan disamarkan sebagai performa baik."
        )
    except ValueError as exc:
        st.warning(str(exc))

with benchmark:
    st.subheader("Pemilihan model yang sesuai untuk deployment")
    st.markdown(
        """
        **Pemilihan otomatis**

        - Klasifikasi high/low membandingkan Logistic Regression, Random Forest, dan Extra Trees
          pada split temporal 80/20, dipilih berdasarkan ROC-AUC held-out.
        - Hasil teks diproses TF-IDF; atribut struktural memakai one-hot encoding.
        - Regresi likes membandingkan Ridge, Random Forest, Extra Trees, dan Gradient Boosting,
          dipilih berdasarkan R-squared tertinggi dan RMSE terendah.

        **Kebijakan deploy**

        Jika held-out ROC-AUC mendekati 0.5 atau regresi memiliki R-squared negatif,
        model tidak dianggap layak untuk prediksi operasional dan hanya ditampilkan sebagai
        model baseline eksperimental. Untuk deployment, lebih aman menyediakan insight
        deskriptif, clustering, dan confidence caveat daripada klaim prediktif.
        """
    )

st.divider()
st.subheader("Data terfilter")
st.dataframe(data, use_container_width=True)

csv_buffer = io.StringIO()
data.drop(columns=["engagement_level"], errors="ignore").to_csv(csv_buffer, index=False)
st.download_button(
    "Unduh data terfilter",
    data=csv_buffer.getvalue(),
    file_name="notebook_engagement_iklim_terfilter.csv",
    mime="text/csv",
)
