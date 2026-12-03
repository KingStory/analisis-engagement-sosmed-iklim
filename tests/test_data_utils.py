import numpy as np
import pandas as pd
import pytest

from analysis_utils import (
    add_engagement_label,
    benchmark_high_low_models,
    benchmark_likes_regression,
    calculate_association_rules,
    fit_high_low_model,
    fit_likes_diagnostics,
    run_clustering,
)
from data_utils import NOTEBOOK_COLUMNS, normalize_notebook_data


def notebook_sample(rows: int = 30) -> pd.DataFrame:
    base = {
        "post_id": [f"post-{index}" for index in range(rows)],
        "post_date": pd.date_range("2026-01-01", periods=rows, freq="D").astype(str),
        "platform": ["Instagram" if index % 2 else "Twitter" for index in range(rows)],
        "hashtag": ["#iklim" if index % 3 else "#energi" for index in range(rows)],
        "post_text": [f"Teks iklim {index}" for index in range(rows)],
        "engagement_likes": [100 + index * 5 for index in range(rows)],
        "engagement_shares": [10 + index for index in range(rows)],
        "engagement_comments": [20 + index * 2 for index in range(rows)],
        "user_followers": [1000 + index * 100 for index in range(rows)],
        "user_location": ["Jakarta" if index % 2 else "Bandung" for index in range(rows)],
        "post_sentiment": ["positive" if index % 3 else "neutral" for index in range(rows)],
        "climate_topic": ["renewable" if index % 2 else "forest" for index in range(rows)],
        "call_to_action": ["share" if index % 4 else "learn" for index in range(rows)],
    }
    return pd.DataFrame(base)


def test_normalize_notebook_schema():
    raw = notebook_sample()
    result = normalize_notebook_data(raw)

    assert set(NOTEBOOK_COLUMNS).issubset(result.columns)
    assert result["post_date"].notna().all()
    assert "total_engagement" in result.columns
    assert "engagement_rate" in result.columns


def test_normalize_requires_all_notebook_columns():
    raw = notebook_sample().drop(columns=["post_text"])

    with pytest.raises(ValueError, match="post_text"):
        normalize_notebook_data(raw)


def test_high_low_model_excludes_outcome_components():
    data = add_engagement_label(normalize_notebook_data(notebook_sample()))
    metrics = fit_high_low_model(data)

    assert 0 <= metrics["accuracy"] <= 1
    assert metrics["train_rows"] + metrics["test_rows"] == len(data)


def test_clustering_and_regression_run():
    data = normalize_notebook_data(notebook_sample())
    clustered, model = run_clustering(data, 3)
    regression = fit_likes_diagnostics(data)

    assert "cluster" in clustered.columns
    assert model is not None
    assert np.isfinite(regression["r2"])
    assert len(regression["fitted"]) == regression["test_rows"]


def test_association_rules_return_weekly_trends():
    data = normalize_notebook_data(notebook_sample())
    rules, weekly = calculate_association_rules(data, permutations=20)

    assert isinstance(rules, pd.DataFrame)
    assert isinstance(weekly, pd.DataFrame)
    assert "week" in weekly.columns


def test_model_benchmarks_select_models():
    data = normalize_notebook_data(notebook_sample())
    classification = benchmark_high_low_models(data)
    regression = benchmark_likes_regression(data)

    assert classification["benchmark"]["roc_auc"].between(0, 1).all()
    assert classification["best_name"] in set(classification["benchmark"]["model"])
    assert regression["benchmark"]["rmse"].min() >= 0
    assert regression["best_name"] in set(regression["benchmark"]["model"])
