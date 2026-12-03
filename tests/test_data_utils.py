import pandas as pd

from data_utils import engagement_metrics, normalize_engagement_data


def test_normalize_engagement_data_supports_indonesian_columns():
    raw = pd.DataFrame(
        {
            "Tanggal": ["2026-01-02", "2026-01-03"],
            "Suka": ["1,250", "300"],
            "Komentar": [25, 10],
            "Pengikut": [10000, 11000],
            "Kategori": ["Hutan", "Energi"],
        }
    )

    result = normalize_engagement_data(raw)

    assert list(result["likes"]) == [1250, 300]
    assert list(result["comments"]) == [25, 10]
    assert list(result["followers"]) == [10000, 11000]
    assert result["date"].notna().all()


def test_engagement_metrics_calculates_totals_and_rate():
    data = pd.DataFrame(
        {
            "likes": [100, 200],
            "comments": [10, 20],
            "followers": [1000, 1000],
        }
    )

    metrics = engagement_metrics(data)

    assert metrics["posts"] == 2
    assert metrics["likes"] == 300
    assert metrics["comments"] == 30
    assert metrics["followers"] == 1000
    assert metrics["engagement_rate"] == 33


def test_normalize_engagement_data_requires_like_and_comment_columns():
    with_exception = pd.DataFrame({"tanggal": ["2026-01-01"], "likes": [10]})

    try:
        normalize_engagement_data(with_exception)
    except ValueError as exc:
        assert "likes dan comments" in str(exc)
    else:
        raise AssertionError("Expected ValueError")
