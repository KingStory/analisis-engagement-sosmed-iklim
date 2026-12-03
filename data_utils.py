from __future__ import annotations

from pathlib import PurePath
from typing import BinaryIO

import pandas as pd


NOTEBOOK_COLUMNS = (
    "post_id",
    "post_date",
    "platform",
    "hashtag",
    "post_text",
    "engagement_likes",
    "engagement_shares",
    "engagement_comments",
    "user_followers",
    "user_location",
    "post_sentiment",
    "climate_topic",
    "call_to_action",
)

NUMERIC_COLUMNS = (
    "engagement_likes",
    "engagement_shares",
    "engagement_comments",
    "user_followers",
)

LEAKAGE_EXCLUDED_COLUMNS = (
    "engagement_likes",
    "engagement_shares",
    "engagement_comments",
)


def clean_column_name(value: object) -> str:
    return str(value).strip().lower().replace("-", "_").replace(" ", "_")


def load_uploaded_file(uploaded_file: BinaryIO, filename: str) -> pd.DataFrame:
    suffix = PurePath(filename).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(uploaded_file)
    if suffix in {".xlsx", ".xls"}:
        try:
            return pd.read_excel(uploaded_file)
        except ImportError as exc:
            raise ValueError(
                "Pembaca Excel belum tersedia. Install openpyxl untuk file .xlsx."
            ) from exc
    raise ValueError("Format file harus CSV, XLSX, atau XLS.")


def normalize_notebook_data(data: pd.DataFrame) -> pd.DataFrame:
    if data.empty:
        raise ValueError("File tidak memiliki baris data.")

    normalized = data.copy()
    normalized.columns = [clean_column_name(column) for column in normalized.columns]

    missing = [column for column in NOTEBOOK_COLUMNS if column not in normalized.columns]
    if missing:
        raise ValueError(
            "Kolom notebook yang hilang: " + ", ".join(missing)
        )

    result = normalized[list(NOTEBOOK_COLUMNS)].copy()
    result["post_date"] = pd.to_datetime(result["post_date"], errors="coerce")

    for column in NUMERIC_COLUMNS:
        result[column] = pd.to_numeric(
            result[column].astype(str).str.replace(",", "", regex=False),
            errors="coerce",
        ).fillna(0).clip(lower=0)

    text_columns = (
        "platform",
        "hashtag",
        "post_text",
        "user_location",
        "post_sentiment",
        "climate_topic",
        "call_to_action",
    )
    for column in text_columns:
        result[column] = result[column].fillna("Unknown").astype(str).str.strip()
        result[column] = result[column].replace("", "Unknown")

    result["total_engagement"] = (
        result["engagement_likes"]
        + result["engagement_shares"]
        + result["engagement_comments"]
    )
    result["engagement_rate"] = (
        result["total_engagement"] / result["user_followers"].replace(0, pd.NA) * 100
    ).fillna(0)
    return result.sort_values("post_date", na_position="last")
