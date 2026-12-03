from __future__ import annotations

from pathlib import PurePath
from typing import BinaryIO

import pandas as pd


COLUMN_ALIASES = {
    "date": ("date", "tanggal", "date_posted", "created_at"),
    "likes": ("likes", "like", "suka"),
    "comments": ("comments", "comment", "komentar"),
    "followers": ("followers", "follower", "pengikut"),
    "platform": ("platform", "sosial_media", "social_media"),
    "account": ("account", "akun", "username"),
    "category": ("category", "kategori", "topik"),
    "post_title": ("post_title", "title", "judul", "post"),
    "caption": ("caption", "caption_post", "isi"),
}


def clean_column_name(value: object) -> str:
    return (
        str(value)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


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


def normalize_engagement_data(data: pd.DataFrame) -> pd.DataFrame:
    if data.empty:
        raise ValueError("File tidak memiliki baris data.")

    normalized = data.copy()
    normalized.columns = [clean_column_name(column) for column in normalized.columns]

    resolved = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in normalized.columns:
                resolved[canonical] = alias
                break

    missing_metrics = [
        canonical
        for canonical in ("likes", "comments")
        if canonical not in resolved
    ]
    if missing_metrics:
        raise ValueError(
            "Kolom likes dan comments wajib tersedia. "
            "Nama yang dikenali: likes/comments atau like/komentar."
        )

    result = pd.DataFrame(index=normalized.index)

    if "date" in resolved:
        result["date"] = pd.to_datetime(
            normalized[resolved["date"]],
            errors="coerce",
            dayfirst=True,
        )

    for canonical in (
        "likes",
        "comments",
        "followers",
        "platform",
        "account",
        "category",
        "post_title",
        "caption",
    ):
        if canonical in resolved:
            result[canonical] = normalized[resolved[canonical]]

    for column in ("likes", "comments", "followers"):
        if column in result.columns:
            result[column] = pd.to_numeric(
                result[column].astype(str).str.replace(",", "", regex=False),
                errors="coerce",
            ).fillna(0)
            result[column] = result[column].clip(lower=0)

    if "date" in result.columns:
        result = result.sort_values("date", na_position="last")

    return result


def engagement_metrics(data: pd.DataFrame) -> dict[str, float | int]:
    likes = float(pd.to_numeric(data["likes"], errors="coerce").fillna(0).sum())
    comments = float(pd.to_numeric(data["comments"], errors="coerce").fillna(0).sum())

    if "followers" in data.columns:
        follower_values = pd.to_numeric(
            data["followers"], errors="coerce"
        ).replace(0, pd.NA).dropna()
        followers = float(follower_values.mean()) if not follower_values.empty else 0.0
    else:
        followers = 0.0

    engagement_rate = (
        ((likes + comments) / followers * 100) if followers > 0 else 0.0
    )

    return {
        "posts": int(len(data)),
        "likes": likes,
        "comments": comments,
        "followers": followers,
        "engagement_rate": engagement_rate,
    }
