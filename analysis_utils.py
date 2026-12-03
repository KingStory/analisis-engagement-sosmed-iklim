from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def add_engagement_label(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    threshold = result["total_engagement"].median()
    result["engagement_level"] = np.where(
        result["total_engagement"] >= threshold,
        "high",
        "low",
    )
    return result


def run_clustering(data: pd.DataFrame, clusters: int = 3) -> tuple[pd.DataFrame, object | None]:
    features = [
        "engagement_likes",
        "engagement_shares",
        "engagement_comments",
        "user_followers",
    ]
    usable = data[features].replace([np.inf, -np.inf], np.nan).dropna()
    cluster_count = min(max(clusters, 2), len(usable))
    if len(usable) < 2:
        return data.assign(cluster=-1), None

    scaler = StandardScaler()
    scaled = scaler.fit_transform(usable)
    model = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
    labels = model.fit_predict(scaled)
    result = data.copy()
    result["cluster"] = -1
    result.loc[usable.index, "cluster"] = labels
    return result, model


def fit_high_low_model(data: pd.DataFrame) -> dict[str, object]:
    model_data = add_engagement_label(data)
    if model_data["engagement_level"].nunique() < 2:
        raise ValueError("Target high/low tidak memiliki dua kelas.")

    categorical = [
        "platform",
        "user_location",
        "post_sentiment",
        "climate_topic",
        "call_to_action",
        "hashtag",
    ]
    numeric = ["user_followers"]
    features = numeric + categorical
    X = model_data[features]
    y = model_data["engagement_level"].map({"low": 0, "high": 1})

    counts = y.value_counts()
    stratify = y if len(model_data) >= 20 and counts.min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=stratify,
    )

    preprocessor = ColumnTransformer(
        [
            ("numeric", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]), numeric),
            ("categorical", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore")),
            ]), categorical),
        ]
    )
    model = Pipeline([
        ("preprocess", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "roc_auc": None,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
    }
    if len(np.unique(y_test)) == 2:
        from sklearn.metrics import roc_auc_score
        metrics["roc_auc"] = float(roc_auc_score(y_test, probabilities))
    return metrics


def fit_likes_diagnostics(data: pd.DataFrame) -> dict[str, object]:
    categorical = [
        "platform",
        "user_location",
        "post_sentiment",
        "climate_topic",
        "call_to_action",
    ]
    numeric = ["user_followers"]
    features = numeric + categorical
    usable = data[features + ["engagement_likes"]].copy()
    usable = usable.replace([np.inf, -np.inf], np.nan)
    usable = usable.dropna(subset=["engagement_likes"])
    if len(usable) < 5:
        raise ValueError("Minimal 5 baris valid diperlukan untuk regresi likes.")

    X = usable[features]
    y = usable["engagement_likes"]
    preprocessor = ColumnTransformer(
        [
            ("numeric", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]), numeric),
            ("categorical", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore")),
            ]), categorical),
        ]
    )
    model = Pipeline([
        ("preprocess", preprocessor),
        ("regressor", LinearRegression()),
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    residuals = y_test - predictions
    return {
        "r2": float(r2_score(y_test, predictions)),
        "rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "fitted": pd.DataFrame({"actual": y_test, "predicted": predictions, "residual": residuals}),
    }


def calculate_association_rules(
    data: pd.DataFrame,
    permutations: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = ("platform", "post_sentiment", "climate_topic", "call_to_action")
    transactions = []
    rng = np.random.default_rng(42)

    for _, row in data.iterrows():
        transaction = {
            f"{column}={row[column]}"
            for column in columns
            if pd.notna(row[column])
        }
        transactions.append(transaction)

    item_counts = {}
    pair_counts = {}
    n = len(transactions)
    if n == 0:
        return pd.DataFrame(), pd.DataFrame()

    for transaction in transactions:
        for item in transaction:
            item_counts[item] = item_counts.get(item, 0) + 1
        items = sorted(transaction)
        for index, left in enumerate(items):
            for right in items[index + 1:]:
                pair = frozenset((left, right))
                pair_counts[pair] = pair_counts.get(pair, 0) + 1

    rows = []
    permutation_pvalues = []
    for pair, pair_count in pair_counts.items():
        left, right = tuple(pair)
        for antecedent, consequent in ((left, right), (right, left)):
            left_count = item_counts[antecedent]
            right_count = item_counts[consequent]
            confidence = pair_count / left_count
            support = pair_count / n
            lift = confidence / (right_count / n)
            if support < 0.05:
                continue

            labels = np.array([antecedent in transaction for transaction in transactions])
            outcomes = np.array([consequent in transaction for transaction in transactions])
            permuted_confidence = []
            for _ in range(permutations):
                shuffled = rng.permutation(outcomes)
                if labels.sum():
                    permuted_confidence.append(
                        float(np.mean(shuffled[labels]))
                    )
            permuted_count = sum(
                value >= confidence for value in permuted_confidence
            )
            p_value = (permuted_count + 1) / (permutations + 1)

            rows.append({
                "rule": f"{antecedent} -> {consequent}",
                "support": support,
                "confidence": confidence,
                "lift": lift,
                "permutation_p": p_value,
            })

    rules = pd.DataFrame(rows).sort_values(
        ["lift", "confidence"],
        ascending=False,
    ) if rows else pd.DataFrame(
        columns=["rule", "support", "confidence", "lift", "permutation_p"]
    )

    weekly = pd.DataFrame()
    if "post_date" in data.columns:
        valid_dates = data[data["post_date"].notna()].copy()
        if not valid_dates.empty:
            valid_dates["week"] = valid_dates["post_date"].dt.to_period("W").dt.start_time
            weekly = valid_dates.groupby("week", as_index=False).agg(
                posts=("post_id", "count"),
                likes=("engagement_likes", "sum"),
                shares=("engagement_shares", "sum"),
                comments=("engagement_comments", "sum"),
                total_engagement=("total_engagement", "sum"),
            )
    return rules, weekly
