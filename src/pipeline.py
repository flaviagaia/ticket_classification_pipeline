from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data_factory import ensure_raw_dataset


def _build_candidates() -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
                ("model", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "linear_svc": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
                ("model", LinearSVC()),
            ]
        ),
        "multinomial_nb": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
                ("model", MultinomialNB()),
            ]
        ),
    }


def run_pipeline(base_dir: str | Path) -> dict:
    base_path = Path(base_dir)
    csv_path = ensure_raw_dataset(base_path)
    dataframe = pd.read_csv(csv_path)

    train_df, test_df = train_test_split(
        dataframe,
        test_size=0.25,
        stratify=dataframe["category"],
        random_state=42,
    )

    candidates = _build_candidates()
    evaluations: dict[str, dict] = {}
    best_name = ""
    best_model: Pipeline | None = None
    best_macro_f1 = -1.0
    best_predictions = None

    for name, pipeline in candidates.items():
        pipeline.fit(train_df["text"], train_df["category"])
        predictions = pipeline.predict(test_df["text"])
        accuracy = accuracy_score(test_df["category"], predictions)
        macro_f1 = f1_score(test_df["category"], predictions, average="macro")
        evaluations[name] = {
            "accuracy": round(float(accuracy), 4),
            "macro_f1": round(float(macro_f1), 4),
        }
        if macro_f1 > best_macro_f1:
            best_name = name
            best_model = pipeline
            best_macro_f1 = macro_f1
            best_predictions = predictions

    assert best_model is not None
    assert best_predictions is not None

    report = classification_report(
        test_df["category"],
        best_predictions,
        output_dict=True,
        zero_division=0,
    )

    artifacts_dir = base_path / "artifacts"
    processed_dir = base_path / "data" / "processed"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    model_path = artifacts_dir / "best_model.joblib"
    metrics_path = artifacts_dir / "metrics.json"
    report_path = processed_dir / "ticket_classification_report.json"

    joblib.dump(best_model, model_path)

    summary = {
        "dataset_rows": int(len(dataframe)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "class_count": int(dataframe["category"].nunique()),
        "selected_model": best_name,
        "candidate_results": evaluations,
        "selected_model_accuracy": round(float(accuracy_score(test_df["category"], best_predictions)), 4),
        "selected_model_macro_f1": round(float(best_macro_f1), 4),
        "class_distribution": dataframe["category"].value_counts().sort_index().to_dict(),
        "classification_report": report,
        "model_artifact": str(model_path),
        "metrics_artifact": str(metrics_path),
        "report_artifact": str(report_path),
    }

    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
