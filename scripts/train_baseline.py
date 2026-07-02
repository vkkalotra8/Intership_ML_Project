from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from config import FEATURE_DIR, METRIC_DIR, MODEL_DIR, RANDOM_SEED
from models.classifiers import build_classifier
from utils import ensure_dirs, set_seed, write_json


def load_features(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    data = np.load(path, allow_pickle=True)
    return data["X_mean"], data["y"], data["label_names"].tolist()


def evaluate_split(model, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
    predictions = model.predict(X)
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "precision_macro": float(precision_score(y, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y, predictions, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y, predictions, average="macro", zero_division=0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train video-only baseline classifiers.")
    parser.add_argument(
        "--classifier",
        choices=["logistic_regression", "random_forest", "small_nn", "all"],
        default="all",
    )
    parser.add_argument("--feature-dir", type=Path, default=FEATURE_DIR)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--metric-dir", type=Path, default=METRIC_DIR)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    set_seed(args.seed)
    ensure_dirs(args.model_dir, args.metric_dir)

    X_train, y_train, label_names = load_features(args.feature_dir / "train_features.npz")
    X_val, y_val, _ = load_features(args.feature_dir / "val_features.npz")

    classifier_names = (
        ["logistic_regression", "random_forest", "small_nn"]
        if args.classifier == "all"
        else [args.classifier]
    )

    summary: dict[str, dict[str, float]] = {}
    for classifier_name in classifier_names:
        print(f"Training {classifier_name}")
        model = build_classifier(classifier_name, random_state=args.seed)
        model.fit(X_train, y_train)

        model_path = args.model_dir / f"{classifier_name}.joblib"
        joblib.dump(
            {
                "model": model,
                "label_names": label_names,
                "feature_type": "resnet50_mean_pool",
            },
            model_path,
        )

        metrics = evaluate_split(model, X_val, y_val)
        summary[classifier_name] = metrics
        print(pd.Series(metrics).to_string())
        print(f"Saved {model_path}")

    write_json(args.metric_dir / "validation_metrics.json", summary)
    print(f"Validation metrics saved to {args.metric_dir / 'validation_metrics.json'}")


if __name__ == "__main__":
    main()

