from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from config import FEATURE_DIR, FIGURE_DIR, METRIC_DIR, MODEL_DIR
from utils import ensure_dirs, write_json


def load_features(path: Path):
    data = np.load(path, allow_pickle=True)
    return data["X_mean"], data["y"], data["video_ids"]


def save_confusion_matrix(cm: np.ndarray, label_names: list[str], output_path: Path) -> None:
    plt.figure(figsize=(9, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=label_names,
        yticklabels=label_names,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Video Baseline Confusion Matrix")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained baseline model on val or test.")
    parser.add_argument("--classifier", default="logistic_regression")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--feature-dir", type=Path, default=FEATURE_DIR)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--metric-dir", type=Path, default=METRIC_DIR)
    parser.add_argument("--figure-dir", type=Path, default=FIGURE_DIR)
    args = parser.parse_args()

    ensure_dirs(args.metric_dir, args.figure_dir)

    model_bundle = joblib.load(args.model_dir / f"{args.classifier}.joblib")
    model = model_bundle["model"]
    label_names = list(model_bundle["label_names"])

    X, y, video_ids = load_features(args.feature_dir / f"{args.split}_features.npz")
    predictions = model.predict(X)

    metrics = {
        "classifier": args.classifier,
        "split": args.split,
        "accuracy": float(accuracy_score(y, predictions)),
        "precision_macro": float(precision_score(y, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y, predictions, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y, predictions, average="macro", zero_division=0)),
        "classification_report": classification_report(
            y,
            predictions,
            target_names=label_names,
            zero_division=0,
            output_dict=True,
        ),
    }

    cm = confusion_matrix(y, predictions, labels=list(range(len(label_names))))

    predictions_df = pd.DataFrame(
        {
            "video_id": video_ids,
            "true_label": [label_names[index] for index in y],
            "predicted_label": [label_names[index] for index in predictions],
        }
    )

    metric_path = args.metric_dir / f"{args.classifier}_{args.split}_metrics.json"
    prediction_path = args.metric_dir / f"{args.classifier}_{args.split}_predictions.csv"
    figure_path = args.figure_dir / f"{args.classifier}_{args.split}_confusion_matrix.png"

    write_json(metric_path, metrics)
    predictions_df.to_csv(prediction_path, index=False)
    save_confusion_matrix(cm, label_names, figure_path)

    print(pd.Series({key: value for key, value in metrics.items() if isinstance(value, float)}).to_string())
    print(f"Saved metrics: {metric_path}")
    print(f"Saved predictions: {prediction_path}")
    print(f"Saved confusion matrix: {figure_path}")


if __name__ == "__main__":
    main()

