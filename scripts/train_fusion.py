from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from config import FEATURE_DIR, FIGURE_DIR, METRIC_DIR, MODEL_DIR, RANDOM_SEED, TEXT_EMBEDDING_DIR
from models.classifiers import build_classifier
from models.fusion import (
    build_pair_dataset,
    predict_pairwise_fusion,
    predict_similarity_matching,
    train_pairwise_fusion_classifier,
    train_similarity_matching,
)
from utils import ensure_dirs, set_seed, write_json


def load_video_features(feature_dir: Path, split: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    data = np.load(feature_dir / f"{split}_features.npz", allow_pickle=True)
    return data["X_mean"], data["y"], data["label_names"].tolist()


def load_text_embeddings(path: Path) -> tuple[np.ndarray, list[str]]:
    data = np.load(path, allow_pickle=True)
    return data["class_embeddings"], data["label_names"].tolist()


def metric_row(experiment: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | str]:
    return {
        "experiment": experiment,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def save_metric_comparison_plot(results_df: pd.DataFrame, output_path: Path) -> None:
    plot_df = results_df.melt(
        id_vars="experiment",
        value_vars=["accuracy", "precision_macro", "recall_macro", "f1_macro"],
        var_name="metric",
        value_name="score",
    )
    plt.figure(figsize=(12, 6))
    sns.barplot(data=plot_df, x="experiment", y="score", hue="metric")
    plt.ylim(0, 1)
    plt.xticks(rotation=20, ha="right")
    plt.title("Video, Text, and Vision-Language Fusion Comparison")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()


def train_text_only_baseline(
    y_train: np.ndarray,
    y_eval: np.ndarray,
    class_embeddings: np.ndarray,
    random_state: int,
) -> np.ndarray:
    # Text-only is a candidate-class prior baseline: it scores action descriptions without video evidence.
    dummy_video = np.zeros((len(y_train), 1), dtype=np.float32)
    X_pair, y_pair = build_pair_dataset(
        video_features=dummy_video,
        labels=y_train,
        class_embeddings=class_embeddings,
        method="text_only",
    )
    classifier = build_classifier("logistic_regression", random_state=random_state)
    classifier.fit(X_pair, y_pair)

    predictions = []
    for _ in y_eval:
        probabilities = classifier.predict_proba(class_embeddings)[:, 1]
        predictions.append(int(np.argmax(probabilities)))
    return np.array(predictions, dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and compare vision-language fusion models.")
    parser.add_argument("--feature-dir", type=Path, default=FEATURE_DIR)
    parser.add_argument("--text-embeddings", type=Path, default=TEXT_EMBEDDING_DIR / "action_text_embeddings.npz")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--metric-dir", type=Path, default=METRIC_DIR)
    parser.add_argument("--figure-dir", type=Path, default=FIGURE_DIR)
    parser.add_argument("--eval-split", choices=["val", "test"], default="test")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--text-weight", type=float, default=0.35)
    args = parser.parse_args()

    set_seed(args.seed)
    ensure_dirs(args.model_dir, args.metric_dir, args.figure_dir)

    X_train, y_train, video_label_names = load_video_features(args.feature_dir, "train")
    X_eval, y_eval, _ = load_video_features(args.feature_dir, args.eval_split)
    class_embeddings, text_label_names = load_text_embeddings(args.text_embeddings)

    if video_label_names != text_label_names:
        raise ValueError("Video label order and text embedding label order do not match.")

    results: list[dict[str, float | str]] = []

    text_only_predictions = train_text_only_baseline(
        y_train=y_train,
        y_eval=y_eval,
        class_embeddings=class_embeddings,
        random_state=args.seed,
    )
    results.append(metric_row("text_only", y_eval, text_only_predictions))

    video_model = build_classifier("logistic_regression", random_state=args.seed)
    video_model.fit(X_train, y_train)
    video_predictions = video_model.predict(X_eval)
    results.append(metric_row("video_only_logistic_regression", y_eval, video_predictions))
    joblib.dump(
        {"model": video_model, "label_names": video_label_names, "feature_type": "resnet50_mean_pool"},
        args.model_dir / "phase2_video_only_logistic_regression.joblib",
    )

    concat_model = train_pairwise_fusion_classifier(
        X_train_video=X_train,
        y_train=y_train,
        class_embeddings=class_embeddings,
        method="concat",
        random_state=args.seed,
    )
    concat_predictions = predict_pairwise_fusion(concat_model, X_eval, class_embeddings)
    results.append(metric_row("fusion_concat", y_eval, concat_predictions))
    joblib.dump({**concat_model, "label_names": video_label_names}, args.model_dir / "fusion_concat.joblib")

    weighted_model = train_pairwise_fusion_classifier(
        X_train_video=X_train,
        y_train=y_train,
        class_embeddings=class_embeddings,
        method="weighted_average",
        random_state=args.seed,
        text_weight=args.text_weight,
    )
    weighted_predictions = predict_pairwise_fusion(weighted_model, X_eval, class_embeddings)
    results.append(metric_row("fusion_weighted_average", y_eval, weighted_predictions))
    joblib.dump({**weighted_model, "label_names": video_label_names}, args.model_dir / "fusion_weighted_average.joblib")

    similarity_model = train_similarity_matching(X_train, y_train, class_embeddings)
    similarity_predictions = predict_similarity_matching(similarity_model, X_eval, class_embeddings)
    results.append(metric_row("fusion_similarity_matching", y_eval, similarity_predictions))
    joblib.dump(
        {
            "model": similarity_model,
            "label_names": video_label_names,
            "method": "similarity_matching",
        },
        args.model_dir / "fusion_similarity_matching.joblib",
    )

    results_df = pd.DataFrame(results)
    full_table_path = args.metric_dir / f"fusion_ablation_{args.eval_split}.csv"
    results_df.to_csv(full_table_path, index=False)
    save_metric_comparison_plot(
        results_df,
        args.figure_dir / f"fusion_metric_comparison_{args.eval_split}.png",
    )

    for metric_name in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]:
        table = results_df[["experiment", metric_name]].sort_values(metric_name, ascending=False)
        table.to_csv(args.metric_dir / f"{metric_name}_comparison_{args.eval_split}.csv", index=False)

    write_json(
        args.metric_dir / f"fusion_ablation_{args.eval_split}.json",
        {
            "eval_split": args.eval_split,
            "text_weight": args.text_weight,
            "results": results,
            "notes": {
                "text_only": "Scores class descriptions without video evidence; this is a semantic prior baseline.",
                "video_only": "Uses only ResNet50 mean-pooled video features.",
                "fusion": "Scores candidate action text embeddings together with video features.",
            },
        },
    )

    print(results_df.to_string(index=False))
    print(f"Saved ablation table: {full_table_path}")


if __name__ == "__main__":
    main()
