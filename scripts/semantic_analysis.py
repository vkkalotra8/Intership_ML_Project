from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity

from config import FIGURE_DIR, METRIC_DIR, TEXT_EMBEDDING_DIR
from utils import ensure_dirs, write_json


def explain_pairs(similarity: np.ndarray, labels: list[str], top_k: int) -> list[dict[str, object]]:
    pairs: list[dict[str, object]] = []
    for i, left in enumerate(labels):
        for j, right in enumerate(labels):
            if j <= i:
                continue
            pairs.append(
                {
                    "class_a": left,
                    "class_b": right,
                    "similarity": float(similarity[i, j]),
                    "why_confusing": pair_reason(left, right),
                }
            )
    return sorted(pairs, key=lambda item: item["similarity"], reverse=True)[:top_k]


def pair_reason(left: str, right: str) -> str:
    pair = {left, right}
    if pair == {"Running", "Walking"}:
        return "Both describe foot-based movement; the main difference is speed."
    if pair == {"Running", "Jumping"}:
        return "Both can include fast body motion and legs leaving or pushing from the ground."
    if pair == {"Walking", "RidingBike"}:
        return "Both can describe forward travel, but riding bike depends on bicycle evidence."
    if pair == {"Drinking", "PlayingGuitar"}:
        return "Both may involve hands near the upper body, so weak visual detail can confuse them."
    return "The class descriptions share some general human-action language."


def save_heatmap(similarity_df: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(9, 7))
    sns.heatmap(similarity_df, annot=True, fmt=".2f", cmap="viridis", vmin=0, vmax=1)
    plt.title("Semantic Similarity Between Action Classes")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute semantic similarity between action classes.")
    parser.add_argument("--embeddings", type=Path, default=TEXT_EMBEDDING_DIR / "action_text_embeddings.npz")
    parser.add_argument("--metric-dir", type=Path, default=METRIC_DIR)
    parser.add_argument("--figure-dir", type=Path, default=FIGURE_DIR)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    ensure_dirs(args.metric_dir, args.figure_dir)
    data = np.load(args.embeddings, allow_pickle=True)
    labels = data["label_names"].tolist()
    class_embeddings = data["class_embeddings"]

    similarity = cosine_similarity(class_embeddings)
    similarity_df = pd.DataFrame(similarity, index=labels, columns=labels)

    csv_path = args.metric_dir / "semantic_similarity_matrix.csv"
    json_path = args.metric_dir / "semantic_confusing_pairs.json"
    figure_path = args.figure_dir / "semantic_similarity_heatmap.png"

    similarity_df.to_csv(csv_path)
    save_heatmap(similarity_df, figure_path)
    write_json(json_path, {"top_confusing_pairs": explain_pairs(similarity, labels, args.top_k)})

    print(f"Saved similarity matrix: {csv_path}")
    print(f"Saved confusing pairs: {json_path}")
    print(f"Saved heatmap: {figure_path}")


if __name__ == "__main__":
    main()
