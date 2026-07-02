from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from config import ACTION_CLASSES, DATA_DIR, SENTENCE_BERT_MODEL, TEXT_EMBEDDING_DIR
from utils import ensure_dirs, read_json, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode action descriptions with Sentence-BERT.")
    parser.add_argument("--descriptions", type=Path, default=DATA_DIR / "action_descriptions.json")
    parser.add_argument("--output-dir", type=Path, default=TEXT_EMBEDDING_DIR)
    parser.add_argument("--model-name", default=SENTENCE_BERT_MODEL)
    args = parser.parse_args()

    ensure_dirs(args.output_dir)
    descriptions = read_json(args.descriptions)
    model = SentenceTransformer(args.model_name)

    all_sentences: list[str] = []
    sentence_labels: list[str] = []
    class_embeddings: list[np.ndarray] = []

    for class_name in ACTION_CLASSES:
        class_descriptions = descriptions[class_name]
        embeddings = model.encode(
            class_descriptions,
            batch_size=16,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)

        all_sentences.extend(class_descriptions)
        sentence_labels.extend([class_name] * len(class_descriptions))
        class_embeddings.append(embeddings.mean(axis=0))

    class_embeddings_array = np.vstack(class_embeddings).astype(np.float32)
    class_embeddings_array = class_embeddings_array / np.linalg.norm(
        class_embeddings_array, axis=1, keepdims=True
    )

    sentence_embeddings = model.encode(
        all_sentences,
        batch_size=16,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)

    output_path = args.output_dir / "action_text_embeddings.npz"
    np.savez_compressed(
        output_path,
        class_embeddings=class_embeddings_array,
        sentence_embeddings=sentence_embeddings,
        label_names=np.array(ACTION_CLASSES),
        sentence_labels=np.array(sentence_labels),
        sentences=np.array(all_sentences),
        model_name=np.array([args.model_name]),
    )

    write_json(
        args.output_dir / "embedding_metadata.json",
        {
            "model_name": args.model_name,
            "classes": ACTION_CLASSES,
            "descriptions_per_class": {label: len(descriptions[label]) for label in ACTION_CLASSES},
            "class_embedding_shape": list(class_embeddings_array.shape),
            "sentence_embedding_shape": list(sentence_embeddings.shape),
        },
    )
    print(f"Saved text embeddings to {output_path}")


if __name__ == "__main__":
    main()
