from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import joblib
import torch
from sklearn.preprocessing import LabelEncoder
from torchvision.models import ResNet50_Weights, resnet50

from config import ACTION_CLASSES, MODEL_DIR, SENTENCE_BERT_MODEL, TEXT_EMBEDDING_DIR
from utils import ensure_dirs, write_json


def save_label_encoder(output_dir: Path) -> Path:
    encoder = LabelEncoder()
    encoder.fit(ACTION_CLASSES)
    output_path = output_dir / "label_encoder.joblib"
    joblib.dump(encoder, output_path)
    return output_path


def save_resnet_feature_extractor(output_dir: Path) -> Path:
    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights)
    model.fc = torch.nn.Identity()
    output_path = output_dir / "resnet50_feature_extractor.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "architecture": "resnet50",
            "weights": str(weights),
            "final_layer": "Identity",
            "feature_dim": 2048,
        },
        output_path,
    )
    return output_path


def copy_text_embeddings(output_dir: Path) -> Path | None:
    source = TEXT_EMBEDDING_DIR / "action_text_embeddings.npz"
    if not source.exists():
        return None
    destination = output_dir / "action_text_embeddings.npz"
    shutil.copy2(source, destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="Export final deployment artifacts.")
    parser.add_argument("--output-dir", type=Path, default=MODEL_DIR / "artifacts")
    args = parser.parse_args()

    ensure_dirs(args.output_dir)
    label_encoder_path = save_label_encoder(args.output_dir)
    resnet_path = save_resnet_feature_extractor(args.output_dir)
    text_embedding_path = copy_text_embeddings(args.output_dir)

    manifest = {
        "resnet_feature_extractor": str(resnet_path),
        "sentence_bert_model": SENTENCE_BERT_MODEL,
        "text_embeddings": str(text_embedding_path) if text_embedding_path else "not_exported_missing_source",
        "label_encoder": str(label_encoder_path),
        "expected_fusion_models": [
            str(MODEL_DIR / "fusion_concat.joblib"),
            str(MODEL_DIR / "fusion_weighted_average.joblib"),
            str(MODEL_DIR / "fusion_similarity_matching.joblib"),
        ],
        "classes": ACTION_CLASSES,
    }
    write_json(args.output_dir / "artifact_manifest.json", manifest)
    print(f"Saved deployment artifacts under {args.output_dir}")


if __name__ == "__main__":
    main()
