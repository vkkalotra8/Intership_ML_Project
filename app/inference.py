from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from app.explanation_engine import generate_explanation
from config import ACTION_CLASSES, IMAGE_SIZE, MODEL_DIR, NUM_FRAMES, TEXT_EMBEDDING_DIR
from models.fusion import predict_pairwise_scores, predict_similarity_scores


def softmax(scores: np.ndarray) -> np.ndarray:
    scores = scores.astype(np.float64)
    scores = scores - np.max(scores)
    exp_scores = np.exp(scores)
    return (exp_scores / exp_scores.sum()).astype(np.float32)


def uniform_indices(total_frames: int, num_frames: int) -> np.ndarray:
    if total_frames <= 0:
        return np.arange(num_frames)
    return np.linspace(0, max(total_frames - 1, 0), num_frames).round().astype(int)


def sample_frames(video_path: Path, num_frames: int = NUM_FRAMES, image_size: int = IMAGE_SIZE) -> list[Image.Image]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open uploaded video: {video_path}")

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frames: list[Image.Image] = []
    last_valid = None

    for frame_index in uniform_indices(total_frames, num_frames):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, frame = capture.read()
        if ok:
            last_valid = frame
        elif last_valid is not None:
            frame = last_valid
        else:
            frame = np.zeros((image_size, image_size, 3), dtype=np.uint8)

        frame = cv2.resize(frame, (image_size, image_size), interpolation=cv2.INTER_AREA)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(frame))

    capture.release()
    return frames


def build_resnet_feature_extractor(device: torch.device) -> tuple[nn.Module, object]:
    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights)
    model.fc = nn.Identity()
    model.eval()
    model.to(device)
    return model, weights.transforms()


@torch.inference_mode()
def extract_video_feature(frames: list[Image.Image], device: torch.device, batch_size: int = 16) -> np.ndarray:
    model, transform = build_resnet_feature_extractor(device)
    tensors = torch.stack([transform(frame.convert("RGB")) for frame in frames])
    features = []

    for start in range(0, len(tensors), batch_size):
        batch = tensors[start : start + batch_size].to(device)
        features.append(model(batch).detach().cpu().numpy())

    sequence_features = np.concatenate(features, axis=0).astype(np.float32)
    return sequence_features.mean(axis=0).reshape(1, -1).astype(np.float32)


def load_text_embeddings(path: Path = TEXT_EMBEDDING_DIR / "action_text_embeddings.npz") -> tuple[np.ndarray, list[str]]:
    data = np.load(path, allow_pickle=True)
    return data["class_embeddings"], data["label_names"].tolist()


def load_model(model_path: Path | None = None) -> dict[str, object]:
    if model_path is None:
        candidates = [
            MODEL_DIR / "fusion_concat.joblib",
            MODEL_DIR / "fusion_weighted_average.joblib",
            MODEL_DIR / "fusion_similarity_matching.joblib",
            MODEL_DIR / "logistic_regression.joblib",
        ]
        model_path = next((path for path in candidates if path.exists()), candidates[0])

    if not model_path.exists():
        raise FileNotFoundError(
            f"Missing model file: {model_path}. Train Phase 1/2 models before running inference."
        )

    bundle = joblib.load(model_path)
    bundle["model_path"] = str(model_path)
    return bundle


def predict_from_feature(
    video_feature: np.ndarray,
    model_bundle: dict[str, object],
    class_embeddings: np.ndarray | None,
    label_names: list[str],
) -> dict[str, object]:
    method = str(model_bundle.get("method", "video_only"))

    if method in {"concat", "weighted_average"}:
        if class_embeddings is None:
            raise ValueError("Fusion model requires text embeddings.")
        raw_scores = predict_pairwise_scores(model_bundle, video_feature, class_embeddings)[0]
        probabilities = softmax(raw_scores)
    elif method == "similarity_matching":
        if class_embeddings is None:
            raise ValueError("Similarity model requires text embeddings.")
        raw_scores = predict_similarity_scores(model_bundle["model"], video_feature, class_embeddings)[0]
        probabilities = softmax(raw_scores)
    else:
        classifier = model_bundle["model"]
        if hasattr(classifier, "predict_proba"):
            probabilities = classifier.predict_proba(video_feature)[0].astype(np.float32)
        else:
            predicted = int(classifier.predict(video_feature)[0])
            probabilities = np.zeros(len(label_names), dtype=np.float32)
            probabilities[predicted] = 1.0

    top_indices = np.argsort(probabilities)[::-1][:3]
    top_predictions = [
        {
            "class": label_names[index],
            "confidence": float(probabilities[index]),
        }
        for index in top_indices
    ]
    predicted_action = top_predictions[0]["class"]
    confidence = top_predictions[0]["confidence"]
    explanation = generate_explanation(predicted_action, confidence)

    return {
        "predicted_action": predicted_action,
        "confidence": confidence,
        "top_predictions": top_predictions,
        "probabilities": probabilities,
        "label_names": label_names,
        "explanation": explanation.explanation,
        "model_path": model_bundle.get("model_path"),
    }


def predict_video(video_bytes: bytes, suffix: str = ".mp4", model_path: Path | None = None) -> dict[str, object]:
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(video_bytes)
        temp_video_path = Path(temp_file.name)

    try:
        frames = sample_frames(temp_video_path)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        video_feature = extract_video_feature(frames, device)
        model_bundle = load_model(model_path)

        class_embeddings = None
        label_names = list(model_bundle.get("label_names", ACTION_CLASSES))
        text_path = TEXT_EMBEDDING_DIR / "action_text_embeddings.npz"
        if text_path.exists():
            class_embeddings, text_labels = load_text_embeddings(text_path)
            label_names = text_labels

        result = predict_from_feature(video_feature, model_bundle, class_embeddings, label_names)
        result["frames"] = frames
        return result
    finally:
        temp_video_path.unlink(missing_ok=True)
