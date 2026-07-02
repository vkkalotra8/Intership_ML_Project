from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline
from sklearn.random_projection import GaussianRandomProjection
from sklearn.preprocessing import StandardScaler

from models.classifiers import build_classifier


def l2_normalize(array: np.ndarray, axis: int = 1, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(array, axis=axis, keepdims=True)
    return array / np.maximum(norm, eps)


def build_pair_dataset(
    video_features: np.ndarray,
    labels: np.ndarray,
    class_embeddings: np.ndarray,
    method: str,
    text_weight: float = 0.35,
    projection: GaussianRandomProjection | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    rows: list[np.ndarray] = []
    targets: list[int] = []

    for video_feature, true_label in zip(video_features, labels):
        for class_index, text_embedding in enumerate(class_embeddings):
            rows.append(
                make_pair_feature(
                    video_feature=video_feature,
                    text_embedding=text_embedding,
                    method=method,
                    text_weight=text_weight,
                    projection=projection,
                )
            )
            targets.append(int(class_index == true_label))

    return np.vstack(rows).astype(np.float32), np.array(targets, dtype=np.int64)


def make_pair_feature(
    video_feature: np.ndarray,
    text_embedding: np.ndarray,
    method: str,
    text_weight: float = 0.35,
    projection: GaussianRandomProjection | None = None,
) -> np.ndarray:
    if method == "concat":
        return np.concatenate([video_feature, text_embedding])

    if method == "weighted_average":
        if projection is None:
            raise ValueError("Projection is required for weighted_average fusion.")
        video_projected = projection.transform(video_feature.reshape(1, -1))[0]
        video_projected = l2_normalize(video_projected.reshape(1, -1))[0]
        text_embedding = l2_normalize(text_embedding.reshape(1, -1))[0]
        return ((1.0 - text_weight) * video_projected) + (text_weight * text_embedding)

    if method == "text_only":
        return text_embedding

    raise ValueError("Unknown pair feature method.")


def train_pairwise_fusion_classifier(
    X_train_video: np.ndarray,
    y_train: np.ndarray,
    class_embeddings: np.ndarray,
    method: str,
    random_state: int,
    text_weight: float = 0.35,
) -> dict[str, object]:
    projection = None
    if method == "weighted_average":
        projection = GaussianRandomProjection(
            n_components=class_embeddings.shape[1],
            random_state=random_state,
        )
        projection.fit(X_train_video)

    X_pair, y_pair = build_pair_dataset(
        video_features=X_train_video,
        labels=y_train,
        class_embeddings=class_embeddings,
        method=method,
        text_weight=text_weight,
        projection=projection,
    )
    classifier = build_classifier("logistic_regression", random_state=random_state)
    classifier.fit(X_pair, y_pair)
    return {"classifier": classifier, "method": method, "projection": projection, "text_weight": text_weight}


def predict_pairwise_fusion(model_bundle: dict[str, object], X_video: np.ndarray, class_embeddings: np.ndarray) -> np.ndarray:
    scores = predict_pairwise_scores(model_bundle, X_video, class_embeddings)
    return np.argmax(scores, axis=1).astype(np.int64)


def predict_pairwise_scores(model_bundle: dict[str, object], X_video: np.ndarray, class_embeddings: np.ndarray) -> np.ndarray:
    classifier = model_bundle["classifier"]
    method = str(model_bundle["method"])
    projection = model_bundle.get("projection")
    text_weight = float(model_bundle.get("text_weight", 0.35))
    scores: list[np.ndarray] = []

    for video_feature in X_video:
        candidate_features = [
            make_pair_feature(
                video_feature=video_feature,
                text_embedding=text_embedding,
                method=method,
                text_weight=text_weight,
                projection=projection,
            )
            for text_embedding in class_embeddings
        ]
        probabilities = classifier.predict_proba(np.vstack(candidate_features))[:, 1]
        scores.append(probabilities)

    return np.vstack(scores).astype(np.float32)


def train_similarity_matching(X_train_video: np.ndarray, y_train: np.ndarray, class_embeddings: np.ndarray) -> Pipeline:
    targets = class_embeddings[y_train]
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("regressor", Ridge(alpha=1.0)),
        ]
    )
    model.fit(X_train_video, targets)
    return model


def predict_similarity_matching(model: Pipeline, X_video: np.ndarray, class_embeddings: np.ndarray) -> np.ndarray:
    scores = predict_similarity_scores(model, X_video, class_embeddings)
    return np.argmax(scores, axis=1).astype(np.int64)


def predict_similarity_scores(model: Pipeline, X_video: np.ndarray, class_embeddings: np.ndarray) -> np.ndarray:
    predicted_text_space = model.predict(X_video)
    predicted_text_space = l2_normalize(predicted_text_space)
    class_embeddings = l2_normalize(class_embeddings)
    return cosine_similarity(predicted_text_space, class_embeddings).astype(np.float32)
