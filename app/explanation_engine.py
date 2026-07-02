from __future__ import annotations

from dataclasses import dataclass


ACTION_CUES = {
    "Running": "rapid body movement, fast leg motion, and semantic descriptions related to jogging and running",
    "Walking": "regular step patterns, slower movement, and descriptions about moving at a normal pace",
    "Jumping": "upward body motion, airborne posture, and descriptions about leaping or bouncing",
    "PlayingGuitar": "hand movement near a guitar-like object and descriptions about strumming a string instrument",
    "RidingBike": "cycling posture, pedaling motion, and descriptions about riding or balancing on a bicycle",
    "Drinking": "hand-to-mouth movement and descriptions about sipping from a cup or bottle",
}


@dataclass(frozen=True)
class ExplanationResult:
    predicted_action: str
    confidence: float
    explanation: str


def generate_explanation(predicted_action: str, confidence: float) -> ExplanationResult:
    cues = ACTION_CUES.get(
        predicted_action,
        "visual evidence from sampled frames and matching semantic action descriptions",
    )
    explanation = (
        f"The model predicts {predicted_action} because the sampled video frames show {cues}. "
        "The final confidence combines visual ResNet50 features with semantic action-description information."
    )
    return ExplanationResult(
        predicted_action=predicted_action,
        confidence=confidence,
        explanation=explanation,
    )
