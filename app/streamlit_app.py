from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from app.inference import predict_video


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"
MODEL_DIR = PROJECT_ROOT / "models"


st.set_page_config(page_title="Action Recognition Demo", layout="wide")

st.title("Semantic Prompt-Guided Human Action Recognition")
st.caption("Video-only and vision-language fusion inference demo")

available_models = [
    path
    for path in [
        MODEL_DIR / "fusion_concat.joblib",
        MODEL_DIR / "fusion_weighted_average.joblib",
        MODEL_DIR / "fusion_similarity_matching.joblib",
        MODEL_DIR / "logistic_regression.joblib",
    ]
    if path.exists()
]

with st.sidebar:
    st.header("Model")
    selected_model = None
    if available_models:
        selected_model = st.selectbox(
            "Choose model",
            available_models,
            format_func=lambda path: path.name,
        )
    else:
        st.warning("No trained model found in models/.")

    st.header("Artifacts")
    st.write("Expected text embeddings:")
    st.code("data/text_embeddings/action_text_embeddings.npz")
    st.write("Expected fusion model:")
    st.code("models/fusion_concat.joblib")

uploaded_file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv", "webm"])

if uploaded_file is None:
    st.info("Upload a short action video to run inference.")
else:
    st.video(uploaded_file)

    if st.button("Run Prediction", type="primary", disabled=selected_model is None):
        with st.spinner("Sampling frames, extracting ResNet50 features, and running the model..."):
            result = predict_video(
                uploaded_file.getvalue(),
                suffix=Path(uploaded_file.name).suffix or ".mp4",
                model_path=selected_model,
            )

        st.subheader("Predicted Action")
        metric_col, model_col = st.columns([1, 2])
        metric_col.metric(result["predicted_action"], f"{result['confidence'] * 100:.1f}%")
        model_col.write("Model used:")
        model_col.code(str(result["model_path"]))

        st.subheader("Explanation")
        st.write(result["explanation"])

        st.subheader("Top-3 Predictions")
        top_df = pd.DataFrame(result["top_predictions"])
        top_df["confidence_percent"] = (top_df["confidence"] * 100).round(2)
        st.dataframe(top_df[["class", "confidence_percent"]], use_container_width=True)

        st.subheader("Class Probability Graph")
        probability_df = pd.DataFrame(
            {
                "class": result["label_names"],
                "probability": result["probabilities"],
            }
        ).sort_values("probability", ascending=False)
        st.bar_chart(probability_df.set_index("class"))

        st.subheader("Sampled Frames")
        frame_cols = st.columns(4)
        for index, frame in enumerate(result["frames"][:8]):
            frame_cols[index % 4].image(frame, caption=f"Frame {index + 1}", use_container_width=True)

        confusion_candidates = sorted(FIGURE_DIR.glob("*confusion_matrix*.png"))
        if confusion_candidates:
            st.subheader("Confusion Matrix")
            st.image(str(confusion_candidates[0]), use_container_width=True)
        else:
            st.info("No confusion matrix image found yet. Run the evaluation script to generate one.")
