from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_VIDEO_DIR = DATA_DIR / "raw"
SPLIT_DIR = DATA_DIR / "splits"
FRAME_DIR = DATA_DIR / "frames"
FEATURE_DIR = DATA_DIR / "features"
TEXT_EMBEDDING_DIR = DATA_DIR / "text_embeddings"

REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
METRIC_DIR = REPORT_DIR / "metrics"
MODEL_DIR = PROJECT_ROOT / "models"

ACTION_CLASSES = [
    "Running",
    "Walking",
    "Jumping",
    "PlayingGuitar",
    "RidingBike",
    "Drinking",
]

VIDEO_EXTENSIONS = {".avi", ".mp4", ".mov", ".mkv", ".webm"}
NUM_FRAMES = 16
IMAGE_SIZE = 224
RANDOM_SEED = 42
SENTENCE_BERT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
