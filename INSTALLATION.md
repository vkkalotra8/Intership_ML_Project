# Installation Guide

## 1. Create Environment

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Beginner note: a virtual environment keeps this project's packages separate from other Python projects.

## 2. Prepare Dataset

Place videos like this:

```text
data/raw/
  Running/
  Walking/
  Jumping/
  PlayingGuitar/
  RidingBike/
  Drinking/
```

## 3. Run Full Training Pipeline

```bash
python scripts/prepare_splits.py
python scripts/extract_frames.py
python scripts/extract_features.py --device auto --batch-size 16
python scripts/train_baseline.py --classifier all
python scripts/create_action_descriptions.py
python scripts/encode_action_descriptions.py
python scripts/semantic_analysis.py
python scripts/train_fusion.py --eval-split test
python scripts/export_artifacts.py
```

## 4. Start App

```bash
streamlit run app/streamlit_app.py
```

The first ResNet50 or Sentence-BERT run may download pretrained weights.
