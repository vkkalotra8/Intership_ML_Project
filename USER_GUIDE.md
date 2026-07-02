# User Guide

## What The App Does

The app accepts a short video, samples 16 frames, extracts ResNet50 visual features, runs the trained classifier or fusion model, and displays:

- predicted action
- confidence score
- top-3 predictions
- probability chart
- sampled frames
- explanation text
- confusion matrix image if it has been generated

## How To Use

1. Run `streamlit run app/streamlit_app.py`.
2. Choose a trained model in the sidebar.
3. Upload a video file.
4. Click **Run Prediction**.
5. Read the predicted action, confidence, top-3 table, and explanation.

## Interpreting Output

Confidence is the model's probability-like score for the top class.

Top-3 predictions are useful when actions look similar, such as `Running` and `Walking`.

The explanation is generated from the predicted class and semantic action descriptions. It is not a human-written manual judgment for each uploaded video.

## Common Problems

If no model appears, run:

```bash
python scripts/train_fusion.py --eval-split test
```

If text embeddings are missing, run:

```bash
python scripts/create_action_descriptions.py
python scripts/encode_action_descriptions.py
```

If the app cannot open a video, try a shorter `.mp4` file.
