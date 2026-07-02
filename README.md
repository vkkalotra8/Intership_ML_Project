# Semantic Prompt-Guided Human Action Recognition using Vision-Language Fusion

Phase 1 builds a video-only baseline for six UCF101 action classes:

- Running
- Walking
- Jumping
- PlayingGuitar
- RidingBike
- Drinking

The baseline extracts 16 frames per video, converts each frame into a ResNet50 feature vector, mean-pools frame features into one video vector, and trains lightweight classifiers.

## Project Structure

```text
data/
  raw/          Put UCF101 subset class folders here
  splits/       Generated train/validation/test CSV files
  frames/       Generated 224x224 extracted frames
  features/     Generated ResNet50 feature files
scripts/
  config.py
  utils.py
  prepare_splits.py
  extract_frames.py
  extract_features.py
  train_baseline.py
  evaluate.py
models/
  classifiers.py
  lstm.py
reports/
  metrics/
  figures/
notebooks/
app/
requirements.txt
```

Beginner concept: a machine learning project is easier to maintain when raw data, generated data, source code, trained models, and reports live in predictable folders.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Beginner concept: a virtual environment keeps this project's Python packages separate from other projects on the same laptop.

## Expected Dataset Layout

```text
data/raw/
  Running/
  Walking/
  Jumping/
  PlayingGuitar/
  RidingBike/
  Drinking/
```

Each class folder should contain videos such as `.avi`, `.mp4`, `.mov`, `.mkv`, or `.webm`.

Beginner concept: supervised learning needs examples grouped with labels. Here, each folder name is treated as the action label.

## Run the Pipeline

### 1. Create 70/15/15 Splits

```bash
python scripts/prepare_splits.py
```

Outputs:

- `data/splits/train.csv`
- `data/splits/val.csv`
- `data/splits/test.csv`
- `data/splits/all_videos.csv`

Beginner concept: train data teaches the model, validation data helps compare model choices, and test data gives the final unbiased score.

### 2. Extract Frames

```bash
python scripts/extract_frames.py
```

Outputs 16 uniformly sampled frames per video under `data/frames/`.

Beginner concept: videos have different lengths, so uniformly sampling 16 frames gives every video the same input size.

### 3. Extract ResNet50 Features

```bash
python scripts/extract_features.py --device auto --batch-size 32
```

Outputs:

- `data/features/train_features.npz`
- `data/features/val_features.npz`
- `data/features/test_features.npz`

Beginner concept: ResNet50 is a pretrained image model. Removing its final classifier turns it into a feature extractor that describes what appears in each frame.

### 4. Train Baseline Classifiers

```bash
python scripts/train_baseline.py --classifier all
```

Models saved:

- `models/logistic_regression.joblib`
- `models/random_forest.joblib`
- `models/small_nn.joblib`

Beginner concept: mean pooling averages the 16 frame features into one video feature, so classic classifiers can learn from videos without a heavy video model.

### 5. Evaluate

```bash
python scripts/evaluate.py --classifier logistic_regression --split test
```

Outputs:

- `reports/metrics/logistic_regression_test_metrics.json`
- `reports/metrics/logistic_regression_test_predictions.csv`
- `reports/figures/logistic_regression_test_confusion_matrix.png`

Beginner concept: accuracy shows overall correctness, precision measures how reliable predictions are, recall measures how many real examples were found, F1 balances precision and recall, and a confusion matrix shows which classes are confused.

## Phase 2: NLP Semantics and Vision-Language Fusion

Phase 2 adds language understanding. Instead of using only video features, the system also represents each action class with natural-language descriptions.

### 1. Create Action Descriptions

```bash
python scripts/create_action_descriptions.py
```

Output:

- `data/action_descriptions.json`

Beginner concept: action descriptions give each class semantic meaning. For example, `Running` is not only a label; it also means moving quickly on foot.

### 2. Encode Descriptions With Sentence-BERT

```bash
python scripts/encode_action_descriptions.py
```

Outputs:

- `data/text_embeddings/action_text_embeddings.npz`
- `data/text_embeddings/embedding_metadata.json`

Beginner concept: Sentence-BERT converts text into vectors. Similar sentences get similar vectors, so "running" and "jogging" should be closer than "running" and "playing guitar".

### 3. Semantic Similarity Analysis

```bash
python scripts/semantic_analysis.py
```

Outputs:

- `reports/metrics/semantic_similarity_matrix.csv`
- `reports/metrics/semantic_confusing_pairs.json`
- `reports/figures/semantic_similarity_heatmap.png`

Beginner concept: cosine similarity measures how close two embeddings point in vector space. A high score means two action descriptions are semantically similar.

### 4. Train Fusion Models And Ablation Study

```bash
python scripts/train_fusion.py --eval-split test
```

Outputs:

- `models/fusion_concat.joblib`
- `models/fusion_weighted_average.joblib`
- `models/fusion_similarity_matching.joblib`
- `reports/metrics/fusion_ablation_test.csv`
- `reports/metrics/accuracy_comparison_test.csv`
- `reports/metrics/precision_macro_comparison_test.csv`
- `reports/metrics/recall_macro_comparison_test.csv`
- `reports/metrics/f1_macro_comparison_test.csv`
- `reports/figures/fusion_metric_comparison_test.png`

Beginner concept: an ablation study compares model versions to understand what each part contributes. Here we compare text only, video only, and video + text.

### Fusion Methods

Method A, concatenation:

```text
combined = [video_feature, text_embedding]
```

This lets the classifier see visual evidence and candidate action meaning together.

Method B, weighted average:

```text
combined = (1 - weight) * projected_video + weight * text_embedding
```

This blends video and text in the same embedding size.

Method C, similarity matching:

```text
video_feature → predicted text space → cosine similarity with each class embedding
```

This asks which action description is closest to the video representation.

Beginner concept: fusion works because vision and language provide different clues. Video features capture appearance and motion, while text embeddings capture action meaning and relationships between labels.

### Research Significance

Video-only models treat labels as unrelated categories. Language embeddings show that some labels are semantically related, such as `Running` and `Walking`. This makes the project more research-oriented because it moves from plain classification toward vision-language understanding and explainable action recognition.

## Final Phase: End-To-End App

After training the baseline and fusion models, run:

```bash
python scripts/export_artifacts.py
streamlit run app/streamlit_app.py
```

The app supports:

- video upload
- 16-frame sampling
- ResNet50 feature extraction
- video-only or fusion model inference
- predicted action and confidence
- top-3 predictions
- probability chart
- sampled frame preview
- explanation text
- confusion matrix display when available

Beginner concept: training scripts build the model, while the app turns that model into something a user can interact with.

## Final Documentation

- `INSTALLATION.md`: setup and full execution commands.
- `USER_GUIDE.md`: how to use the Streamlit app.
- `PROJECT_ARCHITECTURE.md`: architecture diagram and component explanation.
- `FINAL_REPORT.md`: report draft covering methodology, results, limitations, and future work.
- `PPT_OUTLINE.md`: 10-slide presentation outline.
- `GITHUB_GUIDE.md`: repository structure, best practices, and commit sequence.

## File Explanations

- `requirements.txt`: Python dependencies for PyTorch, OpenCV, scikit-learn, plotting, and utilities.
- `data/README.md`: documents where raw videos and generated files should live.
- `scripts/config.py`: central paths, action classes, frame count, image size, and random seed.
- `scripts/utils.py`: shared helper functions for folders, seeds, JSON files, and stable video IDs.
- `scripts/prepare_splits.py`: scans class folders and writes train/validation/test CSV files.
- `scripts/extract_frames.py`: uses OpenCV to sample and save 16 resized frames per video.
- `scripts/extract_features.py`: uses pretrained ResNet50 to create frame and mean-pooled video features.
- `scripts/train_baseline.py`: trains Logistic Regression, Random Forest, and small neural network classifiers.
- `scripts/evaluate.py`: evaluates a saved classifier and exports metrics, predictions, and a confusion matrix.
- `scripts/create_action_descriptions.py`: creates five natural-language descriptions for each action class.
- `scripts/encode_action_descriptions.py`: encodes action descriptions using Sentence-BERT.
- `scripts/semantic_analysis.py`: computes semantic similarity and saves a heatmap plus confusing-pair notes.
- `scripts/train_fusion.py`: trains text-only, video-only, and three vision-language fusion models.
- `scripts/export_artifacts.py`: exports final deployment artifacts such as label encoder and ResNet50 feature extractor state.
- `app/inference.py`: reusable inference pipeline for uploaded videos.
- `app/explanation_engine.py`: generates beginner-readable prediction explanations.
- `app/gradcam.py`: optional visual explanation helper.
- `app/streamlit_app.py`: end-to-end Streamlit application.
- `models/classifiers.py`: creates the three baseline scikit-learn classifiers.
- `models/fusion.py`: shared helper functions for pairwise fusion and similarity matching.
- `models/lstm.py`: optional PyTorch LSTM classifier for future sequence-based experiments.
- `models/__init__.py`: marks `models` as an importable Python package.
- `scripts/__init__.py`: marks `scripts` as an importable Python package.
- `notebooks/README.md`: suggested exploratory notebooks.
- `reports/README.md`: describes generated reports.
- `app/README.md`: placeholder for a future demo app.

## Laptop-Friendly Notes

- Start with a small subset, such as 20-50 videos per class.
- Use `--device cpu` if CUDA is not available.
- Lower `--batch-size` to `8` or `16` if memory is limited.
- Feature extraction is the slowest step; training is fast after features are saved.
- ResNet50 pretrained weights may need to download the first time `extract_features.py` runs.
- Sentence-BERT model weights may need to download the first time `encode_action_descriptions.py` runs.
