# GitHub Guide

## Final Repository Structure

```text
app/
  explanation_engine.py
  gradcam.py
  inference.py
  streamlit_app.py
data/
  raw/
  splits/
  frames/
  features/
  text_embeddings/
models/
  classifiers.py
  fusion.py
  lstm.py
reports/
  figures/
  metrics/
scripts/
  prepare_splits.py
  extract_frames.py
  extract_features.py
  train_baseline.py
  create_action_descriptions.py
  encode_action_descriptions.py
  semantic_analysis.py
  train_fusion.py
  evaluate.py
  export_artifacts.py
README.md
INSTALLATION.md
USER_GUIDE.md
PROJECT_ARCHITECTURE.md
FINAL_REPORT.md
PPT_OUTLINE.md
requirements.txt
```

## Best Practices

- Do not commit raw videos, extracted frames, feature arrays, or model weights if they are large.
- Commit code, documentation, and small example metadata.
- Add generated large artifacts to `.gitignore`.
- Use clear commit messages.
- Keep README commands tested and up to date.

## Suggested Commit Sequence

```bash
git add requirements.txt scripts models README.md
git commit -m "Add baseline action recognition pipeline"

git add scripts/create_action_descriptions.py scripts/encode_action_descriptions.py scripts/semantic_analysis.py scripts/train_fusion.py models/fusion.py
git commit -m "Add NLP semantic encoding and fusion models"

git add app INSTALLATION.md USER_GUIDE.md PROJECT_ARCHITECTURE.md FINAL_REPORT.md PPT_OUTLINE.md GITHUB_GUIDE.md
git commit -m "Add Streamlit demo and final documentation"
```
