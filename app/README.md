# App

This folder contains the final end-to-end demo.

Run:

```bash
streamlit run app/streamlit_app.py
```

Main files:

- `streamlit_app.py`: user interface for video upload and prediction display.
- `inference.py`: samples frames, extracts ResNet50 features, loads models, and predicts actions.
- `explanation_engine.py`: generates readable explanations for predictions.
- `gradcam.py`: optional visual explanation helper.

Beginner concept: training creates the model, while the app makes the model usable by a person.
