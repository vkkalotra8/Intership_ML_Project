# Project Architecture

```mermaid
flowchart TD
    A[Uploaded or Dataset Video] --> B[Uniform Frame Sampling]
    B --> C[16 Frames, 224x224]
    C --> D[ResNet50 Feature Extractor]
    D --> E[Mean-Pooled Video Feature]

    F[Action Descriptions] --> G[Sentence-BERT all-MiniLM-L6-v2]
    G --> H[Class Text Embeddings]

    E --> I[Vision-Language Fusion]
    H --> I
    I --> J[Action Classifier]
    J --> K[Prediction + Confidence + Top-3]
    K --> L[Explanation Engine]
    K --> M[Streamlit Demo]
    C --> M
    L --> M
```

## Components

- Dataset preparation creates train/validation/test splits.
- Frame extraction samples fixed-length video input.
- ResNet50 converts images into visual feature vectors.
- Sentence-BERT converts action descriptions into semantic vectors.
- Fusion combines visual and text information.
- Classifier predicts the action.
- Explanation engine turns prediction results into readable text.
- Streamlit app provides the end-to-end demo.
