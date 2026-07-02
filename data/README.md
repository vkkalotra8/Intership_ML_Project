# Data Layout

Place the UCF101 subset videos here before running the pipeline.

Expected layout:

```text
data/raw/
  Running/
    video_001.avi
  Walking/
    video_001.avi
  Jumping/
    video_001.avi
  PlayingGuitar/
    video_001.avi
  RidingBike/
    video_001.avi
  Drinking/
    video_001.avi
```

Generated folders:

```text
data/splits/      CSV files for train, validation, and test
data/frames/      16 extracted JPG frames per video
data/features/    ResNet50 feature arrays and metadata
```

Beginner concept: raw videos are large and slow to read repeatedly, so this project converts them into a fixed number of frames and then into compact feature vectors.
