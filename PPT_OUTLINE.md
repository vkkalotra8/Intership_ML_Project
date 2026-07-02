# 10-Slide Presentation Outline

## Slide 1: Title

Semantic Prompt-Guided Human Action Recognition using Vision-Language Fusion

## Slide 2: Problem Statement

Classify human actions from videos and provide interpretable predictions.

## Slide 3: Motivation

Video-only models ignore semantic relationships between actions such as running and walking.

## Slide 4: Dataset

UCF101 subset with six classes: Running, Walking, Jumping, PlayingGuitar, RidingBike, Drinking.

## Slide 5: Video Baseline

Frame sampling, ResNet50 feature extraction, mean pooling, and baseline classifiers.

## Slide 6: NLP Semantic Encoding

Five descriptions per class encoded using Sentence-BERT all-MiniLM-L6-v2.

## Slide 7: Fusion Methods

Concatenation, weighted average fusion, and similarity matching.

## Slide 8: Results

Show accuracy, precision, recall, F1-score, confusion matrix, and ablation table.

## Slide 9: Demo App

Upload video, show sampled frames, predicted action, confidence, top-3 predictions, and explanation.

## Slide 10: Limitations And Future Work

Discuss small dataset size, mean pooling limitations, improved temporal models, and better explainability.
