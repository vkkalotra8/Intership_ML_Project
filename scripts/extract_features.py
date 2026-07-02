from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50
from tqdm import tqdm

from config import ACTION_CLASSES, FEATURE_DIR, FRAME_DIR, NUM_FRAMES, SPLIT_DIR
from utils import ensure_dirs, set_seed


def build_feature_extractor(device: torch.device) -> tuple[nn.Module, object]:
    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights)
    model.fc = nn.Identity()
    model.eval()
    model.to(device)
    return model, weights.transforms()


def load_video_frames(frame_root: Path, label: str, video_id: str, transform, num_frames: int) -> torch.Tensor:
    video_dir = frame_root / label / video_id
    frame_paths = sorted(video_dir.glob("frame_*.jpg"))
    if len(frame_paths) != num_frames:
        raise FileNotFoundError(
            f"Expected {num_frames} frames for {video_id}, found {len(frame_paths)} in {video_dir}"
        )

    tensors = []
    for frame_path in frame_paths:
        with Image.open(frame_path) as image:
            tensors.append(transform(image.convert("RGB")))
    return torch.stack(tensors)


@torch.inference_mode()
def extract_split_features(
    split_csv: Path,
    frame_root: Path,
    output_path: Path,
    model: nn.Module,
    transform,
    device: torch.device,
    num_frames: int,
    batch_size: int,
) -> None:
    df = pd.read_csv(split_csv)
    label_to_index = {label: index for index, label in enumerate(ACTION_CLASSES)}

    all_sequence_features: list[np.ndarray] = []
    all_mean_features: list[np.ndarray] = []
    labels: list[int] = []
    video_ids: list[str] = []

    for row in tqdm(df.itertuples(index=False), total=len(df), desc=f"Features {split_csv.stem}"):
        frames = load_video_frames(frame_root, row.label, row.video_id, transform, num_frames)
        frame_features = []

        for start in range(0, len(frames), batch_size):
            batch = frames[start : start + batch_size].to(device)
            features = model(batch).detach().cpu().numpy()
            frame_features.append(features)

        sequence_features = np.concatenate(frame_features, axis=0).astype(np.float32)
        mean_features = sequence_features.mean(axis=0).astype(np.float32)

        all_sequence_features.append(sequence_features)
        all_mean_features.append(mean_features)
        labels.append(label_to_index[row.label])
        video_ids.append(row.video_id)

    ensure_dirs(output_path.parent)
    np.savez_compressed(
        output_path,
        X_seq=np.stack(all_sequence_features),
        X_mean=np.stack(all_mean_features),
        y=np.array(labels, dtype=np.int64),
        video_ids=np.array(video_ids),
        label_names=np.array(ACTION_CLASSES),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract ResNet50 features from saved frames.")
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument("--frame-dir", type=Path, default=FRAME_DIR)
    parser.add_argument("--output-dir", type=Path, default=FEATURE_DIR)
    parser.add_argument("--num-frames", type=int, default=NUM_FRAMES)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    set_seed(args.seed)
    ensure_dirs(args.output_dir)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print(f"Using device: {device}")
    model, transform = build_feature_extractor(device)

    for split_name in ["train", "val", "test"]:
        split_csv = args.split_dir / f"{split_name}.csv"
        if not split_csv.exists():
            raise FileNotFoundError(f"Missing {split_csv}. Run prepare_splits.py first.")

        extract_split_features(
            split_csv=split_csv,
            frame_root=args.frame_dir,
            output_path=args.output_dir / f"{split_name}_features.npz",
            model=model,
            transform=transform,
            device=device,
            num_frames=args.num_frames,
            batch_size=args.batch_size,
        )

    print(f"Feature files saved under {args.output_dir}")


if __name__ == "__main__":
    main()

