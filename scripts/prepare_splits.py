from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from config import ACTION_CLASSES, RANDOM_SEED, RAW_VIDEO_DIR, SPLIT_DIR, VIDEO_EXTENSIONS
from utils import ensure_dirs, safe_video_id, set_seed


def collect_videos(raw_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, str]] = []

    for class_name in ACTION_CLASSES:
        class_dir = raw_dir / class_name
        if not class_dir.exists():
            print(f"Warning: missing class folder {class_dir}")
            continue

        for video_path in sorted(class_dir.iterdir()):
            if video_path.suffix.lower() in VIDEO_EXTENSIONS:
                rows.append(
                    {
                        "video_id": safe_video_id(video_path),
                        "video_path": str(video_path.resolve()),
                        "label": class_name,
                    }
                )

    if not rows:
        raise FileNotFoundError(
            f"No videos found in {raw_dir}. Expected class folders: {ACTION_CLASSES}"
        )

    return pd.DataFrame(rows)


def split_dataset(df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    train_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for _, class_df in df.groupby("label"):
        class_df = class_df.sample(frac=1.0, random_state=int(rng.integers(0, 1_000_000)))
        count = len(class_df)

        train_count = max(1, int(round(count * 0.70)))
        val_count = int(round(count * 0.15))

        if count >= 3 and val_count == 0:
            val_count = 1
        if train_count + val_count >= count and count >= 2:
            train_count = count - val_count - 1

        train_parts.append(class_df.iloc[:train_count])
        val_parts.append(class_df.iloc[train_count : train_count + val_count])
        test_parts.append(class_df.iloc[train_count + val_count :])

    train_df = pd.concat(train_parts, ignore_index=True)
    val_df = pd.concat(val_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)
    return train_df, val_df, test_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Create 70/15/15 train/val/test CSV splits.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_VIDEO_DIR)
    parser.add_argument("--output-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    set_seed(args.seed)
    ensure_dirs(args.output_dir)

    df = collect_videos(args.raw_dir)
    train_df, val_df, test_df = split_dataset(df, args.seed)

    for split_name, split_df in {
        "train": train_df,
        "val": val_df,
        "test": test_df,
    }.items():
        split_df.sort_values(["label", "video_id"]).to_csv(
            args.output_dir / f"{split_name}.csv", index=False
        )

    df.sort_values(["label", "video_id"]).to_csv(args.output_dir / "all_videos.csv", index=False)

    print("Saved splits:")
    print(f"  train: {len(train_df)}")
    print(f"  val:   {len(val_df)}")
    print(f"  test:  {len(test_df)}")


if __name__ == "__main__":
    main()
