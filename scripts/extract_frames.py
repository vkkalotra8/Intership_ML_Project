from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from config import FRAME_DIR, IMAGE_SIZE, NUM_FRAMES, SPLIT_DIR
from utils import ensure_dirs


def uniform_indices(total_frames: int, num_frames: int) -> np.ndarray:
    if total_frames <= 0:
        return np.arange(num_frames)
    return np.linspace(0, max(total_frames - 1, 0), num_frames).round().astype(int)


def read_frame_at(capture: cv2.VideoCapture, frame_index: int):
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame = capture.read()
    return frame if ok else None


def extract_video_frames(
    video_path: Path,
    output_dir: Path,
    num_frames: int,
    image_size: int,
    overwrite: bool,
) -> int:
    existing = sorted(output_dir.glob("frame_*.jpg"))
    if len(existing) == num_frames and not overwrite:
        return len(existing)

    ensure_dirs(output_dir)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = uniform_indices(total_frames, num_frames)
    last_valid = None
    saved = 0

    for frame_number, frame_index in enumerate(indices):
        frame = read_frame_at(capture, int(frame_index))
        if frame is None:
            frame = last_valid
        if frame is None:
            frame = np.zeros((image_size, image_size, 3), dtype=np.uint8)

        last_valid = frame
        frame = cv2.resize(frame, (image_size, image_size), interpolation=cv2.INTER_AREA)
        output_path = output_dir / f"frame_{frame_number:03d}.jpg"
        cv2.imwrite(str(output_path), frame)
        saved += 1

    capture.release()
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 16 uniformly sampled frames per video.")
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument("--output-dir", type=Path, default=FRAME_DIR)
    parser.add_argument("--num-frames", type=int, default=NUM_FRAMES)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    ensure_dirs(args.output_dir)

    split_files = [args.split_dir / name for name in ["train.csv", "val.csv", "test.csv"]]
    missing = [path for path in split_files if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing split files: {missing}. Run prepare_splits.py first.")

    df = pd.concat([pd.read_csv(path) for path in split_files], ignore_index=True)

    failures: list[dict[str, str]] = []
    for row in tqdm(df.itertuples(index=False), total=len(df), desc="Extracting frames"):
        video_path = Path(row.video_path)
        output_dir = args.output_dir / row.label / row.video_id
        try:
            extract_video_frames(
                video_path=video_path,
                output_dir=output_dir,
                num_frames=args.num_frames,
                image_size=args.image_size,
                overwrite=args.overwrite,
            )
        except Exception as exc:
            failures.append({"video_path": str(video_path), "error": str(exc)})

    if failures:
        pd.DataFrame(failures).to_csv(args.output_dir / "frame_extraction_failures.csv", index=False)
        raise RuntimeError(f"Frame extraction failed for {len(failures)} videos.")

    print(f"Frames saved under {args.output_dir}")


if __name__ == "__main__":
    main()

