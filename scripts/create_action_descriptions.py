from __future__ import annotations

import argparse
from pathlib import Path

from config import ACTION_CLASSES, DATA_DIR
from utils import write_json


DEFAULT_DESCRIPTIONS = {
    "Running": [
        "A person is running.",
        "A person is jogging outdoors.",
        "A person is moving quickly on foot.",
        "Someone is sprinting with fast leg movement.",
        "A human is traveling rapidly by running.",
    ],
    "Walking": [
        "A person is walking.",
        "A person is moving at a normal pace.",
        "Someone is strolling forward on foot.",
        "A human is taking regular steps.",
        "A person is slowly moving from one place to another.",
    ],
    "Jumping": [
        "A person is jumping.",
        "Someone is leaping into the air.",
        "A human is pushing off the ground with both feet.",
        "A person is briefly airborne after a jump.",
        "Someone is bouncing upward and landing again.",
    ],
    "PlayingGuitar": [
        "A person is playing guitar.",
        "Someone is strumming a guitar with their hands.",
        "A human is holding a guitar and making music.",
        "A person is performing with a string instrument.",
        "Someone is moving their fingers on guitar strings.",
    ],
    "RidingBike": [
        "A person is riding a bike.",
        "Someone is cycling on a bicycle.",
        "A human is pedaling a bike forward.",
        "A person is balancing on a bicycle while moving.",
        "Someone is traveling by riding a bicycle.",
    ],
    "Drinking": [
        "A person is drinking.",
        "Someone is lifting a cup or bottle to their mouth.",
        "A human is consuming liquid.",
        "A person is taking a sip from a drink.",
        "Someone is holding a beverage and drinking it.",
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a semantic action description database.")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "action_descriptions.json")
    args = parser.parse_args()

    missing = [class_name for class_name in ACTION_CLASSES if class_name not in DEFAULT_DESCRIPTIONS]
    if missing:
        raise ValueError(f"Missing descriptions for classes: {missing}")

    write_json(args.output, DEFAULT_DESCRIPTIONS)
    print(f"Saved action descriptions to {args.output}")


if __name__ == "__main__":
    main()
