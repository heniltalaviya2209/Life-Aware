"""EXPERIMENTAL: train our own keys detector from our photos (fine-tune YOLO11n).

1. Photos:  ``python tools/keys_capture.py`` -> datasets/keys/images/
2. Boxes:   draw a box around the keys in every keys_*.jpg on https://www.makesense.ai
            (label name "keys"), export as YOLO, unzip the .txt files into
            datasets/keys/labels/  (bg_*.jpg photos need no boxes).
3. Train:   python tools/keys_train.py --check     # only check photos + boxes
            python tools/keys_train.py             # check, split, train (CPU: ~1-2 h)
            python tools/keys_train.py --epochs 5  # quick trial run

Result: ``models/keys_yolo11n.pt`` (gitignored). Test it live with
``python tools/keys_test.py --model models/keys_yolo11n.pt --show``.

Rules for the photos:
- keys_*.jpg with a box file      -> training photo with keys
- keys_*.jpg with an EMPTY file   -> photo where the keys are hidden (counts as "no keys")
- keys_*.jpg with NO box file     -> not labelled yet, left out (with a warning)
- bg_*.jpg                        -> photo without keys (empty box file is made for it)
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA_DIR = os.path.join("datasets", "keys")
OUTPUT_MODEL = os.path.join("models", "keys_yolo11n.pt")
BASE_MODEL = os.path.join("models", "yolo11n.pt")  # pretrained COCO weights to start from
VAL_SHARE = 0.2  # 20 % of the photos are kept apart to measure the model
SEED = 7  # fixed, so the train / val split is the same every run


def read_boxes(label_path: str) -> list[list[float]] | None:
    """Boxes from one YOLO label file (``class cx cy w h`` per line), or None if missing.

    Raises ValueError for a broken line, so mistakes are found before training.
    """
    if not os.path.exists(label_path):
        return None
    boxes = []
    with open(label_path, encoding="utf-8") as fh:
        for number, line in enumerate(fh, start=1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5:
                raise ValueError(f"{label_path} line {number}: expected 5 numbers, got {line.strip()!r}")
            values = [float(v) for v in parts]
            if int(values[0]) != 0:
                raise ValueError(f"{label_path} line {number}: class must be 0 (keys), got {parts[0]}")
            if not all(0.0 <= v <= 1.0 for v in values[1:]):
                raise ValueError(f"{label_path} line {number}: box values must be between 0 and 1")
            boxes.append(values)
    return boxes


def collect(data_dir: str) -> tuple[list[tuple[str, list]], list[str]]:
    """Return ([(image_path, boxes), ...], [unlabelled keys photos])."""
    image_dir = os.path.join(data_dir, "images")
    label_dir = os.path.join(data_dir, "labels")
    usable, unlabelled = [], []
    for name in sorted(os.listdir(image_dir)):
        if not name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        stem = os.path.splitext(name)[0]
        boxes = read_boxes(os.path.join(label_dir, stem + ".txt"))
        if boxes is None:
            if name.startswith("bg_"):
                boxes = []  # a photo without keys needs no boxes
            else:
                unlabelled.append(name)
                continue
        usable.append((os.path.join(image_dir, name), boxes))
    return usable, unlabelled


def report(usable: list, unlabelled: list[str]) -> None:
    """Print what will be used for training."""
    with_keys = sum(1 for _, boxes in usable if boxes)
    print(f"Photos with keys (boxes):  {with_keys}")
    print(f"Photos without keys:       {len(usable) - with_keys}")
    print(f"Boxes in total:            {sum(len(b) for _, b in usable)}")
    if unlabelled:
        print(f"NOT labelled yet (left out): {len(unlabelled)}, e.g. {unlabelled[:3]}")


def split(usable: list, val_share: float = VAL_SHARE, seed: int = SEED) -> tuple[list, list]:
    """Shuffle with a fixed seed and split into (train, val); val gets at least 1 photo."""
    items = list(usable)
    random.Random(seed).shuffle(items)
    n_val = max(1, round(len(items) * val_share))
    return items[n_val:], items[:n_val]


def write_yolo_dataset(train: list, val: list, out_dir: str) -> str:
    """Copy photos + box files into Ultralytics' folder layout; return the data.yaml path."""
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)  # rebuilt every run from images/ + labels/
    for part, items in (("train", train), ("val", val)):
        os.makedirs(os.path.join(out_dir, part, "images"))
        os.makedirs(os.path.join(out_dir, part, "labels"))
        for image_path, boxes in items:
            name = os.path.basename(image_path)
            shutil.copy2(image_path, os.path.join(out_dir, part, "images", name))
            label_path = os.path.join(out_dir, part, "labels", os.path.splitext(name)[0] + ".txt")
            with open(label_path, "w", encoding="utf-8") as fh:
                for box in boxes:
                    fh.write("0 " + " ".join(f"{v:.6f}" for v in box[1:]) + "\n")
    yaml_path = os.path.join(out_dir, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as fh:
        fh.write(f"path: {os.path.abspath(out_dir)}\ntrain: train/images\nval: val/images\n")
        fh.write("names:\n  0: keys\n")
    return yaml_path


def train(yaml_path: str, epochs: int, imgsz: int, data_dir: str, device: str) -> str:
    """Fine-tune YOLO11n on our photos; return the path of the best weights."""
    from ultralytics import YOLO  # lazy import: heavy (torch)

    model = YOLO(BASE_MODEL)
    model.train(
        data=yaml_path, epochs=epochs, imgsz=imgsz, batch=8, device=device,
        workers=0,  # 0 = no extra processes (safer on Windows)
        patience=20,  # stop early when the val score has not improved for 20 epochs
        project=os.path.abspath(os.path.join(data_dir, "runs")), name="train", exist_ok=True,
        plots=True, verbose=False,
    )
    return os.path.join(data_dir, "runs", "train", "weights", "best.pt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="only check photos + boxes, no training")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu", help='"cpu", or "0" for the first GPU (Colab)')
    parser.add_argument("--data", default=DATA_DIR, help="folder with images/ and labels/")
    parser.add_argument("--out", default=OUTPUT_MODEL, help="where to save the trained model")
    args = parser.parse_args()

    usable, unlabelled = collect(args.data)
    report(usable, unlabelled)
    if not any(boxes for _, boxes in usable):
        sys.exit("No photo has a box yet - label the keys_*.jpg photos first (see the top of this file).")
    if args.check:
        return

    train_items, val_items = split(usable)
    print(f"Training on {len(train_items)} photos, measuring on {len(val_items)}.")
    yaml_path = write_yolo_dataset(train_items, val_items, os.path.join(args.data, "yolo"))
    best = train(yaml_path, args.epochs, args.imgsz, args.data, args.device)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    shutil.copy2(best, args.out)
    print(f"\nSaved the keys model to {args.out}")
    print(f"Charts and numbers: {os.path.join(args.data, 'runs', 'train')} (results.png, results.csv)")
    print(f"Test it live: python tools/keys_test.py --model {args.out} --show")


if __name__ == "__main__":
    main()
