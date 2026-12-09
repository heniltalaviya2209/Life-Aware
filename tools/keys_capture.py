"""EXPERIMENTAL: take training photos for our own keys detector.

Saves one webcam photo every ``--every`` seconds into ``datasets/keys/images/``
(gitignored - photos of your room never go to GitHub). Move the keys around
between photos: different places, distances, angles and light.

    python tools/keys_capture.py                    # 150 photos, one per second
    python tools/keys_capture.py --count 50 --every 2
    python tools/keys_capture.py --negatives --count 30   # photos WITHOUT keys

Photos without keys ("negatives", file names start with ``bg_``) teach the
model what is NOT keys, so it makes fewer false alarms. Aim for ~150 photos with
keys and ~30 without.

Keys in the window: space = pause / continue, q / Esc = stop.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402

from lifeaware.camera import FrameSource  # noqa: E402
from lifeaware.config import load_config  # noqa: E402

OUTPUT_DIR = os.path.join("datasets", "keys", "images")
TIPS = [
    "Move the keys between photos:",
    "table, sofa, floor, in your hand,",
    "near and far, lying flat and on edge,",
    "light on and off.",
]


def photo_path(folder: str, prefix: str) -> str:
    """A new, unique file name like ``keys_20261208_231500_123.jpg``."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    millis = int(time.time() * 1000) % 1000
    return os.path.join(folder, f"{prefix}_{stamp}_{millis:03d}.jpg")


def draw_status(frame, saved: int, target: int, paused: bool, seconds_left: float, negatives: bool):
    """Return a copy of ``frame`` with the counter and tips (the saved photo has no text)."""
    canvas = frame.copy()
    if paused:
        status = "PAUSED (space = continue)"
    else:
        status = f"Next photo in {seconds_left:.1f} s"
    what = "WITHOUT keys" if negatives else "with keys"
    lines = [f"Photos {what}: {saved}/{target}", status] + ([] if negatives else TIPS)
    for i, text in enumerate(lines):
        y = 25 + 22 * i
        cv2.putText(canvas, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(canvas, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--count", type=int, default=150, help="how many photos to take")
    parser.add_argument("--every", type=float, default=1.0, help="seconds between photos")
    parser.add_argument("--negatives", action="store_true", help="photos WITHOUT keys (bg_*.jpg)")
    parser.add_argument("--source", default=None, help="webcam index (default: config)")
    parser.add_argument("--out", default=OUTPUT_DIR, help="folder for the photos")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    source = args.source if args.source is not None else str(config["camera"]["source"])
    source = int(source) if source.isdigit() else source
    prefix = "bg" if args.negatives else "keys"
    os.makedirs(args.out, exist_ok=True)

    print(f"Saving {args.count} photos ({prefix}_*.jpg) to {args.out}, one every {args.every:g} s.")
    print("Space = pause / continue, q = stop.")
    saved, paused = 0, False
    next_shot = time.time() + 3.0  # 3 s to get ready before the first photo
    window = "Keys capture - EXPERIMENTAL (space = pause, q = stop)"
    with FrameSource(source, max_fps=None, max_failures=config["camera"]["max_failures"]) as cam:
        while cam.status == "ok" and saved < args.count:
            frame, _ = cam.read()
            if frame is None:
                continue
            now = time.time()
            if not paused and now >= next_shot:
                path = photo_path(args.out, prefix)
                cv2.imwrite(path, frame)  # the raw picture, without any text on it
                saved += 1
                next_shot = now + args.every
                print(f"  {saved}/{args.count}  {path}")
            cv2.imshow(window, draw_status(frame, saved, args.count, paused,
                                           max(0.0, next_shot - now), args.negatives))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
                next_shot = time.time() + args.every
        print(f"Camera status: {cam.status}")
    cv2.destroyAllWindows()

    total = len([f for f in os.listdir(args.out) if f.endswith(".jpg")])
    print(f"\nSaved {saved} new photos. The folder {args.out} now has {total} photos.")


if __name__ == "__main__":
    main()
