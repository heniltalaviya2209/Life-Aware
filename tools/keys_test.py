"""EXPERIMENTAL: can an open-vocabulary detector (YOLO-World) see our keys?

"keys" is not one of the 80 COCO classes, so our normal YOLO model can never
find keys. YOLO-World takes the class names as TEXT ("keys") and needs no
training. Keys are small and shiny, so we measure on our own webcam before we
trust it.

    python tools/keys_test.py --show --seconds 20     # hold keys in front of the webcam
    python tools/keys_test.py --source clip.mp4       # a recorded clip (to the end)
    python tools/keys_test.py --min-conf 0.03         # also print very weak guesses
    python tools/keys_test.py --words "bunch of keys" "car key"   # other text prompts
    python tools/keys_test.py --model models/yolov8l-worldv2.pt --imgsz 1280   # bigger + more detail
    python tools/keys_test.py --source scenarios/keys_test/photo_123456.jpg     # one saved photo

In the --show window: q = quit, p = save the raw picture as a photo (to re-test
other models on exactly the same picture later).

Prints every detection (label, confidence, box size, ms per check) and a
summary at the end: frames checked, frames with keys, best / median confidence,
average ms per check. Saves the 3 most confident annotated frames to
scenarios/keys_test/ (gitignored).

The first run downloads the model (~25 MB) into models/. The first
``set_classes`` may also install Ultralytics' CLIP package automatically.
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402

from lifeaware.camera import FrameSource  # noqa: E402
from lifeaware.config import load_config  # noqa: E402
from lifeaware.objects import load_model  # noqa: E402

DEFAULT_MODEL = "models/yolov8s-worldv2.pt"
KEY_WORDS = ["keys", "key", "keychain"]  # text prompts; every hit counts as "keys"
OUTPUT_DIR = os.path.join("scenarios", "keys_test")
FRAMES_TO_SAVE = 3


def find_keys(model, frame, min_conf: float, imgsz: int = 640) -> list[tuple[str, float, list[float]]]:
    """Run the model on one frame; return [(label, confidence, [x1, y1, x2, y2]), ...].

    ``imgsz`` = size the picture is scaled to for the model. Bigger (e.g. 1280)
    keeps more detail for small things like keys, but is slower.
    """
    result = model.predict(frame, conf=min_conf, imgsz=imgsz, verbose=False)[0]
    found = []
    for xyxy, conf, cls_id in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(),
                                  result.boxes.cls.tolist()):
        found.append((result.names[int(cls_id)], float(conf), xyxy))
    return found


def draw_keys(frame, found):
    """Return a copy of ``frame`` with a yellow box and "label conf" per detection."""
    canvas = frame.copy()
    for label, conf, (x1, y1, x2, y2) in found:
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(canvas, p1, p2, (0, 220, 255), 2)
        cv2.putText(canvas, f"{label} {conf:.2f}", (p1[0], max(15, p1[1] - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)
    cv2.putText(canvas, "EXPERIMENTAL keys test (YOLO-World)", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return canvas


def print_summary(checks: int, hit_confs: list[float], times_ms: list[float]) -> None:
    """Print the numbers we write into the README."""
    print("\n=== Keys test summary (EXPERIMENTAL) ===")
    print(f"Frames checked:      {checks}")
    rate = 100 * len(hit_confs) / checks if checks else 0.0
    print(f"Frames with keys:    {len(hit_confs)}  ({rate:.0f} %)")
    if hit_confs:
        print(f"Best confidence:     {max(hit_confs):.2f}")
        print(f"Median confidence:   {statistics.median(hit_confs):.2f}")
    if times_ms:
        print(f"Average per check:   {statistics.mean(times_ms):.0f} ms")


def is_photo(source) -> bool:
    """True if ``source`` is an image file (checked once instead of a live stream)."""
    return isinstance(source, str) and source.lower().endswith((".png", ".jpg", ".jpeg"))


def frames(source, config: dict, seconds: float):
    """Yield frames: one image file once, or webcam / video frames for ``seconds``."""
    if is_photo(source):
        frame = cv2.imread(source)
        if frame is None:
            sys.exit(f"Could not read the photo {source!r}.")
        yield frame
        return
    wall_start = time.time()
    with FrameSource(source, max_fps=config["camera"]["max_fps"],
                     max_failures=config["camera"]["max_failures"]) as cam:
        while cam.status == "ok" and (cam.is_file or time.time() - wall_start < seconds):
            frame, _ = cam.read()
            if frame is not None:
                yield frame
        print(f"Camera status: {cam.status}")


def save_photo(frame) -> None:
    """Save the raw camera picture (no boxes) so we can test other models on it later."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, f"photo_{time.strftime('%H%M%S')}.jpg")
    cv2.imwrite(path, frame)
    print(f"Saved photo {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default=None,
                        help="webcam index, video or photo (.jpg/.png) path (default: config)")
    parser.add_argument("--seconds", type=float, default=20, help="stop a webcam run after this time")
    parser.add_argument("--min-conf", type=float, default=0.15, help="ignore weaker detections")
    parser.add_argument("--words", nargs="+", default=KEY_WORDS,
                        help='text prompts to look for, e.g. --words "bunch of keys" "car key"')
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="e.g. models/yolov8l-worldv2.pt (bigger, slower, maybe better)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="picture size for the model; 1280 keeps more detail for small keys")
    parser.add_argument("--show", action="store_true",
                        help="open a live window (q = quit, p = save the picture as a photo)")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    source = args.source if args.source is not None else str(config["camera"]["source"])
    source = int(source) if source.isdigit() else source

    print(f"Loading {args.model} ...")
    model = load_model(args.model)
    if "world" in os.path.basename(args.model).lower():
        model.set_classes(args.words)  # may install Ultralytics' CLIP package on first use
        print(f"Looking for: {args.words}  (min conf {args.min_conf}, imgsz {args.imgsz})")
    else:  # our own trained model already knows its classes (e.g. keys_yolo11n.pt)
        print(f"Looking for: {list(model.names.values())}  (min conf {args.min_conf}, imgsz {args.imgsz})")

    checks, hit_confs, times_ms = 0, [], []
    best_frames: list[tuple[float, object]] = []  # (best conf, annotated frame), top 3
    for frame in frames(source, config, args.seconds):
        start = time.perf_counter()
        found = find_keys(model, frame, args.min_conf, args.imgsz)
        ms = 1000 * (time.perf_counter() - start)
        if checks > 0 or is_photo(source):  # leave the warm-up check out of a live average
            times_ms.append(ms)
        checks += 1

        height, width = frame.shape[:2]
        for label, conf, (x1, y1, x2, y2) in found:
            w, h = x2 - x1, y2 - y1
            share = 100 * w * h / (width * height)
            print(f"  {label:<9} conf={conf:.2f}  box={w:.0f}x{h:.0f} px ({share:.1f} % of picture)  {ms:.0f} ms")
        if not found:
            print(f"  (nothing)  {ms:.0f} ms")

        view = draw_keys(frame, found)
        if found:
            best = max(conf for _, conf, _ in found)
            hit_confs.append(best)
            best_frames = sorted(best_frames + [(best, view)], key=lambda p: p[0], reverse=True)
            best_frames = best_frames[:FRAMES_TO_SAVE]
        if args.show:
            cv2.imshow("Keys test - EXPERIMENTAL (q = quit, p = save photo)", view)
            key = cv2.waitKey(0 if is_photo(source) else 1) & 0xFF
            if key == ord("p"):
                save_photo(frame)
            if key == ord("q"):
                break
    if args.show:
        cv2.destroyAllWindows()

    print_summary(checks, hit_confs, times_ms)
    if best_frames:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        for i, (conf, view) in enumerate(best_frames, start=1):
            path = os.path.join(OUTPUT_DIR, f"keys_{i}_conf{conf:.2f}.png")
            cv2.imwrite(path, view)
            print(f"Saved {path}")


if __name__ == "__main__":
    main()
