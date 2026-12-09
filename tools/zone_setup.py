"""Set up zones for the camera on THIS computer.

Shows one camera image (or a frame from a video / an image file) with the
current zones drawn on top. Click the corners of an area, name it, and save
all zones to ``config.local.yaml`` (gitignored, one per computer). Points are
saved as fractions of the picture, so they work at any camera resolution.

    python tools/zone_setup.py                 # webcam 0
    python tools/zone_setup.py --source clip.mp4
    python tools/zone_setup.py --save zones.png   # just save the picture

Keys (in the picture window):
    click  = add a corner to the current polygon (printed as pixels + fractions)
    n      = name the clicked polygon (type the name in the terminal), e.g. "sofa"
    w      = write all named zones to config.local.yaml
    c      = clear the clicked points
    s      = save the picture as zones.png
    q / Esc = quit

Zones are checked in the order you name them: if they overlap, the first wins,
so name furniture (sofa, bed, table) before "floor".
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402

from lifeaware.camera import FrameSource  # noqa: E402
from lifeaware.config import load_config, local_config_path  # noqa: E402
from lifeaware.zones import ZoneMap  # noqa: E402


def grab_frame(source):
    """One frame from a webcam index, a video file or an image file."""
    if isinstance(source, str) and source.lower().endswith((".png", ".jpg", ".jpeg")):
        return cv2.imread(source)
    with FrameSource(source, max_fps=None) as cam:
        for _ in range(10):  # webcams often need a few frames to adjust exposure
            frame, _ = cam.read()
        return frame


def to_fraction(x: int, y: int, width: int, height: int) -> list[float]:
    """Pixel (x, y) as a fraction of the picture, rounded to 4 digits."""
    return [round(x / width, 4), round(y / height, 4)]


def save_local_zones(zones: dict[str, list[list[float]]], path: str) -> None:
    """Write ``zones`` (fractions) into the YAML file at ``path``.

    Other keys already in that file are kept; its old ``zones`` are replaced.
    """
    import yaml  # lazy import (PyYAML)

    data = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    data["zones"] = zones
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# This computer's own LifeAware settings (gitignored). Made by tools/zone_setup.py.\n")
        fh.write("# Zones are fractions of the picture (0-1); the first listed wins on overlap.\n")
        yaml.safe_dump(data, fh, sort_keys=False, default_flow_style=None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default="0", help="webcam index, video or image path")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--save", help="save the picture to this file and exit")
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    frame = grab_frame(source)
    if frame is None:
        sys.exit(f"Could not read a frame from {args.source!r}.")
    height, width = frame.shape[:2]
    zones = ZoneMap.from_config(load_config(args.config))
    picture = zones.draw(frame)
    print(f"Image size: {width} x {height} px")

    if args.save:
        cv2.imwrite(args.save, picture)
        print(f"Saved {args.save}")
        return

    local_path = local_config_path(args.config)
    clicked: list[list[int]] = []
    named: dict[str, list[list[float]]] = {}  # zones made in this session, as fractions

    def on_click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked.append([x, y])
            fractions = [to_fraction(px, py, width, height) for px, py in clicked]
            print(f"[{x}, {y}] = {to_fraction(x, y, width, height)}   zone here: "
                  f"{zones.zone_of(x, y, frame_size=(width, height))}")
            print(f"   polygon so far (pixels):    {clicked}")
            print(f"   polygon so far (fractions): {fractions}")

    cv2.namedWindow("zones")
    cv2.setMouseCallback("zones", on_click)
    while True:
        view = picture.copy()
        for x, y in clicked:
            cv2.circle(view, (x, y), 4, (0, 0, 255), -1)
        cv2.imshow("zones", view)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("c"):
            clicked.clear()
        if key == ord("s"):
            cv2.imwrite("zones.png", view)
            print("Saved zones.png")
        if key == ord("n"):
            if len(clicked) < 3:
                print("Click at least 3 corners first.")
                continue
            name = input("Zone name (e.g. sofa, table, floor): ").strip()
            if not name:
                print("No name given - polygon kept, press n again.")
                continue
            named[name] = [to_fraction(x, y, width, height) for x, y in clicked]
            clicked.clear()
            zones = ZoneMap(named)  # show the new zones instead of the old ones
            picture = zones.draw(frame)
            print(f"Zone '{name}' stored. Zones so far: {list(named)}  (w = write)")
        if key == ord("w"):
            if not named:
                print("No named zones yet: click corners, then press n.")
                continue
            save_local_zones(named, local_path)
            print(f"Saved {len(named)} zones to {local_path}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
