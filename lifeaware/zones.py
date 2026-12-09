"""Zones: map a position in the camera picture to a named area ("sofa", "floor", ...).

Zones are polygons loaded from the ``zones`` section of ``config.yaml`` (and
``config.local.yaml``, see ``lifeaware/config.py``). Each point is a **fraction
of the picture**: x = 0.0 is the left edge, 1.0 the right edge; y = 0.0 is the
top, 1.0 the bottom. Fractions work at any camera resolution (640x480, 1280x720,
1920x1080, ...).

Old configs with **pixel** points still work: if any value is above 1, the zone
counts as pixels of ``reference_size`` (default 640x480) and is converted to
fractions. (A pixel zone whose points all lie between 0 and 1 pixel would be
read as fractions - no real zone is that small.)

Use ``tools/zone_setup.py`` to click your own zones into ``config.local.yaml``.
"""

from __future__ import annotations

import numpy as np

# BGR colours used when drawing zones (cycled if there are more zones).
_COLOURS = [(0, 200, 255), (0, 220, 0), (255, 120, 0), (200, 0, 200), (0, 0, 255)]

# Picture size that old pixel zones were written for.
DEFAULT_REFERENCE_SIZE = (640, 480)


class ZoneMap:
    """A set of named polygons. If zones overlap, the first one listed wins."""

    def __init__(
        self,
        zones: dict[str, list[list[float]]] | None = None,
        reference_size: tuple[int, int] = DEFAULT_REFERENCE_SIZE,
    ) -> None:
        self.reference_size = (int(reference_size[0]), int(reference_size[1]))
        polygons = {}
        for name, points in (zones or {}).items():
            polygon = np.asarray(points, dtype=np.float64).reshape(-1, 2)
            if len(polygon) < 3:
                raise ValueError(f"Zone '{name}' needs at least 3 points")
            polygons[name] = polygon

        # Fractions only if ALL values of ALL zones are between 0 and 1.
        are_fractions = all(((p >= 0) & (p <= 1)).all() for p in polygons.values())
        scale = np.array([1.0, 1.0]) if are_fractions else np.array(self.reference_size, dtype=np.float64)

        # Stored as fractions (float64, so points exactly on an edge stay on it).
        self.zones: dict[str, np.ndarray] = {name: p / scale for name, p in polygons.items()}

    @classmethod
    def from_config(cls, config: dict) -> "ZoneMap":
        """Build the zone map from ``load_config()`` (``zones`` + ``zones_reference_size``)."""
        reference = config.get("zones_reference_size") or DEFAULT_REFERENCE_SIZE
        return cls(config.get("zones"), reference_size=tuple(reference))

    def _pixel_polygons(self, size: tuple[int, int]) -> dict[str, np.ndarray]:
        """Zones scaled to a picture of ``size`` = (width, height), in OpenCV's format."""
        scale = np.array(size, dtype=np.float64)
        return {
            name: (fractions * scale).astype(np.float32).reshape(-1, 1, 2)
            for name, fractions in self.zones.items()
        }

    def zone_of(self, x: float, y: float, frame_size: tuple[int, int] | None = None) -> str | None:
        """Name of the zone containing pixel (x, y), or None. Edges count as inside.

        ``frame_size`` = (width, height) of the picture the point comes from.
        Without it, the point counts as a pixel of ``reference_size`` (old behaviour).
        """
        import cv2  # lazy import

        size = frame_size or self.reference_size
        for name, polygon in self._pixel_polygons(size).items():
            if cv2.pointPolygonTest(polygon, (float(x), float(y)), False) >= 0:
                return name
        return None

    def to_fractions(self) -> dict[str, list[list[float]]]:
        """Zones as plain fraction lists ``{name: [[fx, fy], ...]}`` - ready to save as YAML."""
        return {
            name: [[round(float(fx), 4), round(float(fy), 4)] for fx, fy in fractions]
            for name, fractions in self.zones.items()
        }

    def draw(self, frame: np.ndarray) -> np.ndarray:
        """Return a copy of ``frame`` with every zone outlined and labelled."""
        import cv2  # lazy import

        canvas = frame.copy()
        size = (frame.shape[1], frame.shape[0])
        for i, (name, polygon) in enumerate(self._pixel_polygons(size).items()):
            colour = _COLOURS[i % len(_COLOURS)]
            points = np.round(polygon).astype(np.int32)
            cv2.polylines(canvas, [points], isClosed=True, color=colour, thickness=2)
            x, y = points[0][0]
            cv2.putText(
                canvas, name, (int(x) + 4, int(y) + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2, cv2.LINE_AA,
            )
        return canvas
