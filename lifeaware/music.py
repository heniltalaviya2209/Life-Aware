"""Music files for the activity offer (UC1).

The music itself is NOT in Git (copyright, size): each person puts their own
royalty-free files into the ``music/`` folder (``activity.music_dir`` in
config.yaml). The dashboard plays them in the browser.
"""

from __future__ import annotations

import os

EXTENSIONS = (".mp3", ".wav", ".ogg", ".m4a")

# Browser audio formats, by file extension.
FORMATS = {".mp3": "audio/mpeg", ".wav": "audio/wav", ".ogg": "audio/ogg", ".m4a": "audio/mp4"}


def list_tracks(folder: str) -> list[str]:
    """Paths of the music files in ``folder``, sorted by name; [] if the folder is missing."""
    try:
        names = os.listdir(folder)
    except OSError:
        return []
    return [os.path.join(folder, n) for n in sorted(names, key=str.lower)
            if n.lower().endswith(EXTENSIONS) and os.path.isfile(os.path.join(folder, n))]


def audio_format(path: str) -> str:
    """Browser format string for a music file ('audio/mpeg' for .mp3)."""
    return FORMATS.get(os.path.splitext(path)[1].lower(), "audio/mpeg")
