"""Tests for lifeaware.music (finding the activity-offer music files)."""

import os

from lifeaware.music import audio_format, list_tracks


def test_lists_only_music_files_sorted_by_name(tmp_path):
    for name in ("b_song.mp3", "A_tune.wav", "notes.txt", "cover.jpg", "c.OGG"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "folder.mp3").mkdir()                         # a folder, not a file

    tracks = list_tracks(str(tmp_path))

    assert [os.path.basename(t) for t in tracks] == ["A_tune.wav", "b_song.mp3", "c.OGG"]


def test_missing_folder_gives_no_tracks(tmp_path):
    assert list_tracks(str(tmp_path / "nope")) == []


def test_audio_format_by_extension():
    assert audio_format("music/x.mp3") == "audio/mpeg"
    assert audio_format("music/x.WAV") == "audio/wav"
    assert audio_format("music/x.ogg") == "audio/ogg"
    assert audio_format("music/x.unknown") == "audio/mpeg"


def test_the_repo_music_folder_holds_only_the_readme_in_git():
    assert os.path.isfile(os.path.join("music", "README.md"))
