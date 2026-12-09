"""Tests for lifeaware.config.load_config."""

import pytest

from lifeaware.config import DEFAULTS, load_config


def test_missing_file_gives_defaults(tmp_path):
    assert load_config(tmp_path / "nope.yaml") == DEFAULTS


def test_values_are_merged_over_defaults(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("camera:\n  max_fps: 5\n", encoding="utf-8")

    config = load_config(path)

    assert config["camera"]["max_fps"] == 5
    assert config["camera"]["max_failures"] == 15  # default kept
    assert config["objects"]["min_conf"] == 0.4


def test_zones_are_replaced_not_merged(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("zones:\n  bed: [[0, 0], [10, 0], [10, 10]]\n", encoding="utf-8")

    assert list(load_config(path)["zones"]) == ["bed"]


def test_defaults_are_not_changed_by_loading(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("camera:\n  max_fps: 1\n", encoding="utf-8")

    load_config(path)

    assert DEFAULTS["camera"]["max_fps"] == 10


def test_non_mapping_file_is_rejected(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("- just\n- a list\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_config(path)


def test_local_config_overrides_zones(tmp_path, monkeypatch):
    monkeypatch.delenv("LIFEAWARE_LOCAL_CONFIG", raising=False)
    path = tmp_path / "config.yaml"
    path.write_text(
        "camera:\n  max_fps: 5\n"
        "zones:\n  sofa: [[0, 0], [10, 0], [10, 10]]\n  floor: [[0, 10], [20, 10], [20, 20]]\n",
        encoding="utf-8",
    )
    (tmp_path / "config.local.yaml").write_text(
        "zones:\n  bed: [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]]\n", encoding="utf-8"
    )

    config = load_config(path)

    assert list(config["zones"]) == ["bed"]  # replaced as a whole, not merged
    assert config["camera"]["max_fps"] == 5  # shared settings kept


def test_missing_local_config_changes_nothing(tmp_path, monkeypatch):
    monkeypatch.delenv("LIFEAWARE_LOCAL_CONFIG", raising=False)
    path = tmp_path / "config.yaml"
    path.write_text("zones:\n  sofa: [[0, 0], [10, 0], [10, 10]]\n", encoding="utf-8")

    assert list(load_config(path)["zones"]) == ["sofa"]


def test_local_config_path_can_come_from_the_environment(tmp_path, monkeypatch):
    other = tmp_path / "elsewhere.yaml"
    other.write_text("items:\n  sure_conf: 0.9\n", encoding="utf-8")
    monkeypatch.setenv("LIFEAWARE_LOCAL_CONFIG", str(other))

    assert load_config(tmp_path / "config.yaml")["items"]["sure_conf"] == 0.9


def test_repo_config_loads():
    """The real config.yaml in the repo must stay valid."""
    config = load_config("config.yaml")

    assert config["objects"]["classes"]["cell phone"] == "phone"
    assert config["zones"]
