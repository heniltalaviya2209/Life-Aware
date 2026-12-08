"""Tests for UC1 inside the shared worker (fall_panel.FallWorker) and section I. Fake data only."""

import time

import numpy as np
import pytest
from conftest import write_test_video
from test_fall_panel import LYING_BOX, LYING_KPS, _FakeListener, make_config, wait_until
from test_pose import FakeModel

from lifeaware import fall_panel, pose
from lifeaware.activity_panel import _music_status, activity_card
from lifeaware.fall_panel import FallWorker
from lifeaware.schema import Event
from lifeaware.usecases.activity_offer import ActivityOffer
from lifeaware.usecases.fall_check import FallCheck

# One person sitting inside the 64 x 48 test frame (box does not touch the edges).
SITTING_BOX = [15, 5, 35, 35]
SITTING_KPS = np.zeros((17, 3))
SITTING_KPS[5], SITTING_KPS[6] = [20, 10, 0.9], [30, 10, 0.9]     # shoulders
SITTING_KPS[11], SITTING_KPS[12] = [21, 24, 0.9], [29, 24, 0.9]   # hips
SITTING_KPS[13], SITTING_KPS[14] = [21, 27, 0.9], [29, 27, 0.9]   # knees (thighs foreshortened)

TRACKS = ["music/Calm Piano.mp3"]


@pytest.fixture(autouse=True)
def no_real_listener(monkeypatch):
    monkeypatch.setattr(fall_panel, "VoiceListener", _FakeListener)
    # Camera + pose in a thread, so the fake pose model patched into this process is used.
    monkeypatch.setattr(fall_panel, "USE_PROCESS", False)


def fake_model(monkeypatch, box, kps):
    model = FakeModel()
    model.people = [(box, 0.9, kps)]
    monkeypatch.setattr(pose, "load_model", lambda path: model)
    return model


def make_worker(tmp_path, config, seconds=4, activity_settings=None):
    clip = write_test_video(tmp_path / "clip.avi", seconds=seconds, fps=30)
    settings = dict(sit_s=0.6, answer_timeout_s=30, max_gap_s=2)
    settings.update(activity_settings or {})
    activity = ActivityOffer(tracks=TRACKS, **settings)
    return FallWorker(config, str(clip), FallCheck.from_config(config), log_path=None,
                      activity=activity)


def states(machine):
    return [e.new_state for e in machine.events]


def test_sitting_person_gets_the_offer_through_the_worker(tmp_path, monkeypatch):
    fake_model(monkeypatch, SITTING_BOX, SITTING_KPS)
    worker = make_worker(tmp_path, make_config()).start()
    wait_until(lambda: worker.activity.state == "offering")
    worker.stop()

    assert states(worker.activity)[:2] == ["calm", "offering"]
    assert states(worker.check) == []                         # sitting is no fall


def test_yes_button_plays_and_stop_button_stops(tmp_path, monkeypatch):
    fake_model(monkeypatch, SITTING_BOX, SITTING_KPS)
    worker = make_worker(tmp_path, make_config()).start()
    wait_until(lambda: worker.activity.state == "offering")

    [played] = worker.activity_answer("answer_yes")
    assert played.new_state == "playing"
    assert worker.activity.now_playing == TRACKS[0]
    [stopped] = worker.stop_music()
    worker.stop()

    assert stopped.new_state == "cooldown"


def test_spoken_yes_goes_to_the_activity_offer(tmp_path, monkeypatch):
    fake_model(monkeypatch, SITTING_BOX, SITTING_KPS)

    class YesListener(_FakeListener):
        def get_answer(self):
            if not getattr(self, "sent", False):
                self.sent = True
                return ("answer_yes", "yes please")
            return None

    monkeypatch.setattr(fall_panel, "VoiceListener", YesListener)
    worker = make_worker(tmp_path, make_config()).start()
    wait_until(lambda: worker.activity.state == "playing")
    worker.stop()

    assert worker.activity.events[-1].answered == "yes"
    assert states(worker.check) == []                         # the fall check got nothing


def test_spoken_help_during_the_offer_goes_to_the_fall_check(tmp_path, monkeypatch):
    fake_model(monkeypatch, SITTING_BOX, SITTING_KPS)

    class HelpListener(_FakeListener):
        def get_answer(self):
            if not getattr(self, "sent", False):
                self.sent = True
                return ("answer_help", "help")
            return None

    monkeypatch.setattr(fall_panel, "VoiceListener", HelpListener)
    worker = make_worker(tmp_path, make_config()).start()
    wait_until(lambda: worker.check.state == "alarm")
    worker.stop()

    assert worker.check.events[-1].answered == "help"


def test_a_fall_stops_the_music(tmp_path, monkeypatch):
    model = fake_model(monkeypatch, SITTING_BOX, SITTING_KPS)
    worker = make_worker(tmp_path, make_config(), seconds=6).start()
    wait_until(lambda: worker.activity.state == "offering")
    worker.activity_answer("answer_yes")
    assert worker.activity.state == "playing"

    model.people = [(LYING_BOX, 0.9, LYING_KPS)]              # the person is now on the floor
    wait_until(lambda: worker.check.state != "normal")
    wait_until(lambda: worker.activity.state == "cooldown")
    worker.stop()

    assert worker.check.state in ("possible_event", "checking", "alarm")
    assert "fall check has priority" in worker.activity.events[-1].reason
    assert worker.activity.now_playing is None


def test_worker_without_activity_still_works(tmp_path, monkeypatch):
    fake_model(monkeypatch, SITTING_BOX, SITTING_KPS)
    config = make_config()
    clip = write_test_video(tmp_path / "clip.avi", seconds=2, fps=30)
    worker = FallWorker(config, str(clip), FallCheck.from_config(config), log_path=None).start()
    wait_until(lambda: not worker.running)

    assert worker.error is None
    assert worker.activity_answer("answer_yes") == []
    assert worker.stop_music() == []


# ----------------------------------------------------------------- page parts


def test_activity_card_shows_state_reason_and_progress():
    event = Event(time=time.time(), use_case="UC1", old_state="normal", new_state="calm",
                  reason="One person is sitting alone.")
    card = activity_card("calm", event, "calm for 40 s of 120 s")
    assert "SITTING CALMLY" in card and "One person is sitting alone." in card
    assert "calm for 40 s of 120 s" in card


def test_activity_card_escapes_html():
    event = Event(time=1.0, use_case="UC1", old_state="normal", new_state="unknown", reason="<b>x</b>")
    assert "<b>x</b>" not in activity_card("unknown", event)


def test_music_status_lists_the_files(tmp_path):
    assert "No music files" in _music_status(str(tmp_path))
    (tmp_path / "Calm Piano.mp3").write_bytes(b"x")
    status = _music_status(str(tmp_path))
    assert "1 music file(s)" in status and "Calm Piano.mp3" in status
