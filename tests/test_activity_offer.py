"""Tests for lifeaware.usecases.activity_offer (UC1) with FAKE observations only."""

import pytest

from lifeaware.config import load_config
from lifeaware.schema import Observation
from lifeaware.usecases import activity_offer as ao
from lifeaware.usecases.activity_offer import ActivityOffer

# Short timers keep the scenarios readable: calm 10 s -> offer, 15 s to answer.
SETTINGS = dict(sit_s=10, answer_timeout_s=15, max_gap_s=5, cooldown_s=60, play_s=300, leave_s=30)
TRACKS = ["music/Calm Piano.mp3", "music/Morning.wav"]


def pose(t, label="person_sitting", movement=0.0, persons=1, conf=0.8, zone="sofa"):
    return [Observation(time=t, source="pose", label=label, confidence=conf, zone=zone,
                        data={"movement": movement, "persons": persons})]


def audio(t, label):
    return Observation(time=t, source="audio", label=label, confidence=1.0)


def sit(offer, start, end, step=0.5, **kw):
    """One person sits from ``start`` to ``end`` (one analysed frame per step)."""
    events, t = [], start
    while t <= end + 1e-9:
        events += offer.feed_pose(pose(t, **kw), t)
        t += step
    return events


def states(events):
    return [e.new_state for e in events]


@pytest.fixture
def spoken():
    return []


@pytest.fixture
def offer(spoken):
    return ActivityOffer(tracks=TRACKS, say=spoken.append, **SETTINGS)


# ------------------------------------------------------------ main flow


def test_sitting_calmly_leads_to_the_question(offer, spoken):
    events = sit(offer, 0, 10)
    assert states(events) == ["calm", "offering"]
    assert events[0].time == pytest.approx(0)
    assert events[1].time == pytest.approx(10)
    assert spoken == [ao.QUESTION]
    assert all(e.use_case == "UC1" and e.reason for e in events)


def test_yes_plays_the_first_track(offer):
    sit(offer, 0, 10)
    [event] = offer.feed(audio(12, "answer_yes"))
    assert (event.new_state, event.answered) == ("playing", "yes")
    assert offer.now_playing == "music/Calm Piano.mp3"
    assert "Calm Piano" in event.reason


def test_next_yes_plays_the_next_track(offer):
    sit(offer, 0, 10)
    offer.feed(audio(11, "answer_yes"))
    offer.stop_music(20)
    offer.tick(20 + 60)                                       # cooldown over -> normal
    sit(offer, 81, 91)
    offer.feed(audio(92, "answer_yes"))
    assert offer.now_playing == "music/Morning.wav"


def test_no_means_no_music_and_no_new_question_during_cooldown(offer, spoken):
    sit(offer, 0, 10)
    [event] = offer.feed(audio(12, "answer_no"))
    assert (event.new_state, event.answered) == ("cooldown", "no")
    assert offer.now_playing is None
    assert sit(offer, 12.5, 70) == []                         # cooldown runs until 72 s
    assert spoken == [ao.QUESTION]                            # asked only once


def test_no_answer_means_no_music(offer):
    sit(offer, 0, 10)
    events = sit(offer, 10.5, 25)
    assert states(events) == ["cooldown"]
    assert events[0].answered == "unknown"
    assert "No answer" in events[0].reason


def test_unclear_reply_is_not_a_yes(offer):
    sit(offer, 0, 10)
    assert offer.feed(audio(12, "answer_unknown")) == []
    events = sit(offer, 12.5, 25)
    assert states(events) == ["cooldown"]
    assert "could not understand" in events[0].reason


def test_clear_yes_after_an_unclear_reply_still_counts(offer):
    sit(offer, 0, 10)
    offer.feed(audio(12, "answer_unknown"))
    [event] = offer.feed(audio(14, "answer_yes"))
    assert event.new_state == "playing"


def test_answers_without_a_question_are_ignored(offer):
    assert offer.feed(audio(1, "answer_yes")) == []
    assert offer.feed(audio(2, "answer_no")) == []
    assert offer.state == "normal"


def test_cooldown_ends_and_the_offer_can_come_again(offer):
    sit(offer, 0, 10)
    offer.feed(audio(11, "answer_no"))
    [event] = offer.tick(11 + 60)
    assert event.new_state == "normal"
    assert states(sit(offer, 72, 82)) == ["calm", "offering"]


# ---------------------------------------------- when NOT to offer


def test_moving_while_sitting_delays_the_offer(offer):
    events = sit(offer, 0, 20, movement=0.5)                  # fidgeting, eating, knitting...
    assert states(events) == ["calm"]
    events = sit(offer, 20.5, 30)                             # calm counted from the last move at 20.0
    assert states(events) == ["offering"]
    assert events[0].time == pytest.approx(30)


def test_unknown_movement_never_counts_as_calm(offer):
    assert states(sit(offer, 0, 30, movement=None)) == ["calm"]


def test_not_alone_means_no_offer(offer):
    assert sit(offer, 0, 30, persons=2) == []


def test_someone_coming_in_cancels_the_offer(offer):
    sit(offer, 0, 10)
    [event] = offer.feed_pose(pose(11, persons=2), 11)
    assert event.new_state == "normal"
    assert "Someone else" in event.reason


def test_standing_up_cancels_calm_and_offer(offer):
    sit(offer, 0, 5)
    [event] = offer.feed_pose(pose(6, label="person_standing"), 6)
    assert (event.old_state, event.new_state) == ("calm", "normal")

    sit(offer, 7, 17)
    [event] = offer.feed_pose(pose(18, label="person_standing"), 18)
    assert (event.old_state, event.new_state) == ("offering", "normal")


def test_leaving_the_room_cancels_calm(offer):
    sit(offer, 0, 5)
    events = []
    for t in (6, 8, 10, 11):
        events += offer.feed_pose([], t)                      # nobody found
    assert states(events) == ["normal"]


def test_skipped_frames_never_lead_to_an_offer(offer):
    sit(offer, 0, 2)
    for t in (3, 4, 5, 6, 7):                                 # skipped frames only
        assert offer.feed_pose(None, t) == []
    assert offer.state == "calm"                              # no offer without a real sighting
    [event] = offer.feed_pose(None, 7.5)                      # 5.5 s unseen > max_gap_s
    assert event.new_state == "normal"


def test_weak_observations_are_ignored(offer):
    assert sit(offer, 0, 30, conf=0.1) == []


def test_lying_or_unclear_does_not_count_as_sitting(offer):
    assert sit(offer, 0, 30, label="person_lying") == []
    assert sit(offer, 0, 30, label="person_unclear") == []


def test_no_music_files_gives_unknown_and_never_asks(spoken):
    offer = ActivityOffer(tracks=[], say=spoken.append, **SETTINGS)
    events = sit(offer, 0, 10)
    assert states(events) == ["calm", "unknown"]
    assert "no music files" in events[-1].reason
    assert spoken == []
    [event] = offer.feed_pose(pose(11, label="person_standing"), 11)
    assert event.new_state == "normal"


# ---------------------------------------------------------- playing


def test_stop_button_stops_the_music(offer):
    sit(offer, 0, 10)
    offer.feed(audio(11, "answer_yes"))
    [event] = offer.stop_music(30)
    assert (event.old_state, event.new_state) == ("playing", "cooldown")
    assert offer.now_playing is None


def test_music_stops_when_nobody_is_seen(offer):
    sit(offer, 0, 10)
    offer.feed(audio(11, "answer_yes"))
    sit(offer, 11.5, 40, label="person_standing")             # dancing is fine
    assert offer.state == "playing"
    events = []
    for t in range(41, 75, 2):
        events += offer.feed_pose([], t)
    assert states(events) == ["cooldown"]
    assert "Nobody" in events[0].reason


def test_music_stops_after_play_time(offer):
    sit(offer, 0, 10)
    offer.feed(audio(11, "answer_yes"))
    events = sit(offer, 11.5, 320, step=5)
    assert states(events) == ["cooldown"]
    assert "over" in events[0].reason


def test_camera_lost_does_not_stop_the_music(offer):
    sit(offer, 0, 10)
    offer.feed(audio(11, "answer_yes"))
    lost = Observation(time=12, source="camera", label="camera_lost", confidence=1.0)
    assert offer.feed(lost) == []
    assert offer.state == "playing"


def test_camera_lost_while_waiting_gives_unknown(offer):
    sit(offer, 0, 5)
    [event] = offer.feed(Observation(time=6, source="camera", label="camera_lost", confidence=1.0))
    assert event.new_state == "unknown"


# ----------------------------------------------- fall check priority


def test_interrupt_stops_the_music(offer):
    sit(offer, 0, 10)
    offer.feed(audio(11, "answer_yes"))
    [event] = offer.interrupt(20, "the fall check has priority.")
    assert (event.new_state, offer.now_playing) == ("cooldown", None)


def test_interrupt_cancels_an_offer(offer):
    sit(offer, 0, 10)
    [event] = offer.interrupt(11, "the fall check has priority.")
    assert (event.old_state, event.new_state) == ("offering", "normal")


def test_interrupt_in_normal_does_nothing(offer):
    assert offer.interrupt(1, "x") == []


def test_a_failing_voice_does_not_stop_the_offer():
    def broken(text):
        raise RuntimeError("no speaker")

    offer = ActivityOffer(tracks=TRACKS, say=broken, **SETTINGS)
    assert states(sit(offer, 0, 10)) == ["calm", "offering"]


def test_calm_seconds_only_while_calm(offer):
    sit(offer, 0, 4)
    assert offer.calm_seconds(4) == pytest.approx(4)
    sit(offer, 4.5, 10)
    assert offer.calm_seconds(10) is None                     # now offering


# -------------------------------------------------------------- config


def test_unknown_setting_is_an_error():
    with pytest.raises(ValueError):
        ActivityOffer(sit_seconds=5)                          # typo


def test_defaults_contain_an_activity_section(tmp_path):
    config = load_config(tmp_path / "missing.yaml")
    assert config["activity"]["sit_s"] == ao.DEFAULTS["sit_s"]
    assert config["activity"]["music_dir"] == "music"


def test_from_config_reads_the_activity_section(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("activity:\n  sit_s: 30\n  music_dir: songs\n", encoding="utf-8")
    offer = ActivityOffer.from_config(load_config(path), tracks=TRACKS)
    assert offer.settings["sit_s"] == 30
    assert offer.settings["answer_timeout_s"] == ao.DEFAULTS["answer_timeout_s"]


def test_the_real_config_yaml_loads_for_the_activity_offer():
    offer = ActivityOffer.from_config(load_config("config.yaml"))
    assert offer.settings["sit_s"] > 0
