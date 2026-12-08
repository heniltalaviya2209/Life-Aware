"""UC1 – Activity offer ("ready for entertainment").

A person sits alone and calm for a while. The system asks "Would you like to
listen to some music?". Only a "yes" starts the music; "no", no answer, or an
answer it cannot understand leaves the person in peace for a while (cooldown).
This follows the project definition: offer, then accept or decline.

States (the ``new_state`` of every ``Event``, use case "UC1")::

    normal ──one person sits alone──▶ calm
    calm ──hardly moving for ≥ sit_s──▶ offering   (asks the question)
    calm ──stands up / leaves / someone else comes──▶ normal
    offering ──"yes"──▶ playing                 (next music file)
    offering ──"no" / no clear answer in answer_timeout_s──▶ cooldown
    offering ──stands up / leaves──▶ normal
    playing ──Stop / nobody seen for leave_s / play_s over──▶ cooldown
    cooldown ──after cooldown_s──▶ normal
    calm ──no music files──▶ unknown            (cannot offer anything)
    any state but playing ──camera_lost──▶ unknown
    unknown ──person seen standing again──▶ normal

Inputs work like ``FallCheck``: ``feed_pose(result, now)`` with the value of
``PoseDetector.detect`` (None = skipped frame, [] = nobody), ``feed(obs)`` for
camera and audio observations, ``tick(now)`` for timers. Each returns the
``Event``s it caused.

The fall check always has priority: ``interrupt(now, reason)`` ends an offer or
stops the music so the system can ask "Are you okay?" and hear the answer.
"""

from __future__ import annotations

from typing import Callable, Iterable

from lifeaware.pose import LABEL_SITTING, LABEL_STANDING
from lifeaware.schema import Event, Observation

USE_CASE = "UC1"

NORMAL = "normal"
CALM = "calm"
OFFERING = "offering"
PLAYING = "playing"
COOLDOWN = "cooldown"
UNKNOWN = "unknown"

QUESTION = "Would you like to listen to some music? Please say yes or no."

DEFAULTS = {
    "min_conf": 0.3,          # ignore pose observations below this
    "sit_s": 30.0,            # sitting alone and calm this long -> offer music
    "calm_movement": 0.15,    # movement (body-diagonals/s) at or below this = calm
    "max_gap_s": 5.0,         # person not seen this long -> they left (calm/offering)
    "answer_timeout_s": 15.0, # no clear answer within this time -> do not play
    "cooldown_s": 600.0,      # after an offer or music: do not offer again for this long
    "play_s": 600.0,          # stop the music after this long
    "leave_s": 30.0,          # nobody seen this long while music plays -> stop it
}


class ActivityOffer:
    """State machine for UC1. Pure logic: no camera, model, sound or files."""

    def __init__(self, tracks: Iterable[str] = (), say: Callable[[str], None] | None = None,
                 **settings) -> None:
        unknown = set(settings) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown activity settings: {sorted(unknown)}")
        self.settings = {**DEFAULTS, **settings}
        self.tracks = list(tracks)  # music files to play, in order
        self.say = say
        self.state = NORMAL
        self.events: list[Event] = []
        self.now_playing: str | None = None  # path of the music file playing now
        self._next_track = 0
        self._calm_since: float | None = None   # last time the seated person moved
        self._last_seen: float | None = None    # last time the seated person was seen
        self._asked_at: float | None = None
        self._heard_unclear = False
        self._playing_since: float | None = None
        self._cooldown_since: float | None = None

    @classmethod
    def from_config(cls, config: dict, tracks: Iterable[str] = (),
                    say: Callable[[str], None] | None = None) -> "ActivityOffer":
        section = {k: v for k, v in config.get("activity", {}).items() if k in DEFAULTS}
        return cls(tracks=tracks, say=say, **section)

    # ------------------------------------------------------------- helpers

    def _set(self, now: float, new_state: str, reason: str, answered: str | None = None) -> list[Event]:
        if new_state == self.state:
            return []
        event = Event(time=now, use_case=USE_CASE, old_state=self.state,
                      new_state=new_state, reason=reason, answered=answered)
        self.state = new_state
        self.events.append(event)
        if new_state != OFFERING:
            self._asked_at = None
            self._heard_unclear = False
        if new_state != PLAYING:
            self.now_playing = None
            self._playing_since = None
        if new_state in (NORMAL, UNKNOWN, COOLDOWN):
            self._calm_since = None
        if new_state == COOLDOWN:
            self._cooldown_since = now
        return [event]

    def _speak(self, text: str) -> None:
        if self.say is not None:
            try:
                self.say(text)
            except Exception:
                pass  # no sound is better than a crash; the dashboard still shows the offer

    def _pick_track(self) -> str | None:
        if not self.tracks:
            return None
        track = self.tracks[self._next_track % len(self.tracks)]
        self._next_track += 1
        return track

    # -------------------------------------------------------------- inputs

    def feed_pose(self, result: list[Observation] | None, now: float) -> list[Event]:
        """Feed one ``PoseDetector.detect`` result (None = skipped frame)."""
        events: list[Event] = []
        if result is not None:
            for obs in result[:1]:  # the largest person (the detector sorts by size)
                events += self.feed(obs)
        return events + self.tick(now)

    def feed(self, obs: Observation) -> list[Event]:
        """Feed one observation (pose, camera status, answer)."""
        if obs.source == "camera" and obs.label == "camera_lost":
            if self.state == PLAYING:
                return []  # the music does not need the camera
            return self._set(obs.time, UNKNOWN, "The camera stopped working, so I cannot see the room.")
        if obs.source == "audio":
            return self._feed_answer(obs)
        if obs.source == "pose" and obs.confidence >= self.settings["min_conf"]:
            return self._feed_pose_obs(obs)
        return []

    def _feed_answer(self, obs: Observation) -> list[Event]:
        if self.state != OFFERING:
            return []  # answers only mean something while we are asking
        if obs.label == "answer_yes":
            track = self._pick_track()
            if track is None:
                return self._set(obs.time, UNKNOWN, "The person said yes, but there are no music "
                                 "files in the music folder.", answered="yes")
            events = self._set(obs.time, PLAYING, f"The person said yes. Playing \"{_name(track)}\".",
                               answered="yes")
            self.now_playing, self._playing_since = track, obs.time
            return events
        if obs.label == "answer_no":
            return self._set(obs.time, COOLDOWN, "The person said no, thank you. Not asking again "
                             "for a while.", answered="no")
        if obs.label == "answer_unknown":
            self._heard_unclear = True  # keep waiting for a clear yes or no
        return []

    def _feed_pose_obs(self, obs: Observation) -> list[Event]:
        now, label = obs.time, obs.label
        persons = obs.data.get("persons", 1)
        if self.state == PLAYING:
            self._last_seen = now  # someone is still there: keep the music on
            return []
        if self.state == UNKNOWN:
            if label == LABEL_STANDING:
                return self._set(now, NORMAL, "The camera works again and the person is standing.")
            return []
        if self.state == COOLDOWN:
            return []

        alone_and_sitting = label == LABEL_SITTING and persons == 1
        if not alone_and_sitting:
            if label == LABEL_STANDING or persons > 1:
                why = "Someone else is in the room." if persons > 1 else "The person stood up."
                if self.state in (CALM, OFFERING):
                    return self._set(now, NORMAL, why)
            return []  # unclear / lying: no evidence either way

        self._last_seen = now
        movement = obs.data.get("movement")
        if self._calm_since is None or movement is None or movement > self.settings["calm_movement"]:
            self._calm_since = now  # moving, or not known -> calm time starts again
        if self.state == NORMAL:
            return self._set(now, CALM, "One person is sitting alone.")
        if self.state == CALM and now - self._calm_since >= self.settings["sit_s"]:
            if not self.tracks:
                return self._set(now, UNKNOWN, "The person is sitting calmly, but there are no "
                                 "music files in the music folder to offer.")
            minutes = (now - self._calm_since) / 60
            events = self._set(now, OFFERING, f"The person has been sitting calmly for "
                               f"{minutes:.1f} min. Asking: \"{QUESTION}\"")
            self._asked_at = now
            self._speak(QUESTION)
            return events
        return []

    # -------------------------------------------------------------- timers

    def tick(self, now: float) -> list[Event]:
        """Let timers run out. Safe to call as often as you like."""
        s = self.settings
        if self.state in (CALM, OFFERING) and self._last_seen is not None \
                and now - self._last_seen > s["max_gap_s"]:
            return self._set(now, NORMAL, "The person is no longer seen sitting there.")
        if self.state == OFFERING and self._asked_at is not None \
                and now - self._asked_at >= s["answer_timeout_s"]:
            why = ("I heard a reply but could not understand it" if self._heard_unclear
                   else "No answer")
            return self._set(now, COOLDOWN, f"{why}, so no music. Not asking again for a while.",
                             answered="unknown")
        if self.state == PLAYING:
            if self._last_seen is not None and now - self._last_seen > s["leave_s"]:
                return self._set(now, COOLDOWN, "Nobody is seen any more, so the music stopped.")
            if self._playing_since is not None and now - self._playing_since >= s["play_s"]:
                return self._set(now, COOLDOWN, "Music time is over.")
        if self.state == COOLDOWN and self._cooldown_since is not None \
                and now - self._cooldown_since >= s["cooldown_s"]:
            return self._set(now, NORMAL, "Waiting time after the last offer is over.")
        return []

    def calm_seconds(self, now: float) -> float | None:
        """How long the seated person has been calm (only in the CALM state)."""
        if self.state != CALM or self._calm_since is None:
            return None
        return max(0.0, now - self._calm_since)

    # ------------------------------------------------------------ commands

    def answer(self, label: str, now: float) -> list[Event]:
        """An answer from a page button: answer_yes / answer_no."""
        return self.feed(Observation(time=now, source="audio", label=label, confidence=1.0))

    def stop_music(self, now: float, who: str = "the person") -> list[Event]:
        """Stop button on the dashboard."""
        if self.state == PLAYING:
            return self._set(now, COOLDOWN, f"Music stopped by {who}.")
        return []

    def interrupt(self, now: float, reason: str) -> list[Event]:
        """The fall check needs quiet: end an offer or stop the music."""
        if self.state == PLAYING:
            return self._set(now, COOLDOWN, f"Music stopped: {reason}")
        if self.state in (CALM, OFFERING):
            return self._set(now, NORMAL, f"Offer cancelled: {reason}")
        return []


def _name(path: str) -> str:
    """'music/Calm Piano.mp3' -> 'Calm Piano'."""
    import os

    return os.path.splitext(os.path.basename(path))[0]
