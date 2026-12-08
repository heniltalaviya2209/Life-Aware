"""Fall check (UC3) for Streamlit: live camera -> YOLO pose -> FallCheck -> dashboard.

One reusable section, shown in two places:
- ``app.py`` section H (the main dashboard),
- ``demo_fall.py`` (a standalone page, handy for testing and the mid-term demo).

Camera and pose model run in their own process (``lifeaware/vision_worker.py``),
so the web page never slows the model down. The page shows the latest picture,
the current UC3 state with its reason, answer buttons and the event list.

When the check reaches "checking" it asks "Are you okay?" aloud and then listens
for the answer with Vosk (offline speech recognition); the on-screen buttons
remain as a fallback. Every state change is appended to
``events/fall_events.csv`` (gitignored).
"""

from __future__ import annotations

import base64
import csv
import html
import os
import threading
import time
from collections import deque
from datetime import datetime
from typing import Callable

import streamlit as st

from lifeaware.config import load_config
from lifeaware.listener import VoiceListener
from lifeaware.schema import Event, Observation
from lifeaware.usecases import fall_check as fc
from lifeaware.usecases import activity_offer as ao
from lifeaware.usecases.activity_offer import ActivityOffer
from lifeaware.usecases.fall_check import FallCheck

EVENT_LOG = os.path.join("events", "fall_events.csv")

# state -> (title shown on the card, css class, short explanation)
STATE_INFO = {
    fc.NORMAL: ("NORMAL", "ok", "Nothing unusual."),
    fc.POSSIBLE_EVENT: ("POSSIBLE EVENT", "warn", "Someone is lying on the floor. Watching for movement."),
    fc.CHECKING: ("CHECKING", "warn", "Asked “Are you okay?” – waiting for an answer."),
    fc.ALARM: ("ALARM", "bad", "Local alarm. A helper should check now and press Acknowledge."),
    fc.SOLVED: ("SOLVED", "ok", "Handled. Not asking again for a while."),
    fc.UNKNOWN: ("UNKNOWN", "grey", "The system cannot tell. A helper should take a look."),
}

_CSS = """
<style>
.fc-pill {display:inline-flex; align-items:center; gap:7px; padding:4px 12px;
  border-radius:999px; font-size:.8rem; font-weight:600; margin-bottom:8px;
  background:rgba(100,116,139,.12); border:1px solid rgba(100,116,139,.40); color:#64748b;}
.fc-pill.live {background:rgba(34,197,94,.12); border-color:rgba(34,197,94,.45); color:#16a34a;}
.fc-pill.bad  {background:rgba(239,68,68,.12); border-color:rgba(239,68,68,.45); color:#dc2626;}
.fc-dot {width:8px; height:8px; border-radius:50%; background:currentColor;}
.fc-state {border-radius:14px; padding:14px 18px; margin:0 0 12px 0;
  background:rgba(148,163,184,.10); border:1px solid rgba(148,163,184,.35); border-left:8px solid #64748b;}
.fc-state.ok   {border-left-color:#22c55e;}
.fc-state.warn {border-left-color:#f59e0b; background:rgba(245,158,11,.08);}
.fc-state.bad  {border-left-color:#ef4444; background:rgba(239,68,68,.10);}
.fc-state .fc-title {font-size:1.35rem; font-weight:800; letter-spacing:.03em;}
.fc-state .fc-sub {font-size:.85rem; opacity:.75; margin-bottom:6px;}
.fc-state .fc-reason {font-size:1rem; font-weight:600; line-height:1.4;}
.fc-state .fc-meta {font-size:.78rem; opacity:.65; margin-top:6px;}
</style>
"""


def append_event_log(events: list[Event], path: str = EVENT_LOG) -> None:
    """Append events to a CSV file (created with a header if new)."""
    if not events:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new_file = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if new_file:
            writer.writerow(["time", "timestamp", "use_case", "old_state", "new_state", "reason", "answered"])
        for e in events:
            writer.writerow([datetime.fromtimestamp(e.time).isoformat(timespec="seconds"), f"{e.time:.3f}",
                             e.use_case, e.old_state, e.new_state, e.reason, e.answered or ""])


# Camera + pose run in their own process by default (see lifeaware/vision_worker.py):
# inside one process the model shared Python's global lock (GIL) with Streamlit and
# ran ~15x slower (tools/speed_check.py). Tests set this to False to use a thread,
# so a fake model can be patched in.
USE_PROCESS = True


class FallWorker:
    """Camera + pose in a separate process; FallCheck (UC3) + ActivityOffer (UC1) here.

    The vision process (``lifeaware.vision_worker.run_vision``) sends finished
    pictures and pose results; a reader thread in this process feeds them to both
    use cases and drives the voice listener. The fall check always has priority
    (it ends an activity offer or stops the music). All access to ``check`` and
    ``activity`` goes through ``lock`` (the page thread presses buttons while the
    reader thread feeds results).
    """

    def __init__(self, config: dict, source, check: FallCheck, log_path: str | None = EVENT_LOG,
                 activity: ActivityOffer | None = None, use_process: bool | None = None) -> None:
        self.config = config
        self.source = source
        self.check = check
        self.activity = activity  # UC1, optional (None = fall check only)
        self.log_path = log_path
        self.use_process = USE_PROCESS if use_process is None else use_process
        self.every_n_frames = max(1, int(config["pose"]["every_n_frames"]))
        self.model_name = os.path.basename(config["pose"]["model"])
        self.lock = threading.Lock()
        self.latest_view: bytes | None = None  # JPEG with zones and skeleton, for the page
        self.latest_pose: list[Observation] = []
        self.status = "starting"
        self.fps = 0.0
        self.check_ms = 0.0
        self.error: str | None = None
        # Voice answer listener (Vosk + sounddevice), started only while a use
        # case waits for an answer and stopped as soon as it stops waiting.
        self.listener: VoiceListener | None = None
        self.listener_error: str | None = None
        self._listen_from: float | None = None  # wall time when listening may begin
        self.listen_delay_s = float(config["fall"].get("listen_delay_s", 0.5))
        self.started_at = time.time()
        self._frame_times = deque(maxlen=20)
        self._check_times = deque(maxlen=5)
        self._vision = None  # Process or Thread running run_vision
        self._stop = None
        self._queue = None
        self._reader = threading.Thread(target=self._read_loop, daemon=True)

    def start(self) -> "FallWorker":
        from lifeaware.vision_worker import run_vision

        self.started_at = time.time()
        if self.use_process:
            import multiprocessing

            ctx = multiprocessing.get_context("spawn")  # same behaviour on Windows, macOS, Linux
            self._queue, self._stop = ctx.Queue(maxsize=30), ctx.Event()
            self._vision = ctx.Process(target=run_vision, daemon=True,
                                       args=(self.config, self.source, self._queue, self._stop))
            _start_without_main(self._vision)
        else:
            import queue

            self._queue, self._stop = queue.Queue(maxsize=30), threading.Event()
            self._vision = threading.Thread(target=run_vision, daemon=True,
                                            args=(self.config, self.source, self._queue, self._stop))
            self._vision.start()
        self._reader.start()
        return self

    def stop(self) -> None:
        if self._stop is not None:
            self._stop.set()
        self._reader.join(timeout=5)
        if self._vision is not None:
            self._vision.join(timeout=5)
            if self.use_process and self._vision.is_alive():
                self._vision.terminate()  # last resort; frees the webcam
        self._stop_listener()
        if self.status not in ("lost", "ended", "error"):
            self.status = "stopped"

    @property
    def running(self) -> bool:
        return self._reader.is_alive()

    # ---------------------------------------------------------------- inputs

    def _record(self, events: list[Event]) -> list[Event]:
        if events and self.log_path:
            try:
                append_event_log(events, self.log_path)
            except OSError:
                pass  # a full disk must not stop the fall check
        return events

    def answer(self, label: str) -> list[Event]:
        """An answer from a page button: answer_yes/no/help/unknown."""
        obs = Observation(time=time.time(), source="audio", label=label, confidence=1.0)
        with self.lock:
            return self._record(self.check.feed(obs))

    def set_microphone(self, ok: bool) -> None:
        label = "mic_ok" if ok else "mic_lost"
        with self.lock:
            self.check.feed(Observation(time=time.time(), source="audio", label=label, confidence=1.0))

    def activity_answer(self, label: str) -> list[Event]:
        """UC1 answer from a page button: answer_yes / answer_no."""
        if self.activity is None:
            return []
        with self.lock:
            return self._record(self.activity.answer(label, time.time()))

    def stop_music(self) -> list[Event]:
        """UC1 Stop button."""
        if self.activity is None:
            return []
        with self.lock:
            return self._record(self.activity.stop_music(time.time()))

    def _update_activity(self, result, timestamp: float) -> None:
        """Feed UC1 the same pose result; the fall check has priority (call with the lock held)."""
        if self.activity is None:
            return
        if self.check.state in (fc.POSSIBLE_EVENT, fc.CHECKING, fc.ALARM):
            self._record(self.activity.interrupt(timestamp, "the fall check has priority."))
            self._record(self.activity.tick(timestamp))
            return
        self._record(self.activity.feed_pose(result, timestamp))

    def acknowledge(self) -> list[Event]:
        with self.lock:
            return self._record(self.check.acknowledge(time.time(), who="helper"))

    # ------------------------------------------------------------ reader loop

    def _read_loop(self) -> None:
        """Take messages from the vision loop, feed both use cases, drive the listener."""
        import queue

        try:
            while True:
                try:
                    message = self._queue.get(timeout=0.25)
                except queue.Empty:
                    now = time.time()
                    with self.lock:
                        self._record(self.check.tick(now))
                        self._update_activity(None, now)
                    self._manage_listener()
                    if not self._vision.is_alive():
                        if self.status not in ("lost", "ended", "stopped", "error"):
                            self.error = self.error or "The camera/pose process stopped unexpectedly."
                            self.status = "error"
                        return
                    continue
                if not self._handle(message):
                    return
                self._manage_listener()
        finally:
            self._stop_listener()

    def _handle(self, message: tuple) -> bool:
        """Apply one message; return False when the vision loop is finished."""
        kind = message[0]
        if kind == "status":
            self.status = message[1]
        elif kind == "camera":  # camera_lost -> UC3 (and UC1) "unknown"
            with self.lock:
                self._record(self.check.feed(message[1]))
                if self.activity is not None:
                    self._record(self.activity.feed(message[1]))
        elif kind == "tick":
            with self.lock:
                self._record(self.check.tick(message[1]))
                self._update_activity(None, message[1])
        elif kind == "frame":
            _, timestamp, jpeg, result, inference = message
            self._frame_times.append(time.time())
            span = self._frame_times[-1] - self._frame_times[0]
            with self.lock:
                if result is not None:
                    self.latest_pose = result
                    self._check_times.append(inference or 0.0)
                    self.check_ms = 1000 * sum(self._check_times) / len(self._check_times)
                if jpeg is not None:
                    self.latest_view = jpeg
                self.fps = (len(self._frame_times) - 1) / span if span > 0 else 0.0
                self.status = "ok"
                self._record(self.check.feed_pose(result, timestamp))
                self._update_activity(result, timestamp)
        elif kind == "end":
            self.status = message[1]
            return False
        elif kind == "error":
            self.error = message[1]
            self.status = "error"
            return False
        return True

    # -------------------------------------------------------------- listener

    def _asking(self):
        """The use case waiting for a spoken answer: the fall check first, then UC1."""
        if self.check.state == fc.CHECKING:
            return self.check
        if self.activity is not None and self.activity.state == ao.OFFERING:
            return self.activity
        return None

    def _manage_listener(self) -> None:
        """Start/stop the voice listener while a use case waits for an answer."""
        if self._asking() is not None:
            if not self.check.mic_ok:
                # No microphone: don't try to listen. The answer timeout already
                # gives UNKNOWN (never an alarm) when the mic is off.
                self._stop_listener()
                self._listen_from = None
                return
            if self.listener is None and self.listener_error is None:
                now = time.time()
                if self._listen_from is None:
                    self._listen_from = now + self.listen_delay_s
                elif now >= self._listen_from:
                    self._start_listener()
            if self.listener is not None:
                self._drain_listener()
        else:
            self._stop_listener()
            self._listen_from = None

    def _start_listener(self) -> None:
        self.listener = VoiceListener(sample_rate=16000)
        self.listener.start()

    def _stop_listener(self) -> None:
        listener, self.listener = self.listener, None
        if listener is not None:
            listener.stop()

    def _drain_listener(self) -> None:
        """Feed recognised answers (and mic failures) into the state machine."""
        listener = self.listener
        if listener is None:
            return
        while True:
            answer = listener.get_answer()
            if answer is None:
                break
            label, text = answer
            # A definite answer leaves CHECKING and may make the system speak
            # (the alarm announcement). Close the microphone first so it never
            # transcribes that follow-up speech, and stop draining any further
            # (now stale) utterances from this listener.
            definite = label in ("answer_yes", "answer_no", "answer_help")
            if definite:
                self._stop_listener()
            obs = Observation(time=time.time(), source="audio", label=label,
                              confidence=1.0, data={"text": text})
            with self.lock:
                # "help" always goes to the fall check (alarm in any state).
                target = self.check if label == "answer_help" else self._asking()
                if target is not None:
                    self._record(target.feed(obs))
            if definite:
                break
        if listener.error:
            # A missing Vosk model or a microphone that cannot be opened -> mic_lost,
            # which makes a later timeout UNKNOWN instead of an alarm.
            self._stop_listener()
            self.listener_error = listener.error
            with self.lock:
                self._record(self.check.feed(Observation(
                    time=time.time(), source="audio", label="mic_lost", confidence=1.0)))



def _start_without_main(process) -> None:
    """Start a "spawn" process WITHOUT it re-running the main script first.

    A new process normally imports the parent's ``__main__`` first. Inside
    Streamlit that is ``app.py``, so the camera process would run the whole
    dashboard again in the background (hundreds of "missing ScriptRunContext"
    warnings, slow start, reminders spoken twice). ``run_vision`` does not need
    anything from ``__main__``, so we hide it for the moment the process starts.
    """
    import sys
    import types

    real_main = sys.modules["__main__"]
    sys.modules["__main__"] = types.ModuleType("__main__")
    try:
        process.start()
    finally:
        sys.modules["__main__"] = real_main


# ------------------------------------------------------------- worker control


@st.cache_resource
def _active_workers() -> list:
    """Fall workers of ALL browser sessions: only one may hold the camera."""
    return []


def stop_fall_check() -> None:
    """Stop the fall check's camera (e.g. before another section opens the webcam)."""
    for worker in _active_workers():
        worker.stop()
    _active_workers().clear()


def _voice(speak: bool):
    """Blocking text-to-speech, or None when "Speak aloud" is off."""
    if not speak:
        return None
    import reminders  # lazy: pyttsx3 helper from section F

    # Blocking: a use case waits until its question is fully spoken before it
    # starts listening, so it never transcribes its own voice.
    return lambda text: reminders.speak(text, wait=True)


def _new_check(config: dict, speak: bool) -> FallCheck:
    return FallCheck.from_config(config, say=_voice(speak))


def _new_activity(config: dict, speak: bool) -> ActivityOffer:
    """UC1 runs on the same camera; its music comes from the music folder."""
    from lifeaware.music import list_tracks

    tracks = list_tracks(config.get("activity", {}).get("music_dir", "music"))
    return ActivityOffer.from_config(config, tracks=tracks, say=_voice(speak))


def _start_worker(config: dict, source, speak: bool) -> None:
    stop_fall_check()
    check = _new_check(config, speak)
    check.mic_ok = st.session_state.get("fall_mic", True)
    worker = FallWorker(config, source, check, activity=_new_activity(config, speak)).start()
    _active_workers().append(worker)
    st.session_state.fall_worker = worker


def _parse_source(text: str):
    text = str(text).strip()
    return int(text) if text.isdigit() else text


# ---------------------------------------------------------------- page parts


def _render_controls(config: dict, show_source_input: bool, on_start: Callable | None) -> None:
    worker = st.session_state.get("fall_worker")
    running = worker is not None and worker.running
    source = config["camera"]["source"]
    if show_source_input:
        source = st.text_input("Camera", value=str(source), key="fall_source",
                               help="0 = built-in webcam, 1 = second camera, or a video file path")
    start, stop = st.columns(2)
    if start.button("▶ Start fall check", key="fall_start", type="primary",
                    disabled=running, width="stretch"):
        if on_start is not None:
            on_start()
        _start_worker(config, _parse_source(source), st.session_state.get("fall_speak", True))
        st.rerun()
    if stop.button("⏹ Stop", key="fall_stop", disabled=not running, width="stretch"):
        worker.stop()
        st.rerun()


def _status_pill(worker) -> str:
    if worker is None or (not worker.running and worker.status in ("stopped", "ended", "starting")):
        return '<span class="fc-pill"><span class="fc-dot"></span>Camera off</span>'
    if worker.error or worker.status == "lost":
        return '<span class="fc-pill bad"><span class="fc-dot"></span>Camera problem</span>'
    if worker.status == "ok":
        return '<span class="fc-pill live"><span class="fc-dot"></span>Live · watching for falls</span>'
    return f'<span class="fc-pill"><span class="fc-dot"></span>{html.escape(worker.status.capitalize())} …</span>'


@st.fragment(run_every=0.25)
def _live_view() -> None:
    worker = st.session_state.get("fall_worker")
    st.markdown(_status_pill(worker), unsafe_allow_html=True)
    if worker is None:
        st.info("Press **▶ Start fall check**. The camera should see the whole body "
                "(head to feet), e.g. from a shelf a few metres away.")
        return
    with worker.lock:
        view, status, fps = worker.latest_view, worker.status, worker.fps
    if worker.error:
        st.error(f"The fall check stopped because of an error: {worker.error}")
    elif status == "lost":
        st.error("📷 **Camera lost.** The fall check shows UNKNOWN (never an alarm). "
                 "Close other programs using the camera, then press Start.")
    elif status not in ("ok", "stopped", "ended"):
        waited = time.time() - worker.started_at
        if status == "loading model":
            st.caption(f"Loading the pose model … {waited:.0f} s (the first time it is downloaded).")
        else:
            st.caption(f"Opening the camera … {waited:.0f} s. On Windows this can take up to 30 s.")
        if waited > 40:
            st.warning("This is taking very long. Another program may be holding the webcam: "
                       "close other camera apps and terminals running a LifeAware demo, stop "
                       "sections C and G, then press Stop and Start again.")
    if view is not None:
        # The picture goes straight into the page (base64), not through Streamlit's
        # temporary media files: those are often deleted before the browser loads
        # them when the view refreshes 4x per second, which shows a broken image.
        picture = base64.b64encode(view).decode("ascii")
        st.markdown(f'<img src="data:image/jpeg;base64,{picture}" '
                    'style="width:100%; border-radius:8px;" alt="camera view">',
                    unsafe_allow_html=True)
        posture = ", ".join(f"{o.label.replace('person_', '')} ({o.zone or 'no zone'})"
                            for o in worker.latest_pose) or "nobody"
        n = worker.every_n_frames
        every = "every frame" if n == 1 else f"every {_ordinal(n)} frame"
        st.caption(f"Seen: {posture} · {fps:.1f} frames/s · pose check "
                   f"{worker.check_ms:.0f} ms, {every} · {worker.model_name}")


def _ordinal(n: int) -> str:
    """1 -> '1st', 2 -> '2nd', 3 -> '3rd', 11 -> '11th'."""
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def state_card(state: str, last: Event | None, mic_ok: bool) -> str:
    """HTML card for the current UC3 state and the reason of the last change."""
    title, css, sub = STATE_INFO.get(state, (state.upper(), "grey", ""))
    reason = last.reason if last is not None else "No events yet."
    meta = []
    if last is not None:
        meta.append(f"since {datetime.fromtimestamp(last.time):%H:%M:%S}")
        if last.answered:
            meta.append(f"answer: {last.answered}")
    meta.append("microphone ok" if mic_ok else "microphone NOT working")
    return (f'<div class="fc-state {css}"><div class="fc-title">{html.escape(title)}</div>'
            f'<div class="fc-sub">{html.escape(sub)}</div>'
            f'<div class="fc-reason">{html.escape(reason)}</div>'
            f'<div class="fc-meta">{html.escape(" · ".join(meta))}</div></div>')


def events_table(events: list[Event], limit: int = 12):
    """Newest-first rows for st.dataframe."""
    import pandas as pd

    rows = [{
        "Time": datetime.fromtimestamp(e.time).strftime("%H:%M:%S"),
        "Change": f"{e.old_state} → {e.new_state}",
        "Reason": e.reason,
        "Answer": e.answered or "",
    } for e in reversed(events[-limit:])]
    return pd.DataFrame(rows, columns=["Time", "Change", "Reason", "Answer"])


@st.fragment(run_every=0.5)
def _state_panel() -> None:
    worker = st.session_state.get("fall_worker")
    if worker is None:
        st.markdown(state_card(fc.NORMAL, None, st.session_state.get("fall_mic", True)),
                    unsafe_allow_html=True)
        st.caption("Answer buttons work while the fall check is running.")
        return

    with worker.lock:
        state, events, mic_ok = worker.check.state, list(worker.check.events), worker.check.mic_ok
    st.markdown(state_card(state, events[-1] if events else None, mic_ok), unsafe_allow_html=True)

    st.markdown("**Answer** · say “yes”, “no” or “help”, or use the buttons below")
    yes, no, help_, unclear = st.columns(4)
    asking = state == fc.CHECKING
    if yes.button("✅ Yes, I'm okay", key="fall_yes", disabled=not asking, width="stretch"):
        worker.answer("answer_yes")
        st.rerun(scope="fragment")
    if no.button("❌ No", key="fall_no", disabled=not asking, width="stretch"):
        worker.answer("answer_no")
        st.rerun(scope="fragment")
    if help_.button("🆘 Help", key="fall_help", width="stretch"):
        worker.answer("answer_help")
        st.rerun(scope="fragment")
    if unclear.button("❔ Not understood", key="fall_unclear", disabled=not asking, width="stretch"):
        worker.answer("answer_unknown")
        st.rerun(scope="fragment")

    if st.button("🙋 Acknowledge (helper is here)", key="fall_ack",
                 disabled=state not in (fc.ALARM, fc.UNKNOWN), width="stretch"):
        worker.acknowledge()
        st.rerun(scope="fragment")

    st.markdown("**Event history** (also saved to `events/fall_events.csv`)")
    if events:
        st.dataframe(events_table(events), hide_index=True, width="stretch")
    else:
        st.caption("No state changes yet.")


def _on_mic_toggle() -> None:
    worker = st.session_state.get("fall_worker")
    if worker is not None:
        worker.set_microphone(st.session_state.fall_mic)


# --------------------------------------------------------------- public entry


def render_fall_check(
    config: dict | None = None,
    on_start: Callable[[], None] | None = None,
    show_source_input: bool = False,
) -> None:
    """Draw the whole fall check: camera on the left, state and answers on the right.

    ``on_start`` runs just before the fall check opens the webcam (e.g. to stop
    the camera preview or the item finder on the same page).
    """
    config = config or load_config()
    st.markdown(_CSS, unsafe_allow_html=True)

    left, right = st.columns([3, 2], gap="large")
    with left:
        _render_controls(config, show_source_input, on_start)
        _live_view()
    with right:
        a, b = st.columns(2)
        a.toggle("🔊 Speak aloud", value=True, key="fall_speak",
                 help="Takes effect at the next Start.")
        b.toggle("🎤 Microphone works", value=True, key="fall_mic", on_change=_on_mic_toggle,
                 help="Off = a missing answer gives UNKNOWN instead of an alarm.")
        _state_panel()
        timers = config["fall"]
        st.caption(f"Rules: lying on the floor ≥ {timers['min_lying_s']:g} s → possible event · "
                   f"still ≥ {timers['still_s']:g} s → ask · no answer in {timers['answer_timeout_s']:g} s "
                   f"→ alarm (only with a working camera and microphone). Not a medical device; "
                   f"it does not call emergency services.")
