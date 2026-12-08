"""Microphone listening for the fall check (UC3): Vosk speech -> a yes/no answer.

Reuses the shared Vosk model from ``reminders`` and captures live audio with
``sounddevice`` (PortAudio). Heavy imports are lazy, so this module can be
imported and ``classify_answer`` unit-tested without a microphone, a model or
``sounddevice`` installed.

Flow: after the fall check asks "Are you okay?", a :class:`VoiceListener` runs
in a background thread and streams the microphone into a Vosk recogniser. Each
recognised utterance is classified as ``answer_yes`` / ``answer_no`` /
``answer_help`` / ``answer_unknown`` and queued; the worker polls ``get_answer()``
and feeds the result into the UC3 state machine exactly like the answer buttons
do today.
"""

from __future__ import annotations

import json
import queue
import re
import threading

# A real yes/no answer is short; anything longer is almost certainly not an
# answer (e.g. the assistant's own spoken question) and is ignored.
_MAX_ANSWER_WORDS = 4

# Phrases the assistant itself says, which must never count as an answer.
_ECHO_PHRASES = (
    "are you okay",
    "yes or no",
    "say yes",
    "say no",
    "please say",
)

_YES_WORDS = {"yes", "yeah", "yep", "okay", "ok", "fine", "alright"}
_NO_WORDS = {"no", "nope", "nah"}
_HELP_WORDS = {"help", "call", "emergency", "ambulance", "911", "112"}
_NEGATION_WORDS = {"not", "dont", "never"}


def classify_answer(text: str) -> str:
    """Map recognised speech to an answer label for the UC3 state machine.

    Returns one of ``answer_yes`` / ``answer_no`` / ``answer_help`` /
    ``answer_unknown``. Conservative by design:

    - long utterances and the assistant's own question wording are ignored
      (so the spoken question is never mistaken for an answer);
    - "not okay" / "i'm not fine" count as "no".
    """
    text = (text or "").lower()
    text = text.replace("'", "")  # "don't" -> "dont", "i'm" -> "im"
    words = re.findall(r"[a-z0-9]+", text)
    if not words:
        return "answer_unknown"
    if len(words) > _MAX_ANSWER_WORDS:
        return "answer_unknown"

    joined = " ".join(words)
    for phrase in _ECHO_PHRASES:
        if phrase in joined:
            return "answer_unknown"

    has_help = any(w in _HELP_WORDS for w in words)
    has_no = any(w in _NO_WORDS for w in words)
    has_yes = any(w in _YES_WORDS for w in words)
    negated = any(w in _NEGATION_WORDS for w in words)

    if has_help:
        return "answer_help"
    if has_no or (negated and has_yes):
        return "answer_no"
    if has_yes:
        return "answer_yes"
    return "answer_unknown"


class VoiceListener(threading.Thread):
    """Stream the microphone into Vosk and queue classified answers.

    Start it after the fall check asks its question, then poll
    :meth:`get_answer` from the worker thread. Recognised answers are
    ``(label, text)`` tuples. If the microphone or the Vosk model cannot be
    opened, ``error`` is set and the thread exits (the worker turns that into a
    ``mic_lost`` observation, which is UNKNOWN, never an alarm).
    """

    def __init__(self, sample_rate: int = 16000) -> None:
        super().__init__(daemon=True)
        self.sample_rate = sample_rate
        self.answers: queue.Queue[tuple[str, str]] = queue.Queue()
        self.last_text: str | None = None
        self.error: str | None = None
        # NOTE: named ``_stop_event`` (not ``_stop``) because ``threading.Thread``
        # has its own ``_stop()`` method that ``join()`` calls internally.
        self._stop_event = threading.Event()

    def get_answer(self) -> tuple[str, str] | None:
        """Pop the oldest classified answer, or None if there is none yet."""
        try:
            return self.answers.get_nowait()
        except queue.Empty:
            return None

    def stop(self) -> None:
        """Stop the listener (called from the worker thread)."""
        self._stop_event.set()
        self.join(timeout=3)

    def run(self) -> None:
        try:
            import sounddevice as sd  # lazy: PortAudio (microphone)

            import reminders  # lazy: shared Vosk model
            import vosk  # lazy: KaldiRecognizer

            model = reminders.get_vosk_model()
            rec = vosk.KaldiRecognizer(model, self.sample_rate)

            audio_q: queue.Queue[bytes] = queue.Queue()

            def callback(indata, frames, time_info, status):
                audio_q.put(bytes(indata))

            with sd.RawInputStream(
                samplerate=self.sample_rate,
                blocksize=8000,  # 0.5 s at 16 kHz
                dtype="int16",
                channels=1,
                callback=callback,
            ):
                while not self._stop_event.is_set():
                    try:
                        data = audio_q.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    if rec.AcceptWaveform(data):  # True = a final utterance
                        result = json.loads(rec.Result())
                        text = (result.get("text") or "").strip()
                        if not text:
                            continue
                        self.last_text = text
                        self.answers.put((classify_answer(text), text))
        except Exception as exc:  # missing model / no microphone / PortAudio error
            self.error = f"{type(exc).__name__}: {exc}"
