"""Tests for lifeaware.listener.classify_answer (speech text -> answer label).

Pure text classification: no microphone, Vosk model or ``sounddevice`` needed.
"""

import pytest

from lifeaware.listener import VoiceListener, classify_answer


def test_voice_listener_does_not_shadow_thread_stop():
    """Regression: VoiceListener subclasses Thread, whose ``join()`` calls the
    internal ``Thread._stop()`` method. An attribute named ``_stop`` would shadow
    that method and make ``stop()`` raise ``TypeError: 'Event' object is not
    callable``. ``run`` is overridden here so no microphone or model is touched.
    """

    class Dummy(VoiceListener):
        def run(self):  # finish immediately
            pass

    listener = Dummy()
    listener.start()
    listener.join(timeout=2)  # thread has finished: join() now calls Thread._stop()
    listener.stop()  # must not raise


def test_clear_yes_words():
    for text in ("yes", "yeah", "yep", "okay", "ok", "fine", "alright", "i'm okay", "i am fine"):
        assert classify_answer(text) == "answer_yes", text


def test_clear_no_words():
    for text in ("no", "nope", "nah"):
        assert classify_answer(text) == "answer_no", text


def test_help_words():
    for text in ("help", "call someone", "emergency", "ambulance", "911", "112"):
        assert classify_answer(text) == "answer_help", text


def test_negation_turns_yes_into_no():
    assert classify_answer("not okay") == "answer_no"
    assert classify_answer("i'm not fine") == "answer_no"
    assert classify_answer("no") == "answer_no"


def test_unrelated_speech_is_unknown():
    for text in ("hello", "what", "um", "i don't know this room", ""):
        assert classify_answer(text) == "answer_unknown", text


def test_the_question_is_never_an_answer():
    # The assistant's own spoken question must never be classified as yes/no.
    assert classify_answer("are you okay please say yes or no") == "answer_unknown"
    assert classify_answer("are you okay") == "answer_unknown"
    assert classify_answer("yes or no") == "answer_unknown"
    assert classify_answer("say yes or no") == "answer_unknown"


def test_long_utterances_are_ignored():
    # A yes/no answer is short; a longer sentence is not acted on.
    assert classify_answer("i am lying on the floor and i need a doctor") == "answer_unknown"


def test_help_beats_no_and_yes():
    assert classify_answer("no help me") == "answer_help"
    assert classify_answer("yes call") == "answer_help"


@pytest.mark.parametrize("text", ["yes", "no", "help", "not okay"])
def test_never_raises_on_odd_input(text):
    classify_answer(text)  # must not raise
    classify_answer("!!!,,,")
    classify_answer(None)  # type-ignored: defensively handled as ""
