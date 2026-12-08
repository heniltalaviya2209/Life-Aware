"""Activity offer (UC1) for Streamlit: dashboard section I.

UC1 has no camera of its own. It runs inside the worker that section H
(fall check) starts, on the same camera and pose results, so only one program
ever holds the webcam. The page shows the UC1 state with its reason, Yes / No /
Stop buttons, the music player and the UC1 events.

Music plays in the browser (``st.audio`` with autoplay) from the files in the
``music/`` folder; those files are not in Git.
"""

from __future__ import annotations

import html
import os
import time
from datetime import datetime

import streamlit as st

from lifeaware.config import load_config
from lifeaware.fall_panel import _CSS, events_table
from lifeaware.music import audio_format, list_tracks
from lifeaware.schema import Event
from lifeaware.usecases import activity_offer as ao

# state -> (title shown on the card, css class, short explanation)
STATE_INFO = {
    ao.NORMAL: ("NORMAL", "ok", "Nobody is sitting calmly right now."),
    ao.CALM: ("SITTING CALMLY", "ok", "One person is sitting alone. Counting calm time."),
    ao.OFFERING: ("OFFERING MUSIC", "warn", "Asked “Would you like to listen to some music?” – "
                  "waiting for yes or no."),
    ao.PLAYING: ("PLAYING MUSIC", "ok", "The person said yes."),
    ao.COOLDOWN: ("RESTING", "grey", "Not offering again for a while."),
    ao.UNKNOWN: ("UNKNOWN", "grey", "Nothing can be offered right now."),
}


def activity_card(state: str, last: Event | None, extra: str | None = None) -> str:
    """HTML card for the current UC1 state and the reason of the last change."""
    title, css, sub = STATE_INFO.get(state, (state.upper(), "grey", ""))
    reason = last.reason if last is not None else "No events yet."
    meta = []
    if last is not None:
        meta.append(f"since {datetime.fromtimestamp(last.time):%H:%M:%S}")
        if last.answered:
            meta.append(f"answer: {last.answered}")
    if extra:
        meta.append(extra)
    return (f'<div class="fc-state {css}"><div class="fc-title">{html.escape(title)}</div>'
            f'<div class="fc-sub">{html.escape(sub)}</div>'
            f'<div class="fc-reason">{html.escape(reason)}</div>'
            f'<div class="fc-meta">{html.escape(" · ".join(meta))}</div></div>')


def _music_status(folder: str) -> str:
    tracks = list_tracks(folder)
    if not tracks:
        return (f"🎵 No music files in `{folder}/` yet: add .mp3 or .wav files there "
                "(they are not committed to Git), then press Start in section H.")
    names = ", ".join(f"`{os.path.basename(t)}`" for t in tracks[:4])
    more = f" and {len(tracks) - 4} more" if len(tracks) > 4 else ""
    return f"🎵 {len(tracks)} music file(s) in `{folder}/`: {names}{more}"


@st.fragment(run_every=0.5)
def _activity_state() -> None:
    worker = st.session_state.get("fall_worker")
    activity = getattr(worker, "activity", None)
    if worker is None or activity is None or not worker.running:
        st.markdown(activity_card(ao.NORMAL, None, "camera off"), unsafe_allow_html=True)
        st.info("The activity offer uses the camera of section H: press **▶ Start fall check** "
                "there, then sit down alone and stay calm.")
        return

    with worker.lock:
        state, events = activity.state, list(activity.events)
        playing, calm = activity.now_playing, activity.calm_seconds(time.time())
        sit_s = activity.settings["sit_s"]
    extra = f"calm for {calm:.0f} s of {sit_s:.0f} s" if calm is not None else None
    st.markdown(activity_card(state, events[-1] if events else None, extra), unsafe_allow_html=True)

    st.markdown("**Answer** · say “yes” or “no”, or use the buttons")
    yes, no, stop = st.columns(3)
    offering = state == ao.OFFERING
    if yes.button("🎵 Yes, play music", key="act_yes", disabled=not offering, width="stretch"):
        worker.activity_answer("answer_yes")
        st.rerun(scope="fragment")
    if no.button("✖ No, thanks", key="act_no", disabled=not offering, width="stretch"):
        worker.activity_answer("answer_no")
        st.rerun(scope="fragment")
    if stop.button("⏹ Stop music", key="act_stop", disabled=state != ao.PLAYING, width="stretch"):
        worker.stop_music()
        st.rerun(scope="fragment")

    if playing:
        # Same file on every refresh = the same player, so the music keeps playing.
        st.audio(playing, format=audio_format(playing), autoplay=True)

    st.markdown("**Activity events** (also saved to `events/fall_events.csv`)")
    if events:
        st.dataframe(events_table(events), hide_index=True, width="stretch")
    else:
        st.caption("No state changes yet.")


def render_activity_offer(config: dict | None = None) -> None:
    """Draw section I: UC1 state, answers, music player and events."""
    config = config or load_config()
    st.markdown(_CSS, unsafe_allow_html=True)
    settings = config["activity"]
    st.caption(_music_status(settings["music_dir"]))
    _activity_state()
    st.caption(f"Rules: one person sitting alone and calm for {settings['sit_s']:g} s → asks "
               f"“Would you like to listen to some music?” · only “yes” plays music · "
               f"“no” or no answer in {settings['answer_timeout_s']:g} s → no music, not asked "
               f"again for {settings['cooldown_s'] / 60:g} min · the fall check always has priority.")
