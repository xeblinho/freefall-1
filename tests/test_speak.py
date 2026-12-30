"""Spoken replies on this computer (audio/speak.py) and their session wiring."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest

from freefall.audio import local_speech, speak
from freefall.config import Config
from freefall.server.session import HEADER, Session


@pytest.mark.parametrize(
    ("sentence", "default", "want"),
    [
        ("Otwieram Firefoxa.", "en", "pl"),  # Polish words, no Polish letters
        ("Gotowe, strona jest już otwarta.", "en", "pl"),  # a Polish letter decides
        ("Done. The page is open.", "pl", "en"),
        ("Kliknąłem Save.", "en", "pl"),  # an English button name in a Polish sentence
        ("Firefox.", "pl", "pl"),  # nothing to tell by: the spoken language
        ("Firefox.", "", "en"),
    ],
)
def test_each_sentence_is_read_in_its_own_language(sentence, default, want):
    assert speak.language_of(sentence, default or "en") == want


def test_plan_splits_sentences_and_falls_back_to_english_for_unknown_languages():
    assert speak.plan("Gotowe. Done!\nOK") == [("Gotowe.", "pl"), ("Done!", "en"), ("OK", "en")]
    # stt_language Supertonic does not know (Maltese): English
    assert speak.plan("Firefox.", "mt") == [("Firefox.", "en")]


def test_clean_follows_the_reference_preprocessing():
    assert speak.clean("Done — see #3 / “here” 😀") == 'Done - see 3 "here"'  # a quote ends it
    assert speak.clean("a@b ,c") == "a at b,c."


def test_resample_keeps_the_length_ratio_and_a_tone():
    np = pytest.importorskip("numpy")
    t = np.arange(44100) / 44100
    wav = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    out = speak.resample(wav, 44100, 24000)
    assert len(out) == 24000
    spectrum = np.abs(np.fft.rfft(out))
    assert abs(int(np.argmax(spectrum)) - 440) <= 1  # 1 Hz bins at 1 s


def test_pcm16_never_clips():
    np = pytest.importorskip("numpy")
    pcm = speak.pcm16(np.array([0.0, 2.0, -2.0], np.float32))
    values = np.frombuffer(pcm, "<i2")
    assert values[1] == int(0.99 * 32767) and values[2] == -int(0.99 * 32767)


def test_the_voice_is_an_installable_model_but_never_a_speech_to_text_choice(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEFALL_MODELS_DIR", str(tmp_path))
    assert "supertonic:3" in local_speech.VOICES and "supertonic:3" not in local_speech.MODELS
    assert local_speech.model_dir("supertonic:3") == tmp_path / "supertonic-3"
    assert not local_speech.installed("supertonic:3")
    assert local_speech.downloaded() is None  # the voice is never picked to transcribe
    assert "speech-model install supertonic:3" in (speak.problem("supertonic:3") or "speech-model install supertonic:3")
    assert speak.problem("bogus:1").startswith("unknown voice")


class FakeVoice:
    def __init__(self):
        self.said = []

    def speak(self, text, spoken=""):
        self.said.append((text, spoken))
        return b"\x01\x00" * int(speak.RATE * 0.6)  # 0.6 s: three frames


def test_speaker_sends_frames_in_order_and_hush_drops_the_rest():
    async def run():
        sent = []
        voice = FakeVoice()
        gate = asyncio.Event()

        async def send(pcm):
            sent.append(pcm)
            await gate.wait()  # the first frame waits until hushed

        sp = speak.Speaker(voice, send, spoken="pl")
        sp.say("Pierwsze.")
        sp.say("Drugie.")
        sp.say("  ")  # nothing to say
        await asyncio.sleep(0.05)
        sp.hush()
        gate.set()
        await asyncio.sleep(0.05)
        await sp.close()
        return sent, voice.said

    sent, said = asyncio.run(run())
    assert said == [("Pierwsze.", "pl")]  # the queued line was dropped, never made
    assert len(sent) == 1  # and the rest of the first line was not sent


class WS:
    def __init__(self):
        self.sent = []

    async def send(self, msg):
        self.sent.append(msg)


def _created(ws):
    return next(
        e for e in map(json.loads, (m for m in ws.sent if isinstance(m, str))) if e["type"] == "session.created"
    )


@pytest.mark.parametrize(
    ("speak_spec", "capabilities", "spoken"),
    [
        ("supertonic:3", ["voice.out"], True),
        ("supertonic:3", [], False),  # the client cannot play it
        ("", ["voice.out"], False),  # the brain does not speak
    ],
)
def test_a_session_speaks_only_when_both_sides_want_it(monkeypatch, speak_spec, capabilities, spoken):
    from jsonschema import Draft202012Validator

    spec = json.loads((Path(__file__).resolve().parents[1] / "protocol" / "freefall-protocol.v1.json").read_text())
    voice = FakeVoice()
    monkeypatch.setattr(speak, "load", lambda spec, style: voice)

    async def run():
        ws = WS()
        cfg = Config(provider="fake:demo", decider="local", stt="off", stt_language="pl", speak=speak_spec)
        s = Session(cfg, ws=ws)
        await s.create({"mode": "dry-run", "modes": ["dry-run"], "capabilities": capabilities})
        await s.emit("say", text="Gotowe.")
        await asyncio.sleep(0.05)
        await s.close()
        return ws

    ws = asyncio.run(run())
    created = _created(ws)
    assert not list(Draft202012Validator(spec).iter_errors(created)), created
    assert created["data"].get("voice_out", False) is spoken
    media = [m for m in ws.sent if isinstance(m, bytes)]
    if spoken:
        assert voice.said == [("Gotowe.", "pl")]
        assert media and all(HEADER.unpack_from(m)[0] == 3 for m in media)
    else:
        assert voice.said == [] and media == []


def test_a_voice_that_cannot_load_leaves_the_session_silent(monkeypatch):
    def broken(spec, style):
        raise speak.SpeakError("The voice supertonic:3 is not downloaded.")

    monkeypatch.setattr(speak, "load", broken)

    async def run():
        ws = WS()
        s = Session(Config(provider="fake:demo", decider="local", stt="off", speak="supertonic:3"), ws=ws)
        await s.create({"mode": "dry-run", "modes": ["dry-run"], "capabilities": ["voice.out"]})
        await s.close()
        return ws

    assert "voice_out" not in _created(asyncio.run(run()))["data"]


@pytest.mark.skipif(os.environ.get("FREEFALL_VOICE_LIVE") != "1", reason="FREEFALL_VOICE_LIVE=1 runs the real voice")
def test_real_voice_reads_polish_and_english(monkeypatch):
    # conftest points FREEFALL_MODELS_DIR at an empty folder; this one uses the real models.
    monkeypatch.setenv(
        "FREEFALL_MODELS_DIR", os.environ.get("FREEFALL_REAL_MODELS_DIR", str(Path.home() / ".freefall/models"))
    )
    voice = speak.load()
    pcm = voice.speak("Gotowe. Done.", "pl")
    seconds = len(pcm) / 2 / speak.RATE
    assert 0.8 < seconds < 4
