"""Spoken replies on this computer: the brain's `say` lines as voice_out.

Opt-in (`speak = "supertonic:3"` in the config, FREEFALL_SPEAK or --speak):
the brain turns each `say` line into PCM16 24 kHz mono and sends it as
media kind 3 (voice_out) to a client that announced the `voice.out`
capability. Nothing leaves the computer; the text was on screen already.

The voice is Supertonic 3 by Supertone (31 languages, English and Polish
among them; code MIT, model OpenRAIL-M), installed with
`freefall speech-model install supertonic:3`. Each sentence is read in its
own language: Polish when it has Polish letters or words, else the spoken
language (`stt_language`) when Supertonic knows it, else English, so a
Polish answer that names an English app or button still sounds right.

Inference follows py/helper.py of github.com/supertone-inc/supertonic.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from unicodedata import normalize

RATE = 24_000  # voice_out (protocol x-media kind 3)
SPEC = "supertonic:3"
VOICE = "F1"
STEPS = 5  # denoising steps: more is cleaner and slower
SPEED = 1.05
CHUNK_S = 0.25  # one media frame per this much audio
GAP_S = 0.12  # silence between sentences
THREADS = 4

# Supertonic 3's language tags (py/helper.py AVAILABLE_LANGS).
LANGUAGES = frozenset(
    "en ko ja ar bg cs da de el es et fi fr hi hr hu id it lt lv nl pl pt ro ru sk sl sv tr uk vi".split()
)

_POLISH_LETTERS = re.compile(r"[ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]")
_POLISH_WORDS = frozenset(
    """
    nie tak jest się to co na w z do że jak ale czy już jeszcze mam masz ma mamy otwieram otwórz
    zrobione gotowe proszę dobrze teraz tutaj tam ten ta te tego tej który która które oraz albo
    bo więc gdzie kiedy dlaczego może można trzeba chcesz chcę jestem jesteś wszystko nic coś
    kliknij wpisz zamknij zapisz szukam znalazłem znalazłam nie mogę okno plik strona przycisk
    """.split()
)
_ENGLISH_WORDS = frozenset(
    """
    the a an is are was were it this that and or but to of in on for with you your i i'm i'll
    done opened open found can't cannot could would should what which there here now please ok
    """.split()
)
_WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?", re.UNICODE)
_SENTENCE = re.compile(r"(?<=[.!?…])\s+|\n+")


def language_of(sentence: str, default: str = "en") -> str:
    """'pl' for a Polish sentence, else `default`. Polish letters decide at
    once; otherwise the sentence goes to whichever word list it shares more
    words with, and to `default` on a tie."""
    if _POLISH_LETTERS.search(sentence):
        return "pl"
    words = [w.lower() for w in _WORD.findall(sentence)]
    pl = sum(w in _POLISH_WORDS for w in words)
    en = sum(w in _ENGLISH_WORDS for w in words)
    if pl > en:
        return "pl"
    if en > pl:
        return "en"
    return default


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text) if s and s.strip()]


def plan(text: str, spoken: str = "") -> list[tuple[str, str]]:
    """(sentence, language) for each sentence of a say line."""
    default = spoken if spoken in LANGUAGES else "en"
    return [(s, language_of(s, default)) for s in sentences(text)]


_REPLACE = str.maketrans(
    {
        "–": "-",
        "‑": "-",
        "—": "-",
        "_": " ",
        "“": '"',
        "”": '"',
        "„": '"',
        "‘": "'",
        "’": "'",
        "´": "'",
        "`": "'",
        "[": " ",
        "]": " ",
        "|": " ",
        "/": " ",
        "#": " ",
        "→": " ",
        "←": " ",
    }
)
_EMOJI = re.compile("[\U0001f000-\U0001faff\u2600-\u27bf]+")


def clean(text: str) -> str:
    """The reference preprocessing (helper.py _preprocess_text), without the tags."""
    text = normalize("NFKD", text)
    text = _EMOJI.sub("", text).translate(_REPLACE)
    text = re.sub(r"[♥☆♡©\\]", "", text).replace("@", " at ")
    text = re.sub(r" ([,.!?;:'])", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    if text and not re.search(r"[.!?;:,'\")\]}…]$", text):
        text += "."
    return text


def resample(wav, src: int, dst: int):
    """Band-limited resampling of a float signal (FFT): no aliasing from 44.1 kHz down to 24 kHz."""
    import numpy as np

    n = len(wav)
    if src == dst or n == 0:
        return wav
    m = max(1, round(n * dst / src))
    spectrum = np.fft.rfft(wav)
    keep = min(len(spectrum), m // 2 + 1)
    return np.fft.irfft(spectrum[:keep], m) * (m / n)


def pcm16(wav) -> bytes:
    import numpy as np

    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    if peak > 0.99:  # never clip: scale the whole sentence down instead
        wav = wav * (0.99 / peak)
    return (np.clip(wav, -1.0, 1.0) * 32767).astype("<i2").tobytes()


class Supertonic:
    """The four ONNX models, the character table and one voice style."""

    def __init__(self, folder: Path, voice: str = VOICE, threads: int = THREADS):
        import numpy as np
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.log_severity_level = 3

        def load(name: str):
            return ort.InferenceSession(str(folder / f"{name}.onnx"), opts, providers=["CPUExecutionProvider"])

        self._dp, self._enc, self._est, self._voc = (
            load(n) for n in ("duration_predictor", "text_encoder", "vector_estimator", "vocoder")
        )
        cfg = json.loads((folder / "tts.json").read_text())
        self.rate = int(cfg["ae"]["sample_rate"])
        self._chunk = int(cfg["ae"]["base_chunk_size"]) * int(cfg["ttl"]["chunk_compress_factor"])
        self._dim = int(cfg["ttl"]["latent_dim"]) * int(cfg["ttl"]["chunk_compress_factor"])
        self._index = np.array(json.loads((folder / "unicode_indexer.json").read_text()), np.int64)
        style_file = folder / f"{voice}.json"
        if not style_file.is_file():
            raise ValueError(f"unknown voice {voice!r}: use one of F1-F5 or M1-M5")
        style = json.loads(style_file.read_text())

        def tensor(key: str):
            part = style[key]
            return np.array(part["data"], np.float32).reshape(part["dims"])

        self._ttl, self._style_dp = tensor("style_ttl"), tensor("style_dp")
        self._random = np.random.default_rng(0)

    def ids(self, text: str, lang: str):
        import numpy as np

        if lang not in LANGUAGES:
            lang = "en"
        tagged = f"<{lang}>{clean(text)}</{lang}>"
        codes = np.array([ord(c) for c in tagged], np.int64)
        codes = codes[codes < len(self._index)]
        ids = self._index[codes]
        return ids[ids >= 0][None]  # leave out what it has no sound for

    def synth(self, text: str, lang: str = "en", steps: int = STEPS, speed: float = SPEED):
        """Float32 mono at `self.rate`."""
        import numpy as np

        ids = self.ids(text, lang)
        if ids.shape[1] == 0:
            return np.zeros(0, np.float32)
        mask = np.ones((1, 1, ids.shape[1]), np.float32)
        (seconds,) = self._dp.run(None, {"text_ids": ids, "style_dp": self._style_dp, "text_mask": mask})
        samples = max(1, int(float(seconds.reshape(-1)[0]) / speed * self.rate))
        (emb,) = self._enc.run(None, {"text_ids": ids, "style_ttl": self._ttl, "text_mask": mask})
        frames = max(1, -(-samples // self._chunk))
        x = self._random.standard_normal((1, self._dim, frames)).astype(np.float32)
        fixed = {
            "text_emb": emb,
            "style_ttl": self._ttl,
            "text_mask": mask,
            "latent_mask": np.ones((1, 1, frames), np.float32),
            "total_step": np.array([steps], np.float32),
        }
        for step in range(steps):
            (x,) = self._est.run(None, {"noisy_latent": x, "current_step": np.array([step], np.float32), **fixed})
        (wav,) = self._voc.run(None, {"latent": x})
        return wav[0, :samples].astype(np.float32)

    def speak(self, text: str, spoken: str = "") -> bytes:
        """A say line as PCM16 at RATE, each sentence in its own language."""
        import numpy as np

        gap = np.zeros(int(GAP_S * self.rate), np.float32)
        parts = []
        for sentence, lang in plan(text, spoken):
            wav = self.synth(sentence, lang)
            if len(wav):
                parts += [wav, gap]
        if not parts:
            return b""
        return pcm16(resample(np.concatenate(parts[:-1]), self.rate, RATE))


class SpeakError(RuntimeError):
    pass


def problem(spec: str) -> str | None:
    """Why spoken replies cannot run with this voice, or None."""
    from . import local_speech

    if spec not in local_speech.VOICES:
        return f"unknown voice {spec!r}: use {SPEC}"
    if not local_speech.python_supported():
        return local_speech.UNSUPPORTED
    if not local_speech.runtime_available():
        return local_speech.NO_RUNTIME
    if not local_speech.installed(spec):
        return f"The voice {spec} is not downloaded. Run: freefall speech-model install {spec}"
    return None


_loaded: dict[tuple[str, str], Supertonic] = {}


def load(spec: str = SPEC, voice: str = VOICE) -> Supertonic:
    """One copy per voice for the brain's lifetime (about 0.5 GB of weights)."""
    from . import local_speech

    if why := problem(spec):
        raise SpeakError(why)
    key = (spec, voice)
    if key not in _loaded:
        _loaded[key] = Supertonic(local_speech.model_dir(spec), voice)
    return _loaded[key]


class Speaker:
    """Speaks a session's say lines in order, one at a time, off the event loop.

    `send(pcm)` sends one voice_out frame. `hush()` drops what is queued and
    stops the line being sent (a new request or a stop): the client is told
    nothing extra, it just gets no more audio for the old reply."""

    def __init__(self, voice: Supertonic, send: Callable[[bytes], Awaitable[None]], spoken: str = ""):
        self.voice = voice
        self.send = send
        self.spoken = spoken
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._task: asyncio.Task | None = None
        self._generation = 0

    def say(self, text: str) -> None:
        if not text or not text.strip():
            return
        self._queue.put_nowait(text)
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run())

    def hush(self) -> None:
        self._generation += 1
        while not self._queue.empty():
            self._queue.get_nowait()

    async def _run(self) -> None:
        step = int(CHUNK_S * RATE) * 2
        while not self._queue.empty():
            text = self._queue.get_nowait()
            generation = self._generation
            try:
                pcm = await asyncio.to_thread(self.voice.speak, text, self.spoken)
            except Exception as exc:  # a voice error never ends the session
                print(f"spoken reply skipped: {type(exc).__name__}", file=sys.stderr, flush=True)
                continue
            for i in range(0, len(pcm), step):
                if generation != self._generation:
                    break
                await self.send(pcm[i : i + step])

    async def close(self) -> None:
        self.hush()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
