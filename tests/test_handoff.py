"""Claude handoff (handoff.py, Session.after_local/answers_claude/offer_first)
and local planner models (local_llm.py, egress.local_only_problems).

A fake `claude` script stands in for the CLI and empty files stand in for
GGUF models: no network, no plan used, no model loaded."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from freefall import handoff, local_llm
from freefall.config import Config
from freefall.safety.egress import local_only_problems
from freefall.server.session import Session

from test_claude_code import fake_claude

# ------------------------------------------------------------------ words


@pytest.mark.parametrize(
    "text, task",
    [
        ("zapytaj Claude jak zrobić gwint w FreeCAD", "jak zrobić gwint w FreeCAD"),
        ("Claude, co to jest PID?", "co to jest PID?"),
        ("Ask Claude to explain this error", "explain this error"),
        ("Zapytaj Claude’a o to", ""),
        ("zapytaj Claude", ""),
        ("Otwórz Firefoxa", None),
        ("Claudia, open it", None),
        ("open cloud settings", None),
    ],
)
def test_direct_requests_for_claude(text, task):
    assert handoff.direct(text) == task


def test_yes_and_no_in_polish_and_english():
    assert handoff.answer("Tak.") is True and handoff.answer("yes") is True
    assert handoff.answer("Nie, dzięki.") is False and handoff.answer("not now") is False
    assert handoff.answer("nie wiem, co robić") is None


@pytest.mark.parametrize(
    "text, big",
    [
        ("Napisz mi skrypt w Pythonie, który zmienia nazwy zdjęć", True),
        ("write a python script to rename files", True),
        ("porównaj ceny dysków SSD", True),
        ("Otwórz Firefoxa", False),
        ("Kliknij Zapisz", False),
        ("zrób mi kawę", False),
    ],
)
def test_requests_that_look_big(text, big):
    assert handoff.looks_big(text) is big


def test_the_planners_handoff_line():
    assert handoff.is_mark("HANDOFF: pisanie skryptu") and handoff.is_mark('"handoff: x"')
    assert handoff.reason("HANDOFF: pisanie skryptu") == "pisanie skryptu"
    assert all(handoff.maybe_mark(p) for p in ("H", "HAND", "HANDOFF:", "HANDOFF: pis"))
    assert not handoff.maybe_mark("Gotowe") and not handoff.maybe_mark("")


def test_only_the_start_of_a_long_answer_is_spoken():
    answer = "Napisałem skrypt. Zapisz go jako **a.py**.\n\n```python\nprint(1)\n```"
    assert handoff.spoken_part(answer) == "Napisałem skrypt. Zapisz go jako a.py."
    assert len(handoff.spoken_part("Zdanie. " * 200)) <= 401


# ------------------------------------------------------------------ worker


def test_worker_runs_read_only_with_no_settings_mcp_or_session():
    argv = handoff.worker_argv("/usr/bin/claude", "sonnet", "/tmp/p.md")
    assert argv[argv.index("--tools") + 1] == "Read,Grep,Glob,WebSearch,WebFetch"
    assert argv[argv.index("--permission-mode") + 1] == "dontAsk"
    assert argv[argv.index("--setting-sources") + 1] == ""
    assert "--strict-mcp-config" in argv and "--no-session-persistence" in argv
    assert not any("bypass" in a.lower() or a == "--bare" for a in argv)
    denied = argv[argv.index("--disallowedTools") + 1].split(",")
    assert {"Bash", "Edit", "Write"} <= set(denied)
    settings = json.loads(argv[argv.index("--settings") + 1])
    assert "Read(**/.env)" in settings["permissions"]["deny"]


INIT = {
    "type": "system",
    "subtype": "init",
    "tools": ["Read", "Grep", "Glob"],
    "mcp_servers": [],
    "permissionMode": "dontAsk",
}


def run_worker(tmp_path, monkeypatch, lines, image=None):
    script = fake_claude(tmp_path, lines)
    monkeypatch.setenv("FREEFALL_CLAUDE_BIN", str(script))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-should-never-pass")
    worker = handoff.ClaudeWorker("haiku", "", "Polish")
    offer = handoff.Offer("Napisz skrypt", "za dużo kroków", "pl")
    result = asyncio.run(worker.run(offer, image))
    return result, json.loads((tmp_path / "record.json").read_text())


def test_worker_returns_the_answer_and_sends_task_note_and_screen(tmp_path, monkeypatch):
    result, rec = run_worker(
        tmp_path, monkeypatch, [INIT, {"type": "result", "is_error": False, "result": "Gotowe."}], b"\xff\xd8jpeg"
    )
    assert result == "Gotowe."
    assert "ANTHROPIC_API_KEY" not in rec["env"]
    assert rec["cwd_files"] == []  # an empty folder unless the user names one
    content = json.loads(rec["stdin"])["message"]["content"]
    assert content[0]["type"] == "image"
    assert "Napisz skrypt" in content[1]["text"] and "za dużo kroków" in content[1]["text"]
    assert "--model" in rec["argv"] and rec["argv"][rec["argv"].index("--model") + 1] == "haiku"


def test_worker_fails_closed_on_any_tool_but_the_read_tools(tmp_path, monkeypatch):
    lines = [{**INIT, "tools": ["Read", "Bash"]}, {"type": "result", "is_error": False, "result": "x"}]
    with pytest.raises(handoff.HandoffError, match="more than read tools"):
        run_worker(tmp_path, monkeypatch, lines)


def test_worker_names_a_missing_login(tmp_path, monkeypatch):
    lines = [INIT, {"type": "result", "is_error": True, "result": "Invalid API key · Please run /login"}]
    with pytest.raises(handoff.HandoffError, match="not signed in"):
        run_worker(tmp_path, monkeypatch, lines)


# ------------------------------------------------------------------ session


class FakeTasks:
    def __init__(self):
        self.items, self.notes, self.finished = [], {}, []

    def add(self, title):
        t = SimpleNamespace(id=len(self.items) + 1, title=title)
        self.items.append(t)
        return t

    def note(self, text, tid):
        self.notes[tid] = text

    def done(self, tid):
        self.finished.append(tid)


def session(claude="ask", provider="openai-compatible:qwen", language="pl"):
    s = Session.__new__(Session)
    s.cfg = Config(provider=provider, decider="local", stt="off", stt_language=language, claude=claude)
    s.cfg.base_urls = {**s.cfg.base_urls, "openai-compatible": "http://127.0.0.1:9/v1"}
    s.tasks, s.user_tasks, s.stopped = FakeTasks(), set(), set()
    s.claude_offer = s.claude_last = s.claude_job = s.handoff_reason = None
    s.stopping = s.closing = False
    s.speaker = s.ws = None
    s.said, s.started, s.handed = [], [], []

    async def emit(kind, **data):
        if kind == "say":
            s.said.append(data["text"])

    async def publish(*a):
        pass

    async def start(text, **kw):
        s.started.append(text)

    async def start_claude(job):
        s.handed.append(job)

    s.emit, s.publish_tasks, s.start, s.start_claude = emit, publish, start, start_claude
    s.planning_busy = lambda: False
    return s


def brain(spec="openai-compatible:qwen"):
    return SimpleNamespace(provider=SimpleNamespace(name=spec))


def user_task(s, title):
    t = s.tasks.add(title)
    s.user_tasks.add(t.id)
    return t


def test_the_handoff_line_is_never_shown_or_spoken():
    s = session()
    s.emit = Session.emit.__get__(s)  # the real one: it swallows the line
    asyncio.run(s.emit("say", text="HANDOFF: pisanie skryptu"))
    assert s.handoff_reason == "pisanie skryptu"


def test_a_handoff_asks_first_and_a_yes_hands_it_over():
    s = session()
    t = user_task(s, "napisz program")
    s.handoff_reason = "pisanie kodu"
    asyncio.run(s.after_local(t, SimpleNamespace(status="asked"), brain()))
    assert s.said == ["To dla mnie za dużo (pisanie kodu). Przekazać to Claude? Powiedz tak albo nie."]
    assert s.handed == []  # nothing goes to Claude before the yes
    assert asyncio.run(s.answers_claude("Tak.")) is True
    assert [o.task for o in s.handed] == ["napisz program"] and s.claude_offer is None


def test_a_no_closes_the_offer_and_a_new_request_is_not_an_answer():
    s = session()
    s.claude_offer = handoff.Offer("x", "", "pl")
    assert asyncio.run(s.answers_claude("nie")) is True
    assert s.handed == [] and s.said[-1] == "Dobrze, nie przekazuję."
    s.claude_offer = handoff.Offer("x", "", "pl")
    assert asyncio.run(s.answers_claude("Otwórz Firefoxa")) is False
    assert s.claude_offer is None and s.handed == []


def test_a_failed_local_task_offers_claude_too():
    s = session()
    t = user_task(s, "ustaw coś")
    asyncio.run(s.after_local(t, SimpleNamespace(status="failed", error="stuck", summary=""), brain()))
    assert s.said == ["Nie dałem rady. Przekazać to Claude? Powiedz tak albo nie."]


def test_on_request_only_names_claude_and_waits():
    s = session(claude="on-request")
    t = user_task(s, "napisz program")
    s.handoff_reason = "pisanie kodu"
    asyncio.run(s.after_local(t, SimpleNamespace(status="asked"), brain()))
    assert s.claude_offer is None and "zapytaj Claude" in s.said[0]
    assert asyncio.run(s.answers_claude("tak")) is False  # no offer was open
    assert asyncio.run(s.answers_claude("zapytaj Claude o to")) is True
    assert [o.task for o in s.handed] == ["napisz program"]


def test_off_never_hands_over():
    s = session(claude="off")
    assert asyncio.run(s.answers_claude("zapytaj Claude jak to zrobić")) is True
    assert s.handed == [] and "wyłączony" in s.said[-1]
    assert asyncio.run(s.offer_first("napisz skrypt w Pythonie")) is False


def test_a_big_request_is_offered_before_the_local_model_and_no_runs_it_locally():
    s = session()
    assert asyncio.run(s.offer_first("Napisz skrypt w Pythonie do zdjęć")) is True
    assert s.started == [] and "większe zadanie" in s.said[-1]
    assert asyncio.run(s.answers_claude("nie")) is True
    assert s.started == ["Napisz skrypt w Pythonie do zdjęć"] and s.handed == []


def test_a_hosted_planner_gets_no_offer():
    s = session(provider="openrouter:openai/gpt-6.1-terra")
    t = user_task(s, "napisz program")
    s.handoff_reason = "x"
    asyncio.run(s.after_local(t, SimpleNamespace(status="asked"), brain("openrouter:openai/gpt-6.1-terra")))
    assert s.said == [] and s.claude_offer is None


def test_a_user_stop_offers_nothing():
    s = session()
    s.stopping = True
    t = user_task(s, "x")
    asyncio.run(s.after_local(t, SimpleNamespace(status="stopped", error="", summary=""), brain()))
    assert s.said == []


# ------------------------------------------------------------------ local models


def gguf(folder: Path, name: str, size: int = 10) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / name
    p.write_bytes(b"\0" * size)
    return p


def test_scan_groups_parts_pairs_projectors_and_skips_speech_models(tmp_path):
    models = tmp_path / ".local/share/freefall/models"
    gguf(models, "Qwen3.5-4B-Q4_K_M.gguf", 4)
    gguf(models, "Qwen_Qwen3.5-9B-IQ3_XXS.gguf", 9)
    gguf(models, "mmproj-Qwen3.5-9B-Q8_0.gguf")
    gguf(models, "mmproj-F16.gguf")
    gguf(models, "cohere-transcribe-2.0-Q4_K_M.gguf")
    trial = tmp_path / ".local/share/freefall/trial-qwen4"
    gguf(trial, "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", 20)
    gguf(trial, "Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf", 15)
    gguf(trial, "mmproj-F16.gguf")
    found = {m.name: m for m in local_llm.scan(env={}, home=tmp_path)}
    assert list(found) == ["Qwen3.5-4B-Q4_K_M", "Qwen_Qwen3.5-9B-IQ3_XXS", "Qwen4-35B-A3B-UD-IQ3_XXS"]
    assert found["Qwen_Qwen3.5-9B-IQ3_XXS"].mmproj.name == "mmproj-Qwen3.5-9B-Q8_0.gguf"
    assert found["Qwen3.5-4B-Q4_K_M"].mmproj.name == "mmproj-F16.gguf"
    big = found["Qwen4-35B-A3B-UD-IQ3_XXS"]
    assert big.size == 35 and big.path.name.endswith("00001-of-00002.gguf") and big.moe and big.vision


def test_find_by_any_unique_part(tmp_path):
    models = [
        local_llm.LocalLLM("Qwen3.5-4B-Q4_K_M", tmp_path / "a", 1, None),
        local_llm.LocalLLM("Qwen_Qwen3.5-9B-IQ3_XXS", tmp_path / "b", 1, None),
    ]
    assert local_llm.find("9B", models).name == "Qwen_Qwen3.5-9B-IQ3_XXS"
    with pytest.raises(local_llm.LocalModelError, match="several"):
        local_llm.find("qwen", models)
    with pytest.raises(local_llm.LocalModelError, match="no model"):
        local_llm.find("llama", models)


def test_llama_server_listens_on_loopback_only(tmp_path):
    m = local_llm.LocalLLM("Qwen4-35B-A3B", tmp_path / "m.gguf", 1, tmp_path / "mmproj.gguf")
    argv = local_llm.server_argv("/usr/bin/llama-server", m, 4321)
    assert argv[argv.index("--host") + 1] == "127.0.0.1"
    assert argv[argv.index("--mmproj") + 1] == str(tmp_path / "mmproj.gguf")
    assert argv[argv.index("-a") + 1] == "Qwen4-35B-A3B"


def test_fit_notes():
    gb = 2**30
    small = local_llm.LocalLLM("Qwen3.5-9B", Path("x"), int(4.5 * gb), None)
    moe = local_llm.LocalLLM("Qwen4-35B-A3B", Path("y"), int(28.7 * gb), None)
    assert local_llm.fit_note(small, 6144, 12000) == "fits the GPU"
    assert "experts in RAM" in local_llm.fit_note(moe, 6144, 12000)
    assert "close other apps" in local_llm.fit_note(moe, 6144, 12000)


def test_local_only_names_every_hosted_job():
    cfg = Config(
        provider="openrouter:openai/gpt-6.1-terra", decider="openai:gpt-6-luna", stt="openai:gpt-4o-mini-transcribe"
    )
    problems = " | ".join(local_only_problems(cfg))
    assert "planner" in problems and "safety checker" in problems and "speech-to-text" in problems
    cfg = Config(provider="openai-compatible:qwen", decider="local", stt="parakeet:v3")
    cfg.base_urls = {**cfg.base_urls, "openai-compatible": "http://127.0.0.1:5000/v1"}
    assert local_only_problems(cfg) == []
    cfg.base_urls = {**cfg.base_urls, "openai-compatible": "http://192.168.1.5:5000/v1"}
    assert local_only_problems(cfg)
