"""claude-code: plans through the user's Claude Code CLI (providers/claude_code.py).

A fake `claude` script stands in for the CLI: no network, no plan used."""

from __future__ import annotations

import asyncio
import json
import os
import stat
from pathlib import Path

import pytest

from freefall.providers import ProviderError, get_provider, spec_problem
from freefall.providers import claude_code as cc
from freefall.providers.base import Message

INIT = {"type": "system", "subtype": "init", "tools": [], "mcp_servers": [], "apiKeySource": "none"}


def delta(text):
    return {
        "type": "stream_event",
        "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": text}},
    }


def fake_claude(tmp_path: Path, lines: list[dict], exit_code: int = 0) -> Path:
    """A `claude` that records its argv, env and stdin, then prints `lines`."""
    folder = tmp_path / "bin"
    folder.mkdir(mode=0o755)
    record = tmp_path / "record.json"
    out = "\n".join(json.dumps(x) for x in lines)
    script = folder / "claude"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "stdin = sys.stdin.read()\n"
        "prompt = ''\n"
        "if '--system-prompt-file' in sys.argv:\n"
        "    prompt = open(sys.argv[sys.argv.index('--system-prompt-file') + 1]).read()\n"
        f"json.dump({{'argv': sys.argv[1:], 'env': dict(os.environ), 'stdin': stdin, 'cwd': os.getcwd(),"
        f" 'cwd_files': sorted(os.listdir('.')), 'system': prompt}}, open({str(record)!r}, 'w'))\n"
        f"sys.stdout.write({out!r} + '\\n')\n"
        f"sys.exit({exit_code})\n"
    )
    script.chmod(0o755)
    return script


def run(provider, messages, images=()):
    async def go():
        return "".join([d async for d in provider.stream(messages, images=images)])

    return asyncio.run(go())


@pytest.fixture
def claude(tmp_path, monkeypatch):
    def make(lines, exit_code=0):
        script = fake_claude(tmp_path, lines, exit_code)
        monkeypatch.setenv("FREEFALL_CLAUDE_BIN", str(script))
        return tmp_path / "record.json"

    return make


def test_spec_needs_no_model_and_no_key():
    assert spec_problem("claude-code:") is None
    assert spec_problem("claude-code:sonnet") is None
    from freefall.cli import _key_vendors

    assert list(_key_vendors("claude-code:sonnet")) == []
    assert get_provider("claude-code:haiku").name == "claude-code:haiku"


def test_a_turn_streams_text_with_every_tool_and_key_kept_out(claude, monkeypatch):
    record = claude([INIT, delta('say "Gotowe."\n'), delta('done "ok"'), {"type": "result", "is_error": False}])
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-should-never-pass")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-never")
    p = get_provider("claude-code:sonnet")
    out = run(
        p,
        [
            Message("system", "SYSTEM RULES"),
            Message("user", "first"),
            Message("assistant", 'say "hi"'),
            Message("user", "otwórz Firefoxa"),
        ],
    )
    assert out == 'say "Gotowe."\ndone "ok"'
    rec = json.loads(record.read_text())
    argv = rec["argv"]
    # Locked down: no tools, no MCP, no settings, no saved session, the plan's own login.
    for flag in ("-p", "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence"):
        assert flag in argv
    assert argv[argv.index("--tools") + 1] == ""
    assert argv[argv.index("--setting-sources") + 1] == ""
    assert json.loads(argv[argv.index("--mcp-config") + 1]) == {"mcpServers": {}}
    assert argv[argv.index("--model") + 1] == "sonnet"
    assert "--bare" not in argv
    assert "ANTHROPIC_API_KEY" not in rec["env"] and "OPENAI_API_KEY" not in rec["env"]
    assert rec["env"]["DISABLE_AUTOUPDATER"] == "1"
    # An empty folder of its own, holding only the system prompt.
    assert rec["cwd_files"] == [".system-prompt"] and rec["system"] == "SYSTEM RULES"
    assert not os.path.exists(rec["cwd"])  # removed after the turn
    # Earlier turns folded into the one user message, the latest last.
    msg = json.loads(rec["stdin"])
    text = msg["message"]["content"][-1]["text"]
    assert text.index("first") < text.index('say "hi"') < text.index("otwórz Firefoxa")
    assert text.endswith("otwórz Firefoxa")


def test_images_go_before_the_text(claude):
    from freefall.providers.base import Frame

    record = claude([INIT, delta("done"), {"type": "result", "is_error": False}])
    frame = Frame(jpeg=b"\xff\xd8jpeg", width=2, height=2, t=0.0)
    run(get_provider("claude-code:"), [Message("user", "co widzisz?")], images=[frame])
    content = json.loads(json.loads(record.read_text())["stdin"])["message"]["content"]
    assert [c["type"] for c in content] == ["image", "text"]
    assert content[0]["source"]["type"] == "base64"
    assert "--model" not in json.loads(record.read_text())["argv"]  # claude-code: = the CLI's default


def test_tools_or_mcp_reported_on_start_stop_the_turn(claude):
    claude([{**INIT, "tools": ["Bash"]}, delta("click 1 1"), {"type": "result", "is_error": False}])
    with pytest.raises(ProviderError, match="tools or MCP"):
        run(get_provider("claude-code:haiku"), [Message("user", "x")])


@pytest.mark.parametrize(
    ("result", "match"),
    [
        ("Not logged in · Please run /login", "not signed in"),
        ("Claude usage limit reached", "usage limit"),
    ],
)
def test_errors_say_what_to_do(claude, result, match):
    claude([INIT, {"type": "result", "is_error": True, "result": result}])
    with pytest.raises(ProviderError, match=match) as err:
        run(get_provider("claude-code:haiku"), [Message("user", "x")])
    if "limit" in result:
        assert err.value.status == 429  # a blip: retried once, as for an API 429


def test_a_cli_that_exits_without_a_result_is_an_error(claude):
    claude([INIT], exit_code=1)
    with pytest.raises(ProviderError, match="without an answer"):
        run(get_provider("claude-code:haiku"), [Message("user", "x")])


def test_an_untrusted_binary_is_refused(tmp_path, monkeypatch):
    script = fake_claude(tmp_path, [])
    script.chmod(script.stat().st_mode | stat.S_IWOTH)  # anyone could replace it
    monkeypatch.setenv("FREEFALL_CLAUDE_BIN", str(script))
    path, why = cc.find_claude()
    assert path is None and "FREEFALL_CLAUDE_BIN" in why


def test_named_as_anthropic_in_consent_and_billed_as_a_plan():
    from freefall.activity import PLAN_VENDORS
    from freefall.consent import _VENDOR_LABELS

    assert _VENDOR_LABELS["claude-code"] == "Anthropic"
    assert "claude-code" in PLAN_VENDORS
