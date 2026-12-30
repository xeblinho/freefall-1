"""Claude plan provider: plans through the user's own Claude Code CLI.

`claude-code:<model>` (`claude-code:sonnet`, `claude-code:haiku`,
`claude-code:opus` or a full model id; `claude-code:` alone is the CLI's
default model) runs the `claude` command the user installed and signed in
with (`claude`, then /login), once per planner turn, in print mode with
stream-json in and out. People with a Claude plan (Pro, Max) can then run
Freefall without an API key, as `chatgpt:` does for a ChatGPT plan.

What Freefall does and does not do here:

- It finds `claude` in the usual install folders, then absolute PATH folders,
  or takes an absolute `FREEFALL_CLAUDE_BIN`. The file and its folder must be
  owned by root or the user and not writable by others (the same check as
  for Codex). It never installs, updates or downloads it.
- It never reads, copies or forwards the user's Claude credentials. The CLI
  signs in by itself. ANTHROPIC_API_KEY and every other key are left out of
  its environment, so the plan is used, never a key by accident.
- Claude runs with no tools at all (`--tools ""`), no MCP server
  (`--strict-mcp-config` with an empty config), no settings, hooks, skills
  or slash commands (`--setting-sources ""`, `--disable-slash-commands`),
  no saved session (`--no-session-persistence`), in an empty folder. The
  init line must report no tools and no MCP server, or the turn stops.
- It writes command lines as text; they go through the same LineParser,
  safety gate and mode (dry-run, background, drive) as every other planner.

Each `stream()` is one process with one user message: the system prompt
(from a file in the empty folder), earlier turns folded into that message
as text, then the screen frames as images and the latest text. Each turn
costs one start of the CLI (about 1 s) on top of the model's own time, and
counts against the plan's usage limits like any Claude Code message.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import AsyncIterator, Sequence

from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec
from .chatgpt import executable_refusal, kill_tree

# Environment the CLI keeps: where it finds its own login and config, the
# locale, proxies and certificates. Never a key.
_KEEP_ENV = (
    "HOME",
    "USER",
    "LOGNAME",
    "PATH",
    "LANG",
    "TERM",
    "TMPDIR",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_CACHE_HOME",
    "XDG_STATE_HOME",
    "XDG_RUNTIME_DIR",
    "CLAUDE_CONFIG_DIR",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "NODE_EXTRA_CA_CERTS",
    "HTTPS_PROXY",
    "https_proxy",
    "HTTP_PROXY",
    "http_proxy",
    "NO_PROXY",
    "no_proxy",
)
TURN_TIMEOUT_S = 180.0
SIGN_IN = "Sign in once: run `claude` in a terminal and use /login (a Claude Pro or Max plan)."


def child_env(env: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ if env is None else env
    out = {k: v for k, v in env.items() if k in _KEEP_ENV or k.startswith("LC_")}
    out["DISABLE_AUTOUPDATER"] = "1"  # never updates itself from a Freefall turn
    out["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    return out


def _candidates(home: Path, env: dict[str, str]) -> list[str]:
    found = [
        str(home / ".local/bin/claude"),
        str(home / ".claude/local/claude"),
        "/usr/local/bin/claude",
        "/usr/bin/claude",
    ]
    for d in env.get("PATH", "").split(os.pathsep):
        if d and os.path.isabs(d):  # never relative or current-folder entries
            found.append(os.path.join(d, "claude"))
    return found


def find_claude(env: dict[str, str] | None = None, home: Path | None = None) -> tuple[str | None, str]:
    """(path, "") for a trusted `claude`, else (None, why)."""
    env = os.environ if env is None else env
    explicit = env.get("FREEFALL_CLAUDE_BIN", "").strip()
    if explicit:
        why = executable_refusal(explicit)
        return (None, f"FREEFALL_CLAUDE_BIN: {why}") if why else (explicit, "")
    refusals = []
    for c in _candidates(home or Path.home(), env):
        if not os.path.exists(c):
            continue
        why = executable_refusal(c)
        if why is None:
            return c, ""
        refusals.append(why)
    if refusals:
        return None, f"claude was found but refused: {refusals[0]}"
    return (
        None,
        "The Claude Code CLI (claude) is not installed. Install it from https://claude.com/claude-code, then: "
        + SIGN_IN,
    )


def fold(messages: list[Message]) -> tuple[str, str]:
    """(system prompt, user text): the CLI takes one user message, so earlier
    turns are folded into it, labelled, oldest first."""
    system = "\n\n".join(m.content for m in messages if m.role == "system")
    convo = [m for m in messages if m.role != "system"]
    if not convo:
        return system, ""
    *earlier, last = convo
    if last.role != "user":
        earlier, last = convo, Message("user", "")
    parts = []
    if earlier:
        lines = [f"[{'you' if m.role == 'assistant' else 'user'}]\n{m.content}" for m in earlier]
        parts.append("Earlier in this conversation:\n\n" + "\n\n".join(lines) + "\n\nNow:")
    parts.append(last.content)
    return system, "\n\n".join(p for p in parts if p)


def user_line(text: str, images: Sequence[Frame]) -> str:
    content = [{"type": "image", "source": {"type": "base64", "media_type": f.mime, "data": f.b64()}} for f in images]
    content.append({"type": "text", "text": text or "(no text)"})
    return json.dumps({"type": "user", "message": {"role": "user", "content": content}})


def argv(claude: str, model: str, system_file: str) -> list[str]:
    args = [
        claude,
        "-p",
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--verbose",
        "--include-partial-messages",
        "--system-prompt-file",
        system_file,
        "--tools",
        "",
        "--strict-mcp-config",
        "--mcp-config",
        '{"mcpServers":{}}',
        "--setting-sources",
        "",
        "--disable-slash-commands",
        "--no-session-persistence",
    ]
    if model:
        args += ["--model", model]
    return args


class ClaudeCodeProvider:
    planner_tools = False
    supports_images = True
    supports_audio_in = False

    def __init__(self, model: str = "", config=None):
        self.model = model
        self.name = f"claude-code:{model}" if model else "claude-code:"
        self.timing = StreamTiming()

    async def warm(self) -> None:
        return None

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        claude, why = find_claude()
        if claude is None:
            raise ProviderError(why)
        self.timing = StreamTiming()
        system, text = fold(messages)
        with tempfile.TemporaryDirectory(prefix="freefall-claude-") as folder:
            system_file = os.path.join(folder, ".system-prompt")
            with open(system_file, "w", encoding="utf-8") as f:
                f.write(system or "You write Freefall command lines.")
            proc = await asyncio.create_subprocess_exec(
                *argv(claude, self.model, system_file),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=folder,
                env=child_env(),
                limit=16 * 1024 * 1024,
                start_new_session=sys.platform != "win32",
            )
            try:
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write((user_line(text, images) + "\n").encode())
                await proc.stdin.drain()
                proc.stdin.close()
                self.timing.mark_headers()
                async for delta in self._read(proc):
                    yield delta
            finally:
                if proc.returncode is None:
                    kill_tree(proc)
                    await proc.wait()

    async def _read(self, proc) -> AsyncIterator[str]:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + TURN_TIMEOUT_S
        result = None
        while True:
            left = deadline - loop.time()
            if left <= 0:
                raise ProviderError(f"Claude Code did not answer within {TURN_TIMEOUT_S:.0f} s")
            try:
                async with asyncio.timeout(left):
                    raw = await proc.stdout.readline()
            except TimeoutError:
                raise ProviderError(f"Claude Code did not answer within {TURN_TIMEOUT_S:.0f} s") from None
            if not raw:
                break
            try:
                msg = json.loads(raw)
            except ValueError:
                continue  # not a protocol line
            kind = msg.get("type")
            if kind == "system" and msg.get("subtype") == "init":
                if msg.get("tools") or msg.get("mcp_servers"):
                    # Fail closed: the lockdown flags did not hold.
                    raise ProviderError("Claude Code started with tools or MCP servers on; Freefall stopped the turn")
            elif kind == "stream_event":
                ev = msg.get("event") or {}
                delta = ev.get("delta") or {}
                if ev.get("type") == "content_block_delta" and delta.get("type") == "text_delta":
                    text = delta.get("text")
                    if isinstance(text, str) and text:
                        self.timing.mark_token()
                        yield text
                elif ev.get("type") == "message_start":
                    usage = (ev.get("message") or {}).get("usage") or {}
                    self.timing.input_tokens = usage.get("input_tokens")
                    self.timing.cached_tokens = usage.get("cache_read_input_tokens")
                elif ev.get("type") == "message_delta":
                    self.timing.output_tokens = (ev.get("usage") or {}).get("output_tokens")
                    if (ev.get("delta") or {}).get("stop_reason") == "max_tokens":
                        self.timing.truncated = True
            elif kind == "result":
                result = msg
                break
        self.timing.mark_done()
        if result is None:
            await proc.wait()
            tail = (await proc.stderr.read()).decode(errors="replace").strip().splitlines()[-1:] if proc.stderr else []
            hint = f": {tail[0][:200]}" if tail else ""
            raise ProviderError(f"Claude Code stopped without an answer (exit {proc.returncode}){hint}")
        if result.get("is_error"):
            said = str(result.get("result") or result.get("subtype") or "error")[:300]
            low = said.lower()
            if "login" in low or "auth" in low or "api key" in low:
                raise ProviderError(f"Claude Code is not signed in. {SIGN_IN}")
            status = 429 if ("limit" in low or "overloaded" in low) else None
            raise ProviderError(f"Claude Code error: {said}", status=status)


def create(model: str, config) -> ClaudeCodeProvider:
    return ClaudeCodeProvider(model, config)


def available() -> bool:
    return find_claude()[0] is not None
