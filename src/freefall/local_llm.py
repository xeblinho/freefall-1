"""Planner models on this computer: find GGUF files, pick one, run llama-server.

`freefall local list` shows the models found; `freefall serve --local-model
NAME` starts llama-server for it on 127.0.0.1 (with the vision projector
that sits beside it, if any), waits until it answers, and plans with it
through `openai-compatible:`. The server is the brain's own child: it stops
with the brain. Nothing is downloaded and no hosted service is called.

Folders searched, in order: FREEFALL_LLM_DIRS (separated by ':'),
~/.freefall/llm, ~/.local/share/freefall/models and every folder below
~/.local/share/freefall (where an earlier Freefall kept its models).

A model split into parts (`-00001-of-00002.gguf`) is one model; the first
part is the one llama-server opens. A file whose name starts with `mmproj`
is a vision projector, never a model. Speech models (transcribe, whisper,
parakeet) are not planners and are left out.
"""

from __future__ import annotations

import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

_PART = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.I)
_NOT_PLANNERS = re.compile(r"transcribe|whisper|parakeet|canary|tts|embed|rerank", re.I)
# Mixture-of-experts names: "35B-A3B" (35 B in all, 3 B active).
_MOE = re.compile(r"\d+(?:\.\d+)?B-A\d+(?:\.\d+)?B", re.I)
# Qwen4 is newer than some packaged llama.cpp builds; Ollama ships a newer one.
NEWER_SERVER = "/usr/lib/ollama/llama-server"
READY_TIMEOUT_S = 300.0


class LocalModelError(RuntimeError):
    pass


@dataclass(frozen=True)
class LocalLLM:
    name: str  # what --local-model takes: the file name without parts and .gguf
    path: Path  # the file llama-server opens (first part)
    size: int  # bytes, all parts
    mmproj: Path | None  # vision projector beside it

    @property
    def vision(self) -> bool:
        return self.mmproj is not None

    @property
    def moe(self) -> bool:
        return bool(_MOE.search(self.name))

    @property
    def gb(self) -> float:
        return self.size / 1e9


def folders(env: dict[str, str] | None = None, home: Path | None = None) -> list[Path]:
    env = os.environ if env is None else env
    home = home or Path.home()
    out = [Path(p).expanduser() for p in env.get("FREEFALL_LLM_DIRS", "").split(":") if p.strip()]
    out += [home / ".freefall/llm", home / ".local/share/freefall/models"]
    base = home / ".local/share/freefall"
    if base.is_dir():
        out += sorted(p for p in base.iterdir() if p.is_dir())
    seen, unique = set(), []
    for f in out:
        key = f.resolve() if f.exists() else f
        if key not in seen:
            seen.add(key)
            unique.append(f)
    return unique


_SIZE = re.compile(r"\d+(?:\.\d+)?b", re.I)


def _family(name: str) -> str | None:
    """'Qwen_Qwen3.5-9B-IQ3_XXS' -> 'qwen3.5-9b'; None when the name has no size."""
    low = name.lower().removeprefix("mmproj").strip("-_")
    low = re.sub(r"^[a-z0-9]+_", "", low)  # a publisher prefix ("Qwen_", "unsloth_")
    m = _SIZE.search(low)
    return low[: m.end()] if m else None


def _projectors(folder: Path, names: list[str]) -> dict[str, Path]:
    """Model name -> its vision projector in `folder`. A projector named after
    a model's family and size is that model's; a generic one (mmproj-F16)
    goes to the one model of the folder that has none yet, if only one."""
    found = sorted(folder.glob("mmproj*.gguf"))
    out: dict[str, Path] = {}
    generic = []
    for p in found:
        fam = _family(p.stem)
        owners = [n for n in names if fam and _family(n) == fam]
        if fam and len(owners) == 1:
            out[owners[0]] = p
        elif not fam:
            generic.append(p)
    left = [n for n in names if n not in out]
    if len(generic) == 1 and len(left) == 1:
        out[left[0]] = generic[0]
    return out


def scan(env: dict[str, str] | None = None, home: Path | None = None) -> list[LocalLLM]:
    models: dict[str, LocalLLM] = {}
    for folder in folders(env, home):
        if not folder.is_dir():
            continue
        files = sorted(p for p in folder.glob("*.gguf") if p.is_file() and not p.name.lower().startswith("mmproj"))
        groups: dict[str, list[Path]] = {}
        for p in files:
            if _NOT_PLANNERS.search(p.name):
                continue
            m = _PART.search(p.name)
            name = p.name[: m.start()] if m else p.name[: -len(".gguf")]
            groups.setdefault(name, []).append(p)
        projectors = _projectors(folder, list(groups))
        for name, parts in groups.items():
            if name in models:
                continue  # an earlier folder wins
            parts.sort()
            models[name] = LocalLLM(name, parts[0], sum(p.stat().st_size for p in parts), projectors.get(name))
    return sorted(models.values(), key=lambda m: m.size)


def find(name: str, models: list[LocalLLM] | None = None) -> LocalLLM:
    """By exact name, else the one model whose name contains `name` (any case)."""
    models = scan() if models is None else models
    for m in models:
        if m.name == name or str(m.path) == name:
            return m
    hits = [m for m in models if name.lower() in m.name.lower()]
    if len(hits) == 1:
        return hits[0]
    names = ", ".join(m.name for m in (hits or models)) or "none found (freefall local list)"
    what = "matches several models" if hits else "matches no model"
    raise LocalModelError(f"--local-model {name!r} {what}: {names}")


def gpu_memory_mb() -> int | None:
    """Total memory of the first NVIDIA GPU, or None (no nvidia-smi)."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.run(
            [smi, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout
        return int(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def ram_available_mb() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except OSError:
        pass
    return None


def fit_note(m: LocalLLM, vram_mb: int | None, ram_mb: int | None) -> str:
    """How the model will run here, in a few words."""
    need = m.size / 2**20 + (m.mmproj.stat().st_size / 2**20 if m.mmproj else 0)
    if vram_mb and need < vram_mb * 0.85:
        return "fits the GPU"
    if m.moe:
        where = "experts in RAM, the rest on the GPU" if vram_mb else "on the CPU"
        if ram_mb is not None and need > ram_mb + (vram_mb or 0):
            return f"{where}; needs about {need / 1024:.0f} GB, {ram_mb / 1024:.0f} GB RAM free now: close other apps"
        return f"{where}: slower to start answering"
    return "part on the GPU, part on the CPU: slow" if vram_mb else "on the CPU: slow"


def server_binary(m: LocalLLM, env: dict[str, str] | None = None) -> str:
    env = os.environ if env is None else env
    if explicit := env.get("FREEFALL_LLAMA_SERVER", "").strip():
        return explicit
    if "qwen4" in m.name.lower() and os.access(NEWER_SERVER, os.X_OK):
        return NEWER_SERVER
    found = shutil.which("llama-server", path=env.get("PATH"))
    if found:
        return found
    if os.access(NEWER_SERVER, os.X_OK):
        return NEWER_SERVER
    raise LocalModelError("llama-server is not installed (Arch: pacman -S llama.cpp, or the AUR llama.cpp-cuda)")


def server_env(binary: str, env: dict[str, str] | None = None) -> dict[str, str]:
    """Ollama's build loads its CUDA backend from Ollama's own folder."""
    env = dict(os.environ if env is None else env)
    if binary == NEWER_SERVER:
        cuda = "/usr/lib/ollama/cuda_v13"
        env["LD_LIBRARY_PATH"] = f"/usr/lib/ollama:{cuda}" + (
            f":{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else ""
        )
        if os.path.exists(f"{cuda}/libggml-cuda.so"):
            env.setdefault("GGML_BACKEND_PATH", f"{cuda}/libggml-cuda.so")
    return env


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def server_argv(binary: str, m: LocalLLM, port: int, ctx: int = 16384, spare_vram_mb: int = 512) -> list[str]:
    args = [binary, "-m", str(m.path)]
    if m.mmproj:
        args += ["--mmproj", str(m.mmproj)]
    args += [
        "--host",
        "127.0.0.1",  # loopback only: nothing else on the network reaches it
        "--port",
        str(port),
        "-a",
        m.name,
        "-c",
        str(ctx),
        "-np",
        "1",
        "-fa",
        "on",
        "--fit-target",
        str(spare_vram_mb),  # llama.cpp puts as much as fits on the GPU, MoE experts in RAM first
        "--jinja",
        "--reasoning",
        "off",  # a planner turn writes command lines; thinking only delays them
        "--no-webui",
    ]
    return args


class LocalServer:
    """One llama-server for one model, owned by the brain."""

    def __init__(self, model: LocalLLM, *, port: int | None = None, ctx: int = 16384, log: Path | None = None):
        self.model = model
        self.port = port or free_port()
        self.ctx = ctx
        self.log = log or Path.home() / ".freefall" / "llama-server.log"
        self.proc: subprocess.Popen | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def start(self, progress=lambda line: None) -> None:
        binary = server_binary(self.model)
        argv = server_argv(binary, self.model, self.port, self.ctx)
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log, "ab") as log:
            self.proc = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=server_env(binary),
                start_new_session=sys.platform != "win32",
            )
        progress(f"local model: starting {self.model.name} ({self.model.gb:.1f} GB) with {binary}")
        deadline = time.monotonic() + READY_TIMEOUT_S
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise LocalModelError(f"llama-server stopped (exit {self.proc.returncode}); see {self.log}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        progress(f"local model: {self.model.name} ready on 127.0.0.1:{self.port}")
                        return
            except OSError:
                pass
            time.sleep(0.5)
        self.stop()
        raise LocalModelError(f"llama-server did not get ready in {READY_TIMEOUT_S:.0f} s; see {self.log}")

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.proc = None
