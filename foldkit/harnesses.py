"""Harness-agnostic runner adapters for coding agents driving foldkit.

Supports:
  - rho-agent   (default, Anthropic/OpenAI via rho_agent SDK + bwrap sandbox)
  - claude-code (Anthropic Claude Code CLI: `claude -p ... --output-format json`)
  - codex       (OpenAI Codex CLI: `codex exec --json ...`)
  - codex-local (ChatGPT login on the Mac, dispatched by submit-practice.py)
  - gemini-cli  (Google Gemini CLI: `gemini --output-format json --yolo -p ...`)
  - custom      (arbitrary CLI template via LAUNDRY_HARNESS_CMD)
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

from .budget import SessionBudget


SUPPORTED_HARNESSES = ("rho-agent", "claude-code", "codex", "codex-local", "gemini-cli", "custom")

DEFAULT_MODELS = {
    "rho-agent": "gpt-6.2-sol",
    "claude-code": "claude-fable-5-2",
    "codex": "gpt-6.2-sol",
    "codex-local": "default",
    "gemini-cli": "gemini-4-neon",
    "custom": "gpt-6.2-sol",
}

# USD per million tokens: (input, cached_input, output) for fallback pricing
# when a CLI reports token counts without a precomputed total_cost_usd.
FALLBACK_PRICES = {
    "gpt-6.2-sol": (2.0, 0.1, 10.0),
    "gpt-6.2-astra": (8.0, 0.4, 40.0),
    "gemini-4-neon": (3.0, 0.15, 15.0),
    "gemini-2.5-pro": (1.25, 0.3125, 10.0),
    "gemini-2.5-flash": (0.15, 0.0375, 0.60),
}

PREFLIGHT = """
import glob, os, socket, sys
sys.path.insert(0, os.getcwd())
from foldkit import Robot
assert 'joints' in Robot().observe(), 'bridge gave no observation'
for path in sys.argv[1:]:
    assert not os.access(path, os.R_OK), path + ' is readable by the actor'
for entry in glob.glob('/proc/[0-9]*/cmdline'):
    if entry.split('/')[2] == str(os.getpid()):
        continue
    try:
        command = open(entry, 'rb').read()
    except OSError:
        continue
    assert b'sim-observer' not in command and b'foldkit.bridge' not in command, \\
        'the simulator or bridge process is visible to the actor'
probe = socket.socket()
probe.settimeout(3)
try:
    probe.connect(('169.254.169.254', 80))
except OSError:
    pass
else:
    raise AssertionError('the cloud metadata service is reachable by the actor')
"""


@dataclass
class HarnessResult:
    status: str
    usage: dict
    text: str


# Provider failures that no retry inside the session can fix. A session that
# ends on one of these is an aborted run, not a finished candidate.
FATAL_PROVIDER_PATTERNS = (
    "no credits remaining",
    "insufficient_quota",
    "exceeded your current quota",
    "credit balance is too low",
    "billing_not_active",
    "invalid_api_key",
    "invalid api key",
    "incorrect api key",
    "authentication_error",
    "account_deactivated",
)


def fatal_provider_error(*texts: str) -> str | None:
    """Return the first text that carries a billing or credential failure."""
    for text in texts:
        low = (text or "").lower()
        if any(pat in low for pat in FATAL_PROVIDER_PATTERNS):
            return " ".join(text.split())[:300]
    return None


def recover_rho_session(session_dir: Path) -> tuple[dict, str]:
    """Usage and last LLM error of a rho-agent session, read from its own files.

    rho-agent returns empty usage and text when a session ends in an error, but
    the session directory still holds the spend (meta.json) and the provider's
    message (trace.jsonl).
    """
    usage: dict = {}
    error = ""
    try:
        meta = json.loads((session_dir / "meta.json").read_text())
        usage = {
            "total_input_tokens": int(meta.get("input_tokens", 0) or 0),
            "total_output_tokens": int(meta.get("output_tokens", 0) or 0),
            "total_cost_usd": float(meta.get("cost_usd", 0.0) or 0.0),
        }
    except (OSError, ValueError):
        pass
    try:
        with (session_dir / "trace.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                if '"llm_error"' not in line:
                    continue
                try:
                    error = str(json.loads(line).get("error") or error)
                except ValueError:
                    continue
    except OSError:
        pass
    return usage, error


def default_model_for_harness(harness: str) -> str:
    return DEFAULT_MODELS.get(harness, "gpt-6.2-sol")


def api_key_env_name(harness: str, model: str) -> str:
    if harness == "codex-local":
        raise ValueError("codex-local requires local ChatGPT login, never an API key")
    if harness == "claude-code":
        return "ANTHROPIC_API_KEY"
    if harness == "codex":
        return "OPENAI_API_KEY"
    if harness == "gemini-cli":
        return "GEMINI_API_KEY"
    if model.startswith("claude-"):
        return "ANTHROPIC_API_KEY"
    if model.startswith("gemini-"):
        return "GEMINI_API_KEY"
    return "OPENAI_API_KEY"


def validate_harness_model_pair(harness: str, model: str) -> None:
    if harness not in SUPPORTED_HARNESSES:
        raise ValueError(f"Unsupported harness {harness!r}; expected one of {SUPPORTED_HARNESSES}")
    if harness == "rho-agent" and model.startswith("gemini-"):
        raise ValueError(
            f"Model {model!r} is not supported on harness 'rho-agent' "
            f"(Gemini requires thought_signature preservation); use --harness gemini-cli"
        )
    if harness == "claude-code" and (model.startswith("gpt-") or model.startswith("gemini-")):
        raise ValueError(f"Model {model!r} does not match harness 'claude-code'")
    if harness in ("codex", "codex-local") and (model.startswith("claude-") or model.startswith("gemini-")):
        raise ValueError(f"Model {model!r} does not match harness 'codex'")
    if harness == "gemini-cli" and (model.startswith("claude-") or model.startswith("gpt-")):
        raise ValueError(f"Model {model!r} does not match harness 'gemini-cli'")


def validate_harness_runtime(harness: str, model: str, custom_cmd: str = "") -> None:
    """Fail fast before Isaac Sim boots if harness binary/pricing/config is invalid."""
    validate_harness_model_pair(harness, model)
    if harness == "rho-agent":
        from rho_agent.client.pricing import can_price, prices_from_env
        if model in FALLBACK_PRICES:
            p_in, p_cached, p_out = FALLBACK_PRICES[model]
            os.environ.update(
                RHO_AGENT_PRICE_INPUT=str(p_in),
                RHO_AGENT_PRICE_CACHED_INPUT=str(p_cached),
                RHO_AGENT_PRICE_OUTPUT=str(p_out),
            )
        if not can_price(model, prices_from_env()):
            raise RuntimeError(f"Missing model price for cost accounting: {model}")
    elif harness == "claude-code":
        if not shutil.which("claude"):
            raise RuntimeError("claude-code harness requested but `claude` CLI is not on PATH")
    elif harness == "codex":
        if not shutil.which("codex"):
            raise RuntimeError("codex harness requested but `codex` CLI is not on PATH")
    elif harness == "gemini-cli":
        if not shutil.which("gemini"):
            raise RuntimeError("gemini-cli harness requested but `gemini` CLI is not on PATH")
    elif harness == "custom":
        if not custom_cmd.strip():
            raise RuntimeError("custom harness requires LAUNDRY_HARNESS_CMD (--harness-cmd)")


def _price_tuple(model: str) -> tuple[float, float, float] | None:
    env_in = os.environ.get("LAUNDRY_PRICE_INPUT")
    env_out = os.environ.get("LAUNDRY_PRICE_OUTPUT")
    if env_in and env_out:
        env_cached = os.environ.get("LAUNDRY_PRICE_CACHED_INPUT", env_in)
        return float(env_in), float(env_cached), float(env_out)
    return FALLBACK_PRICES.get(model)


def _wrap_bwrap(cmd: list[str], workspace: Path) -> list[str]:
    """Run non-rho-agent CLIs inside the same bwrap PID/FS isolation as preflight."""
    bwrap = shutil.which("bwrap")
    if not bwrap:
        return cmd
    ws = str(workspace.resolve())
    wrapped = [bwrap, "--ro-bind", "/", "/", "--bind", ws, ws]
    home = Path(os.environ.get("HOME", "")).resolve() if os.environ.get("HOME") else None
    if home and home.is_dir() and str(home) != ws:
        wrapped += ["--bind", str(home), str(home)]
    wrapped += ["--tmpfs", "/tmp", "--unshare-pid", "--proc", "/proc", "--dev", "/dev"]
    return wrapped + cmd


def run_preflight(workspace: Path, deny_paths: list[str], *, harness: str, store_dir: Path) -> None:
    """Verify bridge connectivity and evaluator/metadata isolation before any LLM call."""
    preflight = workspace.parent / "preflight.py"
    preflight.write_text(PREFLIGHT, encoding="utf-8")
    try:
        if harness == "rho-agent":
            from rho_agent import Access
            from rho_agent.sandbox import create_sandbox
            access = Access(deny_read=Access().deny_read + (str(store_dir),))
            sandbox = create_sandbox(access, workspace)
            cmd = sandbox.wrap([sys.executable, str(preflight), *deny_paths])
            subprocess.run(cmd, cwd=workspace, env=sandbox.env(), check=True)
        else:
            cmd = _wrap_bwrap([sys.executable, str(preflight), *deny_paths], workspace)
            subprocess.run(cmd, cwd=workspace, check=True)
    finally:
        preflight.unlink(missing_ok=True)


def parse_claude_code_output(stdout: str, stderr: str, returncode: int) -> HarnessResult:
    """Parse `claude -p --output-format json` stdout into a normalized HarnessResult."""
    data = None
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                data = obj
                break
        except json.JSONDecodeError:
            continue
    if data is None:
        try:
            obj = json.loads(stdout)
            if isinstance(obj, dict):
                data = obj
        except json.JSONDecodeError:
            data = {}

    raw_usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    cost = data.get("total_cost_usd")
    if cost is None:
        cost = data.get("cost_usd", raw_usage.get("total_cost_usd", 0.0))
    usage = {
        "total_input_tokens": int(raw_usage.get("input_tokens", 0) or 0),
        "total_output_tokens": int(raw_usage.get("output_tokens", 0) or 0),
        "total_cached_tokens": int(raw_usage.get("cache_read_input_tokens", 0) or 0),
        "total_cost_usd": float(cost or 0.0),
        "num_turns": int(data.get("num_turns", 0) or 0),
    }
    text = str(data.get("result") or stdout.strip() or stderr.strip())
    subtype = data.get("subtype")
    is_error = bool(data.get("is_error")) or returncode != 0
    if is_error:
        status = f"error({subtype or returncode})"
    elif subtype and subtype != "success":
        status = str(subtype)
    else:
        status = "completed"
    return HarnessResult(status=status, usage=usage, text=text)


def parse_codex_output(stdout: str, stderr: str, returncode: int, model: str = "") -> HarnessResult:
    """Parse `codex exec --json` JSONL events into a normalized HarnessResult."""
    in_tok = out_tok = cached_tok = 0
    explicit_cost: float | None = None
    messages: list[str] = []
    event_error: str | None = None
    saw_turn_completed = False
    fallback_usage: tuple[int, int, int, float | None] | None = None

    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue
        ev_type = ev.get("type")
        if ev_type in ("error", "turn.failed"):
            event_error = str(ev.get("message") or ev.get("error") or ev_type)
        u = ev.get("usage")
        if isinstance(u, dict):
            p_in = int(u.get("input_tokens", 0) or 0)
            p_out = int(u.get("output_tokens", 0) or 0)
            p_ch = int(u.get("cached_input_tokens", 0) or 0)
            c_usd = float(u["total_cost_usd"]) if u.get("total_cost_usd") is not None else None
            if ev_type == "turn.completed":
                saw_turn_completed = True
                in_tok += p_in
                out_tok += p_out
                cached_tok += p_ch
                if c_usd is not None:
                    explicit_cost = (explicit_cost or 0.0) + c_usd
            else:
                fallback_usage = (p_in, p_out, p_ch, c_usd)
        item = ev.get("item") if isinstance(ev.get("item"), dict) else None
        if item and item.get("type") in ("agent_message", "message"):
            txt = item.get("text") or ""
            if isinstance(txt, str) and txt.strip():
                messages.append(txt.strip())
        elif ev_type == "agent_message" and isinstance(ev.get("text"), str):
            messages.append(ev["text"].strip())

    if not saw_turn_completed and fallback_usage is not None:
        in_tok, out_tok, cached_tok, explicit_cost = fallback_usage

    prices = _price_tuple(model)
    if explicit_cost is not None:
        cost = explicit_cost
    elif prices is not None:
        p_in, p_cached, p_out = prices
        uncached = max(0, in_tok - cached_tok)
        cost = (uncached * p_in + cached_tok * p_cached + out_tok * p_out) / 1_000_000.0
    else:
        cost = 0.0

    usage = {
        "total_input_tokens": in_tok,
        "total_output_tokens": out_tok,
        "total_cached_tokens": cached_tok,
        "total_cost_usd": round(cost, 6),
    }
    text = messages[-1] if messages else (event_error or stdout.strip() or stderr.strip())
    if returncode != 0:
        status = f"error({returncode})"
    elif event_error:
        status = f"error({event_error[:40]})"
    else:
        status = "completed"
    return HarnessResult(status=status, usage=usage, text=text)


def parse_gemini_cli_output(stdout: str, stderr: str, returncode: int, model: str = "") -> HarnessResult:
    """Parse `gemini --output-format json` stdout into a normalized HarnessResult."""
    decoder = json.JSONDecoder()
    data: dict = {}
    pos = 0
    while True:
        idx = stdout.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end = decoder.raw_decode(stdout, idx)
            if isinstance(obj, dict) and ("response" in obj or "stats" in obj or "error" in obj):
                data = obj
            pos = end
        except json.JSONDecodeError:
            pos = idx + 1

    in_tok = out_tok = cached_tok = thought_tok = 0
    cost = 0.0
    models_stats = ((data.get("stats") or {}).get("models") or {})
    if isinstance(models_stats, dict):
        for m_name, m_info in models_stats.items():
            toks = (m_info.get("tokens") or {}) if isinstance(m_info, dict) else {}
            p = int(toks.get("prompt") or toks.get("input") or 0)
            c = int(toks.get("candidates") or toks.get("output") or 0)
            ch = int(toks.get("cached", 0) or 0)
            th = int(toks.get("thoughts", 0) or 0)
            in_tok += p
            out_tok += c
            cached_tok += ch
            thought_tok += th
            prices = _price_tuple(m_name) or _price_tuple(model)
            if prices is not None:
                p_in, p_cached, p_out = prices
                uncached = max(0, p - ch)
                cost += (uncached * p_in + ch * p_cached + (c + th) * p_out) / 1_000_000.0

    usage = {
        "total_input_tokens": in_tok,
        "total_output_tokens": out_tok,
        "total_cached_tokens": cached_tok,
        "total_reasoning_tokens": thought_tok,
        "total_cost_usd": round(cost, 6),
    }
    text = str(data.get("response") or stdout.strip() or stderr.strip())
    has_err = bool(data.get("error")) or returncode != 0
    status = f"error({returncode})" if has_err else "completed"
    return HarnessResult(status=status, usage=usage, text=text)


async def _run_rho_agent(
    *,
    prompt: str,
    system_prompt: str,
    workspace: Path,
    store_dir: Path,
    model: str,
    api_key: str,
    reasoning_effort: str,
    max_cost_usd: float,
    max_wall_seconds: float,
    max_turns: int,
    allow_view_image: bool,
    budget: SessionBudget | None = None,
) -> HarnessResult:
    from rho_agent import Access, Agent, AgentConfig, SessionStore
    from rho_agent.client.pricing import can_price, prices_from_env

    is_anthropic = model.startswith("claude-")
    base_url = "https://api.anthropic.com" if is_anthropic else "https://api.openai.com/v1"
    if model in FALLBACK_PRICES:
        p_in, p_cached, p_out = FALLBACK_PRICES[model]
        os.environ.update(
            RHO_AGENT_PRICE_INPUT=str(p_in),
            RHO_AGENT_PRICE_CACHED_INPUT=str(p_cached),
            RHO_AGENT_PRICE_OUTPUT=str(p_out),
        )
    if not can_price(model, prices_from_env()):
        raise RuntimeError(f"Missing model price for cost accounting: {model}")
    access = Access(deny_read=Access().deny_read + (str(store_dir),))
    tools = ["bash", "view_image"] if allow_view_image else ["bash"]
    cfg = AgentConfig(
        model=model,
        base_url=base_url,
        system_prompt=system_prompt,
        working_dir=str(workspace),
        access=access,
        tools=tools,
        reasoning_effort=reasoning_effort,
        max_cost_usd=max_cost_usd,
        max_wall_seconds=max_wall_seconds,
        max_call_seconds=120,
        compact_at_tokens=240_000,
    )
    os.environ["RHO_AGENT_API_KEY"] = api_key
    known = {p.name for p in store_dir.iterdir()}
    try:
        session = SessionStore(store_dir).create_session(Agent(cfg))
    finally:
        os.environ.pop("RHO_AGENT_API_KEY", None)
    calls = 0

    def publish_usage(event):
        nonlocal calls
        if event.type == "api_call_complete":
            # rho's max_turns counts model round-trips, not individual tool calls.
            calls = event.usage["call_index"]
        elif event.type != "compact_end":
            return
        # The cost used for rho's own cap includes context compaction.
        budget.publish(calls, session.state.usage["cost_usd"])

    if budget is not None:
        budget.publish(0, 0.0)
    res = await session.run(prompt, max_turns=max_turns, on_event=publish_usage if budget else None)
    usage, text = res.usage or {}, res.text or ""
    if str(res.status).startswith("error"):
        created = [p for p in store_dir.iterdir() if p.is_dir() and p.name not in known]
        if len(created) == 1:
            seen_usage, seen_error = recover_rho_session(created[0])
            usage = usage or seen_usage
            text = text or seen_error
    return HarnessResult(status=res.status, usage=usage, text=text)


def _run_claude_code(
    *,
    prompt: str,
    system_prompt: str,
    workspace: Path,
    model: str,
    api_key: str,
    max_cost_usd: float,
    max_wall_seconds: float,
    max_turns: int,
) -> HarnessResult:
    binary = shutil.which("claude")
    if not binary:
        raise RuntimeError("claude-code harness requested but `claude` CLI is not on PATH")
    cmd = _wrap_bwrap([
        binary,
        "-p", prompt,
        "--output-format", "json",
        "--dangerously-skip-permissions",
        "--max-turns", str(max_turns),
        "--max-budget-usd", f"{max_cost_usd:.2f}",
        "--append-system-prompt", system_prompt,
        *(["--model", model] if model else []),
    ], workspace)
    env = dict(os.environ, ANTHROPIC_API_KEY=api_key)
    try:
        proc = subprocess.run(
            cmd, cwd=workspace, env=env, capture_output=True, text=True,
            timeout=max(30.0, max_wall_seconds),
        )
        return parse_claude_code_output(proc.stdout, proc.stderr, proc.returncode)
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        parsed = parse_claude_code_output(out, err, 124)
        parsed.status = "timeout"
        return parsed


def _run_codex(
    *,
    prompt: str,
    system_prompt: str,
    workspace: Path,
    model: str,
    api_key: str,
    reasoning_effort: str,
    max_wall_seconds: float,
) -> HarnessResult:
    binary = shutil.which("codex")
    if not binary:
        raise RuntimeError("codex harness requested but `codex` CLI is not on PATH")
    full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
    # Outer bwrap + laundryactor + iptables provide OS/network isolation; bypass Codex's
    # inner Linux sandbox so nested bwrap doesn't fail and 127.0.0.1:8765 stays reachable.
    cmd = _wrap_bwrap([
        binary, "exec",
        "--json",
        "--dangerously-bypass-approvals-and-sandbox",
        "--skip-git-repo-check",
        "-C", str(workspace),
        *(["--model", model] if model else []),
        *(["-c", f'model_reasoning_effort="{reasoning_effort}"'] if reasoning_effort else []),
        "--",
        full_prompt,
    ], workspace)
    env = dict(os.environ, CODEX_API_KEY=api_key, OPENAI_API_KEY=api_key)
    try:
        proc = subprocess.run(
            cmd, cwd=workspace, env=env, capture_output=True, text=True,
            timeout=max(30.0, max_wall_seconds),
        )
        return parse_codex_output(proc.stdout, proc.stderr, proc.returncode, model=model)
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        parsed = parse_codex_output(out, err, 124, model=model)
        parsed.status = "timeout"
        return parsed


def _run_gemini_cli(
    *,
    prompt: str,
    system_prompt: str,
    workspace: Path,
    model: str,
    api_key: str,
    max_wall_seconds: float,
) -> HarnessResult:
    binary = shutil.which("gemini")
    if not binary:
        raise RuntimeError("gemini-cli harness requested but `gemini` CLI is not on PATH")
    full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
    cmd = _wrap_bwrap([
        binary,
        "--output-format", "json",
        "--yolo",
        *(["--model", model] if model else []),
        "-p", full_prompt,
    ], workspace)
    env = dict(os.environ, GEMINI_API_KEY=api_key)
    try:
        proc = subprocess.run(
            cmd, cwd=workspace, env=env, capture_output=True, text=True,
            timeout=max(30.0, max_wall_seconds),
        )
        return parse_gemini_cli_output(proc.stdout, proc.stderr, proc.returncode, model=model)
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        parsed = parse_gemini_cli_output(out, err, 124, model=model)
        parsed.status = "timeout"
        return parsed


def _run_custom(
    *,
    custom_cmd: str,
    prompt: str,
    system_prompt: str,
    workspace: Path,
    model: str,
    api_key: str,
    max_cost_usd: float,
    max_wall_seconds: float,
    max_turns: int,
) -> HarnessResult:
    if not custom_cmd.strip():
        raise RuntimeError("custom harness requires LAUNDRY_HARNESS_CMD (--harness-cmd)")
    # Put prompt file inside workspace/scratch so bwrap can read it cleanly.
    scratch = workspace / "scratch"
    scratch.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=scratch, suffix=".prompt.txt", delete=False, encoding="utf-8") as fh:
        fh.write(f"{system_prompt}\n\n{prompt}" if system_prompt else prompt)
        prompt_file = Path(fh.name)
    try:
        formatted = custom_cmd.format(
            prompt_file=str(prompt_file),
            workspace=str(workspace),
            model=model,
            max_cost_usd=f"{max_cost_usd:.2f}",
            max_turns=str(max_turns),
        )
        cmd = _wrap_bwrap(shlex.split(formatted), workspace)
        env = dict(os.environ)
        env[api_key_env_name("custom", model)] = api_key
        proc = subprocess.run(
            cmd, cwd=workspace, env=env, capture_output=True, text=True,
            timeout=max(30.0, max_wall_seconds),
        )
        status = "completed" if proc.returncode == 0 else f"error({proc.returncode})"
        return HarnessResult(
            status=status,
            usage={"total_cost_usd": 0.0},
            text=(proc.stdout.strip() or proc.stderr.strip()),
        )
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return HarnessResult(status="timeout", usage={"total_cost_usd": 0.0}, text=(out.strip() or err.strip()))
    finally:
        prompt_file.unlink(missing_ok=True)


async def run_harness(
    harness: str,
    *,
    prompt: str,
    system_prompt: str,
    workspace: Path,
    store_dir: Path,
    model: str,
    api_key: str,
    reasoning_effort: str,
    max_cost_usd: float,
    max_wall_seconds: float,
    max_turns: int,
    allow_view_image: bool = True,
    custom_cmd: str = "",
    session_phase: str | None = None,
) -> HarnessResult:
    budget = None
    if session_phase is not None:
        budget = SessionBudget(workspace / "session.json", session_phase, time.time() + max_wall_seconds,
                               max_turns, max_cost_usd)
        # CLI adapters collect accounting at process exit. Unknown is different from zero.
        budget.publish()
    if harness == "rho-agent":
        return await _run_rho_agent(
            prompt=prompt,
            system_prompt=system_prompt,
            workspace=workspace,
            store_dir=store_dir,
            model=model,
            api_key=api_key,
            reasoning_effort=reasoning_effort,
            max_cost_usd=max_cost_usd,
            max_wall_seconds=max_wall_seconds,
            max_turns=max_turns,
            allow_view_image=allow_view_image,
            budget=budget,
        )
    if harness == "claude-code":
        return await asyncio.to_thread(
            _run_claude_code,
            prompt=prompt,
            system_prompt=system_prompt,
            workspace=workspace,
            model=model,
            api_key=api_key,
            max_cost_usd=max_cost_usd,
            max_wall_seconds=max_wall_seconds,
            max_turns=max_turns,
        )
    if harness == "codex":
        return await asyncio.to_thread(
            _run_codex,
            prompt=prompt,
            system_prompt=system_prompt,
            workspace=workspace,
            model=model,
            api_key=api_key,
            reasoning_effort=reasoning_effort,
            max_wall_seconds=max_wall_seconds,
        )
    if harness == "gemini-cli":
        return await asyncio.to_thread(
            _run_gemini_cli,
            prompt=prompt,
            system_prompt=system_prompt,
            workspace=workspace,
            model=model,
            api_key=api_key,
            max_wall_seconds=max_wall_seconds,
        )
    if harness == "custom":
        return await asyncio.to_thread(
            _run_custom,
            custom_cmd=custom_cmd,
            prompt=prompt,
            system_prompt=system_prompt,
            workspace=workspace,
            model=model,
            api_key=api_key,
            max_cost_usd=max_cost_usd,
            max_wall_seconds=max_wall_seconds,
            max_turns=max_turns,
        )
    raise ValueError(f"Unsupported harness {harness!r}; expected one of {SUPPORTED_HARNESSES}")
