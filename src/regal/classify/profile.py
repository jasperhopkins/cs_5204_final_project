"""Approach C: per-tool online profiles (EWMA of duration and regime votes).

Each finished step updates the profile under its *key*. Every call to a generic tool
such as ``bash`` has the same tool name, so for tools with a ``command`` argument the
key is the command's program (``bash:pytest``, ``bash:python -m unittest``). LLM steps
use ``llm:<model>``. At dispatch, a key seen at least ``min_n`` times predicts its
majority regime and an EWMA duration estimate (for D2's admission control).

Proxies run as separate processes (one MCP proxy per agent session), so profiles are
shared through an append-only observation log: each process appends one JSON line per
finished step and replays lines written by others before predicting. Replaying the
same log in the same order gives every process the same profiles.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import shlex
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from regal.events import IoClass, Prediction, Regime

ALPHA = 0.3  # EWMA weight of the newest observation
MIN_N = 2  # observations of a key before its regime is trusted
MAX_PROGRAMS = 3  # programs kept in a command key

# Programs that only set up the shell; the next command in the chain does the work.
_SETUP = {"cd", "pushd", "popd", "export", "source", ".", "set", "unset", "true", ":"}
# Wrappers whose argument is the real program.
_WRAPPERS = {"sudo", "time", "nohup", "nice", "stdbuf", "env", "timeout", "exec", "command"}
_SEPARATORS = {"&&", "||", ";", "|", "&", "\n"}
_HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1")
_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_PYTHON = re.compile(r"^python(\d+(\.\d+)?)?$")
# Programs whose subcommand decides the cost: `pip install` moves bulk data, `pip list`
# doesn't. Their key keeps the subcommand.
_SUBCOMMANDS = {
    "pip", "pip3", "uv", "poetry", "conda", "mamba", "npm", "pnpm", "yarn", "cargo", "go",
    "git", "apt", "apt-get", "dnf", "yum", "brew", "docker", "podman", "kubectl", "huggingface-cli",
}  # fmt: skip
# Their global options that take a value (`git -C dir status`, `kubectl -n ns get`).
_VALUE_OPTS = {"-C", "-c", "-n", "-f", "--namespace", "--context", "--git-dir", "--work-tree"}


def _strip_heredocs(command: str) -> str:
    """Drop heredoc bodies, whose contents are data, not commands."""
    out, lines, i = [], command.split("\n"), 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        i += 1
        for m in _HEREDOC.finditer(line):
            while i < len(lines) and lines[i].strip() != m.group(2):
                i += 1
            i += 1  # the delimiter line
    return "\n".join(out)


def _tokens(command: str) -> list[str]:
    text = _strip_heredocs(command).replace("\n", " ; ")
    try:
        lexer = shlex.shlex(text, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        return list(lexer)
    except ValueError:  # unbalanced quotes
        return text.split()


def _program(words: list[str]) -> str | None:
    """Program of one simple command, skipping assignments and wrappers."""
    i = 0
    while i < len(words):
        w = words[i]
        if _ASSIGN.match(w) or w.startswith("-") or w.replace(".", "").isdigit():
            i += 1  # VAR=x, a wrapper's option, or `timeout 30`
        elif w in _WRAPPERS:
            i += 1
        else:
            break
    if i >= len(words):
        return None
    prog = os.path.basename(words[i])
    rest = words[i + 1 :]
    if _PYTHON.match(prog):
        prog = "python"
        for j, arg in enumerate(rest):
            if arg == "-m" and j + 1 < len(rest):
                return f"python -m {_with_subcommand(rest[j + 1], rest[j + 2 :])}"
            if arg == "-c":
                return "python -c"
            if not arg.startswith("-"):
                return f"python {os.path.basename(arg)}"
    if prog in {"bash", "sh", "zsh", "dash"}:
        # `bash -c CMD`, also with combined flags such as `bash -lc CMD`
        for j, arg in enumerate(rest[:-1]):
            if arg.startswith("-") and not arg.startswith("--") and "c" in arg:
                return command_key(rest[j + 1])
    return _with_subcommand(prog, rest)


def _with_subcommand(prog: str, rest: list[str]) -> str:
    if prog not in _SUBCOMMANDS:
        return prog
    words = iter(rest)
    for w in words:
        if w in _VALUE_OPTS:
            next(words, None)
        elif not w.startswith("-"):
            return f"{prog} {w}"
    return prog


def command_key(command: str) -> str:
    """Programs that do the work in a shell command line, joined with ``+``.

    ``cd /work && python -m unittest -v`` -> ``python -m unittest``;
    ``cat <<'EOF' > f.py ... EOF`` -> ``cat``; ``FOO=1 timeout 30 pytest -x`` -> ``pytest``;
    ``sed -i ... f.py && pytest`` -> ``sed+pytest`` (a chain costs what its parts cost).
    """
    simple: list[list[str]] = [[]]
    for tok in _tokens(command):
        if tok in _SEPARATORS:
            simple.append([])
        elif not (tok and set(tok) <= set("<>|&;()")):  # redirections, subshell parens
            simple[-1].append(tok)
    progs = [p for p in (_program(words) for words in simple if words) if p]
    work = list(dict.fromkeys(p for p in progs if p not in _SETUP))[:MAX_PROGRAMS]
    return "+".join(work or progs[:1] or ["?"])


def _size_bucket(n: int) -> int:
    return max(0, n.bit_length() - 6)  # 0 for < 64 B, then one bucket per doubling


def profile_key(tool: str | None, args: Any) -> str:
    """History key for a tool call: the program for shell-like tools, otherwise the
    argument shape (sorted keys and a size bucket)."""
    tool = tool or "?"
    if isinstance(args, Mapping):
        cmd = args.get("command") or args.get("cmd")
        if isinstance(cmd, str):
            return f"{tool}:{command_key(cmd)}"
        size = len(json.dumps(args, separators=(",", ":")))
        return f"{tool}:{','.join(sorted(args))}:{_size_bucket(size)}"
    return tool


def llm_key(model: str | None) -> str:
    return f"llm:{model or '?'}"


def context_key(key: str, previous: str | None) -> str:
    """``key`` conditioned on the session's previous step. LLM time depends mostly on
    reply length, which the previous tool predicts well (after ``cat`` the model tends
    to rewrite the file; after a test run it replies briefly). Only the collector sees
    both streams, so only it can use this key."""
    return f"{key}|after:{previous or '^'}"


@dataclass(slots=True)
class IoSample:
    """One step's bandwidth observation, as recorded in the profile log."""

    io_class: IoClass
    disk_bps: float | None = None
    net_bps: float | None = None


@dataclass(slots=True)
class Stats:
    n: int = 0
    duration_ms: float = 0.0  # EWMA
    cpu_ratio: float | None = None  # EWMA
    votes: dict[str, float] = field(default_factory=dict)  # decayed regime votes
    n_io: int = 0  # observations that carried a bandwidth class
    io_votes: dict[str, float] = field(default_factory=dict)  # decayed bandwidth-class votes
    disk_bps: float | None = None  # EWMA
    net_bps: float | None = None  # EWMA

    def update(
        self, regime: Regime, duration_ms: float, cpu_ratio: float | None, io: IoSample | None
    ) -> None:
        self.n += 1
        a = 1.0 if self.n == 1 else ALPHA
        self.duration_ms += a * (duration_ms - self.duration_ms)
        self.cpu_ratio = _ewma(self.cpu_ratio, cpu_ratio, a)
        _vote(self.votes, regime)
        if io is not None:
            self.n_io += 1
            b = 1.0 if self.n_io == 1 else ALPHA
            _vote(self.io_votes, io.io_class)
            self.disk_bps = _ewma(self.disk_bps, io.disk_bps, b)
            self.net_bps = _ewma(self.net_bps, io.net_bps, b)

    def majority(self) -> tuple[Regime, float]:
        regime, v = max(self.votes.items(), key=lambda kv: kv[1])
        return Regime(regime), v / sum(self.votes.values())

    def io_majority(self) -> IoClass | None:
        if not self.io_votes:
            return None
        return IoClass(max(self.io_votes.items(), key=lambda kv: kv[1])[0])


def _ewma(prev: float | None, x: float | None, a: float) -> float | None:
    if x is None:
        return prev
    if prev is None:
        return x
    return prev + a * (x - prev)


def _vote(votes: dict[str, float], label: str) -> None:
    for k in votes:
        votes[k] *= 1.0 - ALPHA
    votes[label] = votes.get(label, 0.0) + ALPHA


class Profiles:
    """In-memory profiles: one entry per key, plus one per tool name (a coarser
    fallback for the duration estimate of keys not seen yet)."""

    def __init__(self, min_n: int = MIN_N) -> None:
        self.min_n = min_n
        self.stats: dict[str, Stats] = {}

    def update(
        self,
        key: str,
        name: str | None,
        regime: Regime,
        duration_ms: float,
        cpu_ratio: float | None = None,
        io: IoSample | None = None,
    ) -> None:
        if regime == Regime.UNKNOWN:
            return
        for k in {key, f"name:{name}"}:
            self.stats.setdefault(k, Stats()).update(regime, duration_ms, cpu_ratio, io)

    def predict(self, key: str, name: str | None = None) -> Prediction | None:
        """Regime and duration for ``key``, or None with no history at all. The regime is
        UNKNOWN (but the duration may be set) until the key has ``min_n`` observations."""
        s = self.stats.get(key)
        if s is not None and s.n >= self.min_n:
            regime, share = s.majority()
            p = Prediction(regime, share * s.n / (s.n + 1), s.duration_ms, "C", s.cpu_ratio)
            if s.n_io >= self.min_n:
                p.io_class, p.est_disk_bps, p.est_net_bps = s.io_majority(), s.disk_bps, s.net_bps
            return p
        coarse = s if s is not None else self.stats.get(f"name:{name}")
        if coarse is None:
            return None
        return Prediction(Regime.UNKNOWN, 0.0, coarse.duration_ms, None, coarse.cpu_ratio)


def refine(rule: Prediction, profile: Prediction | None) -> Prediction:
    """Tiered prediction: approach A, overridden by a confident approach C profile.
    A's LLM labels are kept (they come from the call type, which C can't improve), but
    C still supplies the duration estimate."""
    if profile is None:
        return rule
    if profile.regime != Regime.UNKNOWN and rule.regime in (
        Regime.UNKNOWN,
        Regime.CPU_TOOL,
        Regime.IO_TOOL,
    ):
        return profile
    return Prediction(
        rule.regime,
        rule.confidence,
        profile.est_duration_ms,
        rule.source,
        profile.est_cpu_ratio,
        profile.io_class,
        profile.est_disk_bps,
        profile.est_net_bps,
    )


class ProfileStore:
    """Profiles backed by an append-only JSONL log shared between processes.

    ``path=None`` keeps everything in memory (single process).
    """

    def __init__(self, path: str | Path | None = None, min_n: int = MIN_N) -> None:
        self.path = Path(path) if path else None
        self.profiles = Profiles(min_n)
        self._offset = 0
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.touch()
            self.refresh()

    def refresh(self) -> None:
        """Apply observations appended since the last refresh (by any process)."""
        if self.path is None:
            return
        with self.path.open("rb") as f:
            f.seek(self._offset)
            data = f.read()
        end = data.rfind(b"\n") + 1  # leave a partially written last line for later
        for line in data[:end].splitlines():
            try:
                o = json.loads(line)
                io = None
                if o.get("io"):
                    io = IoSample(IoClass(o["io"]), o.get("dbps"), o.get("nbps"))
                self.profiles.update(
                    o["key"], o.get("name"), Regime(o["regime"]), o["ms"], o.get("cpu"), io
                )
            except (ValueError, KeyError):
                continue
        self._offset += end

    def record(
        self,
        key: str,
        name: str | None,
        regime: Regime,
        duration_ms: float,
        cpu_ratio: float | None = None,
        io: IoSample | None = None,
    ) -> None:
        if self.path is None:
            self.profiles.update(key, name, regime, duration_ms, cpu_ratio, io)
            return
        rec = {"key": key, "name": name, "regime": str(regime), "ms": round(duration_ms, 3),
               "cpu": None if cpu_ratio is None else round(cpu_ratio, 4)}  # fmt: skip
        if io is not None:
            rec |= {"io": str(io.io_class), "dbps": _round(io.disk_bps), "nbps": _round(io.net_bps)}
        line = json.dumps(rec, separators=(",", ":"))
        with self.path.open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.write(line + "\n")
        self.refresh()

    def predict(self, key: str, name: str | None = None) -> Prediction | None:
        self.refresh()
        return self.profiles.predict(key, name)


def _round(x: float | None) -> float | None:
    return None if x is None else round(x)
