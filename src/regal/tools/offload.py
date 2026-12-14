"""Call-level admission and placement on the tool node (``regal_calls``).

A session's sandbox lives on its *home* node, picked once per session by the scheduler.
With ``regal-tool-node --scheduler URL``, the home tool node also asks the scheduler
about each tool call that D1 predicts to be heavy, before running it, and the call runs
where the scheduler says (:class:`regal.sched.policy.CallPlacer`):

* **at home**, possibly after waiting for CPU there (call-level admission);
* **on another node**, in a *satellite* sandbox: same image, limits, environment and
  datasets, created on that node the first time a call of the session goes there and
  kept until the session's sandbox is deleted.

**Prediction.** The call's profile key (approach C, ``bash:pytest``) is looked up first in
this session's own history of that key (cores = container CPU s / wall s, and duration,
as EWMAs), which tells apart calls the shared key lumps together, such as
``python -c`` one-liners, and then in the node's shared approach-C profile. A call
without either is not asked about: it runs at home, and the next one of its kind is
known.

**Working directory.** The session's state is its working directory (the sandbox's
``cwd``): each call is a fresh ``bash -lc``, so shell state doesn't carry over anyway.
Before an offloaded call, the files that changed at home since the satellite was last
in step (size or modification time differ, compared on ``find`` manifests) are copied
over as a tar archive, and files deleted at home are deleted there; after the call, the
satellite's changes come back the same way. A session's calls run one at a time
(ReAct), so the two copies never change at once. Calls that would change the sandbox
outside its working directory, such as package installs, always run at home, and a
sandbox only takes part if its creator asks (``offload: true``): it is the creator's
promise that what later calls depend on lives under ``cwd``.

**Data** (D3b): a satellite mounts the session's datasets, so the scheduler only offers
nodes that already hold all of them. A call never moves data; it moves to the data.

Everything here runs inside sandbox containers (``podman exec``), never on the host.
The images need ``sh``, GNU ``find``, ``tar`` and ``xargs`` (Debian-based images have
them). If anything fails before the call is forwarded, it runs at home instead.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import httpx

from regal.classify.profile import ProfileStore, command_key, profile_key

if TYPE_CHECKING:
    from regal.tools.node import Sandbox, ToolNode

PROTOCOL_VERSION = "2025-06-18"
ALPHA = 0.5  # EWMA weight of a session's newest call of a key
# A key whose program installs or removes packages changes the sandbox outside its
# working directory; such calls stay at home.
_PACKAGE_MANAGERS = {
    "pip", "pip3", "uv", "poetry", "conda", "mamba", "micromamba", "npm", "pnpm", "yarn",
    "cargo", "go", "gem", "apt", "apt-get", "dnf", "yum", "apk", "brew",
}  # fmt: skip
_MUTATING = {"install", "add", "sync", "remove", "uninstall", "update", "upgrade", "get",
             "pip", "build-dep", "reinstall"}  # fmt: skip

Manifest = dict[str, tuple[int, str]]  # path under cwd -> (size, mtime as find prints it)


class OffloadUnavailable(RuntimeError):
    """The call could not be sent to the other node; run it at home."""


# working-directory sync (all inside the sandbox's container)


def diff(old: Manifest, new: Manifest) -> tuple[list[str], list[str], int]:
    """(paths new or changed in ``new``, paths gone from it, bytes of the changed ones)."""
    changed = [p for p, v in new.items() if old.get(p) != v]
    deleted = [p for p in old if p not in new]
    return changed, deleted, sum(new[p][0] for p in changed)


async def _exec(argv: list[str], stdin: bytes | None = None, timeout: float = 300) -> bytes:
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(stdin), timeout)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        raise
    if proc.returncode != 0:
        raise RuntimeError(f"{argv[-1][:60]!r} failed ({proc.returncode}): {err.decode()[-300:]}")
    return out


_MANIFEST_SH = (
    'mkdir -p "$1" && cd "$1" && '
    "find . -xdev \\( -type f -o -type l \\) -printf '%P\\0%s\\0%T@\\0'"
)


async def manifest(runtime: str, container: str, cwd: str) -> Manifest:
    out = await _exec([runtime, "exec", container, "sh", "-c", _MANIFEST_SH, "sh", cwd])
    parts = out.split(b"\0")
    m: Manifest = {}
    for i in range(0, len(parts) - 2, 3):
        path = parts[i].decode("utf-8", "surrogateescape")
        m[path] = (int(parts[i + 1]), parts[i + 2].decode())
    return m


async def pack(runtime: str, container: str, cwd: str, paths: list[str]) -> bytes:
    """A tar archive (POSIX format: sub-second modification times) of these paths."""
    names = b"".join(p.encode("utf-8", "surrogateescape") + b"\0" for p in paths)
    return await _exec(
        [runtime, "exec", "-i", container, "tar", "-C", cwd, "--format=posix",
         "--ignore-failed-read", "--null", "-T", "-", "-cf", "-"],
        stdin=names,
    )  # fmt: skip


async def unpack(runtime: str, container: str, cwd: str, archive: bytes) -> None:
    await _exec(
        [runtime, "exec", "-i", container, "sh", "-c",
         'mkdir -p "$1" && exec tar -C "$1" -xf -', "sh", cwd],
        stdin=archive,
    )  # fmt: skip


async def remove(runtime: str, container: str, cwd: str, paths: list[str]) -> None:
    names = b"".join(p.encode("utf-8", "surrogateescape") + b"\0" for p in paths)
    await _exec(
        [runtime, "exec", "-i", container, "sh", "-c",
         'cd "$1" && exec xargs -0 -r rm -f --', "sh", cwd],
        stdin=names,
    )  # fmt: skip


# what a call is predicted to need


@dataclass(slots=True)
class CallStat:
    cores: float
    duration_s: float
    n: int = 1


@dataclass(slots=True)
class CallPrediction:
    key: str
    cores: float
    duration_s: float
    source: str  # "session" (this session's history of the key) or "profile" (approach C)


class CallHistory:
    """Per session and profile key: cores and duration of its calls so far (EWMA)."""

    def __init__(self, alpha: float = ALPHA) -> None:
        self.alpha = alpha
        self.stats: dict[str, dict[str, CallStat]] = {}

    def record(self, session: str, key: str, cpu_s: float, wall_s: float) -> None:
        if wall_s <= 0:
            return
        cores = max(0.0, cpu_s / wall_s)
        keys = self.stats.setdefault(session, {})
        s = keys.get(key)
        if s is None:
            keys[key] = CallStat(cores, wall_s)
        else:
            s.cores += self.alpha * (cores - s.cores)
            s.duration_s += self.alpha * (wall_s - s.duration_s)
            s.n += 1

    def get(self, session: str, key: str) -> CallStat | None:
        return self.stats.get(session, {}).get(key)

    def forget(self, session: str) -> None:
        self.stats.pop(session, None)


def mutates_environment(command: str) -> bool:
    """Whether a shell command installs or removes packages (changes the sandbox
    outside its working directory)."""
    for prog in command_key(command).split("+"):
        words = prog.split()
        if words[:2] == ["python", "-m"]:
            words = words[2:]
        if len(words) >= 2 and words[0] in _PACKAGE_MANAGERS and words[1] in _MUTATING:
            return True
    return False


# satellites and the scheduler


@dataclass(slots=True)
class Satellite:
    url: str  # the other node's tool node
    sid: str
    synced: Manifest = field(default_factory=dict)  # what both copies hold
    calls: int = 0


@dataclass(slots=True)
class Decision:
    call: str | None  # the scheduler's id, to report the call finished
    tool_node: str | None  # where to run it (None: at home)
    reason: str
    waited_ms: float = 0.0


@dataclass(slots=True)
class Sync:
    """Transfer of one offloaded call."""

    push_bytes: int = 0
    pull_bytes: int = 0
    push_s: float = 0.0
    pull_s: float = 0.0
    created: bool = False


class Offloader:
    def __init__(
        self,
        scheduler: str,
        advertise: str,
        token: str | None = None,
        profile: str | None = None,
        min_cores: float = 1.5,
        min_s: float = 0.5,
        runtime: str = "podman",
    ) -> None:
        self.scheduler = scheduler.rstrip("/")
        self.advertise = advertise.rstrip("/")  # this tool node's URL, as the scheduler has it
        self.min_cores = min_cores
        self.min_s = min_s
        self.runtime = runtime
        headers = {"authorization": f"Bearer {token}"} if token else {}
        self.http = httpx.AsyncClient(headers=headers, timeout=httpx.Timeout(60, connect=5))
        self.profiles = ProfileStore(profile) if profile else None
        self.history = CallHistory()
        self.satellites: dict[str, dict[str, Satellite]] = {}  # home sandbox -> url -> sat
        # home sandbox -> its working directory as of the last copy: sizes the transfer
        # when asking (listing it before every heavy call costs a runtime exec, and most
        # heavy calls stay home)
        self.known: dict[str, Manifest] = {}
        self.locks: dict[str, asyncio.Lock] = {}
        self.stats = {"asked": 0, "offloaded": 0, "fallback": 0, "waited_ms": 0.0}

    def lock(self, sid: str) -> asyncio.Lock:
        return self.locks.setdefault(sid, asyncio.Lock())

    # prediction

    def predict(self, session: str, msg: dict[str, Any]) -> CallPrediction | None:
        params = msg.get("params") or {}
        name, args = params.get("name"), params.get("arguments") or {}
        key = profile_key(name, args)
        s = self.history.get(session, key)
        if s is not None:
            return CallPrediction(key, s.cores, s.duration_s, "session")
        if self.profiles is not None:
            p = self.profiles.predict(key, name)
            if p is not None and p.est_cpu_ratio is not None and p.est_duration_ms:
                return CallPrediction(key, p.est_cpu_ratio, p.est_duration_ms / 1000, "profile")
        return None

    def heavy(self, pred: CallPrediction | None) -> bool:
        return pred is not None and pred.cores >= self.min_cores and pred.duration_s >= self.min_s

    def offloadable(self, sbx: Sandbox, msg: dict[str, Any]) -> bool:
        if not sbx.spec.offload:
            return False
        args = (msg.get("params") or {}).get("arguments") or {}
        cwd = args.get("cwd") if isinstance(args, dict) else None
        root = sbx.spec.cwd.rstrip("/") or "/"
        if isinstance(cwd, str) and cwd not in ("", "/", root) and not cwd.startswith(root + "/"):
            return False  # it works in a directory that isn't kept in step
        cmd = args.get("command") if isinstance(args, dict) else None
        return not (isinstance(cmd, str) and mutates_environment(cmd))

    # scheduler

    async def ask(self, sbx: Sandbox, pred: CallPrediction, offloadable: bool) -> Decision | None:
        """Where the scheduler wants the call; None if it can't be reached. The transfer
        is sized from the working directory as of the last copy (none yet: only the
        satellite's creation is priced)."""
        body: dict[str, Any] = {
            "session": sbx.spec.session,
            "home": self.advertise,
            "key": pred.key,
            "cores": round(pred.cores, 3),
            "duration_s": round(pred.duration_s, 3),
            "source": pred.source,
            "offloadable": offloadable,
            "data": sbx.spec.datasets,
        }
        home_m = self.known.get(sbx.id)
        body["sync_bytes"] = {}
        if home_m is not None:
            # Stale by whatever calls at home changed since; the copy itself uses a
            # fresh listing.
            body["workdir_bytes"] = sum(v[0] for v in home_m.values())
            body["sync_bytes"] = {
                url: diff(sat.synced, home_m)[2]
                for url, sat in self.satellites.get(sbx.id, {}).items()
            }
        self.stats["asked"] += 1
        try:
            resp = await self.http.post(f"{self.scheduler}/v1/calls", json=body, timeout=120)
            resp.raise_for_status()
            out = resp.json()
        except (httpx.HTTPError, ValueError):
            return None
        target = (out.get("tool_node") or "").rstrip("/") or None
        self.stats["waited_ms"] += out.get("waited_ms") or 0.0
        return Decision(
            out.get("call"),
            None if target in (None, self.advertise) else target,
            str(out.get("reason")),
            float(out.get("waited_ms") or 0.0),
        )

    async def done(self, decision: Decision, observed: dict[str, Any]) -> None:
        if not decision.call:
            return
        with contextlib.suppress(httpx.HTTPError):
            await self.http.request(
                "DELETE", f"{self.scheduler}/v1/calls/{decision.call}", json=observed, timeout=10
            )

    # running a call elsewhere

    async def _satellite(self, node: ToolNode, sbx: Sandbox, url: str, sync: Sync) -> Satellite:
        sats = self.satellites.setdefault(sbx.id, {})
        if url in sats:
            return sats[url]
        spec = sbx.spec
        body = {
            "session": spec.session, "image": spec.image, "cwd": spec.cwd, "cpus": spec.cpus,
            "memory": spec.memory, "network": spec.network, "env": spec.env,
            "interpreter": spec.interpreter, "datasets": spec.datasets,
        }  # fmt: skip
        try:
            resp = await self.http.post(f"{url}/v1/sandboxes", json=body, timeout=660)
            resp.raise_for_status()
            sid = resp.json()["id"]
        except (httpx.HTTPError, ValueError, KeyError) as e:
            raise OffloadUnavailable(f"could not create a satellite on {url}: {e}") from None
        sat = Satellite(url, sid)
        sats[url] = sat  # registered first, so a failed handshake still gets it deleted
        sync.created = True
        init = {"jsonrpc": "2.0", "id": "regal-init", "method": "initialize",
                "params": {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                           "clientInfo": {"name": "regal-tool-node", "version": "0"}}}  # fmt: skip
        try:
            await self._mcp(sat, init, 60)
            await self._mcp(sat, {"jsonrpc": "2.0", "method": "notifications/initialized"}, 60)
        except (httpx.HTTPError, ValueError) as e:
            raise OffloadUnavailable(f"satellite on {url} did not initialize: {e}") from None
        return sat

    async def _mcp(self, sat: Satellite, msg: dict[str, Any], timeout: float) -> httpx.Response:
        resp = await self.http.post(
            f"{sat.url}/v1/sandboxes/{sat.sid}/mcp",
            json=msg,
            headers={
                "accept": "application/json, text/event-stream",
                "mcp-session-id": sat.sid,
                "x-regal-placed": self.advertise,  # placed already: the satellite runs it
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp

    async def run_remote(
        self, node: ToolNode, sbx: Sandbox, url: str, msg: dict[str, Any], home_m: Manifest
    ) -> tuple[dict[str, Any], float | None, float, Sync]:
        """Run one tools/call in the session's satellite on ``url``, keeping the working
        directory in step. Returns (JSON-RPC reply, CPU s, wall s of the call, transfer).
        Raises OffloadUnavailable when the call was not sent."""
        rt, cwd, sync = self.runtime, sbx.spec.cwd, Sync()
        sat = await self._satellite(node, sbx, url, sync)
        base = f"{url}/v1/sandboxes/{sat.sid}"
        t = time.monotonic()
        try:
            changed, deleted, nbytes = diff(sat.synced, home_m)
            if changed:
                archive = await pack(rt, sbx.container, cwd, changed)
                resp = await self.http.put(f"{base}/tree", content=archive, timeout=600)
                resp.raise_for_status()
            if deleted:
                resp = await self.http.post(f"{base}/remove", json={"paths": deleted})
                resp.raise_for_status()
        except (httpx.HTTPError, RuntimeError, TimeoutError) as e:
            await self.drop(sbx.id, url)  # its copy is in an unknown state
            err = f"could not copy the working directory to {url}: {e}"
            raise OffloadUnavailable(err) from None
        sat.synced = dict(home_m)
        sync.push_bytes, sync.push_s = nbytes, time.monotonic() - t

        timeout = float(((msg.get("params") or {}).get("arguments") or {}).get("timeout") or 600)
        t = time.monotonic()
        try:
            resp = await self._mcp(sat, msg, timeout + 60)
            reply = resp.json()
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:  # the satellite is gone (reaped): not run
                self.satellites.get(sbx.id, {}).pop(url, None)
                raise OffloadUnavailable(f"satellite on {url} is gone") from None
            raise
        wall = time.monotonic() - t
        cpu = resp.headers.get("x-regal-call-cpu-s")
        sat.calls += 1

        t = time.monotonic()
        try:
            resp = (await self.http.get(f"{base}/manifest")).raise_for_status()
            remote_m = _manifest_of(resp.json())
            changed, deleted, nbytes = diff(sat.synced, remote_m)
            if changed:
                resp = await self.http.post(f"{base}/pack", json={"paths": changed}, timeout=600)
                await unpack(rt, sbx.container, cwd, resp.raise_for_status().content)
            if deleted:
                await remove(rt, sbx.container, cwd, deleted)
        except (httpx.HTTPError, RuntimeError, TimeoutError, ValueError) as e:
            await self.drop(sbx.id, url)
            err = f"the call ran on {url} but its changes could not be copied back: {e}"
            return _error_reply(msg.get("id"), err), None, wall, sync
        sat.synced = remote_m
        self.known[sbx.id] = remote_m
        sync.pull_bytes, sync.pull_s = nbytes, time.monotonic() - t
        return reply, None if cpu is None else float(cpu), wall, sync

    async def drop(self, sid: str, url: str) -> dict[str, Any] | None:
        """Delete one satellite; returns its usage (CPU s, D1 summary) if the node had it."""
        sat = self.satellites.get(sid, {}).pop(url, None)
        if sat is None:
            return None
        base = f"{url}/v1/sandboxes/{sat.sid}"
        with contextlib.suppress(httpx.HTTPError, ValueError):
            await self.http.delete(base, timeout=120)
            resp = await self.http.get(base, timeout=10)
            if resp.status_code == 200:
                return resp.json()
        return None

    async def close(self, sid: str) -> list[dict[str, Any]]:
        """Delete a home sandbox's satellites; returns their usage."""
        urls = list(self.satellites.get(sid, {}))
        used = await asyncio.gather(*(self.drop(sid, u) for u in urls))
        self.satellites.pop(sid, None)
        self.known.pop(sid, None)
        self.locks.pop(sid, None)
        return [u for u in used if u]

    async def aclose(self) -> None:
        await self.http.aclose()


def _manifest_of(body: Any) -> Manifest:
    files = body.get("files") if isinstance(body, dict) else None
    if not isinstance(files, dict):
        raise ValueError("bad manifest")
    return {str(p): (int(v[0]), str(v[1])) for p, v in files.items()}


def _error_reply(rid: Any, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32603, "message": message}}


def merge_d1(a: dict[str, Any] | None, b: dict[str, Any] | None) -> dict[str, Any] | None:
    """Sum two sessions' D1 summaries (home sandbox and a satellite)."""
    if not a or not b:
        return a or b
    out = json.loads(json.dumps(a))
    for k in ("steps", "tool_s", "work_cpu_s", "disk_bytes", "net_bytes", "predicted",
              "predicted_right"):  # fmt: skip
        out[k] = round((out.get(k) or 0) + (b.get(k) or 0), 3)
    for regime, r in (b.get("regimes") or {}).items():
        o = out.setdefault("regimes", {}).setdefault(regime, {"steps": 0, "s": 0.0, "cpu_s": 0.0})
        for f in ("steps", "s", "cpu_s"):
            o[f] = round(o[f] + r.get(f, 0), 3)
    for io, n in (b.get("io") or {}).items():
        out.setdefault("io", {})[io] = out.get("io", {}).get(io, 0) + n
    return out
