"""Minimal synchronous MCP clients (stdio and Streamable HTTP), for harnesses with a
blocking loop."""

from __future__ import annotations

import json
import queue
import subprocess
import threading
import time
from typing import Any

import httpx

PROTOCOL_VERSION = "2025-06-18"


class McpError(RuntimeError):
    pass


class _McpClient:
    def request(self, method: str, params: dict | None = None, timeout: float = 60.0) -> dict:
        raise NotImplementedError

    def notify(self, method: str, params: dict | None = None) -> None:
        raise NotImplementedError

    def initialize(self) -> dict:
        result = self.request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "regal", "version": "0.1"},
            },
        )
        self.notify("notifications/initialized")
        return result

    def list_tools(self) -> list[dict]:
        return self.request("tools/list").get("tools", [])

    def call_tool(self, name: str, arguments: dict, timeout: float = 60.0) -> dict:
        return self.request("tools/call", {"name": name, "arguments": arguments}, timeout)

    def close(self, timeout: float = 10.0) -> None:
        raise NotImplementedError


class McpStdioClient(_McpClient):
    def __init__(self, argv: list[str]) -> None:
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self._lines: queue.Queue[bytes | None] = queue.Queue()
        self._next_id = 0
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            self._lines.put(line)
        self._lines.put(None)  # EOF

    def _send(self, msg: dict[str, Any]) -> None:
        self.proc.stdin.write(json.dumps(msg).encode() + b"\n")
        self.proc.stdin.flush()

    def notify(self, method: str, params: dict | None = None) -> None:
        self._send({"jsonrpc": "2.0", "method": method, **({"params": params} if params else {})})

    def request(self, method: str, params: dict | None = None, timeout: float = 60.0) -> dict:
        self._next_id += 1
        rid = self._next_id
        self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}})
        while True:
            try:
                line = self._lines.get(timeout=timeout)
            except queue.Empty:
                raise McpError(f"{method}: no response within {timeout}s") from None
            if line is None:
                raise McpError(f"{method}: server exited (code {self.proc.poll()})")
            msg = json.loads(line)
            if msg.get("id") != rid or "method" in msg:
                continue  # notifications and server-initiated requests are ignored
            if "error" in msg:
                raise McpError(f"{method}: {msg['error']}")
            return msg.get("result") or {}

    def close(self, timeout: float = 10.0) -> None:
        if self.proc.poll() is not None:
            return
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=timeout)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            self.proc.terminate()
            self.proc.wait()


class McpHttpClient(_McpClient):
    """MCP over Streamable HTTP. Handles JSON and SSE responses; never opens the optional
    GET stream. ``calls`` records each ``tools/call`` as the client saw it (JSON-RPC id,
    wall-clock start, round-trip ms), so the network handoff can be measured against
    the server-side StepEvent with the same request id."""

    def __init__(self, url: str, headers: dict[str, str] | None = None) -> None:
        self.url = url
        self.http = httpx.Client(headers=headers or {}, timeout=None)
        self.session_id: str | None = None
        self.calls: list[dict[str, Any]] = []
        self._next_id = 0
        self._lock = threading.Lock()

    def _post(self, msg: dict[str, Any], timeout: float | None) -> httpx.Response:
        headers = {
            "accept": "application/json, text/event-stream",
            "content-type": "application/json",
            "mcp-protocol-version": PROTOCOL_VERSION,
        }
        if self.session_id:
            headers["mcp-session-id"] = self.session_id
        try:
            resp = self.http.post(self.url, content=json.dumps(msg), headers=headers,
                                  timeout=timeout)  # fmt: skip
        except httpx.TimeoutException:
            raise McpError(f"{msg.get('method')}: no response within {timeout}s") from None
        except httpx.HTTPError as e:
            raise McpError(f"{msg.get('method')}: {type(e).__name__}: {e}") from None
        if sid := resp.headers.get("mcp-session-id"):
            self.session_id = sid
        return resp

    def notify(self, method: str, params: dict | None = None) -> None:
        msg = {"jsonrpc": "2.0", "method": method, **({"params": params} if params else {})}
        resp = self._post(msg, timeout=30)
        if resp.status_code >= 400:
            raise McpError(f"{method}: HTTP {resp.status_code} {resp.text[:200]}")

    def request(self, method: str, params: dict | None = None, timeout: float = 60.0) -> dict:
        with self._lock:
            self._next_id += 1
            rid = self._next_id
        msg = {"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}}
        t_wall, t0 = time.time_ns(), time.monotonic()
        resp = self._post(msg, timeout)
        reply = self._find_reply(resp, rid, method)
        if method == "tools/call":
            self.calls.append({
                "request_id": rid, "name": (params or {}).get("name"), "t_wall_ns": t_wall,
                "client_ms": round((time.monotonic() - t0) * 1000, 3),
                "req_bytes": len(json.dumps(msg)), "resp_bytes": len(resp.content),
            })  # fmt: skip
        if "error" in reply:
            raise McpError(f"{method}: {reply['error']}")
        return reply.get("result") or {}

    @staticmethod
    def _find_reply(resp: httpx.Response, rid: int, method: str) -> dict:
        ctype = resp.headers.get("content-type", "")
        if resp.status_code >= 400 and "json" not in ctype:
            raise McpError(f"{method}: HTTP {resp.status_code} {resp.text[:200]}")
        if ctype.startswith("text/event-stream"):
            candidates = []
            for line in resp.text.splitlines():
                if line.startswith("data:"):
                    try:
                        candidates.append(json.loads(line[5:].strip()))
                    except ValueError:
                        continue
        else:
            try:
                body = resp.json()
            except ValueError:
                raise McpError(f"{method}: HTTP {resp.status_code}, not JSON") from None
            candidates = body if isinstance(body, list) else [body]
        for msg in candidates:
            if isinstance(msg, dict) and msg.get("id") == rid and "method" not in msg:
                return msg
        for msg in candidates:  # e.g. a parse error, answered with id null
            if isinstance(msg, dict) and "error" in msg:
                return msg
        raise McpError(f"{method}: no response for request {rid} (HTTP {resp.status_code})")

    def close(self, timeout: float = 10.0) -> None:
        self.http.close()
