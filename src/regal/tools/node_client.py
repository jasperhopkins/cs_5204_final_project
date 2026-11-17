"""Client for ``regal-tool-node``'s sandbox API (see ``regal.tools.node``)."""

from __future__ import annotations

import io
import os
import tarfile
from pathlib import Path
from typing import Any

import httpx


class ToolNodeError(RuntimeError):
    pass


class ToolNodeClient:
    def __init__(self, base_url: str, token: str | None = None, timeout: float = 60.0) -> None:
        self.base = base_url.rstrip("/")
        token = token or os.environ.get("REGAL_TOOL_NODE_TOKEN")
        self.headers = {"authorization": f"Bearer {token}"} if token else {}
        self.http = httpx.Client(base_url=self.base, headers=self.headers, timeout=timeout)

    def _check(self, resp: httpx.Response, what: str) -> httpx.Response:
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("error", resp.text)
            except ValueError:
                detail = resp.text
            raise ToolNodeError(f"{what}: HTTP {resp.status_code}: {detail}")
        return resp

    def create(self, session: str, **spec: Any) -> dict[str, Any]:
        """Create a sandbox; ``spec`` is image, cwd, cpus, memory, network, env,
        interpreter. Can take minutes if the node has to pull the image."""
        body = {"session": session, **{k: v for k, v in spec.items() if v is not None}}
        resp = self.http.post("/v1/sandboxes", json=body, timeout=660)
        return self._check(resp, "create sandbox").json()

    def mcp_url(self, sid: str) -> str:
        return f"{self.base}/v1/sandboxes/{sid}/mcp"

    def upload_dir(self, sid: str, src: str | Path, dest: str) -> None:
        """Copy a directory's contents into the sandbox at ``dest`` (like
        ``podman cp src/. container:dest``)."""
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            src = Path(src)
            for child in sorted(src.iterdir()):
                tar.add(child, arcname=child.name)
        resp = self.http.put(
            f"/v1/sandboxes/{sid}/files",
            params={"path": dest},
            content=buf.getvalue(),
            headers={"content-type": "application/x-tar"},
            timeout=300,
        )
        self._check(resp, "upload files")

    def exec(self, sid: str, command: str, cwd: str | None = None, timeout: float = 300) -> dict:
        body = {"command": command, "timeout": timeout, **({"cwd": cwd} if cwd else {})}
        resp = self.http.post(f"/v1/sandboxes/{sid}/exec", json=body, timeout=timeout + 30)
        return self._check(resp, "exec").json()

    def events(self, sid: str) -> str:
        return self._check(self.http.get(f"/v1/sandboxes/{sid}/events"), "events").text

    def catalog(self, sid: str) -> str | None:
        resp = self.http.get(f"/v1/sandboxes/{sid}/catalog")
        return None if resp.status_code == 404 else self._check(resp, "catalog").text

    def delete(self, sid: str) -> None:
        resp = self.http.delete(f"/v1/sandboxes/{sid}", timeout=120)
        if resp.status_code != 404:
            self._check(resp, "delete sandbox")

    def close(self) -> None:
        self.http.close()
