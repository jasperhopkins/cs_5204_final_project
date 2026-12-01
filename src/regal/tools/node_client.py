"""Client for ``regal-tool-node``'s sandbox API (see ``regal.tools.node``)."""

from __future__ import annotations

import io
import os
import tarfile
import time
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

    def has_dataset(self, name: str, wait_s: float = 1800) -> bool:
        """Whether the node holds the dataset; waits while another client stages it."""
        deadline = time.monotonic() + wait_s
        while True:
            resp = self.http.get(f"/v1/datasets/{name}")
            if resp.status_code == 404:
                return False
            if resp.status_code != 202 or time.monotonic() > deadline:
                self._check(resp, "dataset")
                return resp.status_code == 200
            time.sleep(0.2)

    def ensure_dataset(
        self, name: str, archive: str | Path, limit_bps: float | None = None
    ) -> bool:
        """Make the node hold the dataset; returns True if this call staged it."""
        if self.has_dataset(name):
            return False
        return bool(self.stage_dataset(name, archive, limit_bps).get("staged"))

    def stage_dataset(
        self, name: str, archive: str | Path, limit_bps: float | None = None
    ) -> dict[str, Any]:
        """Stage a dataset on the node from a tar archive (streamed). Returns its info,
        with ``staged`` false if the node already held it. ``limit_bps`` caps the upload
        rate, to emulate a network link on a single host."""
        resp = self.http.put(
            f"/v1/datasets/{name}",
            content=_read_chunks(Path(archive), limit_bps),
            headers={"content-type": "application/x-tar"},
            timeout=1800,
        )
        return self._check(resp, "stage dataset").json()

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


def _read_chunks(path: Path, limit_bps: float | None, chunk: int = 1 << 20):
    t0, sent = time.monotonic(), 0
    with path.open("rb") as f:
        while data := f.read(chunk):
            yield data
            sent += len(data)
            if limit_bps:
                ahead = sent / limit_bps - (time.monotonic() - t0)
                if ahead > 0:
                    time.sleep(ahead)
