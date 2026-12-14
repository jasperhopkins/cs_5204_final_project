"""mini-SWE-agent environment that runs every action through REGAL's MCP proxy.

mini-SWE-agent normally runs ``docker exec`` itself. This adapter keeps its container
setup but sends each command as an MCP ``tools/call`` to ``regal.tools.bash_server``,
wrapped by ``regal-mcp-proxy --container <id>``. The agent loop is unchanged; select
it with ``environment_class: regal.harness.mswea_env.RegalMcpEnvironment``.

With ``tool_node`` set, the sandbox runs on that ``regal-tool-node`` instead (possibly
another node), and calls go over MCP Streamable HTTP. The node's MCP proxy records the
events; at cleanup they are copied to ``events_path`` (and the catalog to
``catalog_path``), and the client-side timing of every call goes to
``tool_client.jsonl`` next to ``events_path``.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

from minisweagent.environments.docker import DockerEnvironment, DockerEnvironmentConfig

from regal.harness.mcp_client import McpHttpClient, McpStdioClient
from regal.tools.node_client import ToolNodeClient


class RegalMcpEnvironmentConfig(DockerEnvironmentConfig):
    executable: str = "podman"
    # Sandbox defaults: no network, bounded CPU and memory.
    run_args: list[str] = ["--rm", "--network=none", "--cpus=4", "--memory=4g"]
    session_id: str = "mswea"
    events_path: str = "traces/tool_events.jsonl"
    catalog_path: str | None = None
    setup_dir: str | None = None
    """Host directory copied into the container at ``cwd`` before the run."""
    proxy_args: list[str] = []
    """Extra arguments for regal-mcp-proxy, e.g. ["--interval-ms", "10"]. Local only: a
    tool node configures its own proxies."""
    tool_node: str | None = None
    """Base URL of a regal-tool-node; the sandbox runs there instead of locally."""
    tool_node_token: str | None = None
    """Bearer token for the tool node (default: $REGAL_TOOL_NODE_TOKEN)."""
    cpus: float = 4.0
    memory: str = "4g"
    network: bool = False
    """Sandbox limits on a tool node, which ignores ``run_args``."""
    datasets: list[str] = []
    """Datasets mounted read-only at /data/<name> (tool node only)."""
    dataset_archives: dict[str, str] = {}
    """Tar archives to stage a dataset from when the tool node doesn't hold it."""
    offload: bool = False
    """Let the tool node run single tool calls on other nodes (``regal_calls``): the
    task's state must live under ``cwd``, which is copied there and back."""


class RegalMcpEnvironment(DockerEnvironment):
    def __init__(
        self,
        *,
        config_class: type = RegalMcpEnvironmentConfig,
        logger: logging.Logger | None = None,
        **kwargs,
    ):
        self.client: McpStdioClient | McpHttpClient | None = None
        self.node: ToolNodeClient | None = None
        self.node_id: str | None = None
        super().__init__(config_class=config_class, logger=logger, **kwargs)
        cfg = self.config
        if self.node is not None:
            if cfg.setup_dir:
                self.node.upload_dir(self.container_id, cfg.setup_dir, cfg.cwd)
            self.client = McpHttpClient(
                self.node.mcp_url(self.container_id), headers=self.node.headers
            )
        else:
            if cfg.setup_dir:
                subprocess.run(
                    [
                        cfg.executable,
                        "cp",
                        f"{cfg.setup_dir.rstrip('/')}/.",
                        f"{self.container_id}:{cfg.cwd}",
                    ],
                    check=True,
                )
            self.client = McpStdioClient(self._local_proxy_argv())
        self.client.initialize()
        self.client.list_tools()  # lets the proxy record the tool catalog

    def _env(self) -> dict[str, str]:
        cfg = self.config
        return {k: os.environ[k] for k in cfg.forward_env if k in os.environ} | cfg.env

    def _local_proxy_argv(self) -> list[str]:
        cfg = self.config
        return [
            sys.executable, "-m", "regal.proxy.mcp_proxy",
            "--session", cfg.session_id,
            "--events", cfg.events_path,
            "--container", self.container_id,
            "--container-runtime", cfg.executable,
            *(["--catalog", cfg.catalog_path] if cfg.catalog_path else []),
            *cfg.proxy_args,
            "--",
            sys.executable, "-m", "regal.tools.bash_server",
            "--container", self.container_id,
            "--runtime", cfg.executable,
            "--interpreter", shlex.join(cfg.interpreter),
            *(arg for k, v in self._env().items() for arg in ("--env", f"{k}={v}")),
        ]  # fmt: skip

    def _start_container(self):
        cfg = self.config
        if cfg.tool_node:
            self.node = ToolNodeClient(cfg.tool_node, token=cfg.tool_node_token)
            for name in cfg.datasets:
                archive = cfg.dataset_archives.get(name)
                if archive and self.node.ensure_dataset(name, archive):
                    self.logger.info(f"Staged dataset {name} on the tool node")
            sbx = self.node.create(
                cfg.session_id,
                image=cfg.image,
                cwd=cfg.cwd,
                cpus=cfg.cpus,
                memory=cfg.memory,
                network=cfg.network,
                env=self._env(),
                interpreter=list(cfg.interpreter),
                datasets=list(cfg.datasets) or None,
                offload=cfg.offload or None,
            )
            self.container_id = sbx["id"]  # the sandbox id stands in for the container
            self.node_id = sbx.get("node_id")
            self.logger.info(f"Started sandbox {sbx['id']} on tool node {self.node_id}")
            return
        if cfg.datasets:
            raise ValueError("datasets need a tool node (tool_node=...)")
        # Unlike Docker, Podman refuses a `-w` directory that doesn't exist in the image.
        cwd = self.config.cwd
        self.config.cwd = "/"
        try:
            super()._start_container()
        finally:
            self.config.cwd = cwd
        exe = self.config.executable
        subprocess.run([exe, "exec", self.container_id, "mkdir", "-p", cwd], check=True)

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        assert self.client is not None, "environment not initialized"
        timeout = timeout or self.config.timeout
        args = {
            "command": action.get("command", ""),
            "cwd": cwd or self.config.cwd,
            "timeout": timeout,
        }
        try:
            result = self.client.call_tool("bash", args, timeout=timeout + 30)
            data = result.get("structuredContent") or json.loads(result["content"][0]["text"])
            output = {
                "output": data.get("output", ""),
                "returncode": data.get("returncode", -1),
                "exception_info": data.get("exception_info", ""),
            }
        except Exception as e:
            output = {
                "output": "",
                "returncode": -1,
                "exception_info": f"An error occurred while executing the command: {e}",
                "extra": {"exception_type": type(e).__name__, "exception": str(e)},
            }
        self._check_finished(output)
        return output

    def run_check(self, command: str, timeout: float = 300) -> int:
        """Run a grading command in the sandbox, outside the MCP proxy (so it is not in
        the trace). Returns its exit code."""
        if self.node is not None:
            return self.node.exec(self.container_id, command, self.config.cwd, timeout)[
                "returncode"
            ]
        proc = subprocess.run(
            [self.config.executable, "exec", "-w", self.config.cwd, self.container_id,
             "bash", "-c", command],
            capture_output=True,
            timeout=timeout,
        )  # fmt: skip
        return proc.returncode

    def cleanup(self):
        client = getattr(self, "client", None)
        if client is not None:
            self.client = None
            client.close()
        node = getattr(self, "node", None)
        if node is None:
            super().cleanup()
            return
        sid, self.container_id, self.node = self.container_id, None, None
        if sid is None:
            node.close()
            return
        try:
            node.delete(sid)  # the proxy writes its last events while it shuts down
            self._save_remote_trace(node, sid, client)
        finally:
            node.close()

    def _save_remote_trace(self, node: ToolNodeClient, sid: str, client) -> None:
        cfg = self.config
        events = Path(cfg.events_path)
        events.parent.mkdir(parents=True, exist_ok=True)
        with events.open("a") as f:
            f.write(node.events(sid))
        if cfg.catalog_path and (catalog := node.catalog(sid)) is not None:
            Path(cfg.catalog_path).write_text(catalog)
        if isinstance(client, McpHttpClient) and client.calls:
            with (events.parent / "tool_client.jsonl").open("a") as f:
                for call in client.calls:
                    row = {"session_id": cfg.session_id, "sandbox": sid, "node_id": self.node_id}
                    f.write(json.dumps(row | call) + "\n")
