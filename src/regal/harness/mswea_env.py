"""mini-SWE-agent environment that runs every action through REGAL's MCP proxy.

mini-SWE-agent normally runs ``docker exec`` itself. This adapter keeps its container
setup but sends each command as an MCP ``tools/call`` to ``regal.tools.bash_server``,
wrapped by ``regal-mcp-proxy --container <id>``. The agent loop is unchanged; select
it with ``environment_class: regal.harness.mswea_env.RegalMcpEnvironment``.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
import subprocess
import sys
from typing import Any

from minisweagent.environments.docker import DockerEnvironment, DockerEnvironmentConfig

from regal.harness.mcp_client import McpStdioClient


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
    """Extra arguments for regal-mcp-proxy, e.g. ["--interval-ms", "10"]."""


class RegalMcpEnvironment(DockerEnvironment):
    def __init__(
        self,
        *,
        config_class: type = RegalMcpEnvironmentConfig,
        logger: logging.Logger | None = None,
        **kwargs,
    ):
        self.client: McpStdioClient | None = None
        super().__init__(config_class=config_class, logger=logger, **kwargs)
        cfg = self.config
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
        env = {k: os.environ[k] for k in cfg.forward_env if k in os.environ} | cfg.env
        argv = [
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
            *(arg for k, v in env.items() for arg in ("--env", f"{k}={v}")),
        ]  # fmt: skip
        self.client = McpStdioClient(argv)
        self.client.initialize()
        self.client.list_tools()  # lets the proxy record the tool catalog

    def _start_container(self):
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

    def cleanup(self):
        if getattr(self, "client", None) is not None:
            self.client.close()
            self.client = None
        super().cleanup()
