"""MCP stdio server with one ``bash`` tool that runs commands inside a container.

    python -m regal.tools.bash_server --container <id> [--runtime podman]

Commands never run on the host: each call is a ``<runtime> exec`` into an existing
container. Put ``regal-mcp-proxy --container <id>`` in front so the container's
cgroup is attributed to each call.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess

from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel


class BashResult(BaseModel):
    output: str
    returncode: int
    exception_info: str = ""


def build_server(container: str, runtime: str, interpreter: list[str], env: dict[str, str]):
    server = MCPServer("regal-bash")

    @server.tool(description="Execute a bash command in the task container.")
    def bash(command: str, cwd: str = "/", timeout: int = 30) -> BashResult:
        cmd = [runtime, "exec", "-w", cwd]
        for key, value in env.items():
            cmd += ["-e", f"{key}={value}"]
        cmd += [container, *interpreter, command]
        try:
            proc = subprocess.run(
                cmd,
                text=True,
                encoding="utf-8",
                errors="replace",
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=timeout,
            )
            return BashResult(output=proc.stdout, returncode=proc.returncode)
        except subprocess.TimeoutExpired as e:
            out = e.output.decode("utf-8", "replace") if isinstance(e.output, bytes) else e.output
            return BashResult(
                output=out or "",
                returncode=-1,
                exception_info=f"Command timed out after {timeout}s",
            )

    return server


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--container", required=True)
    ap.add_argument("--runtime", default="podman")
    ap.add_argument("--interpreter", default="bash -lc")
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    env = dict(kv.split("=", 1) for kv in args.env)
    build_server(args.container, args.runtime, shlex.split(args.interpreter), env).run("stdio")


if __name__ == "__main__":
    main()
