"""Run mini-SWE-agent on a task with both REGAL proxies in the path.

    uv run regal-llm-proxy --upstream http://127.0.0.1:8000 --events traces/llm_events.jsonl &
    uv run python -m regal.harness.run_mswea --task-dir tasks/toy_primes --repeat 5

LLM calls go to the LLM proxy (tagged with the session header); bash actions go
through regal-mcp-proxy into a sandboxed Podman container. Each run writes
``traces/<session>/``: tool events, tool catalog, trajectory, and result.json.

With ``--tool-node URL`` the sandbox (and its MCP proxy) runs on a ``regal-tool-node``,
possibly on another node; the tool node then owns ``--profile``/``--bus``/
``--node-agent`` for its proxies, and the runner adds ``tool_client.jsonl`` (client-side
call times) to the session's directory.

With ``--scheduler URL`` each session first asks ``regal-scheduler`` for a placement:
the tool node for its sandbox and the inference worker for its LLM calls (sent as the
``x-regal-pin`` header, which ``regal-router`` honours). The session is released when
it ends, naming its sandbox, so the scheduler learns ``--workload``'s CPU demand.

``--data NAME[=ARCHIVE]`` (repeatable) mounts a dataset at ``/data/NAME`` in a tool-node
sandbox. The scheduler is told the session reads it and places it near the data; if the
chosen node doesn't hold it, the runner stages it there from ARCHIVE (a tar file).
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path

import httpx
from minisweagent.agents.default import DefaultAgent
from minisweagent.config import get_config_from_spec
from minisweagent.models.litellm_model import LitellmModel
from minisweagent.models.litellm_textbased_model import LitellmTextbasedModel

from regal.harness.mswea_env import RegalMcpEnvironment


def use_text_actions(mode: str, model_name: str) -> bool:
    if mode != "auto":
        return mode == "text"
    # Qwen2.5-Coder writes tool calls as plain text that vLLM's hermes parser misses.
    return "coder" in model_name.lower()


def admit(
    scheduler: str, session: str, workload: str | None, data: list[str] | None = None
) -> dict:
    resp = httpx.post(
        f"{scheduler.rstrip('/')}/v1/sessions",
        json={
            "session": session,
            "workload": workload,
            "timeout_s": 3600,
            **({"data": data} if data else {}),
        },  # fmt: skip
        timeout=3700,
    )
    if resp.status_code != 200:
        raise SystemExit(f"scheduler refused session {session}: {resp.status_code} {resp.text}")
    return resp.json()


def release(scheduler: str, session: str, sandbox: str | None) -> None:
    try:
        httpx.delete(
            f"{scheduler.rstrip('/')}/v1/sessions/{session}",
            params={"sandbox": sandbox} if sandbox else None,
            timeout=30,
        )
    except httpx.HTTPError as e:
        print(f"warning: could not release {session}: {e}", flush=True)


def run_one(args: argparse.Namespace, session: str, task: str, model_name: str) -> dict:
    out = args.out / session
    out.mkdir(parents=True, exist_ok=True)
    data = list(args.datasets)
    placement = admit(args.scheduler, session, args.workload, data) if args.scheduler else None
    try:
        return _run_placed(args, session, task, model_name, out, placement)
    finally:
        if placement is not None:
            release(args.scheduler, session, placement.get("sandbox"))


def _run_placed(
    args: argparse.Namespace,
    session: str,
    task: str,
    model_name: str,
    out: Path,
    placement: dict | None,
) -> dict:
    tool_node = placement["tool_node"] if placement else args.tool_node
    headers = {"x-regal-session": session}
    if placement and placement.get("worker"):
        headers["x-regal-pin"] = placement["worker"]
    text = use_text_actions(args.actions, model_name)
    base = get_config_from_spec("mini_textbased.yaml" if text else "mini.yaml")
    model_cls = LitellmTextbasedModel if text else LitellmModel
    model = model_cls(
        **base.get("model", {})
        | {
            "model_name": f"hosted_vllm/{model_name}",
            "cost_tracking": "ignore_errors",
            "model_kwargs": base["model"].get("model_kwargs", {})
            | {
                "api_base": args.llm_proxy,
                "api_key": "unused",
                "max_tokens": args.max_tokens,
                **({"temperature": args.temperature} if args.temperature is not None else {}),
                "extra_headers": headers,
            },
        }
    )
    run_args = ["--rm", "--cpus=4", "--memory=4g"]
    if not args.network:
        run_args.append("--network=none")
    env = RegalMcpEnvironment(
        image=args.image,
        cwd="/work",
        env=base.get("environment", {}).get("env", {}),
        run_args=run_args,
        timeout=120,
        session_id=session,
        events_path=str(out / "tool_events.jsonl"),
        catalog_path=str(out / "tool_catalog.json"),
        setup_dir=str(args.task_dir) if args.task_dir else None,
        tool_node=tool_node,
        cpus=4,
        memory="4g",
        network=args.network,
        datasets=list(args.datasets),
        dataset_archives={k: v for k, v in args.datasets.items() if v},
        offload=args.offload,
        proxy_args=[
            *(["--profile", str(args.profile)] if args.profile else []),
            *(["--bus", str(args.bus)] if args.bus else []),
            *(["--node-agent", str(args.node_agent)] if args.node_agent else []),
        ],
    )
    agent_cfg = {k: v for k, v in base["agent"].items() if k != "mode"}
    agent = DefaultAgent(
        model,
        env,
        **agent_cfg
        | {"step_limit": args.step_limit, "cost_limit": 0, "output_path": out / "trajectory.json"},
    )
    if placement is not None:
        placement["sandbox"] = env.container_id  # released with the session
    t0 = time.monotonic()
    try:
        result = agent.run(task)
    except Exception as e:  # e.g. context window exceeded; the trajectory is already saved
        result = {"exit_status": type(e).__name__}
    wall_s = time.monotonic() - t0
    try:
        # Checked directly with `podman exec`, outside the MCP proxy, so it isn't in the trace.
        solved = env.run_check(args.check) == 0 if args.check else None
    finally:
        env.cleanup()
    summary = {
        "session": session,
        "model": model_name,
        "actions": "text" if text else "toolcall",
        "exit_status": result.get("exit_status"),
        "llm_calls": agent.n_calls,
        "solved": solved,
        "tool_node": env.node_id if tool_node else None,
        **(
            {
                "placed_on": placement["node"],
                "worker": placement["worker"],
                "queued_ms": placement["queued_ms"],
            }
            if placement
            else {}
        ),  # fmt: skip
        "wall_s": round(wall_s, 1),
    }
    (out / "result.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task-dir", type=Path, help="copied to /work; TASK.md is the task text")
    ap.add_argument("--task", help="task text (default: <task-dir>/TASK.md)")
    ap.add_argument(
        "--check",
        help="shell command run in /work after the agent stops; exit 0 = solved "
        "(default: `bash check.sh` if <task-dir>/check.sh exists)",
    )
    ap.add_argument("--image", default="docker.io/library/python:3.12-slim")
    ap.add_argument("--llm-proxy", default="http://127.0.0.1:9000/v1")
    ap.add_argument("--model", help="served model name (default: first from /v1/models)")
    ap.add_argument("--session", help="session id, or prefix with --repeat (default: random)")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("traces"))
    ap.add_argument("--step-limit", type=int, default=30)
    ap.add_argument(
        "--temperature",
        type=float,
        help="default: the model's generation_config (greedy decoding makes Qwen-7B loop)",
    )
    ap.add_argument("--max-tokens", type=int, default=2048, help="cap per LLM response")
    ap.add_argument(
        "--actions",
        choices=["auto", "toolcall", "text"],
        default="auto",
        help="toolcall: OpenAI tool calls; text: bash code blocks in the reply; "
        "auto: text for Qwen2.5-Coder models, otherwise toolcall",
    )
    ap.add_argument("--network", action="store_true", help="allow container network access")
    ap.add_argument(
        "--profile",
        type=Path,
        help="approach-C observation log shared by the MCP proxies (and the LLM proxy)",
    )
    ap.add_argument("--bus", type=Path, help="collector socket the MCP proxies publish to")
    ap.add_argument(
        "--node-agent", type=Path, help="node agent socket the MCP proxies report calls to"
    )
    ap.add_argument(
        "--tool-node",
        help="run the sandbox on this regal-tool-node (base URL; token from "
        "$REGAL_TOOL_NODE_TOKEN) instead of locally",
    )
    ap.add_argument(
        "--scheduler", help="ask this regal-scheduler where to run each session (base URL)"
    )
    ap.add_argument("--workload", help="workload label the scheduler learns CPU demand for")
    ap.add_argument("--offload", action="store_true",
                    help="let the tool node run heavy calls on other nodes (scheduler "
                    "policy regal_calls); the task's state must live under /work")  # fmt: skip
    ap.add_argument("--data", action="append", default=[], metavar="NAME[=ARCHIVE]",
                    help="mount dataset NAME at /data/NAME (tool node); stage it from the "
                    "tar ARCHIVE if the node lacks it (repeatable)")  # fmt: skip
    args = ap.parse_args()
    args.datasets = {n: (a or None) for n, _, a in (d.partition("=") for d in args.data)}
    if args.datasets and not (args.tool_node or args.scheduler):
        ap.error("--data needs --tool-node or --scheduler")
    if args.scheduler and args.tool_node:
        ap.error("--scheduler picks the tool node; don't pass --tool-node too")
    if (args.tool_node or args.scheduler) and (args.profile or args.bus or args.node_agent):
        print(
            "note: with --tool-node, --profile/--bus/--node-agent are the tool node's "
            "options; ignored here",
            flush=True,
        )

    task = args.task or (args.task_dir / "TASK.md").read_text()
    if args.check is None and args.task_dir and (args.task_dir / "check.sh").exists():
        args.check = "bash check.sh"
    model_name = args.model or httpx.get(f"{args.llm_proxy}/models").json()["data"][0]["id"]
    prefix = args.session or f"mswea-{uuid.uuid4().hex[:8]}"
    for i in range(args.repeat):
        session = prefix if args.repeat == 1 else f"{prefix}-{i}"
        summary = run_one(args, session, task, model_name)
        print(" ".join(f"{k}={v}" for k, v in summary.items()), flush=True)


if __name__ == "__main__":
    main()
