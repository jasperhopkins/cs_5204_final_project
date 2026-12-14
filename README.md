# REGAL: Regime-Aware Scheduling of Agentic LLM Workloads

REGAL (REgime-aware, Governance-Aware, Locality-aware scheduler) is a CS 5204 (Operating Systems, Virginia Tech, Fall 2026) project. AI agents alternate between GPU-bound inference and CPU- or I/O-bound tool calls. REGAL watches unmodified agents at the two protocols they already use (the OpenAI chat API and MCP), labels each step as GPU, CPU or I/O work, learns each workload's demand, and uses it to admit and place agent sessions on a small cluster: near their cached conversation, near free cores, and near their data.

**Paper:** [`paper/`](paper/) (LaTeX source; see `paper/main.tex`). The appendix lists the hardware, every command and the parameters behind each result.

**Team:** Jasper Hopkins, Zachary Babka, Michael Esser, Syed Sadain Haider Shah.

## Components

| Deliverable | What it is | Command |
|---|---|---|
| D1 regime classifier | LLM proxy and MCP proxy that label every step, predicting tool cost from command history | `regal-llm-proxy`, `regal-mcp-proxy`, `regal-collector` |
| D2 admission and placement | Scheduler with heavy/light admission queues and learned CPU and GPU demand per workload | `regal-scheduler` |
| D3a KV locality | Inference router that keeps each session on the worker caching its prompt | `regal-router` |
| D3b tool and data locality | Remote sandbox service with per-node CPU limits and a dataset cache | `regal-tool-node` |
| Support | Node metrics agent; scripted vLLM stand-in for benchmarks | `regal-node-agent`, `regal-mock-llm` |

## Quick start

Requires Linux with cgroup v2, Python 3.12, [uv](https://docs.astral.sh/uv/) and rootless Podman. A GPU is needed only for real inference.

```bash
uv sync --all-extras                    # dependencies, MCP SDK, mini-SWE-agent
uv run pytest                           # test suite (some tests need Podman)
uv run python scripts/mock_deploy.py    # full stack with a scripted LLM, checked against ground truth
```

Real inference (vLLM in Podman, Qwen2.5-Coder-7B-Instruct-AWQ):

```bash
scripts/vllm.sh up
uv run regal-llm-proxy --upstream http://127.0.0.1:8000 --events traces/llm_events.jsonl &
uv run python -m regal.harness.run_mswea --task-dir tasks/toy_primes --session S --repeat 8
uv run python -m regal.analysis.batch --prefix S
```

Benchmarks from the paper (placement needs at least 24 CPUs):

```bash
uv run python scripts/route_bench.py --workers 3 --sessions 24 --rate 0.5 --seed 0   # KV routing
uv run python scripts/place_bench.py --sessions 40 --rate 0.8 --seed 0               # placement
SEEDS="0 1 2" scripts/promise_sweep.sh && uv run python scripts/place_summary.py traces/sweep-promise
```

The placement results run on a four-node cluster *emulated* on one 24-core machine, with simulated GPU workers. Section 4.1 of the paper describes the emulation, and Section 5 discusses which results we expect to hold on real hardware.

**Safety:** code produced by an agent never runs on the host. It runs in rootless Podman sandboxes with no network unless allowed.

## Layout

```
src/regal/
  proxy/      LLM and MCP interception proxies
  classify/   regime rules, command profiles, next-step model
  node/       /proc, cgroup v2, PSI and NVML readers; node agent
  tools/      bash MCP server, tool node, datasets, call offload
  sched/      cluster state, placement policies, scheduler service
  router/     inference router and prefix tree
  harness/    mini-SWE-agent integration, mock LLM
  analysis/   timelines, batch reports, predictor replay
scripts/      vLLM launcher, mock deployment, benchmarks, sweeps
tasks/        toy_primes, the agent task
deploy/       Containerfile and Kubernetes manifests
docs/         proposal, design notes per phase, evaluation status, technical guide
paper/        final report
tests/
```

Raw benchmark output goes to `traces/`, which is not version-controlled.
