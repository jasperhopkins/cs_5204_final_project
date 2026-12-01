# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository state

- Python 3.12 package managed with `uv` (installed at `~/.local/bin/uv`). Source is in `src/regal/`, tests are in `tests/`.
  - Setup: `uv sync --extra gpu` (the `gpu` extra adds read-only NVML sampling)
  - Test: `uv run pytest`
  - Lint/format: `uv run ruff check . && uv run ruff format .`
  - Run the LLM proxy: `uv run regal-llm-proxy --upstream http://localhost:8000 --port 9000 [--remote]`
  - vLLM (rootless Podman + CDI GPU, bound to 127.0.0.1:8000): `scripts/vllm.sh up|down|logs|status`. Default model is Qwen2.5-Coder-7B-Instruct-AWQ. On the 12 GB laptop GPU that leaves about 33k tokens of KV cache, so only about 2 concurrent requests at 16k context.
  - Smoke test through the proxy: `uv run regal-llm-proxy --upstream http://127.0.0.1:8000 --inject-stream-usage &` then `uv run python scripts/smoke_llm.py [--stream]`
  - mini-SWE-agent behind both proxies (needs `uv sync --all-extras`, vLLM up, and the LLM proxy writing `traces/llm_events.jsonl`): `uv run python -m regal.harness.run_mswea --task-dir tasks/toy_primes --session S [--repeat N]`.
    - Agent commands run only inside a `--network=none` Podman container, through `regal.tools.bash_server` behind `regal-mcp-proxy --container`.
    - `--actions auto` picks text-based actions for Qwen2.5-Coder, whose tool calls vLLM's hermes parser misses.
    - The task's `check.sh` decides `solved` in `traces/S/result.json`.
  - One session's timeline: `uv run python -m regal.analysis.timeline --session S traces/llm_events.jsonl traces/S/tool_events.jsonl`
  - Batch report: `uv run python -m regal.analysis.batch --prefix S`
  - Wrap an MCP stdio server: `uv run regal-mcp-proxy --session S --events traces/tool_events.jsonl -- <server cmd...>`
  - Event bus and approach E: `uv run regal-collector --socket traces/regal.sock --out traces/merged.jsonl`. Then pass `--bus traces/regal.sock` to the LLM proxy and to `run_mswea` (which forwards it to its MCP proxies). Add `--profile traces/profile.jsonl` to both to share approach-C profiles across processes.
  - Node agent (node headroom and in-flight tool calls for placement; `GET /metrics` Prometheus, `GET /v1/node` JSON): `uv run regal-node-agent --port 9100 --socket traces/node.sock`, then pass `--node-agent traces/node.sock` to `run_mswea` (forwarded to its MCP proxies). `--proc`/`--sys` point it at host mounts when containerized; it needs the host network to see the node's interfaces.
  - Mock deployment (full stack with a scripted LLM instead of vLLM; no GPU needed; checks against ground truth): `uv run python scripts/mock_deploy.py [--sequential 3] [--parallel 2]`. Exits non-zero on any failed check. Report goes to `traces/mock-*/report.txt`.
  - Replay predictors over recorded runs: `uv run python -m regal.analysis.predict_eval --prefix S [--traces DIR --llm-events FILE]`
  - Inference router (`regal-router`): `uv run regal-router --worker URL [--worker URL ...] [--discover dns://HOST:PORT] --policy round_robin|least_load|session|cache_aware --port 8080 --log traces/router.jsonl`. Put it behind the LLM proxy with `regal-llm-proxy --upstream http://127.0.0.1:8080 --forward-session` (the proxy strips the session header otherwise). Responses carry `x-regal-worker` and `x-regal-route`. `GET /v1/sessions/{id}` returns a session's LLM usage (calls, tokens, seconds), which the scheduler reads to learn GPU demand.
  - Routing benchmark (mock workers, open-loop agent sessions, every policy on the same workload): `uv run python scripts/route_bench.py [--workers 3 --sessions 24 --rate 0.5 --seed 0]`. Report goes to `traces/route-bench-*/report.txt`.
  - Tool node (remote sandboxes over MCP Streamable HTTP): `uv run regal-tool-node --port 9200 [--profile P --bus SOCK --node-agent SOCK] [--token T]`, then pass `--tool-node http://HOST:9200` to `run_mswea` (token from `REGAL_TOOL_NODE_TOKEN`). The node owns sandbox policy (network off unless `--allow-network`, CPU/memory caps, image allow-list). Datasets: `--dataset NAME=PATH` (pinned) and `--dataset-cache 20g` (staged via `PUT /v1/datasets/NAME`, a tar); a sandbox created with `datasets: [NAME]` gets them read-only at `/data/NAME`. The proxies report calls to the tool node's own socket, which relays them to `--node-agent`; `GET /v1/node` carries predicted in-flight cores and held datasets, and each sandbox a `d1` summary (steps by observed regime and bandwidth class). `mock_deploy.py --tool-node` runs the mock stack through it. Each session gets `tool_client.jsonl` (client-side call times) next to its tool events.
  - Scheduler (D2 + D3b, session admission and (worker, tool node) pairing): `uv run regal-scheduler --cluster cluster.json --policy round_robin|least_load|central_fifo|regal|regal_noadmit|regal_nod1|regal_sesscap|regal_nodata --port 9300 --log traces/sched.jsonl [--gpu-overcommit 2 --router URL]` (cluster file format in `sched/cluster.py`; `worker_slots` and `router` enable GPU-demand admission, `link_bps` prices dataset fetches). `central_fifo` is the centralized baseline; the `regal_no*`/`regal_sesscap` names are ablations. Tool nodes report load at `GET /v1/node`; give each node's tool node `--cpuset` to pin its sandboxes. Then `run_mswea --scheduler http://HOST:9300 --workload LABEL [--data NAME=ARCHIVE.tar]` (sends `x-regal-pin`, which `regal-router` honours; `--data` mounts a dataset, staging it if the node lacks it). `mock_deploy.py --scheduler` runs the mock stack through scheduler, tool node and router.
  - Placement benchmark (4 emulated 4-core nodes on disjoint CPU sets, engine-mode mock workers, open-loop build/debug/chat/scan sessions, a router on the LLM path, every policy): `uv run python scripts/place_bench.py [--sessions 40 --rate 0.8 --seed 0] [--mix build=0.3,debug=0.15,chat=0.15,scan=0.4 --datasets 4 --dataset-mb 300]`; aggregate seeds with `scripts/place_summary.py DIR`. Needs 24 CPUs; control plane on CPUs 0-7. Report goes to `traces/place-bench-*/report.txt`. `regal-mock-llm --host-cpu-ms N --cpuset CPUS` is the engine model (real host CPU per step).
  - Avoid `pkill -f`/`pgrep -f` with a pattern that also appears in your own shell command line: it kills the shell. Kill by PID.
  - Kubernetes: `scripts/k8s.sh build` (Podman image `localhost/regal:dev`), `scripts/k8s.sh load kind|k3s`, `scripts/k8s.sh up mock|gpu`. Manifests are in `deploy/k8s` (kustomize base plus `mock` and `gpu` overlays), and the kind config is `deploy/kind/cluster.yaml`. No cluster tooling is installed on the dev laptop. `tests/test_deploy.py` checks the manifests against the code.
- Phase 1 plan: `docs/phase1-regime-classifier-plan.md`. Inference routing layer and I/O bandwidth classes: `docs/phase2-routing-layer.md`. Placement design (D2/D3b, DistServe lessons) and the tool node: `docs/phase3-placement-design.md`.
- Layout: `events.py` (StepEvent schema, dual-clock `Stamp`), `proxy/` (OpenAI-compatible LLM proxy; MCP stdio proxy), `node/` (`/proc`, cgroup v2, PSI, and NVML sampler; vLLM `/metrics` scraper; `host.py` node-wide readers and `agent.py` node agent), `tools/` (bash MCP server; `node.py` the `regal-tool-node` sandbox service, `node_client.py` its client), `harness/` (mini-SWE-agent adapter and runner), `analysis/` (timeline), `classify/` (approach A rules, timestamp join, approach B heuristics, approach C `profile.py`, approach E `sequence.py`), `collector.py` (event-bus collector; runs E per session), `harness/mock_llm.py` (scripted OpenAI-compatible server with a bounded prefix cache, decode slots and vLLM `/metrics`; scripts in `scripts/mock/`, kept out of `tasks/` because task dirs are copied into the agent's container), `sched/` (`cluster.py` node/worker state from tool nodes, `policy.py` demand learning and placement policies, `service.py` the `regal-scheduler` admission queues and API), `router/` (`radix.py` SGLang-style approximate prefix tree, `policy.py` routing policies, `pool.py` workers with static/DNS discovery, `gateway.py` the `regal-router` app), `deploy/` (Containerfile, Kubernetes manifests).
- Safety: never run code generated by an agent workload directly on the host. Run it in rootless Podman. Anything that needs root (eBPF, dnf) is run by the user.
- Podman does not create a missing `-w` workdir (Docker does). Work done via `podman exec` lands in the container's cgroup, not under the exec caller's process tree, so attribute it through the cgroup. The MCP proxy classifies on the container cgroup (work) and reports the server tree, including the `podman` client (~40–70 ms CPU per call), separately as `observed.harness_cpu_s`.
- Tool steps carry a bandwidth class (`IoClass`: `light`, `disk`, `net`) orthogonal to the regime: bulk copies on NVMe often run CPU-bound. Disk bytes are the larger of the cgroup's `io.stat` delta (device traffic, but buffered writes land on writeback seconds later) and the summed rises of the members' `/proc/<pid>/io` (counted when pages are dirtied, lost when a process exits between samples). `memory.stat` `file_dirty` is lazily flushed (seconds stale) and is not used. The dev laptop's btrfs uses zstd compression, so test with incompressible data (`/dev/urandom`), and coreutils `cp` reflinks (no data moves).
- Do not commit; the user commits.
- `CS5204_Project_Proposal_Final.pdf` (repo root) is the project proposal and the source of truth for scope. Read it with `pdftotext -layout CS5204_Project_Proposal_Final.pdf -`.

## Project: REGAL

REGAL (REgime-aware, Governance-Aware, Locality-aware scheduler) is a CS5204 (Operating Systems) team project. It takes the single-node CPU/GPU-aware scheduling ideas for agentic LLM workloads from Raj et al., arXiv:2511.00739 (CPU-aware micro-batching and mixed CPU/GPU admission control) and extends them to a small cluster of heterogeneous nodes.

Agent workloads, especially ReAct-style loops, keep switching between two regimes: CPU-bound or I/O-bound tool execution, and GPU-bound LLM inference. Tool execution can account for up to 88% of end-to-end latency.

### Planned components (from the proposal)

1. **Runtime regime classifier (Deliverable 1).** Labels each agent step as CPU-tool-bound, GPU-inference-bound, or I/O-bound. It must stay framework-agnostic: use generic signals such as call type, which device is active, and wait state, not hooks specific to one agent framework. It should sit in front of different harnesses (ReAct loops, host-orchestrated pipelines) without changes to them.
2. **Distributed CPU/GPU-aware admission and placement (Deliverable 2).** A cluster-level scheduler with request-type-aware queues for each node class, plus a cluster-wide concurrency policy. That policy keeps CPU oversubscription on one node from starving GPU utilization elsewhere.
3. **Locality and affinity-aware routing (Deliverable 3).** Follow-up inference calls go to nodes that already hold warm KV-cache or session state for that request. Tool calls go to nodes co-located with the data or resources the tool needs.
4. **Stretch goal: compliance-aware scheduling.** Declarative policies (data-residency labels, tool-access scope, trust-domain tags) first narrow the cluster to a feasible node set. The performance-aware placement from Deliverables 2–3 then runs only within that set. Compliance is a hard scheduling constraint here, not a separate interception layer added afterward.

### Design constraints

- Keep the control plane thin. Reuse existing serving infrastructure (e.g., vLLM-style inference servers) instead of building new inference or sandboxing primitives.
- The target is a modest, non-specialized cluster: a handful of mixed CPU-heavy and GPU-heavy nodes, not edge or resource-constrained hardware.

### Evaluation plan

- Workloads: tool-heavy, inference-heavy, and mixed agentic workloads under open-loop arrival.
- Metrics: P50/P90 latency and throughput, compared against locality-blind (load-only or round-robin) and centralized baselines. Deliverable 3 also measures how much redundant recompute is avoided.
- Stretch goal: policy-violation rate and scheduling/enforcement overhead under adversarial or misconfigured placement requests, compared against an unconstrained scheduler.

## Team

Syed Sadain Haider Shah, Michael Esser, Zachary Babka, Jasper Hopkins (Virginia Tech).
