# REGAL technical guide: code, setup and how to run everything

**As of:** 2026-12-13 · **Branch:** `tool-call-placement` (uncommitted work on top of `b9c5610`) · **Tests:** 153 collected

This is the one-stop onboarding document for the REGAL codebase. It explains how to set up a machine, what every component does, how the pieces talk to each other, how to run each experiment, and where results and known limits are written up. The phase docs remain the detailed record. This guide points to them rather than repeating every number:

| Doc | What it covers |
|---|---|
| `CS5204_Project_Proposal_Final.pdf` | Scope; the source of truth (`pdftotext -layout CS5204_Project_Proposal_Final.pdf -`) |
| `docs/phase1-regime-classifier-plan.md` | D1 plan, signals, approaches A–F, early measurements |
| `docs/work-manifest.md` | Phase 1 snapshot (2026-10-02); older than this guide |
| `docs/phase1-progress-report.md` | Approaches C and E, event bus, mock deployment, real vLLM results |
| `docs/phase2-routing-layer.md` | `regal-router`, routing benchmark, I/O bandwidth classes, Kubernetes |
| `docs/phase3-placement-design.md` | Tool node, scheduler (D2/D3b), DistServe lessons, call-level placement (§9) |
| `docs/mvp-status.md` | Current results, the deliverable checklist, what to change in the slides |
| `CLAUDE.md` | A condensed command reference (kept in sync with the code) |

---

## 1. What REGAL is, in one page

Agentic LLM workloads (ReAct-style loops) alternate between **GPU-bound inference** and **CPU- or I/O-bound tool execution**. REGAL schedules such workloads across a small heterogeneous cluster. It extends the single-node ideas of Raj et al. (arXiv:2511.00739) to a cluster. It has three deliverables plus a stretch goal:

| Deliverable | What it is | Where in the code | Status |
|---|---|---|---|
| **D1** Runtime regime classifier | Labels each agent step `GPU_INFER` / `CPU_TOOL` / `IO_TOOL` (plus a bandwidth class `light`/`disk`/`net`), framework-agnostically, by observing the agent at protocol boundaries (OpenAI API and MCP) | `proxy/`, `node/`, `classify/`, `collector.py` | Done |
| **D2** CPU/GPU-aware admission and placement | Cluster scheduler: heavy/light admission queues, demand learned per workload, GPU-side admission by expected decode-slot demand | `sched/` (`regal-scheduler`) | Done; emulated cluster only |
| **D3a** KV/session locality | Inference router with session-affinity and SGLang-style cache-aware routing; the scheduler pins each session to a worker | `router/` (`regal-router`) | Done; mock workers only |
| **D3b** Tool/data co-location | Remote sandboxes on tool nodes, datasets per node, placement that prices missing bytes | `tools/node.py`, `tools/datasets.py`, `sched/` | Done |
| Stretch: compliance-aware scheduling | Policy filters narrow the feasible node set first | (extension slot in the router, §3.2 of phase 2) | Not started |

**Design stance:**
- Keep the control plane thin and reuse existing serving infrastructure (vLLM, Podman). REGAL does not build inference or sandboxing primitives.
- The agent harness stays **unchanged**. REGAL sits in front of it as two proxies, and the scheduler is consulted only once per session, off the data path.
- Placement is **session-level**: a session's KV cache and sandbox workspace are the heavy state, so the (inference worker, tool node) pair is picked at admission and kept. Per-call placement (`regal_calls`) was built and measured, but it did not beat session-level placement (§9.4).

---

## 2. Machine setup

### 2.1 What the dev box has

All results so far come from one laptop: Fedora-based (Nobara), kernel 7.x, Core Ultra 9 275HX (24 cores: P-cores 0–7, E-cores 8–23), RTX 5070 Ti 12 GB, NVMe with **btrfs + zstd compression**. That last point matters for I/O tests (§12).

### 2.2 Prerequisites

| Need | For | Notes |
|---|---|---|
| Python 3.12 | everything | `requires-python >= 3.12` |
| `uv` | env and deps | installed at `~/.local/bin/uv`; the lockfile is `uv.lock` |
| Rootless **Podman** | sandboxes, vLLM, image builds | Podman does **not** create a missing `-w` workdir (Docker does) |
| cgroup v2 with delegation to the user | per-container CPU/I/O attribution | default on modern Fedora |
| NVIDIA driver + NVIDIA Container Toolkit **CDI** spec | vLLM on the GPU | check with `nvidia-ctk cdi list`; needs root to install |
| ≥ 24 CPUs | `place_bench.py` | 4 emulated nodes × 4 cores plus 8 for the control plane |
| `kind`/`k3s`/`kubectl` | Kubernetes path only | **not installed** on the dev laptop |

**Rules for the team:**
- **Never run agent-generated code on the host.** It always runs in rootless Podman, with `--network=none` unless explicitly allowed.
- Anything that needs root (eBPF, `dnf`, k3s install, NVIDIA toolkit) is done by a human, not by scripts or by Claude.
- Don't `pkill -f`/`pgrep -f` with a pattern that also appears in your own shell command line: you will kill your shell. Kill by PID.

### 2.3 Install

```bash
uv sync                    # core: httpx, starlette, uvicorn
uv sync --extra gpu        # + nvidia-ml-py (read-only NVML sampling)
uv sync --all-extras       # + mcp SDK and mini-swe-agent (needed for any agent run)
```

The dev group (`pytest`, `pytest-asyncio`, `ruff`, `mcp`) is installed by default with `uv sync`.

| Extra | Packages | Needed for |
|---|---|---|
| (core) | `httpx`, `starlette`, `uvicorn` | proxies, router, scheduler, tool node, node agent |
| `gpu` | `nvidia-ml-py` | GPU utilization sampling |
| `agents` | `mcp>=2.2`, `mini-swe-agent>=2.4.6` | `run_mswea`, `bash_server`, `mock_deploy.py`, benchmarks |

### 2.4 Verify the install

```bash
uv run pytest                                  # 153 tests; some need Podman
uv run ruff check . && uv run ruff format .    # lint + format (line length 100, py312; rules E,F,I,B,UP)
uv run python scripts/mock_deploy.py           # full stack with a scripted LLM, no GPU; exit 0 = all checks pass
```

Known flake: 1 of 10 full test runs on 2026-12-05 failed once, and the test was not identified. If it happens, rerun with `uv run pytest -rf` and note which test failed.

### 2.5 vLLM (real inference)

`scripts/vllm.sh up|down|logs|status` runs vLLM's OpenAI server in rootless Podman, bound to **127.0.0.1:8000** only.

| Env var | Default |
|---|---|
| `VLLM_IMAGE` | `vllm/vllm-openai` pinned by digest (vLLM 0.30.0, torch 2.13, CUDA 13.0) so the team runs one build |
| `VLLM_MODEL` | `Qwen/Qwen2.5-Coder-7B-Instruct-AWQ` |
| `VLLM_MAX_LEN` | 16384 |
| `VLLM_GPU_UTIL` | 0.85 |
| `VLLM_TOOL_PARSER` | `hermes` |
| `HF_HOME` | `~/.cache/huggingface` (mounted into the container) |

- Flags always passed: `--enable-prefix-caching --enable-prompt-tokens-details --enable-auto-tool-choice`.
- `--security-opt=label=disable` is required on Fedora's SELinux for CDI GPU access.
- On the 12 GB GPU the model leaves about **33k tokens of KV cache**: about 2 concurrent requests at 16k context.
- The first `up` downloads the model and waits up to 15 min for `/health`.

Smoke test:

```bash
uv run regal-llm-proxy --upstream http://127.0.0.1:8000 --inject-stream-usage &
uv run python scripts/smoke_llm.py [--stream]
```

---

## 3. Repository map

```
src/regal/
  events.py            StepEvent schema, dual-clock Stamp, Regime, IoClass, Phase
  sessions.py          per-session step numbering, previous-step RETURN stamp
  sinks.py             JsonlSink, MemorySink, SocketSink (event bus), TeeSink
  collector.py         regal-collector: event bus, merged log, approach E
  proxy/
    llm_proxy.py       OpenAI-compatible LLM proxy (Starlette + httpx)
    __main__.py        regal-llm-proxy CLI
    mcp_proxy.py       regal-mcp-proxy: MCP stdio relay + sampling + classification
  node/
    procfs.py          /proc readers (stat, threads, io, ctx switches, children, net)
    cgroup.py          cgroup v2 snapshots (cpu.stat, io.stat, io.pressure, members, netns)
    sampler.py         background sampler (20 ms default)
    gpu.py             read-only NVML
    vllm_metrics.py    vLLM /metrics scraper (old and new metric names)
    host.py            node-wide readers (CPU, mem, disks, NICs, PSI)
    agent.py           regal-node-agent: headroom + in-flight tool calls
  classify/
    rules.py           approach A (call-type rules)
    join.py            sample/step join, features, approach B thresholds, io_class
    profile.py         approach C (per-command online profiles, shared log)
    sequence.py        approach E (n-gram next-step model)
  harness/
    mswea_env.py       mini-SWE-agent environment that routes bash through MCP
    mcp_client.py      MCP stdio and Streamable HTTP clients
    run_mswea.py       runner: one or more agent sessions on a task
    mock_llm.py        regal-mock-llm: scripted vLLM stand-in (cache, slots, engine CPU)
  router/
    radix.py           SGLang-style approximate prefix tree (text, multi-tenant)
    policy.py          round_robin, least_load, session, cache_aware
    pool.py            workers: static or DNS discovery, health, metrics
    gateway.py         regal-router app
  tools/
    bash_server.py     MCP server with one `bash` tool -> podman exec
    node.py            regal-tool-node: remote sandboxes over MCP Streamable HTTP
    node_client.py     its client
    datasets.py        pinned + staged (LRU) datasets, safe tar extraction
    d1.py              per-sandbox D1 summaries; relay to the node agent
    offload.py         call-level placement: satellites, cwd sync
  sched/
    cluster.py         cluster file, node/worker state, tool-node polling
    policy.py          demand learning, session policies, CallPlacer
    service.py         regal-scheduler: queues, admission, release/learning, API
  analysis/
    timeline.py        one session's merged timeline
    batch.py           batch report over sessions
    predict_eval.py    replay predictors over recorded traces
scripts/
  vllm.sh              vLLM in Podman
  smoke_llm.py         LLM proxy smoke test
  mock_deploy.py       full-stack mock deployment with ground-truth checks
  mock/toy_primes.json scripted LLM replies (kept out of tasks/ on purpose)
  route_bench.py       D3a routing benchmark
  place_bench.py       D2/D3b placement benchmark (emulated 4-node cluster)
  place_summary.py     aggregate place_bench runs across seeds
  promise_sweep.sh     the sweep behind docs/mvp-status.md
  k8s.sh               build/load/up/down for Kubernetes
tasks/toy_primes/      the one real task: fix primes.py so the tests pass
deploy/                Containerfile, kustomize base + mock/gpu overlays, kind config
tests/                 153 tests (see §10)
traces/                all run output (gitignored; lives only on the machine that made it)
```

About 9,400 lines of Python in `src/regal`, 3,400 in tests and 2,200 in scripts. The console scripts are defined in `pyproject.toml`:

| Command | Entry point |
|---|---|
| `regal-llm-proxy` | `regal.proxy.__main__:main` |
| `regal-mcp-proxy` | `regal.proxy.mcp_proxy:main` |
| `regal-collector` | `regal.collector:main` |
| `regal-node-agent` | `regal.node.agent:main` |
| `regal-mock-llm` | `regal.harness.mock_llm:main` |
| `regal-router` | `regal.router.gateway:main` |
| `regal-tool-node` | `regal.tools.node:main` |
| `regal-scheduler` | `regal.sched.service:main` |

---

## 4. Architecture

### 4.1 Single node (D1)

```
 mini-SWE-agent (unchanged loop)
   │ LiteLLM, header x-regal-session              │ RegalMcpEnvironment.execute()
   ▼                                              ▼
 regal-llm-proxy :9000 ──► vLLM :8000         regal-mcp-proxy --container <id>   (MCP stdio)
   │ StepEvent(kind=llm)                          │ StepEvent(kind=tool), samples container cgroup
   │                                              ▼
   │                                          regal.tools.bash_server ──podman exec──► sandbox
   │                                              │                                  (--network=none)
   ├──► traces/llm_events.jsonl                   ├──► traces/<session>/tool_events.jsonl
   └──► --bus SOCK ──► regal-collector ◄──────────┘    --node-agent SOCK ──► regal-node-agent
                        merged.jsonl, approach E                             /metrics, /v1/node
```

### 4.2 Cluster (D2 + D3)

```
 harness ─POST /v1/sessions──► regal-scheduler ──GET /v1/node (1 s)──► tool nodes (one per node)
         ◄─{tool_node, worker}─┘   heavy | light queues               ▲
                                   demand per workload (EWMA)         │ GET /v1/sessions/{id}
         ─sandbox + MCP (HTTP)──► regal-tool-node ─► regal-mcp-proxy ─► bash_server ─► podman
         ─LLM calls, x-regal-pin──► regal-llm-proxy --forward-session ─► regal-router ─► workers
         ─DELETE /v1/sessions/{id}?sandbox=…  (scheduler learns cpu_s, tool_s, D1 summary, GPU usage)
```

The scheduler is **not on the data path**: one call at admission and one at release per session. The exception is `regal_calls`, where tool nodes also ask it about heavy calls.

### 4.3 Clocks and joins

Every `Stamp` holds `mono_ns` (`CLOCK_MONOTONIC`: durations and same-node joins with samples and eBPF) and `wall_ns` (`CLOCK_REALTIME`: cross-node correlation only, assuming chrony). `timeline` orders by monotonic stamps, which is correct only on one host. Cross-host timelines are an open item.

---

## 5. D1: the regime classifier

### 5.1 The event schema (`events.py`)

Each agent step becomes one `StepEvent`:

| Field | Meaning |
|---|---|
| `session_id`, `step_idx`, `node_id`, `kind` (`llm`/`tool`) | identity |
| `name`, `profile_key` | tool name or endpoint; history key such as `bash:python -m unittest` or `llm:<model>` |
| `stamps: {Phase: Stamp}` | `recv → forward → first_byte → last_byte → return` (plus `proc_start/proc_exit`) |
| `prev_return` | previous step's RETURN; the gap to this RECV is agent-side orchestration time |
| `predicted: Prediction` | made at dispatch: `regime`, `confidence`, `est_duration_ms`, `source` (`A`/`C`), `est_cpu_ratio`, `io_class`, `est_disk_bps`, `est_net_bps` |
| `observed: Observation` | after the step: `regime`, `cpu_ratio`, `blocked_frac`, `disk_bytes`, `other_io_bytes`, `net_bytes`, `io_stall_s`, `io_class`, `gpu_util`, `cpu_s` (work), `harness_cpu_s` |
| `llm: LlmInfo` | model, stream, status, prompt/cached/completion tokens, `finish_reason`, requested tools, `worker` |
| `tool: ToolInfo` | MCP server, JSON-RPC id, argument size and keys, error, cancelled, `concurrent` |

Schema changes have been **additive only**, and old traces still load via `StepEvent.from_dict`. Keep it that way.

### 5.2 Interception: the two proxies

**`regal-llm-proxy`** (`proxy/llm_proxy.py`) is a Starlette catch-all route that relays to `--upstream` with httpx and supports both streaming (SSE) and non-streaming responses.
- It records tokens, cached tokens, `finish_reason` and requested tools.
- `--inject-stream-usage` adds `stream_options.include_usage` so streamed calls report tokens.
- If the upstream is down, it returns 502 and still writes an event.
- `--forward-session` passes `x-regal-session` upstream (needed when the upstream is `regal-router`; otherwise the header is stripped) and records `x-regal-worker`.
- `--remote` marks the upstream as outside the cluster, so approach A labels its calls `IO_TOOL` instead of `GPU_INFER`.
- Flags: `--upstream` (required), `--host 127.0.0.1`, `--port 9000`, `--node-id`, `--events traces/events.jsonl`, `--profile`, `--bus`.

**`regal-mcp-proxy`** (`proxy/mcp_proxy.py`) spawns the real MCP server (`-- <server cmd...>`) and relays newline-delimited JSON-RPC **byte for byte** (256 MiB line limit). It:
- timestamps every `tools/call`, records the `tools/list` catalog, cancellations, errors and concurrency;
- samples **two targets separately**: the *work* (the container's cgroup, via `--container <id>` or `--cgroup PATH`) and the *harness* (the MCP server's process tree, including the `podman exec` client, ~40–70 ms CPU per call). The harness cost goes to `observed.harness_cpu_s`, so it doesn't pollute the label;
- predicts at RECV (A + C) and labels after RETURN (B);
- forwards SIGTERM/SIGINT;
- flags: `--session` (or `REGAL_SESSION_ID`), `--events traces/tool_events.jsonl`, `--catalog`, `--tool-table JSON`, `--container`, `--cgroup` (repeatable), `--interval-ms 20`, `--gpu`, `--profile`, `--bus`, `--node-agent`.

Why the cgroup: work done through `podman exec` lands in the **container's** cgroup, not under the exec caller's process tree. Attribute it through the cgroup.

### 5.3 The approaches

| Approach | File | When | How |
|---|---|---|---|
| **A**: call-type rules | `classify/rules.py` | at dispatch, free | local LLM → `GPU_INFER` (0.95); remote LLM → `IO_TOOL` (0.9); tool → lookup in `--tool-table` (0.7), otherwise `UNKNOWN` |
| **B**: sampled thresholds | `classify/join.py` | after the step | joins 20 ms samples to the step window. CPU ratio ≥ 0.5 → `CPU_TOOL`; ≤ 0.2 → `IO_TOOL`; in between, a step is CPU-bound if ≥ 50% of samples have a runnable thread |
| **C**: per-command profiles | `classify/profile.py` | at dispatch | `command_key` reduces a shell command to its working programs (`cd /work && python -m unittest -v` → `python -m unittest`; chains up to 3, e.g. `sed+pytest`; setup commands dropped, wrappers unwrapped, heredoc bodies ignored, subcommands kept for pip/git/etc.). Per key: EWMA (α 0.3) of duration, CPU ratio, disk/net bytes/s, and decayed votes for regime and io_class. A key is trusted after `MIN_N = 2` observations. A confident C overrides A |
| **E**: next-step sequence | `classify/sequence.py`, run in `collector.py` | one LLM call ahead | n-gram (default order 4 = two tool steps back) with backoff; predicts the session's next tool step and its regime when the previous step finishes |
| D (supervised ML), F (semantic cold start) | | | not started |

**Profile sharing.** `ProfileStore` appends one JSON line per finished step to a shared JSONL log under `flock`. Each process replays the lines it hasn't seen before predicting, so all proxies on a node hold identical profiles and new sessions start warm, with no central service on the dispatch path.

### 5.4 Bandwidth class (`IoClass`)

The bandwidth class is a second axis, orthogonal to the regime, because bulk copies on NVMe often run **CPU-bound** (a 300 MB `dd oflag=direct` has CPU ratio 0.66).
- A step is bulk on a resource when it moves ≥ 16 MiB at an average of ≥ 4 MiB/s.
- If it is bulk on both, `net` wins over `disk`.
- Disk bytes are the larger of the cgroup `io.stat` delta and the summed **rises** of the members' `/proc/<pid>/io`. Buffered writes reach `io.stat` only at writeback, seconds later; per-process counters vanish when the process exits.
- `memory.stat` `file_dirty` is lazily flushed and is **not** used.
- Network bytes are rx+tx of the sandbox's own network namespace, excluding `lo`.
- Stall time comes from the cgroup's `io.pressure`. It is recorded, not yet used for the label.
- Known gap: a buffered writer that lives less than one 20 ms sample is undercounted. The fix would be eBPF (needs root).

### 5.5 Event bus and collector

- `SocketSink` is fire-and-forget newline JSON over a Unix socket. It never blocks a proxy, and it drops and counts events while the collector is down. The JSONL files remain the durable record.
- `regal-collector --socket traces/regal.sock --out traces/merged.jsonl [--order 4]` writes `{event, collected, next, next_tool}` per event.
- Query: send `{"op":"predict","session_id":S}` on the socket to get the latest `{next, next_tool}`.
- It is the only place where a session's LLM and tool steps meet, so approach E and the best LLM-duration estimate (keyed on model + previous tool) live here.

### 5.6 Node agent (`regal-node-agent`)

`uv run regal-node-agent --port 9100 --socket traces/node.sock [--interval 1 --window 10 --proc /host/proc --sys /host/sys]`

- `GET /metrics` (Prometheus) and `GET /v1/node` (JSON).
- **Node data:** CPU cores busy/free, memory, PSI, per-disk throughput/IOPS/latency/queue depth/busy fraction, and per-NIC rx/tx and link speed.
- **Tool data:** in-flight calls by predicted regime and io_class, with expected cores and bandwidth; completed calls by observed class, with work and harness CPU and bytes.
- Proxies report over the socket:
  - `{"op":"tool_start", session_id, step_idx, profile_key, regime, est_cpu_ratio, est_duration_ms, io_class, est_disk_bps, est_net_bps, cgroups}`
  - `{"op":"tool_end", session_id, step_idx, regime, cpu_s, harness_cpu_s, io_class, disk_bytes, net_bytes}`
- A call is in flight until its end message or until its proxy's connection closes, so a crashed proxy can't leave phantom load.
- When containerized, `--proc`/`--sys` point at host mounts, and the agent needs the host network to see the node's interfaces.

---

## 6. The agent harness

- **Agent:** mini-SWE-agent, unchanged. `harness/mswea_env.py` provides `RegalMcpEnvironment`. It keeps mini-SWE-agent's container setup but sends each command as an MCP `tools/call` to `regal.tools.bash_server`, wrapped by `regal-mcp-proxy --container <id>`.
- **Remote mode:** with a tool node, it uses MCP Streamable HTTP (`McpHttpClient`) instead of stdio. At cleanup it copies the remote events and catalog back and writes client-side call times to `tool_client.jsonl`.
- **Actions:** `--actions auto` picks text-based actions (bash code blocks in the reply) for Qwen2.5-Coder, because vLLM's hermes parser misses its tool calls. Other models use `toolcall`.
- **Task:** `tasks/toy_primes/`. `TASK.md` is the prompt, the directory is copied into `/work`, and `check.sh` decides `solved` (it also verifies `test_primes.py` was not modified, by SHA-256). `scripts/mock/` holds mock scripts outside `tasks/` because task directories get copied into the agent's container.

```bash
uv sync --all-extras
scripts/vllm.sh up
uv run regal-llm-proxy --upstream http://127.0.0.1:8000 --events traces/llm_events.jsonl &
uv run python -m regal.harness.run_mswea --task-dir tasks/toy_primes --session S [--repeat N]
```

| `run_mswea` flag | Default | Purpose |
|---|---|---|
| `--task-dir`, `--task`, `--check` | | task directory, prompt override, grader (default `bash check.sh`) |
| `--image` | `docker.io/library/python:3.12-slim` | sandbox image |
| `--llm-proxy` | `http://127.0.0.1:9000/v1` | where LLM calls go |
| `--model` | first from `/v1/models` | |
| `--session`, `--repeat` | random, 1 | with `--repeat N`, sessions are `S-0 … S-(N-1)` |
| `--step-limit`, `--max-tokens`, `--temperature` | 30, 2048, model default | greedy decoding makes Qwen-7B loop |
| `--actions` | `auto` | `auto`/`toolcall`/`text` |
| `--network` | off | allow sandbox network |
| `--profile`, `--bus`, `--node-agent` | | local mode: shared C log, collector socket, node agent socket |
| `--tool-node URL` | | run the sandbox on a tool node (token from `REGAL_TOOL_NODE_TOKEN`) |
| `--scheduler URL`, `--workload LABEL` | | ask the scheduler for placement; the label is what demand is learned per |
| `--offload` | | opt this sandbox into call-level offload (`regal_calls`) |
| `--data NAME[=ARCHIVE]` | | mount a dataset at `/data/NAME`, staging it from a tar if needed |

`--scheduler` and `--tool-node` are mutually exclusive. With either, `--profile/--bus/--node-agent` belong to the tool node and are ignored by the runner.

**Output per session:** `traces/<session>/` holds `tool_events.jsonl`, `tool_catalog.json`, `trajectory.json`, `result.json` (with `solved`), and `tool_client.jsonl` in remote mode.

---

## 7. D3a: the inference router (`regal-router`)

```bash
uv run regal-router --worker URL [--worker URL ...] [--discover dns://HOST:PORT] \
  --policy round_robin|least_load|session|cache_aware --port 8080 --log traces/router.jsonl
uv run regal-llm-proxy --upstream http://127.0.0.1:8080 --forward-session
```

**Request path:**
1. Candidates are the healthy workers that serve the model. This is the extension point for the governance filter and admission.
2. The policy picks one and gives a reason (`rr`, `least_load`, `session`, `prefix`, `cold`, `imbalanced`).
3. The request is relayed unchanged; SSE passes through. A refused connection marks the worker down and retries once elsewhere. Nothing is retried after a worker accepts a request (completions aren't idempotent).
4. The response gets `x-regal-worker` and `x-regal-route`, and one decision-log line is written.

**`x-regal-pin`:** the scheduler's chosen worker; the router honours it while that worker is healthy.

| Policy | Rule |
|---|---|
| `round_robin` | cycle |
| `least_load` | fewest in-flight requests through the router |
| `session` | rendezvous hash of the session id; a leaving worker moves only its own sessions |
| `cache_aware` | SGLang's rule. If the pool is imbalanced (max − min > `--balance-abs` 4 and max > `--balance-rel` · min), pick the least loaded. Otherwise, if the longest cached prefix covers > `--cache-threshold` of the prompt, pick its most recent holder. Otherwise pick the smallest tree. Per-worker tree size is capped at `--max-tree-chars` by LRU |

`router/radix.py` is a shared, edge-compressed prefix tree over **text**, not tokens: the router doesn't tokenize, and for a fixed model and template a text prefix implies a token prefix.

**Endpoints:** `/v1/models`, `/v1/router` (pool state), `GET /v1/sessions/{id}` (per-session calls, prompt/cached/completion tokens and seconds, which the scheduler uses to learn GPU demand), `/metrics`, `/healthz`, `/readyz`, and a catch-all relay.

**Discovery:** `--discover dns://inference.regal.svc.cluster.local:8000` re-resolves every poll (1 s), and each A record is a worker (a Kubernetes headless Service, so no RBAC is needed). Each poll checks `/health` and scrapes `/metrics`; every 10th poll refreshes `/v1/models`.

**Benchmark:** `uv run python scripts/route_bench.py [--workers 3 --sessions 24 --rate 0.5 --seed 0]` runs every policy on fresh mock workers with an identical workload. Result: `session`/`cache_aware` recompute **2.4–2.9× less prefill**, with ~25% lower median TTFT. SGLang's rule *herds* sessions onto one worker (52–55% of calls), because a shared system prompt clears its cache threshold, so plain session affinity beat it (phase 2 §4).

---

## 8. D3b: the tool node (`regal-tool-node`)

```bash
uv run regal-tool-node --port 9200 [--profile P --bus SOCK --node-agent SOCK] [--token T] \
  [--cpuset 8-11] [--dataset NAME=PATH ...] [--dataset-cache 20g] [--scheduler URL --advertise URL]
```

Remote sandboxes over MCP Streamable HTTP. The MCP proxy must run where the container runs (it samples the container's cgroup), so the tool node runs one unchanged stdio `regal-mcp-proxy` per sandbox and bridges it to HTTP. Any MCP-over-HTTP client works, including the official SDK with no REGAL code (tested).

**Sandbox policy is owned by the node; clients can never pass raw `podman run` arguments:**
- `--network=none` unless started with `--allow-network`;
- `--max-cpus`, `--max-memory 8g`, `--max-sandboxes`;
- image allow-list (`--image`, repeatable; `--any-image` to disable);
- `--idle-timeout` reaping;
- binds 127.0.0.1 by default;
- optional bearer token (`--token` / `REGAL_TOOL_NODE_TOKEN`);
- `--cpuset` pins all sandboxes;
- all sandboxes are removed on shutdown.

| Endpoint | Purpose |
|---|---|
| `POST /v1/sandboxes` | create: `{session, image, cwd, cpus, memory, network, env, interpreter, datasets, offload}` → `{id, session, node_id, mcp}` |
| `PUT /v1/sandboxes/{id}/files?path=/work` | upload a tar (`podman cp -`) |
| `POST /v1/sandboxes/{id}/mcp` | MCP Streamable HTTP (JSON responses; `GET`/`DELETE` → 405) |
| `POST /v1/sandboxes/{id}/exec` | untraced command, for graders |
| `GET /v1/sandboxes/{id}/events`, `/catalog` | the sandbox's tool StepEvents (JSONL) and catalog |
| `GET /v1/sandboxes`, `GET /v1/sandboxes/{id}`, `DELETE /v1/sandboxes/{id}` | list (usage: `cpu_s`, `tool_s`, `active_s`, `d1` summary, offloads), get, delete |
| `GET /v1/node` | cores, busy cores over 5 s, `inflight.expected_cores` (D1), sandbox count, held datasets |
| `GET /v1/datasets`, `GET/PUT /v1/datasets/{name}` | list, status (202 while an upload is in progress), stage a tar |
| `GET .../manifest`, `POST .../pack`, `PUT .../tree`, `POST .../remove` | peer endpoints for call offload (§9.4) |
| `GET /healthz` | liveness (no token needed) |

**Datasets** (`tools/datasets.py`):
- Pinned datasets are `--dataset NAME=PATH`. Staged datasets go to an LRU cache of size `--dataset-cache`; a dataset mounted by a live sandbox is never evicted, and `0` refuses staging.
- Extraction uses `tarfile`'s `data` filter: no absolute paths, escaping links or devices.
- Concurrent uploads of the same name are serialized.
- Sandboxes get datasets read-only at `/data/<name>`.

**D1 relay** (`tools/d1.py`): each sandbox's MCP proxy reports to the tool node's own socket. The tool node keeps a per-sandbox D1 summary (steps by observed regime and bandwidth class) and relays every message to `--node-agent` over one upstream connection per proxy.

**Handoff cost** (measured over 64 real calls): client round trip minus the node's RECV→RETURN is P50 3.2 ms over loopback, against 162 ms median tool steps. Per-call tool/LLM proximity isn't worth optimizing; session-scoped state is what to place (phase 3 §3.1, §6.5).

---

## 9. D2: the scheduler (`regal-scheduler`)

```bash
uv run regal-scheduler --cluster cluster.json --policy regal --port 9300 --log traces/sched.jsonl \
  [--overcommit 1.0 --light-cores 1.0 --prior-cores 1.0 --gpu-overcommit 2.0 --router URL]
uv run python -m regal.harness.run_mswea --scheduler http://HOST:9300 --workload LABEL [--data NAME=ARCHIVE.tar] ...
```

### 9.1 Cluster file

```json
{"worker_max_sessions": 6,
 "worker_slots": 4, "worker_tpot_ms": 20, "worker_prefill_ms_per_1k": 50,
 "router": "http://10.0.0.1:8080", "link_bps": 125000000,
 "nodes": [
   {"name": "gpu0", "class": "gpu", "tool_node": "http://10.0.0.1:9200",
    "workers": ["http://10.0.0.1:8000"], "reserve_cores": 1},
   {"name": "cpu0", "class": "cpu", "tool_node": "http://10.0.0.2:9200"}]}
```

| Key | Meaning |
|---|---|
| `reserve_cores` | cores kept free for the inference engine's host side on GPU nodes |
| `worker_max_sessions` | session cap used by session-count admission (`regal_sesscap`, `central_fifo`) |
| `worker_slots` | decode slots (vLLM `max_num_seqs`), filled by GPU-demand admission |
| `worker_kv_sessions` | optional hard cap on sessions, from KV memory |
| `worker_tpot_ms`, `worker_prefill_ms_per_1k` | convert token counts into GPU seconds |
| `router` | the `regal-router` to read per-session usage from |
| `link_bps` | bandwidth for dataset fetches and cwd copies |

A worker entry can be a URL or an object with `url` and any of `slots`, `kv_sessions`, `tpot_ms`, `prefill_ms_per_1k`, `max_sessions`. Each tool node is polled every second (`GET /v1/node`).

### 9.2 API

| Endpoint | Purpose |
|---|---|
| `POST /v1/sessions` | `{session, workload?, hint?, data?, timeout?}` → `{node, node_class, tool_node, worker, worker_node, reason, queue, queued_ms, demand_*, data, data_fetch}`. Blocks while the session waits in its queue |
| `DELETE /v1/sessions/{id}?sandbox=…` | release; the scheduler reads the sandbox's usage and the router's session usage, and learns |
| `POST /v1/calls`, `DELETE /v1/calls/{id}` | call-level admission (`regal_calls` only) |
| `GET /v1/cluster` | full state: nodes, workers, queues, demand, calls |
| `/metrics`, `/healthz` | Prometheus, liveness |

### 9.3 How `regal` decides (`sched/policy.py`)

**Demand learned per workload label** (EWMA over finished sessions):
- `cores` = CPU s / active s: average share of a node, which is what capacity adds up (Little's law).
- `intensity` = CPU s / tool-call s: cores used while tools run. This decides the type: **heavy** if ≥ `--light-cores` (1.0). It doesn't stretch when the LLM is slow.
- `gpu` = GPU s / (GPU s + tool s), where GPU s = completion × TPOT + uncached prompt × prefill per token: the decode slots the session keeps busy. Chat ≈ 0.9, build ≈ 0.1–0.4.
- CPU numbers come from the D1 summary (labelled work CPU, excluding harness CPU). Raw cgroup counters are the fallback.
- **Cold start**, in order of preference: finished sessions; live sandboxes of the same workload (≥ 2 classified steps with D1, or ≥ 1 s of tool time); the caller's hint; a prior of 1 core, which means heavy. Waiting sessions are re-queued whenever their workload's estimate changes.

**Placement:**
1. **GPU side.** Pick the least-loaded worker whose Σ`gpu` + this session ≤ `slots × --gpu-overcommit`. An unseen workload counts as a full slot. If no worker fits, wait.
2. **CPU side.** A node *fits* if headroom = capacity × `--overcommit` − expected cores of placed sessions − this demand ≥ 0, **and** max(measured busy cores, D1 predicted in-flight cores) < its cores.
3. **Ranking.** Least data to fetch (`missing bytes / link_bps`) first, then most headroom; CPU-class nodes win ties.
4. **Ski rental for data.** If the best fitting node lacks the data but a holder exists, wait for the holder, but no longer than fetching would take. Data being fetched counts as `incoming` (for up to 120 s), so later sessions follow it.
5. **Light sessions** go to their worker's own node when it fits ("light_colocated"). **Heavy** sessions go to the best node.
6. **Nothing fits?** The session waits in its type's FIFO queue (`heavy` or `light`). A blocked heavy session blocks only heavy sessions behind it, so light sessions keep reaching the GPUs.

### 9.4 Policies and ablations

| Policy | What it is |
|---|---|
| `round_robin` | cycle nodes and workers; locality- and load-blind |
| `least_load` | fewest sessions, for node and worker; **load-only baseline** |
| `central_fifo` | **centralized baseline**: one global FIFO, admission by session cap + measured busy cores, no regime/demand/locality signals |
| `regal` | full REGAL (above) |
| `regal_noadmit` | same placement, never waits |
| `regal_nod1` | no D1: cgroup counters only, no in-flight predictions |
| `regal_sesscap` | old session-count GPU cap instead of decode-slot demand |
| `regal_nodata` | ignores dataset locality |
| `regal_calls` | `regal` + per-call admission and offload of heavy tool calls |

**`regal_calls` in brief** (phase 3 §9):
- Start tool nodes with `--scheduler URL [--advertise URL --offload-min-cores 1.5 --offload-min-s 0.5]` and create sandboxes with `offload: true` (`run_mswea --offload`).
- Calls predicted to be heavy (from the session's own history, else the shared C profile) ask the scheduler: run at home, wait for room (ski-rental budget, capped by `--max-call-wait-s`), or run in a **satellite** sandbox on another node that already holds all of the session's datasets.
- The working directory is diffed (`find` manifests) and copied there and back as a tar.
- Package installs and calls outside `cwd` always stay home.
- Scheduler flags: `--offload-margin 0.2 --satellite-create-s 2.0 --max-call-wait-s 30`.
- **It was measured and did not beat `regal`.** Session-level `regal` is the approach we present.

---

## 10. Testing

`uv run pytest` (pytest-asyncio in auto mode). Some tests need rootless Podman and pull `python:3.12-slim`.

| File | Tests | Covers |
|---|---|---|
| `test_scheduler.py` | 31 | demand learning, D1 vs ablation, live estimates, in-flight blocking, decode-slot admission, data-local placement, ski rental, `central_fifo`, `CallPlacer`, HTTP API |
| `test_profile.py` | 22 | `command_key` shapes, EWMA/votes, tiered refine, multi-process log, torn lines |
| `test_router.py` | 21 | policies, radix tree, discovery, retry, pin header, session usage, a client-disconnect race |
| `test_tool_node.py` | 17 | sandbox policy, HTTP/SSE MCP, auth, caps, cleanup, datasets, D1 summary, offload to a 2nd tool node (Podman) |
| `test_io_class.py` | 14 | thresholds, buffered writes, real sandboxes (`dd`, reflink `cp`, 48 MB HTTP over an internal network) |
| `test_node_agent.py` | 8 | metrics, in-flight accounting, dropped connections |
| `test_deploy.py` | 6 | renders both kustomize overlays; every container runs a real console script with accepted flags |
| `test_llm_proxy.py`, `test_mcp_proxy.py`, `test_mock_llm.py` | 6 each | proxy relay, streaming, prediction, warm start; mock LLM cache/slots |
| `test_sampler_join.py`, `test_sequence_collector.py` | 5 each | sampler resilience, CPU in a child of a shell; n-gram, bus round trip |
| others | 6 | analysis, vLLM metric names, MCP SDK compatibility, mswea env |

Helpers: `tests/fake_mcp_server.py` and `tests/sdk_mcp_server.py`.

**Mock deployment** (the integration test that matters most):

```bash
uv run python scripts/mock_deploy.py [--sequential 3] [--parallel 2] [--tool-node | --scheduler]
```

- Starts every real component as its own process with `regal-mock-llm` replaying `scripts/mock/toy_primes.json`.
- Runs real mini-SWE-agent sessions in real Podman sandboxes and checks against per-step ground truth: relay correctness, stamp order, B accuracy, C and E at dispatch, bus delivery, node-agent counts, io_class, and hygiene (no leftover containers, no tracebacks in any log).
- Exits non-zero on any failure. The report goes to `traces/mock-*/report.txt`.
- It has found real bugs that unit tests missed (phase 1 progress §3.4), so run it after any change to the data path.

---

## 11. Experiments and how to reproduce them

| Experiment | Command | Report |
|---|---|---|
| D1 on real vLLM | §6 plus collector/profile, then `python -m regal.analysis.batch --prefix S` and `predict_eval --prefix S` | stdout |
| D1 replay | `uv run python -m regal.analysis.predict_eval --prefix S [--traces DIR --llm-events FILE]` | stdout |
| One session's timeline | `uv run python -m regal.analysis.timeline --session S traces/llm_events.jsonl traces/S/tool_events.jsonl` | stdout |
| D3a routing | `uv run python scripts/route_bench.py --seed 0` | `traces/route-bench-*/report.txt` |
| D2/D3b placement | `uv run python scripts/place_bench.py [--sessions 40 --rate 0.8 --seed 0 --policies ... --mix ...]` | `traces/place-bench-*/report.txt` |
| Full results sweep | `scripts/promise_sweep.sh` (~1 h/seed; `SEEDS="0 1 2"`) then `uv run python scripts/place_summary.py traces/sweep-promise` | |

**The emulated cluster (`place_bench.py`):**
- Four 4-core "nodes" on disjoint CPU sets: `gpu0` 8–11, `gpu1` 12–15, `cpu0` 16–19, `cpu1` 20–23. The control plane runs on 0–7.
- GPU nodes run an **engine-mode** mock worker (`regal-mock-llm --host-cpu-ms N --cpuset CPUS`), which burns real host CPU per engine step and then sleeps for the "GPU" step. Every node runs a tool node with `--cpuset`.
- LLM calls go through a `regal-router`.
- Sessions arrive open-loop (Poisson) as `build` (4-process CPU bursts), `debug` (1-process), `chat` (trivial tools, long replies), `scan` (reads a dataset pinned on node *i* mod 4) and `spiky` (short bursts).
- Every policy sees the same seeded arrival schedule on fresh services. Session latency includes admission queueing.
- Dataset uploads are paced at `--link-gbps`, and datasets are random bytes (btrfs compresses).

**Headline results** (details and caveats in `docs/mvp-status.md`):

| Claim | Number |
|---|---|
| D2, inference-bound | `regal` session P50 −36% vs `least_load`, −22% vs `central_fifo` (1 seed) |
| D2, CPU-overloaded | P90 34.2 vs 35.8 s, tool-burst P90 −21% (3 seeds); modest but consistent |
| D3b, data-heavy | 18/18 scan sessions placed next to their data, 0 datasets staged; P50 55 vs 72 s (3 seeds) |
| D3a | 2.4–2.9× less prefill recompute, ~25% lower median TTFT (3 seeds) |
| D1 | C 84/84 and E 80/84 correct before dispatch on real vLLM runs; proxy overhead < 0.5 ms |
| Did not help | D1 in-flight predictions (`regal` vs `regal_nod1`), and `regal_calls` vs `regal` |

Caveats to state with every number: one host emulating 4 nodes, mock inference workers for placement runs, and seed-to-seed variation of up to ~20% (treat differences under ~10% as noise).

---

## 12. Gotchas we hit (read before measuring anything)

1. **btrfs zstd compresses test data.** 200 MB of zeros became 6.5 MB on disk. Use `/dev/urandom`.
2. **coreutils `cp` reflinks** on btrfs, so no data moves. Use real copies when testing disk I/O.
3. **Buffered writes** show up in `io.stat` only at writeback, often during a later step (§5.4).
4. **`/proc/<pid>/status` raises `ProcessLookupError` (ESRCH)**, not `FileNotFoundError`, when the process exits mid-read. This once silently killed the sampler thread. All readers now treat ENOENT/ESRCH/EACCES as "process gone".
5. **Podman doesn't create a missing `-w` workdir.**
6. **`podman exec` work belongs to the container's cgroup**, not the caller's process tree.
7. **CPU time-slicing barely starves a sleep-heavy engine.** With 4× oversubscription the engine slowed only ~5% (EEVDF lets the waking engine preempt hogs). On this testbed, keeping CPU-heavy tools off GPU nodes protects the engine little; the gain is less tool-on-tool contention (phase 3 §7.4).
8. **Per-call control-plane work is expensive.** One extra `podman exec` per heavy call slowed even `ls` on idle nodes (P90 382 → 900 ms).
9. **Qwen2.5-Coder tool calls** aren't parsed by vLLM's hermes parser, hence `--actions auto` → text actions.
10. **`traces/` is gitignored.** Raw results exist only on the machine that made them; copy any you need to share.

---

## 13. Kubernetes (built, not run on a real cluster)

```bash
scripts/k8s.sh build                 # podman build -f deploy/Containerfile -t localhost/regal:dev .
scripts/k8s.sh load kind|k3s
scripts/k8s.sh up mock|gpu
scripts/k8s.sh status | down
```

- **Image:** `deploy/Containerfile` is the control-plane image (uv-locked, non-root uid 1000, `--extra gpu`, includes `scripts/mock`). vLLM uses its own image.
- **`deploy/k8s/base`:** namespace `regal`; router Deployment + ClusterIP + NodePort 30080; `regal-node` DaemonSet (node agent :9100 + collector, hostNetwork, host `/proc`/`/sys` read-only, sockets in hostPath `/run/regal`).
- **Overlays:** `mock` (3 CPU-only mock workers + headless Service `inference`) and `gpu` (vLLM DaemonSet on nodes labelled `regal.io/node-class=gpu`, `nvidia.com/gpu: 1`, `runtimeClassName: nvidia`).
- **kind:** `KIND_EXPERIMENTAL_PROVIDER=podman kind create cluster --config deploy/kind/cluster.yaml` (1 control plane + 2 workers labelled cpu/gpu).
- **Boundary:** Kubernetes deploys and heals the long-lived services. It does **not** place agent steps (pod startup takes seconds; steps take 0.1–10 s). Harnesses and sandboxes stay on rootless Podman outside Kubernetes for now.
- **Router replicas:** one, because the prefix tree is in-process.
- **Verification:** the image builds; DNS discovery was verified in a Podman network that mimics a headless Service; `tests/test_deploy.py` checks the manifests against the code. **Never applied to a real cluster**, since kind/k3s/kubectl aren't installed here.

---

## 14. Running on real multiple machines (not yet done; suggested recipe)

1. On each node: rootless Podman, `uv sync --all-extras`, and chrony for clock sync.
2. On each node: `regal-node-agent --socket /run/regal/node.sock` and `regal-tool-node --host 0.0.0.0 --port 9200 --token $T --node-agent /run/regal/node.sock --profile … [--dataset …]`.
3. GPU node(s): `scripts/vllm.sh up` (binds 127.0.0.1; expose it through the router, not directly).
4. One control node: `regal-router --worker http://gpu0:8000 … --policy session`, `regal-scheduler --cluster cluster.json --router http://…:8080`, and `regal-llm-proxy --upstream http://…:8080 --forward-session`.
5. Harness: `run_mswea --scheduler http://ctl:9300 --workload LABEL --llm-proxy http://…:9000/v1`, with `REGAL_TOOL_NODE_TOKEN` set.
6. Known issues: cross-host timelines need `wall_ns` ordering, the event bus is per-node Unix sockets, and the first remote LAN run has not happened yet.

---

## 15. Open items (from `docs/mvp-status.md` §4)

1. Seeds 1–2 for the inference-bound regime.
2. **Adaptive GPU overcommit** from vLLM's `num_requests_waiting` (already scraped by the router). A fixed value works in one regime but not the other (1.4 vs 2.0).
3. One run on two real machines (at least one GPU).
4. A second harness for D1's framework-agnostic claim (a small host-orchestrated pipeline is enough).
5. Find the intermittent test failure.
6. Further out: eBPF ground truth (needs root), marginal-locality routing that fixes SGLang herding, KV retention during tool calls, pre-created satellites, heterogeneous nodes, and the compliance stretch goal.

---

## 16. Working conventions

- **Commits:** only humans commit. All current work is uncommitted on `tool-call-placement`; check `git status` before you start.
- **Schema:** additive changes only, so old traces keep loading.
- **Before you push a change to the data path:** run `uv run pytest`, `uv run ruff check . && uv run ruff format .` and `uv run python scripts/mock_deploy.py`.
- **Benchmarks:** run every policy against the same seed back to back on an otherwise idle host. Report seed ranges, not single numbers.
- **Docs:** results go in the phase docs and `docs/mvp-status.md`; commands go in `CLAUDE.md`; this guide is the entry point.
