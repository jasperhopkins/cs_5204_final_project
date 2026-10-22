# REGAL Phase 1: Work Manifest

Snapshot of everything built so far for Deliverable 1, the runtime regime classifier. As of 2026-10-02.
The plan and measured findings are in [`phase1-regime-classifier-plan.md`](phase1-regime-classifier-plan.md), especially §10.
Work after this snapshot (approaches C and E, event bus, mock deployment) is in [`phase1-progress-report.md`](phase1-progress-report.md).

## 1. Summary

A working single-node pipeline that observes an unmodified agent loop at its protocol boundaries:

- **LLM calls** pass through an OpenAI-compatible proxy in front of vLLM.
- **Tool calls** pass through an MCP proxy, and their commands run in a sandboxed Podman container.

Each step becomes a timestamped `StepEvent`. Tool steps are labeled CPU- or I/O-bound from unprivileged `/proc` and cgroup v2 sampling (approach A, call-type rules, plus approach B, threshold heuristics). mini-SWE-agent runs end to end on a toy bug-fix task, and a batch report summarizes outcomes, regime shares, cache reuse, and harness overhead.

- **Code:** about 2,100 lines of Python in `src/regal/`, plus 21 tests (all pass), with `ruff` lint and format clean.
- **Repo state:** branch `phase1-skeleton`. **Nothing is committed**; everything is in the working tree for review.

## 2. Architecture

```
 mini-SWE-agent (unchanged loop)
   │  LiteLLM, header x-regal-session              │  RegalMcpEnvironment.execute()
   ▼                                               ▼
 regal-llm-proxy :9000 ──► vLLM :8000          regal-mcp-proxy --container <id>   (MCP stdio)
   │ StepEvent(kind=llm)    (Podman, GPU)          │  StepEvent(kind=tool)
   ▼                                               ▼
 traces/llm_events.jsonl                       regal.tools.bash_server ──podman exec──► task container
                                                   │                                   (--network=none)
                                     samples: harness = server process tree
                                              work    = container cgroup  ──► label
                                                   ▼
                                           traces/<session>/tool_events.jsonl
```

`regal.analysis` merges both event streams by monotonic timestamp.

## 3. Repository inventory

| Path | Purpose |
|---|---|
| **Core** | |
| `src/regal/events.py` | `StepEvent` schema; `Stamp` (monotonic + wall clock); `Phase` (recv → forward → first_byte → last_byte → return); `Prediction`/`Observation` (incl. `cpu_s`, `harness_cpu_s`); `LlmInfo`; `ToolInfo` |
| `src/regal/sessions.py` | Per-session step numbering and previous-step RETURN stamp (for gaps) |
| `src/regal/sinks.py` | `JsonlSink` (thread-safe), `MemorySink` (tests) |
| **Proxies** | |
| `src/regal/proxy/llm_proxy.py` | Starlette/httpx proxy. Streaming and non-streaming. Records tokens, cached tokens, `finish_reason`, and requested tools. Returns 502 with an event if upstream is down. Optional `stream_options.include_usage` injection |
| `src/regal/proxy/__main__.py` | `regal-llm-proxy` CLI |
| `src/regal/proxy/mcp_proxy.py` | `regal-mcp-proxy` CLI. Spawns the real MCP server and relays newline JSON-RPC byte for byte (256 MiB line limit). Timestamps `tools/call`, records the `tools/list` catalog, cancellations, errors, and concurrency. Samples harness and work (`--container`/`--cgroup`) separately. Forwards SIGTERM/SIGINT |
| **Node sampling** (unprivileged) | |
| `src/regal/node/procfs.py` | `/proc` readers: stat (incl. reaped-children CPU), thread states, io, context switches, children, PSI. `TreeSnapshot` (mergeable) |
| `src/regal/node/cgroup.py` | cgroup v2 snapshot (`cpu.stat`, `io.stat`, member processes); `container_cgroup()` via `podman inspect` |
| `src/regal/node/sampler.py` | Background sampler over keyed targets (process tree or any snapshot function), every 20 ms by default |
| `src/regal/node/gpu.py` | Read-only NVML (`nvidia-ml-py`, `gpu` extra) |
| `src/regal/node/vllm_metrics.py` | Prometheus `/metrics` scraper; handles old and new metric names (`kv_cache_usage_perc` / `gpu_cache_usage_perc`) |
| **Classification** | |
| `src/regal/classify/rules.py` | Approach A: local LLM → `GPU_INFER`, remote LLM → `IO_TOOL`, tool → lookup table, else `UNKNOWN` |
| `src/regal/classify/join.py` | Joins samples to step intervals; computes features; approach B thresholds (0.5 / 0.2, plus a runnable-thread tie-break); `observe()` with optional harness samples; sliding-window detection |
| **Agent harness** (`agents` extra) | |
| `src/regal/tools/bash_server.py` | MCP server (official SDK 2.x) with one `bash` tool that runs `podman exec` into a given container |
| `src/regal/harness/mcp_client.py` | Minimal synchronous MCP stdio client |
| `src/regal/harness/mswea_env.py` | `RegalMcpEnvironment`: mini-SWE-agent environment that routes actions through `regal-mcp-proxy`. Podman sandbox defaults; creates the workdir; copies the task in |
| `src/regal/harness/run_mswea.py` | Runner: model config pointed at the LLM proxy; `--actions auto/toolcall/text`; `--repeat`; `--check` (defaults to the task's `check.sh`); `--max-tokens`; writes `result.json` |
| **Analysis** | |
| `src/regal/analysis/timeline.py` | Per-session merged timeline; `regime_totals()` (time per regime plus orchestration gaps) |
| `src/regal/analysis/batch.py` | Batch report: solved/exit status per run, regime shares, label counts, harness CPU, LLM token and cache stats |
| **Scripts and tasks** | |
| `scripts/vllm.sh` | `up/down/logs/status` for vLLM 0.30 in rootless Podman. Image pinned by digest. Bound to 127.0.0.1:8000. Default model Qwen2.5-Coder-7B-Instruct-AWQ, 16k context, prefix caching and cached-token reporting on, `hermes` tool parser |
| `scripts/smoke_llm.py` | Two-turn tool-calling smoke test through the LLM proxy |
| `tasks/toy_primes/` | Bug-fix task: two bugs in `primes.py`, a CPU-heavy unittest, `TASK.md` with editing guidance, `check.sh` (tests pass and the test file's hash is unchanged) |
| **Docs and config** | |
| `docs/phase1-regime-classifier-plan.md` | Phase 1 plan, updated with findings (§10) |
| `CLAUDE.md` | Commands, layout, safety rules, gotchas |
| `pyproject.toml`, `uv.lock`, `.python-version` | Python 3.12, `uv`; extras `gpu`, `agents`; dev group: pytest, pytest-asyncio, ruff, mcp |
| `.gitignore` | Ignores `.venv/`, caches, `traces/`, `*.jsonl` |

## 4. Tests (21; `uv run pytest`, ~9 s)

| File | Covers |
|---|---|
| `test_llm_proxy.py` (6) | Stamp ordering, usage/cached tokens, tool names, SSE parsing and usage injection, session steps and gaps, passthrough paths, 502 path, JSON round trip |
| `test_mcp_proxy.py` (5) | Real subprocess around `fake_mcp_server.py`: CPU vs I/O labels, catalog, 500 KB result, errors, concurrency marking, tool-table prediction |
| `test_mcp_sdk.py` (1) | Official MCP SDK client ↔ SDK server (`sdk_mcp_server.py`) through the proxy |
| `test_sampler_join.py` (4) | Real processes: busy loop → CPU, `sleep` → I/O, CPU in a shell's child, too few samples → UNKNOWN |
| `test_mswea_env.py` (1) | Podman integration (skipped if Podman or the image is missing): commands run in the container; `ls` → I/O; tests → CPU; harness CPU split; submit detection |
| `test_vllm_metrics.py` (2) | Prometheus parsing, legacy metric names |
| `test_analysis.py` (2) | Regime totals and gaps across both event streams |

## 5. How to run

Run everything from the repo root. All relative paths resolve against the working directory, so starting a component from inside `traces/` writes its files to `traces/traces/...`.

```bash
uv sync --all-extras                                  # Python 3.12 venv in .venv
scripts/vllm.sh up                                    # ~3 min warm start
RUN=traces/demo; mkdir -p $RUN

# Collector (approach E) and LLM proxy, sharing the bus and the approach-C profile log
uv run regal-collector --socket $RUN/regal.sock --out $RUN/merged.jsonl &
uv run regal-llm-proxy --upstream http://127.0.0.1:8000 --events $RUN/llm_events.jsonl \
    --profile $RUN/profile.jsonl --bus $RUN/regal.sock &

# Optional: node agent (headroom and in-flight tool calls); add --node-agent $RUN/node.sock below
# uv run regal-node-agent --port 9100 --socket $RUN/node.sock &

uv run python -m regal.harness.run_mswea --task-dir tasks/toy_primes --session demo --repeat 4 \
    --out $RUN --profile $RUN/profile.jsonl --bus $RUN/regal.sock

uv run python -m regal.analysis.batch --prefix demo --traces $RUN --llm-events $RUN/llm_events.jsonl
uv run python -m regal.analysis.predict_eval --prefix demo --traces $RUN --llm-events $RUN/llm_events.jsonl
uv run python -m regal.analysis.timeline --session demo-0 $RUN/llm_events.jsonl $RUN/demo-0/tool_events.jsonl

scripts/vllm.sh down; pkill -f 'regal-(llm-proxy|collector|node-agent)'   # free the GPU and ports
```

`--profile` is what makes tool predictions work. The bash tool has no approach-A rule, so every tool prediction comes from approach C. Approach C needs two observations of a command (e.g. `cat`, `python -m unittest`) before it predicts that command's regime. Without `--profile`, each session's MCP proxy keeps its profiles in memory and discards them when the session ends. A typical 4–9 call session then ends before most commands get a prediction, and nearly every tool step shows `UNKNOWN`. With a shared log, the first session warms the profile for the rest. Reuse the same `profile.jsonl` across runs to start warm.

## 6. Traces produced (`traces/`, gitignored)

| Sessions | Setup | Outcome |
|---|---|---|
| `toy1` | Qwen2.5-7B-Instruct, tool calls, temperature 0 | Looped running tests; context overflow; 93% inference |
| `toy2` | same, default sampling | 30-step limit; one 14k-token reply; 98.6% inference |
| `coder1` | Qwen2.5-Coder-7B, text actions, original `TASK.md` | 30-step limit; fixed 1 of 2 bugs |
| `coder2-0..7` | + editing guidance and `check.sh` (before the work/harness split) | 5/8 solved; short-step labels noisy |
| `coder3-0..7` | + work/harness split | 3/8 solved; short steps 77/77 I/O, long steps 70/70 CPU |

`llm_events.jsonl` holds every LLM step from all sessions, including the smoke tests. Each session directory has `tool_events.jsonl`, `tool_catalog.json`, `trajectory.json` (mini-SWE-agent format), `result.json` (coder2/coder3), and `timeline.txt` (some).

## 7. Key decisions and why

| Decision | Reason |
|---|---|
| Develop on the laptop; isolate only risky parts | A VM can't use the laptop GPU well and distorts `/proc`, CPU, and GPU signals |
| All agent commands in rootless Podman, `--network=none`, 4 CPUs / 4 GB | Agent-generated code never runs on the host |
| Intercept with an OpenAI-compatible proxy and an MCP proxy | Framework-agnostic boundaries; no hooks inside the harness |
| Dual-clock stamps | Monotonic for durations and same-node joins (same clock as eBPF); wall clock for cross-node ordering |
| Unprivileged sampling only | eBPF (root) is reserved for offline ground truth, run by the user |
| Classify on the container cgroup; report harness CPU separately | `podman exec` client cost (~60 ms CPU per call) otherwise mislabels short commands |
| mini-SWE-agent through a thin environment adapter | It doesn't speak MCP; the adapter replaces only its command runner |
| Qwen2.5-Coder-7B default, with text actions | Short replies give a mixed regime profile; its tool calls aren't parsed by vLLM's `hermes` parser |
| vLLM image pinned by digest | Same build for the whole team (vLLM 0.30.0, CUDA 13.0) |

## 8. Known limitations

- **Approaches not built yet:** C (per-tool EWMA), D, E, and F; the event bus; and eBPF ground truth. Labels are validated by the clear separation between short and long steps, not yet by F1 against ground truth.
- **Overlapping calls:** concurrent calls on one MCP server share samples; they are flagged with `tool.concurrent > 1`.
- **Separate step numbering:** the LLM and tool proxies number steps independently; merge by timestamp (done in `analysis/`).
- **HTTP MCP:** only stdio MCP is supported, not Streamable HTTP.
- **Disk accounting:** under rootless Podman it is incomplete (200 MB written with fsync → ~7 MB in `io.stat`).
- **GPU-using tools:** not yet attributed to individual processes.
- **One task:** single laptop node; workloads are inference-heavy (~80%) next to the "tools up to 88%" setting in Raj et al.
- **Streaming usage:** token counts for streaming LLM calls need `--inject-stream-usage`, which is off by default.

## 9. Changes outside the repository

| Item | Detail |
|---|---|
| `uv` 0.12.22 | `pip install --user uv` → `~/.local/bin/uv` |
| Podman images pulled | `vllm/vllm-openai` (21.8 GB, by digest), `python:3.12-slim`, `ubuntu:24.04` (GPU check) |
| Hugging Face cache | `~/.cache/huggingface`: Qwen2.5-7B-Instruct-AWQ and Qwen2.5-Coder-7B-Instruct-AWQ (~11 GB total) |
| mini-SWE-agent config dir | `~/.config/mini-swe-agent/`, an empty directory created automatically on import |
| Claude memory | Note to never commit in this repo |

No `sudo` was used. The NVIDIA container toolkit and its device spec were already installed.

## 10. Still running

| Process | Stop with |
|---|---|
| `regal-vllm` container (Qwen2.5-Coder, ~9 GB GPU memory) | `scripts/vllm.sh down` |
| `regal-llm-proxy` on :9000 → `traces/llm_events.jsonl` | `pkill -f regal-llm-proxy` |
