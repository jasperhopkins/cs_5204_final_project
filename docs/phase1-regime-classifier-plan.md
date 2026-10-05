# Phase 1 Plan: Runtime Regime Classifier (Deliverable 1)

## 1. Goal and scope

Label every agent step, at runtime, as one of:

| Label | Meaning | Dominant resource |
|---|---|---|
| `GPU_INFER` | LLM call served by an inference server **inside our cluster** | GPU (SMs, HBM, KV cache) |
| `CPU_TOOL` | Tool doing local computation: code exec, tests, parsing, local retrieval | CPU cores |
| `IO_TOOL` | Tool mostly blocked: web/API calls, DB queries, disk reads, **remote** LLM APIs | Network or disk wait |
| `UNKNOWN` | Not enough evidence yet (for example, the first ms of an unseen tool) | n/a |

Phase 1 must deliver more than an after-the-fact label. Deliverables 2 and 3 have to place a step before it runs, so the classifier also needs to **predict** each step's regime and expected duration. Requirements:

- **Framework-agnostic.** Intercept at protocol and OS boundaries only (HTTP, MCP, processes, cgroups), never inside LangChain, SWE-agent, or similar frameworks.
- **Cheap.** Under 2% CPU overhead per node. A prediction must be available before the step is dispatched.
- **Output** is a stream of `StepEvent` records that the Phase 2 scheduler consumes (§6).

## 2. Interception points (where the runtime sits)

| Shim | What it wraps | Why it is framework-agnostic |
|---|---|---|
| **LLM proxy** | OpenAI-compatible HTTP proxy in front of vLLM (`/v1/chat/completions`, `/v1/completions`) | Nearly every harness can target an OpenAI-style base URL |
| **Tool proxy** | MCP stdio proxy (`tools/call`), plus a generic subprocess/HTTP wrapper for non-MCP tools | MCP is the de facto tool protocol. Non-MCP tools are still processes or sockets |
| **Node agent** | One daemon per node that samples `/proc`, cgroup v2, PSI, NVML, and optional eBPF | Sees all processes, whatever framework launched them |

Session and step identity come from a `session_id` header (or the API key / conversation ID) attached by the proxies. Steps are the intervals between consecutive proxy-observed calls.

**Harnesses that don't speak MCP** (e.g., mini-SWE-agent, which runs `docker exec` itself) need a thin environment adapter that sends each action as an MCP `tools/call`. This replaces the harness's command runner, not its agent loop.

**Sandboxed tools: split work from harness.** Work done via `podman exec` runs in the container's cgroup, not under the caller's process tree. The tool proxy therefore samples two targets per call: the container cgroup (**work**, which decides the label) and the MCP server's own tree, including the `podman` client (**harness**, reported as `harness_cpu_s` and kept out of the label). See §10.

## 3. Signals the runtime can extract

### 3a. Pre-execution signals (available at dispatch time, used for prediction)

| Signal | Source | Used for |
|---|---|---|
| Call type (LLM vs tool) | Which proxy saw the call | Strongest prior |
| LLM target (local vLLM vs remote API) | Proxy upstream URL | A remote LLM counts as `IO_TOOL` from the cluster's view |
| Previous LLM `finish_reason` (`tool_calls` vs `stop`) | LLM proxy response | Predicts the next step type and session end. **Only for tool-calling agents:** text-based agents (actions parsed from reply text) always return `stop` |
| Tool name, server, argument shape (size, hash of keys) | MCP `tools/call` / tool proxy | Key into the per-tool history |
| Tool description / schema | MCP `tools/list` | Bootstraps unseen tools (§5, approach F) |
| Prompt length, `max_tokens`, cached-prefix tokens | LLM request + vLLM usage stats | Predicts inference duration; KV-locality hint for D3 |
| Session history (step sequence so far) | Proxy log | Sequence models (§5, approach E) |

### 3b. In-execution signals (sampled every 10–50 ms; used to confirm or correct the label)

| Signal | Source | Indicates |
|---|---|---|
| On-CPU ratio = Δ(utime+stime) / Δwall | `/proc/<pid>/stat`, cgroup `cpu.stat` | High (≥0.6 per busy thread) → `CPU_TOOL` |
| Task state R / S / D | `/proc/<pid>/stat`, `/proc/<pid>/task/*/stat` | D = disk wait, S on socket = network wait |
| Run-queue delay | `/proc/<pid>/schedstat`, PSI `/proc/pressure/cpu` | CPU contention (key input for D2) |
| Disk bytes, syscalls | `/proc/<pid>/io` (`read_bytes`, `write_bytes`, `syscr`) | Disk-bound I/O |
| Network bytes / open sockets | `/proc/<pid>/net/dev`, `ss`, eBPF `tcp_sendmsg`/`tcp_recvmsg` | Network-bound I/O |
| Voluntary vs. involuntary context switches | `/proc/<pid>/status` | Many voluntary switches → blocking; many involuntary → CPU contention |
| Off-CPU time and reason | eBPF `sched_switch` (bcc `offcputime`) | Precise wait-state attribution (also the ground-truth source) |
| I/O and memory pressure | PSI `/proc/pressure/{io,memory}` | Node-level I/O saturation |
| GPU SM utilization, memory, per-process util | NVML (`pynvml`), DCGM | GPU activity, including tools that use the GPU (embeddings, local models) |
| vLLM queue/batch state | vLLM `/metrics`: `num_requests_running`/`waiting`, `gpu_cache_usage_perc`, prefix-cache hit rate, TTFT, TPOT | Inference load and KV-cache state (shared with D2/D3) |
| Process tree / exec'd binary | `/proc/<pid>/cmdline`, eBPF `sched_process_exec` | `pytest`, `gcc`, `python` → CPU; `curl`, `psql` → I/O |

**Ground truth vs. online features.** For offline labeling we run with full eBPF tracing and assign each step the resource where it spent the largest share of wall time: GPU-busy, on-CPU, or off-CPU blocked on I/O. The online classifier gets only the cheap subset. This keeps evaluation honest and measures what the extra cost of eBPF actually buys.

## 4. Agent traces to collect and analyze

### 4a. Traces we generate (the main data, with resource ground truth)

Run each workload through the proxies and node agent on our cluster, using an open-weight model on vLLM (e.g., Qwen2.5/Qwen3 7–32B, Llama-3.x-8B):

| Workload | Harness | Expected dominant regime |
|---|---|---|
| SWE-bench Lite/Verified subset | mini-SWE-agent or SWE-agent | `CPU_TOOL` (tests, builds) + `GPU_INFER` |
| Terminal-Bench subset | its reference harness | `CPU_TOOL` |
| HotpotQA / FEVER ReAct (Wikipedia API) | minimal ReAct loop | `IO_TOOL` + `GPU_INFER` |
| RAG over a local corpus (FAISS/ENNS retrieval) | Haystack or LangChain | `CPU_TOOL` (retrieval) + `GPU_INFER` |
| WebArena / BrowserGym (if time) | BrowserGym | `IO_TOOL` + CPU (browser) |
| τ-bench (tau-bench) | its harness | Inference-heavy, light tools |
| Workloads characterized in Raj et al. [1] | reproduce what is feasible | Cross-check against the paper's profiles |

Using at least two different harnesses on the same task (e.g., SWE-agent and OpenHands) gives us a direct portability test: train on one harness, test on the other.

### 4b. Public traces (no resource data; used for sequence structure and simulation)

| Source | What we extract |
|---|---|
| SWE-bench `experiments` repo trajectories, `nebius/SWE-agent-trajectories` (HF), OpenHands trajectories | Tool-call sequences, step counts, LLM→tool transition probabilities, argument distributions |
| Azure LLM inference traces (AzurePublicDataset 2023/2024), BurstGPT | Arrival processes and token-length distributions for open-loop load |
| Mooncake traces (KV block hashes) | Prefix-reuse patterns (mainly for D3, but collected now) |

From any trace we compute: the per-tool distribution of duration and on-CPU ratio, the regime-transition matrix, run lengths of each regime, the share of end-to-end latency per regime (to reproduce the "tools up to 88%" result), and how predictable step N+1 is from steps 1..N.

## 5. Online profiling approaches

Each approach either **predicts** (before execution) or **detects** (during execution).

| # | Approach | Mode | Mechanism | Pros | Cons |
|---|---|---|---|---|---|
| A | **Call-type rules** | Predict | LLM→local vLLM ⇒ `GPU_INFER`; remote LLM ⇒ `IO_TOOL`; tool ⇒ static lookup table, else `UNKNOWN` | Zero cost; settles the LLM-vs-tool split, which is most steps | Cannot split CPU vs I/O for unseen tools |
| B | **Threshold heuristics on runtime signals** | Detect | After a 50–100 ms window: on-CPU ratio ≥ θ_cpu ⇒ `CPU_TOOL`; mostly D/S state, or net/disk bytes ≥ θ_io ⇒ `IO_TOOL`; GPU process util ≥ θ_gpu ⇒ GPU. Re-evaluate every window to catch phase changes inside a step. Implemented with θ_hi = 0.5, θ_lo = 0.2, and a runnable-thread tie-breaker in between | Interpretable, harness-independent | Thresholds need tuning per node class; detection lags by one window; **mislabels short calls unless harness overhead is excluded (§10)** |
| C | **Per-tool online profile (EWMA)** | Predict | Key = (tool, arg-shape bucket). Keep an EWMA of on-CPU ratio, I/O bytes, and duration, plus a confidence count. Predict the majority regime once n ≥ k; otherwise fall back to A | Cheap; adapts online; also gives a **duration estimate** for D2 | Cold start; tools whose behavior depends on their arguments |
| D | **Lightweight supervised ML** | Both | Gradient-boosted trees (LightGBM) or a shallow decision tree on §3 features. Online variant: Hoeffding tree / online logistic regression (`river`) | Learns feature interactions; µs inference; a tree can be exported back into rules | Needs labeled traces; risk of overfitting to one harness |
| E | **Sequence model** | Predict next step | Markov chain / n-gram over (regime, tool) per session; optional small HMM. Predicts the next regime and its duration | Enables **pre-placement** (D2) and KV-retention decisions (D3); the only next-step signal for text-based agents, where `finish_reason` carries none | Weak on very diverse tool sets; heavier variants (LSTM) are probably not worth the cost |
| F | **Semantic cold start** | Predict | Embed MCP tool name and description with a small embedding model, then use nearest-neighbor over known tools for an initial regime | Handles unseen tools with no history | Extra model; can be wrong; use only as a prior, never as the final label |

**Recommended design (tiered hybrid):**

```
predict(step) = A  →  refined by C (if tool history is confident)  →  else F prior
detect(step)  = B sliding window, overrides the prediction when it disagrees for ≥2 windows
learn         = every finished step updates C (and E); D is trained offline as a comparison
```

A+B+C is the baseline we commit to ship. D, E, and F are ablations. We keep D or E only if they measurably beat A+B+C on the metrics below.

## 6. Output interface (contract with Phase 2/3)

```jsonc
StepEvent {
  session_id, step_idx, node_id, pid/cgroup,
  kind: "llm" | "tool",  tool_name?, llm_target?,
  predicted: { regime, confidence, est_duration_ms },     // at dispatch
  observed:  { regime, cpu_ratio, cpu_s, io_bytes, net_bytes,  // updated per window, finalized at end
               gpu_util, runq_delay_ms, duration_ms,
               harness_cpu_s },  // tool-dispatch overhead (MCP server, `podman exec`), kept out of the label
  llm?: { model, stream, status_code, prompt_tokens, cached_tokens, completion_tokens,
          finish_reason, requested_tools },
  // each stamp = { mono_ns: CLOCK_MONOTONIC, wall_ns: CLOCK_REALTIME }
  stamps: { recv, forward, first_byte, last_byte, proc_start?, proc_exit?, return },
  prev_return   // previous step's return stamp; recv - prev_return = agent orchestration gap
}
```

Monotonic stamps join with node-agent samples and eBPF events on the same node; wall stamps are used only across nodes (chrony-synced). Events go out on a local bus (ZeroMQ or Redis Streams) and are written to Parquet so they can be analyzed offline.

## 7. Evaluation of Phase 1

| Metric | Target |
|---|---|
| Classification macro-F1 vs eBPF ground truth (per step) | ≥ 0.90 detect, ≥ 0.80 predict |
| Time-to-label (from step start until the label is stable) | ≤ 100 ms detect, 0 ms predict |
| Duration prediction error (MAPE, from approach C/E) | Report; used by D2 |
| Overhead: node-agent CPU %, added proxy latency | < 2% CPU, < 1 ms p50 per call |
| Portability: train on harness X, test on harness Y | F1 drop ≤ 0.05 |
| Robustness under CPU contention (co-located load) | F1 stays within 0.05 of the uncontended case |

## 8. Work breakdown and milestones

| Week | Milestone | Output |
|---|---|---|
| 1 | Cluster setup: vLLM on GPU node(s), LLM proxy, MCP/tool proxy skeleton, `StepEvent` schema | Proxies log steps end-to-end |
| 2 | Node agent (`/proc`, PSI, cgroup, NVML, vLLM `/metrics`); eBPF ground-truth tracer | Per-step resource timelines |
| 3 | Run §4a workloads on two or more harnesses; ingest §4b public traces; trace characterization notebook | Labeled dataset + regime/transition stats |
| 4 | Implement A+B+C online; tune thresholds; offline D, E, F experiments | Classifier + ablation results |
| 5 | Overhead, portability, and contention evaluation; freeze the `StepEvent` API for Phase 2 | Phase 1 report section + stable API |

**Progress (2026-10-05):** approach C (per-tool profiles shared through an append-only log), approach E (n-gram next-step model in a new event-bus collector), a replay evaluator, and a mock deployment with ground-truth checks are done. See [`phase1-progress-report.md`](phase1-progress-report.md). eBPF ground truth and a second harness remain.

**Progress (2026-10-02):** week 1 is done. Parts of weeks 2–4 are done as well: the `/proc`, cgroup, PSI, NVML, and vLLM `/metrics` samplers; approaches A and B; and the first mini-SWE-agent traces. Not started yet: eBPF ground truth, approach C, the event bus, and a second harness. See §10.

Suggested parallel workstreams for 4 people: (1) proxies and the event bus, (2) node agent and eBPF ground truth, (3) workloads, harnesses, and trace collection, (4) classifier and analysis.

## 9. Risks

- **Interleaved CPU and I/O within one tool** (e.g., `pip install`): handle it with B's per-window relabeling and report a time-weighted mix, not a single label.
- **GPU-using tools** are attributed to `GPU_INFER` through NVML per-process utilization. Add a `GPU_TOOL` sub-label if this turns out to be common.
- **Containers or sandboxes hide PIDs**: *resolved* for rootless Podman by attributing through the container's cgroup v2 path (§2, §10).
- **Disk accounting under rootless Podman is incomplete**: a 200 MB `dd ... conv=fsync` in the container showed only ~7 MB in the cgroup's `io.stat`. Labels are unaffected because they are CPU-driven, but disk-heavy tools need another source, such as eBPF block tracing or the storage driver's own process.
- **Weak local models flail**: 7B agents loop, try to open editors, or break files. That skews traces toward long, repetitive sessions, so report solved and failed runs separately.
- **One laptop GPU makes inference dominate** (~80% of wall time). To reach the tool-heavy regime of [1] we need tool-heavier tasks, faster or shorter inference, or concurrent sessions.
- **eBPF needs root/kernel support**: it is used only for ground truth. The online path must work without it.

## 10. Status and findings (as of 2026-10-02)

### 10a. Implemented (single laptop node: RTX 5070 Ti 12 GB, 24 cores)

| Component | Code | Notes |
|---|---|---|
| `StepEvent` schema, dual-clock stamps | `src/regal/events.py` | Matches §6, plus `cpu_s` / `harness_cpu_s` |
| LLM proxy (OpenAI-compatible, streaming) | `src/regal/proxy/llm_proxy.py` | Records tokens, cached tokens, `finish_reason`, and requested tools |
| MCP stdio tool proxy | `src/regal/proxy/mcp_proxy.py` | Relays byte for byte; tested against the official MCP SDK 2.x |
| Samplers: `/proc` tree, cgroup v2, PSI, NVML, vLLM `/metrics` | `src/regal/node/` | Unprivileged (no root) |
| Approach A (rules) + B (thresholds), timestamp join | `src/regal/classify/` | |
| vLLM 0.30 in rootless Podman | `scripts/vllm.sh` | Default model: Qwen2.5-Coder-7B-Instruct-AWQ, about 33k tokens of KV cache |
| mini-SWE-agent behind both proxies | `src/regal/harness/`, `src/regal/tools/bash_server.py` | Commands run only in a `--network=none` container |
| Timeline and batch reports | `src/regal/analysis/` | |

### 10b. Measured results (toy bug-fix task `tasks/toy_primes`, 8-run batches)

| Metric | Value |
|---|---|
| Solve rate (Qwen2.5-Coder-7B, text-based actions) | 5/8 and 3/8 in two batches |
| Wall-time share, pooled over 8 runs | `GPU_INFER` 78.6%, `CPU_TOOL` 17.2%, `IO_TOOL` 3.8%, orchestration 0.4% |
| Tool-step labels (147 steps) | <500 ms: 77/77 `IO_TOOL` (work CPU ratio 0.04–0.18). ≥500 ms: 70/70 `CPU_TOOL` (0.72–0.92) |
| Harness overhead per tool call (MCP server + `podman exec`) | median 60 ms CPU; ~2.7% of session wall time |
| LLM calls | median 61 output tokens; **97% of prompt tokens served from the prefix cache** |
| Streaming TTFT, cold vs warm prefix | 91 ms vs 23 ms (smoke test) |
| MCP proxy sampling cost at 20 ms | ~2.6% of one core per proxy, about 0.1% of the node |
| Proxy-added latency | sub-millisecond (RECV→FORWARD ≈ 0.3–0.5 ms) |

### 10c. Findings that change the plan

1. **Harness overhead must be split from tool work.** Before the split, short commands (`cat`, `ls`) had a CPU ratio of ~0.44, almost all `podman exec` client cost, and split ~50/50 between labels. After the split, short and long steps are separated by a wide margin (0.18 vs 0.72). Report harness CPU as its own cost, because it is real node CPU that D2's admission control must budget for.
2. **Model choice shapes the trace.** Qwen2.5-7B-Instruct wrote long replies (up to 14k tokens), so inference took 93–99% of wall time. Qwen2.5-Coder-7B writes short replies (median 61–92 tokens), which gives a mixed regime profile. Qwen2.5-Coder's tool calls are emitted as text that vLLM's `hermes` parser misses, so it runs in text-action mode.
3. **`finish_reason` is not a universal next-step signal.** Text-based agents always end with `stop`. That raises the priority of approach E (sequence model) and of the tool proxy's own RECV as the step boundary.
4. **The prefix cache is decisive for agent loops.** 97–98% of each prompt is cached, and a warm prefix cut TTFT about 4×. Losing a session's KV cache (bad routing or eviction) costs a full re-prefill every step. This is direct motivation for D3, with a quantified upside.
5. **Orchestration gaps are negligible** for this harness (0.1–1.1% of wall time), so the step boundaries seen by the two proxies cover nearly all of each session.

### 10d. Next steps

- ~~Approach C (per-tool EWMA of duration and regime)~~ done 2026-10-05, keyed by the command's working programs (e.g. `bash:sed+python -m unittest`). Approach E and the event bus are done too; see the progress report.
- eBPF ground truth (run by the user with root, or in a VM) to measure B's F1 properly, instead of relying on the separation seen in §10b.
- Tool-heavier and I/O-heavy tasks (network-enabled retrieval, a local RAG corpus) to exercise `IO_TOOL` beyond trivial commands.
- A second harness (SWE-agent or OpenHands) for the portability metric.
- Concurrent sessions, to observe contention (PSI, vLLM queueing) ahead of D2.
