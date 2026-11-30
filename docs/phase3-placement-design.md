# REGAL Phase 3 design: tool placement, admission, and what DistServe teaches

**Date:** 2026-11-17 · **Branch:** `node-agent` · **Status:** design note; step 1 implemented (§6)

## 1. Where the project stands (stretch goal excluded)

| Deliverable | State | Remaining |
|---|---|---|
| **D1** regime classifier | Approaches A, B, C, E and the bandwidth class (`light`/`disk`/`net`) work end to end. E predicts the next tool one LLM call before dispatch. | A second harness (the deliverable claims framework-agnostic), eBPF ground truth (needs root), workloads beyond `toy_primes`. |
| **D2** distributed admission and placement | `regal-scheduler` (§7): learned per-workload CPU demand, heavy/light admission queues, GPU-side session caps, regime-aware placement. Benchmarked against round-robin and load-only on an emulated 4-node cluster (§7.5). | GPU caps by expected GPU demand rather than session count; adaptive overcommit; real multi-node runs. |
| **D3a** KV/session affinity | `session` and `cache_aware` routing, benchmarked (2.4–2.9× less prefill recompute than locality-blind). | A capacity-aware, marginal-locality policy that fixes SGLang's herding (phase 2 §7); KV retention across tool calls (§3.4). |
| **D3b** tool/data co-location | Remote sandboxes (step 1, §6) and session pairing of sandbox node and worker (step 2, §7). | Data-aware placement (datasets, caches) beyond CPU headroom. |
| **Evaluation** | Synthetic routing bench; one real task. | Tool-heavy, inference-heavy and mixed workloads under open-loop arrival on ≥ 2 nodes. |

D2 and D3b both decide *where a tool step runs*, so they are built as one placement service.

## 2. DistServe in one paragraph

DistServe (Zhong et al., OSDI '24) splits prefill and decode onto different GPUs because colocating them makes each phase interfere with the other and forces one parallelism plan on both. It then (a) chooses per-phase parallelism and replica counts by searching configurations with a simulator fitted to the workload, maximizing **goodput** (requests per GPU that meet both TTFT and TPOT SLOs); (b) in clusters with slow cross-node links, uses a *low node-affinity* placement that keeps each prefill/decode pair inside one node, so the KV handoff uses NVLink; (c) has decode *pull* KV from prefill, so prefill GPU memory doubles as the queue buffer; and (d) replans when the workload's length distribution shifts.

## 3. What carries over to REGAL

### 3.1 Start with the handoff cost: it argues against per-call tool/LLM co-location

DistServe's placement is driven by the size of the KV handoff relative to link bandwidth. In an agent loop the per-step handoff between the LLM phase and the tool phase is tiny: a command string out, 100–1200 tokens (a few KB) of output back. Crossing nodes costs one LAN round trip, well under a millisecond, against steps of 0.1–10 s. The heavy state does not move between steps; it is **session-scoped**:

- the session's KV cache on its inference worker: Qwen2.5-7B stores 2 × 28 layers × 4 KV heads × 128 × 2 bytes ≈ 57 KB per token, about 0.9 GB at 16k context;
- the sandbox workspace: repository, installed dependencies, caches (hundreds of MB to GB).

So moving a tool "next to the LLM" buys almost nothing per call. Tools go next to **their data** (D3b's wording); the LLM side of locality is the KV cache (D3a). Step 1 measures the handoff directly (client-side call time minus the node's own RECV→RETURN time) so this claim rests on numbers.

### 3.2 Session pairing = DistServe's low node-affinity placement

Because both heavy states are per session, placement is a **pairing decision made at session admission**: choose an (inference worker, sandbox node) pair and keep it. Move either only when a cost model says to: re-prefill cost (tokens × prefill rate) or workspace copy cost (bytes / bandwidth) against expected queueing delay where it is now. Deciding once with headroom in view also addresses the herding seen with SGLang's per-call rule.

### 3.3 Interference argues for separating heavy tools from GPU nodes, guided by the classifier

DistServe disaggregates because the phases interfere. Ours interfere too: Raj et al. show CPU-heavy tool work starves the host-side work that keeps the GPU busy. Placement rule from D1's outputs:

| Predicted step | Placement |
|---|---|
| `CPU_TOOL`, high predicted CPU (approach C EWMA) | sandbox on a CPU-class node |
| `light`, short | may share the GPU node if it has CPU headroom |
| `disk` | node holding the data, or with disk bandwidth headroom |
| `net` | node with NIC headroom |

Since a sandbox holds its workspace, these rules apply at sandbox (session) placement, using the session's predicted mix; per-step moves are not on the table.

### 3.4 Pull-based handoff → KV retention during tool calls

DistServe keeps KV on the prefill GPU until decode pulls it. In an agent loop the session's KV sits idle on its worker during each tool call and is evicted under memory pressure, forcing a full re-prefill when the session returns. REGAL already predicts tool duration (C) and the next tool (E) before dispatch, so the router can count sessions expected back soon as reserved cache capacity, return short-tool sessions to their holder, and route long-tool sessions freely. InferCept (ICML '24) and Continuum make this keep-or-evict decision inside the engine; REGAL makes it at the router from framework-agnostic signals.

### 3.5 Simulator-driven configuration and replanning → D2's concurrency policy

`route_bench`'s mock workers already form a simulator. D2 searches per-node-class caps (tool slots, inference concurrency) for goodput under TTFT and step-latency SLOs, using the workload mix from approach C profiles, and replans when the mix shifts between tool-heavy and inference-heavy. Evaluation reports goodput alongside P50/P90.

### 3.6 What does not transfer

Prefill/decode disaggregation itself needs several GPUs with fast links; on one 12 GB GPU serving ~2 requests there is nothing to split. Phases in an agent loop also last seconds, not milliseconds, so they are far less sensitive to handoff cost.

## 4. Plan

1. **Remote sandboxes** (`regal-tool-node`): a harness can run its tool calls on another node. *Done, §6.*
2. **Placement service** for D2 + D3b: session pairing at admission (§3.2), regime-aware sandbox placement (§3.3), per-node-class admission caps; compared with `least_load`/`round_robin` placement. *Done, §7.*
3. **Capacity-aware, marginal-locality inference policy** with KV reservation for sessions in a tool call (§3.4), benchmarked against `session` and `cache_aware`.
4. **Workloads:** at least one tool-heavy and one I/O-heavy task beyond `toy_primes`; a second harness if time allows.

## 5. Open questions

- Cross-node event transport and clocks. Tool events now come from the tool node, LLM events from the harness node. `timeline` orders by monotonic stamps, which only works when both run on one host; across hosts it must use `wall_ns` with chrony-synced clocks. The bus is still per-node Unix sockets.
- Workspace migration. Moving a sandbox means `podman commit` + transfer, or a checkpoint (CRIU, needs root). Step 2 can start with "never migrate" and measure what it costs.

## 6. Step 1: remote sandboxes (`regal-tool-node`)

### 6.1 Topology

```
 harness node                                 tool node (any node with rootless Podman)
 ─────────────                                ──────────────────────────────────────────
 mini-SWE-agent                               regal-tool-node :9200
   RegalMcpEnvironment(tool_node=URL)  ─HTTP─►  POST /v1/sandboxes          podman run (sandbox)
     McpHttpClient (Streamable HTTP)   ─HTTP─►  POST /v1/sandboxes/{id}/mcp ─stdio─► regal-mcp-proxy
                                                                                   ─► bash_server ─► podman exec
                                                    events, profile, bus, node agent: all node-local
```

The MCP proxy has to run where the container runs, because it samples the container's cgroup. The tool node therefore runs one unchanged stdio `regal-mcp-proxy` per sandbox and bridges it to MCP's Streamable HTTP transport. A harness that already speaks MCP over HTTP (the official SDK client, tested) can use a remote sandbox without REGAL code.

### 6.2 API

| Method and path | Purpose |
|---|---|
| `POST /v1/sandboxes` | Create a sandbox: `{session, image, cwd, cpus, memory, network, env, interpreter}`. Returns `{id, session, node_id, mcp}`. |
| `PUT /v1/sandboxes/{id}/files?path=/work` | Upload a tar archive into the sandbox (`podman cp -`). |
| `POST /v1/sandboxes/{id}/mcp` | MCP Streamable HTTP endpoint (JSON responses; `GET` and `DELETE` answer 405, which the spec allows). |
| `POST /v1/sandboxes/{id}/exec` | Untraced command, for graders such as `check.sh`. |
| `GET /v1/sandboxes/{id}/events`, `/catalog` | The sandbox's tool StepEvents (JSONL) and tool catalog. |
| `DELETE /v1/sandboxes/{id}` | Stop the proxy, remove the container. |
| `GET /v1/sandboxes`, `GET /healthz` | Listing and liveness. |

### 6.3 Safety

The tool node runs arbitrary commands, so the node owns sandbox policy and clients cannot pass raw `podman run` arguments. It always uses `--network=none` unless started with `--allow-network`, caps CPUs and memory (`--max-cpus`, `--max-memory`), can restrict images (`--image`, repeatable), caps the sandbox count, and reaps sandboxes idle longer than `--idle-timeout`. It binds 127.0.0.1 unless told otherwise and can require a bearer token (`--token` or `REGAL_TOOL_NODE_TOKEN`). All sandboxes are removed on shutdown.

### 6.4 Usage

```bash
uv run regal-tool-node --port 9200 [--profile P --bus SOCK --node-agent SOCK]
uv run python -m regal.harness.run_mswea --task-dir tasks/toy_primes --tool-node http://127.0.0.1:9200
uv run python scripts/mock_deploy.py --tool-node     # full mock stack with remote sandboxes
```

At cleanup the harness copies the sandbox's tool events and catalog into `traces/<session>/` so `timeline`, `batch` and `predict_eval` work unchanged, and writes `traces/<session>/tool_client.jsonl`: per call, the client-side duration, for the handoff measurement in §3.1.

### 6.5 Verification (2026-11-17, laptop node, tool node on the same host)

- **Tests:** `tests/test_tool_node.py` (6). It covers spec and policy enforcement (no raw `podman` arguments, image allow-list, network off, CPU/memory caps), the HTTP client's JSON and SSE replies, token auth, the sandbox cap, cleanup on shutdown, and the mini-SWE-agent environment running remotely with its trace brought back. It also checks that the **official MCP SDK client** works over Streamable HTTP with no REGAL code. Full suite: 108 passed; ruff clean.
- **Mock deployment, `--tool-node`:** all 30 checks pass, including approach B/C/E accuracy, node-agent accounting, bus delivery, no leftover containers, and the two new checks: the client call log matches the node's events by request id, and the handoff is reported. The local mode still passes.
- **Real stack:** vLLM (Qwen2.5-Coder-7B-AWQ) → LLM proxy, and mini-SWE-agent → `regal-tool-node` (with node-local profile, bus and node agent), 3 sessions of `toy_primes`. All 64 tool calls ran remotely with no tool errors. The node agent counted 64; the collector merged 129 events (65 LLM + 64 tool); `batch` and `timeline` work unchanged on the copied traces; the tool node removed every sandbox. 1/3 sessions solved. The two failures are the model looping on a wrong edit (the repo's earlier traces: 8/16), not tool failures.
- **Handoff (§3.1):** client round trip minus the node's RECV→RETURN, over 64 real calls: **P50 3.2 ms, P90 3.7 ms, max 4.0 ms**. Responses: median 953 B, max 4.9 KB. Tool steps take a median 162 ms and LLM calls take seconds. This is over loopback, so it is mostly HTTP/JSON overhead rather than wire time. A LAN hop adds about 0.1–0.5 ms per call, so the remote path stays around 2% of a median tool step. That supports §3.1: per-call tool/LLM proximity is not worth optimizing, and session-scoped state is what to place.
- **Not yet shown:** a second physical node. Cross-host timelines also need wall-clock ordering (§5).

## 7. Step 2: session admission and placement (`regal-scheduler`)

**Branch:** `placement-scheduler` (from `c8250f7`) · **Status:** implemented, uncommitted.

### 7.1 What it does

A harness asks `regal-scheduler` for a session before it starts. The answer is a **pair**: the tool node that will hold the sandbox, and the inference worker that will hold the KV cache (§3.2). The harness creates its sandbox there and pins its LLM calls to the worker (`x-regal-pin`, which `regal-router` honours while that worker is healthy). When the session ends, the harness releases it and names its sandbox. The scheduler reads the sandbox's CPU use from the tool node and learns the workload's demand. Nothing in the agent loop changes, and the scheduler is not on the data path.

```
 harness ─POST /v1/sessions──► regal-scheduler ─GET /v1/node (1 s)──► tool nodes
         ◄─ {tool_node, worker} ─┘     ▲ admission queues: heavy | light
         ─sandbox + MCP──► tool node   │ demand per workload (EWMA)
         ─LLM calls, x-regal-pin──► LLM proxy ─► regal-router ─► worker
         ─DELETE /v1/sessions/{id}?sandbox=…  (learns cpu_s, active_s, tool_s)
```

| Piece | File |
|---|---|
| Cluster state: nodes (class, tool node, reserve), workers, polling `GET /v1/node` | `src/regal/sched/cluster.py` |
| Demand model and placement policies | `src/regal/sched/policy.py` |
| Admission queues, release and learning, HTTP API, decision log, `/metrics` | `src/regal/sched/service.py` (`regal-scheduler`) |
| Tool node: `--cpuset` pinning; per-sandbox `cpu_s` (container `cpu.stat`), `tool_s` (time in `tools/call`), `active_s`; `GET /v1/node` (cores, busy cores over 5 s) | `src/regal/tools/node.py` |
| Router pin header | `src/regal/router/gateway.py` |
| Harness: `run_mswea --scheduler URL --workload LABEL` | `src/regal/harness/run_mswea.py` |
| Engine-mode mock worker (`--host-cpu-ms`, `--cpuset`) | `src/regal/harness/mock_llm.py` |
| Benchmark and seed aggregation | `scripts/place_bench.py`, `scripts/place_summary.py` |

### 7.2 Policy

- **Demand**, estimated per workload label:
  - `cores` = CPU s / active s, the session's average share of a node's CPU. By Little's law this is what capacity accounting should add up.
  - `intensity` = CPU s / tool-call s, the cores its tools use while running. This decides the request type: **heavy** if ≥ `--light-cores` (1.0). Intensity does not depend on LLM speed.
  - **Where the estimates come from**, in order of preference:
    1. finished sessions (EWMA);
    2. while none has finished, the workload's *live* sandboxes, once their tools have run for at least 1 s (the scheduler reads each tool node's sandbox list every poll);
    3. the caller's hint;
    4. a prior (1 core, so the type is heavy).
  - **Waiting sessions are re-classified** whenever their workload's estimate changes, and move between queues in arrival order.
- **`regal` placement:**
  - The worker is the least-loaded one with a free session slot (GPU-side admission).
  - A heavy session goes to the node with the most CPU headroom (capacity × overcommit − expected cores − its own), CPU nodes first on ties. GPU nodes keep `reserve_cores` for the engine.
  - A light session goes to its worker's own node when it fits there.
  - A node fits only if its measured busy cores are also below its core count.
- **Admission:** if nothing fits, the session waits in a FIFO queue for its type. A heavy session that doesn't fit blocks only heavy sessions behind it, so light ones keep reaching the GPUs. `regal_noadmit` is the same placement without waiting, as an ablation.
- **Baselines:** `round_robin` and `least_load` (fewest sessions), applied to both the sandbox node and the worker.

**Four bugs the benchmark found** (fixed; the runs before the fixes are in `traces/sweep-prefix-v1/` and `traces/sweep-prefix-v2/` and are not used below):

1. **Classifying by `cores` alone.** When the GPUs were overloaded, builds measured only 0.23 cores on average, because sessions spent most of their time waiting on the LLM. Fixed by adding `intensity`.
2. **Cold start under load.** At 0.9 sessions/s, every session arriving before the first of its workload finished carried the heavy prior. All 20 waiting sessions sat in the heavy queue, including 7 debugs and 2 chats stuck behind builds, and stayed there after their workloads were learned. Fixed by live estimates and re-queueing.
3. **Inflated busy-core readings.** The tool node reported up to 10 "busy cores" on a 4-core set: a sandbox being deleted dropped out of the CPU total until it was retired, so a window starting in that dip inflated the rate. Fixed by counting closing sandboxes, and by sampling on the event loop so no sample sees a sandbox halfway through.
4. **The CLI default disagreed with the policy.** After fix 1, `regal-scheduler` still defaulted to `--light-cores 0.5`, so debug sessions (intensity 0.65 cores) counted as heavy and queued behind builds. A failed edit script had left that half of the change unapplied. The benchmark now passes `--light-cores` explicitly and prints it in the report header.

### 7.3 Emulated cluster

`scripts/place_bench.py` builds four 4-core "nodes" on disjoint E-core sets of the laptop's Core Ultra 9 275HX:

| Node | CPUs | Runs |
|---|---|---|
| `gpu0` | 8–11 | engine-mode mock worker + tool node |
| `gpu1` | 12–15 | engine-mode mock worker + tool node |
| `cpu0` | 16–19 | tool node |
| `cpu1` | 20–23 | tool node |
| control plane | 0–7 (P-cores) | scheduler, tool-node processes, MCP proxies, driver |

- **Workers:** an engine-mode worker models vLLM's engine core as one host loop. Each step burns real CPU (`--host-cpu-ms`), then sleeps for the GPU step, so CPU contention on the worker's cores really slows inference.
- **Sessions:** open-loop Poisson arrivals, each running 8 LLM↔tool steps. Types:
  - `build`: 4-process CPU bursts, short replies;
  - `debug`: 1-process CPU steps;
  - `chat`: trivial tools, long replies.
- **Measurement:** sessions never pass a demand hint; the scheduler learns it. Every policy sees the same seeded arrival schedule on fresh services. Session latency runs from arrival to finish, so it includes admission queueing.

### 7.4 Finding: CPU time-slicing barely starves a sleep-heavy engine

Before building on Raj et al.'s CPU-starves-GPU effect, I measured it. One engine worker was pinned to 4 cores, and pure CPU hogs were added on the same cores:

| Engine host CPU per step | Hogs on its 4 cores | Call latency P50 | Host stretch (wall / CPU) |
|---|---|---|---|
| 4 ms | 0 → 6 | 2209 → 2219 ms | 1.01 → 1.04 |
| 8 ms | 0 → 6 → 16 | 2638 → 2675 → 2769 ms | 1.02 → 1.04 → 1.08 |

Linux's EEVDF scheduler lets a thread that sleeps through most of each step preempt CPU hogs when it wakes. So even 4× oversubscription costs the engine only about 5%. On a real GPU node, the starvation Raj et al. report must come from what this model leaves out: memory-bandwidth and cache contention, the GIL, the tokenizer/API-server process, and cgroup weights across pods. On this testbed, "keep CPU-heavy tools off GPU nodes" therefore protects the engine very little. Its value has to come from tool-side contention and from keeping GPU-node CPUs free. The benchmark reports engine stretch so this can be checked per run.

### 7.5 Results (3 seeds per cell, 40 sessions each, every policy on the same schedule)

Values are means over seeds 0–2, with min–max in parentheses where it matters. Latencies are in seconds; session latency includes admission queueing. There were no failed sessions in any of the 108 policy runs, and every service stopped cleanly. `traces/` is gitignored, so the raw runs are only on the machine that made them. To reproduce, on a host with ≥ 24 CPUs and rootless Podman (about 13 minutes per 4-policy run):

```bash
CPU="--mix build=0.5,debug=0.25,chat=0.25 --token-scale 0.5 --max-num-seqs 8 --burst-s 2.0"
for seed in 0 1 2; do
  uv run python scripts/place_bench.py --sessions 40 --rate 0.8 --seed $seed --out traces/sweep/gpu08-s$seed
  uv run python scripts/place_bench.py --sessions 40 --rate 0.6 --seed $seed $CPU --out traces/sweep/cpu06-s$seed
  uv run python scripts/place_bench.py --sessions 40 --rate 0.9 --seed $seed $CPU --out traces/sweep/cpu09-s$seed
  # regal's overcommit (only regal): add --policies regal --overcommit 1.5 (or 2.0)
done
uv run python scripts/place_summary.py traces/sweep --markdown
```

**Inference-bound** (`gpu08`: 0.8 sessions/s, mix 35/30/35, 4 decode slots per worker; GPUs ~90% busy, demand above capacity):

| Policy | Session P50 | Session P90 | Build P90 | LLM P50 | LLM P90 | Queue P90 | Sessions/min |
|---|---|---|---|---|---|---|---|
| round_robin | 92.7 | 125.9 | 103.7 | 10.8 | 17.0 | 0 | 14.5 |
| least_load | 92.9 | 125.6 | 99.2 | 10.7 | 17.2 | 0 | 14.2 |
| regal_noadmit | 99.5 | 116.2 | 97.4 | 11.1 | 16.8 | 0 | 15.1 |
| **regal** | **70.7** (61–82) | **113.4** | **58.6** | **5.6** | **9.6** | 43.8 | 14.6 |

**CPU-balanced** (`cpu06`: 0.6 sessions/s, mix 50/25/25 builds/debug/chat, 2 s × 4-process bursts, 8 decode slots):

| Policy | Session P50 | Session P90 | Build P90 | Burst P90 | Peak busy on GPU nodes | Queue P90 | Sessions/min |
|---|---|---|---|---|---|---|---|
| round_robin | 18.6 | 30.1 | 25.5 | 4.98 | 3.6 / 3.4 | 0 | 25.2 |
| least_load | 17.7 | 29.7 | 23.8 | 4.92 | 3.5 / 3.6 | 0 | 25.1 |
| regal_noadmit | 17.9 | 29.8 | **20.9** | 4.12 | 3.1 / 3.4 | 0 | 25.1 |
| regal (overcommit 1.0) | 20.5 | 33.6 | 27.1 | **3.49** | 2.9 / 2.9 | 7.6 | 24.6 |
| regal (overcommit 1.5) | **17.2** | **29.4** | 23.4 | 3.92 | 2.9 / 3.5 | 2.4 | 25.3 |

**CPU-overloaded** (`cpu09`: the same mix at 0.9 sessions/s):

| Policy | Session P50 | Session P90 | Build P90 | Burst P90 | LLM P90 | Queue P90 | Sessions/min |
|---|---|---|---|---|---|---|---|
| round_robin | 22.9 | 36.6 | 32.9 | 7.17 | 3.94 | 0 | 31.8 |
| least_load | **22.2** | 36.1 | 28.7 | 6.11 | 3.94 | 0 | **32.5** |
| regal_noadmit | 22.6 | **34.4** | **26.1** | 5.61 | 3.94 | 0 | **32.5** |
| regal (overcommit 1.0) | 26.6 | 39.1 | 37.3 | **3.75** | 3.60 | 18.9 | 28.2 |
| regal (overcommit 1.5) | 23.6 | 36.1 | 28.0 | 5.11 | 3.54 | 9.3 | 29.6 |
| regal (overcommit 2.0) | 24.6 | 35.5 | 27.2 | 5.37 | 3.58 | 10.0 | 29.7 |

### 7.6 What the results say

1. **GPU-side admission is the largest win.**
   - When inference is the bottleneck, capping sessions per worker and queueing the rest cuts session P50 by 24% and LLM latency by half, at the same throughput.
   - CPU-light sessions benefit most: build P90 is 41–44% lower, because once admitted they spend little time on the GPU.
   - This is the classic result that FCFS admission beats processor sharing for jobs of similar size.
   - The `regal_noadmit` ablation shows that the gain comes from admission, not from placement.
2. **Regime-aware placement is a modest, consistent win for CPU-heavy sessions.**
   - Placement alone (`regal_noadmit`) cuts build P90 by 9–18% and burst P90 by 8–22% against the better baseline, in both CPU regimes and on every seed.
   - It does this without costing throughput or overall latency, and it keeps GPU nodes' CPUs less busy.
   - The engine itself was barely affected in any policy (§7.4), so the benefit is less tool-on-tool contention, not protection of the GPU.
3. **CPU-side admission trades throughput for tool latency, and the session-count GPU cap is too blunt under mixed load.**
   - At overcommit 1.0, admission gives the best tool tails (burst P90 −30% to −40%), but costs 3–13% throughput and end-to-end latency.
   - At overcommit 1.5, `regal` is marginally best overall in the balanced regime.
   - In the overloaded regime, raising overcommit to 2.0 changes nothing. Every queueing event there happens with exactly 16 sessions admitted (2 workers × the cap of 8), so the GPU-side session cap is what queues. It counts a build, which barely uses the GPU, the same as a chat.

**Next for D2:**

- Cap workers by the *expected GPU demand* of their sessions instead of by session count. Learn decode tokens per session per workload, from the router's decision log or the LLM proxy's events, the same way CPU demand is learned.
- Make overcommit adaptive, using measured busy cores and PSI.
- These experiments use emulated nodes and a mock engine. Repeat the GPU-side result on real vLLM workers once a second GPU node is available.
