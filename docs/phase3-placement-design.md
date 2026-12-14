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
5. **Step 3 (§8):** D1 signals in the scheduler, data-aware placement, GPU-demand admission, `central_fifo` baseline. *Done; seed 0 measured.*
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

## 8. Step 3: classifier signals in placement, data locality, GPU demand, centralized baseline

**Branch:** `placement-d1-data-gpu` (from `c11929e`) · **Status:** implemented, uncommitted.

This step closes four gaps from the 2026-11-30 review: the scheduler did not use D1, D3b ignored data, GPU-side admission counted sessions, and the evaluation had no centralized baseline.

### 8.1 D1 → D2: the scheduler now consumes the classifier

Before this step, `regal-scheduler` learned CPU demand from raw cgroup counters and never read a D1 output. Now each sandbox's MCP proxy reports its calls to the tool node's own socket. The socket uses the node-agent protocol: `tool_start` carries approach A/C's prediction, and `tool_end` carries approach B's label. The tool node relays every message to the real node agent over one upstream connection per proxy, so the agent still drops a crashed proxy's calls (`src/regal/tools/d1.py`). The scheduler uses three D1 signals:

| Signal | Where it comes from | How the scheduler uses it |
|---|---|---|
| Per-session steps by observed regime (work CPU s, step s), bandwidth class, disk/net bytes | Sandbox `d1` summary (approach B) | Demand learning: `cores` and `intensity` come from labelled work CPU, which excludes harness CPU (`podman exec`, MCP server), instead of the container's `cpu.stat`. It also learns `disk_bps` per workload. |
| Live estimates for a new workload | The same summaries while sessions run | A live estimate needs 2 classified steps instead of 1 s of tool time. |
| Predicted cores of tool calls in flight | `GET /v1/node` `inflight.expected_cores` (approach C's `est_cpu_ratio`) | A node fits only if *max*(measured busy, predicted in-flight) < its cores. A burst that has just started counts before it shows up in the 5 s measurement window. |

`regal_nod1` is the ablation: cgroup counters only, and no in-flight predictions.

### 8.2 D3b: data-aware placement

- **Tool node** (`src/regal/tools/datasets.py`):
  - Pinned datasets (`--dataset NAME=PATH`) and a staged-dataset cache (`--dataset-cache`, LRU; datasets a live sandbox has mounted are never evicted).
  - `PUT /v1/datasets/{name}` takes a tar archive. Extraction uses `tarfile`'s `data` filter (no absolute paths, links out of the tree, or devices). Concurrent uploads of the same name are serialized, and `GET` answers 202 while one is in progress, so a second client waits instead of uploading again.
  - Sandboxes mount their datasets read-only at `/data/<name>`.
- **Scheduler:** a session names its datasets (`data: [...]`). For each node, the cost of the missing bytes is `bytes / link_bps` seconds. Among nodes that fit, the least to fetch wins, then headroom.
  - If only non-holders fit but a holder exists, the session waits for the holder, but no longer than fetching would take: the ski-rental rule, at most 2× the better choice.
  - After placing a session on a node that lacks the data, the scheduler counts the data as on its way there (`incoming`, until the node reports it or 120 s pass), so the next session that needs it follows.
- **Harness:** `run_mswea --data NAME=ARCHIVE` stages the dataset if needed and mounts it.
- **Ablation:** `regal_nodata`.

### 8.3 D2: GPU-side admission by expected decode-slot demand

- **Router:** `regal-router` keeps per-session usage (calls, prompt, cached and completion tokens, seconds in flight) at `GET /v1/sessions/{id}`.
- **What is learned:** on release, the scheduler converts that usage to GPU seconds on an idle worker:

  ```
  GPU s = completion × TPOT + uncached prompt × prefill time per token
  ```

  It learns `gpu = GPU s / (GPU s + tool s)` per workload: the fraction of a decode slot the session keeps busy. Like `intensity`, this does not stretch when the GPUs are slow.
- **Admission rule:** a worker admits while Σ`gpu` over its sessions ≤ `worker_slots` × `--gpu-overcommit` (default 2). An optional `worker_kv_sessions` is a hard cap from KV memory.
- **Cold start:** a workload never seen counts as a full slot. So with 4 slots and overcommit 2, cold behaviour equals the old cap of 8 sessions.
- **Ablation:** `regal_sesscap`, the old session-count cap.

### 8.4 Centralized baseline

The proposal's evaluation compares against "locality-blind and centralized baselines", and the second was missing. `central_fifo` is a single global FIFO queue with one dispatcher that has a global view of load, but no regime, demand or locality signals:

- The head of the queue is admitted when some worker has a session slot (the same cap as `regal_sesscap`) and some node's measured busy cores are below its cores.
- It goes to the least busy node and the worker with the fewest sessions.

Because it has admission control, it separates what *admission* buys from what REGAL's per-type queues and regime-aware placement buy. This reading of "centralized" is an assumption; if the proposal meant something else (e.g. one node running everything), it is a different baseline.

### 8.5 Benchmark changes

`scripts/place_bench.py`:

- LLM calls go through a `regal-router` (pinned to the scheduler's worker) so GPU demand can be learned, and tool nodes share an approach-C profile.
- A `scan` session type reads one of `--datasets` datasets: dataset *i* is pinned on node *i* mod 4. A scan session placed elsewhere stages its dataset first, and that time counts in its latency.
- Uploads are paced at `--link-gbps`, because loopback (~330 MB/s measured) is faster than a LAN.
- Datasets are random bytes, since the laptop's btrfs compresses.
- The report adds scan latency, staging counts and time, and learned GPU demand. `place_summary.py` reads both old and new summaries.

### 8.6 Verification

- **Tests:** 138 pass and `ruff` is clean. New tests cover:
  - D1-based learning vs the ablation
  - early live estimates
  - in-flight predictions blocking a node
  - decode-slot admission vs the session cap, and GPU demand learned from the router
  - data-local placement, the ski-rental wait, and following data on its way
  - `central_fifo`'s single queue with head-of-line blocking
  - the D1 tracker, including relaying to the node agent
  - the dataset store (staging, LRU eviction of unmounted datasets, bad archives, relative cache dirs)
  - router per-session usage
  - a Podman integration test that mounts a pinned and a staged dataset read-only and reads back the sandbox's D1 summary
- **Mock deployment with `--scheduler`:** all checks pass. The node agent still counts every tool call through the tool node's relay.

### 8.7 Results (seed 0 only; 40 sessions per policy, same arrival schedule)

Raw runs are in `traces/sweep-d123/` (gitignored). With one seed, differences under ~10% are within noise; earlier sweeps (§7.5) varied by up to 20% across seeds. LLM calls now pass through the router, so these numbers are not directly comparable with §7.5. Every policy completed 40/40 sessions in all three regimes, and every service stopped cleanly. To reproduce, run with `SEEDS="0 1 2"`:

```bash
CPU="--mix build=0.5,debug=0.25,chat=0.25 --token-scale 0.5 --max-num-seqs 8 --burst-s 2.0 --overcommit 1.5"
DATA="--mix build=0.3,debug=0.15,chat=0.15,scan=0.4 --datasets 4 --dataset-mb 300 --dataset-cache-mb 400 --link-gbps 1 --overcommit 1.5"
uv run python scripts/place_bench.py --sessions 40 --rate 0.8 --seed $s --policies round_robin,least_load,central_fifo,regal_sesscap,regal --out traces/sweep-d123/gpu08-s$s
uv run python scripts/place_bench.py --sessions 40 --rate 0.9 --seed $s $CPU --policies least_load,central_fifo,regal_sesscap,regal_nod1,regal --out traces/sweep-d123/cpu09-s$s
uv run python scripts/place_bench.py --sessions 40 --rate 0.8 --seed $s $DATA --policies least_load,central_fifo,regal_nodata,regal --out traces/sweep-d123/data08-s$s
```

**Inference-bound** (`gpu08`):

| Policy | Session P50 | Session P90 | Build P90 | Queue P90 | LLM P50 | Sessions/min |
|---|---|---|---|---|---|---|
| round_robin | 104.0 | 140.8 | 123.5 | 0 | 11.8 | 13.1 |
| least_load | 110.4 | 130.2 | 115.2 | 0 | 12.8 | 13.7 |
| central_fifo | 87.8 | **118.1** | 98.0 | 63.7 | 5.9 | 13.8 |
| regal_sesscap | **76.7** | 121.3 | **76.7** | 60.5 | **5.6** | 13.7 |
| regal | 84.4 | 124.6 | 93.9 | 55.3 | 7.2 | 13.5 |

**CPU-overloaded** (`cpu09`):

| Policy | Session P50 | Session P90 | Build P90 | Debug P90 | Burst P90 | Queue P90 | Sessions/min |
|---|---|---|---|---|---|---|---|
| least_load | 21.7 | 37.8 | 30.9 | 23.3 | 6.47 | 0 | 32.5 |
| central_fifo | 26.3 | 34.6 | 33.8 | 30.0 | 5.61 | 10.0 | 30.1 |
| regal_sesscap | 21.8 | 34.7 | **21.8** | 33.8 | **4.23** | 13.1 | 29.8 |
| regal_nod1 | 21.8 | 34.4 | 23.1 | 20.7 | 5.40 | 0 | 32.0 |
| regal | 21.7 | **34.3** | 24.8 | 20.8 | 5.39 | 0 | **32.7** |

**Data-heavy** (`data08`: 40% `scan` sessions over 4 × 300 MB datasets, one pinned per node, 400 MB staging cache per node, 1 Gb/s):

| Policy | Session P50 | Session P90 | Scan P50 / P90 | Scans with data local | Staged | Staging s total | Build P90 | Sessions/min |
|---|---|---|---|---|---|---|---|---|
| least_load | 75.3 | 92.6 | 74.0 / 83.0 | 10/18 | 8 | 21.8 | 75.7 | 17.7 |
| central_fifo | 64.4 | **89.0** | 46.9 / 83.2 | 8/18 | 9 | 27.0 | 69.1 | 17.4 |
| regal_nodata | 52.5 | 91.2 | 50.3 / 73.8 | 14/18 | 4 | 11.1 | **48.0** | 17.5 |
| regal | **50.9** | 89.9 | 49.2 / 76.6 | **18/18** | **0** | **0.0** | 50.5 | 17.7 |

### 8.8 What the results say

1. **Admission is still the largest single win, and REGAL adds to it.**
   - Inference-bound: the centralized FIFO alone halves LLM latency against the load-only baselines (P50 −20% to −16%).
   - Per-type queues plus regime-aware placement (`regal_sesscap`) cut a further 13% off P50 and 22% off build P90 against `central_fifo`.
   - Data-heavy: `regal` beats `central_fifo` by 21% at P50.
   - So most of what `central_fifo` buys is admission. REGAL's extra gain comes from separating request types and keeping CPU-heavy sessions off GPU nodes.
2. **GPU-demand admission fixes the CPU-overloaded case, as predicted, and costs some of the inference-bound case.**
   - Learned slot demand separates the workloads clearly: chat 0.91–0.96, debug 0.53–0.74, build 0.10–0.39 (lower when tools run longer).
   - CPU-overloaded: the session cap had been the binding limit (§7.6). Removing it took the queue P90 from 13.1 s to 0 and throughput from 29.8 to 32.7 sessions/min (the best of all policies), and halved P90 for the debug sessions that had been stuck (33.8 → 20.8 s). The cost is tool contention: burst P90 rose from 4.2 to 5.4 s, still below `least_load`'s 6.5 s.
   - Inference-bound: `--gpu-overcommit 2` admits up to 8 slots' worth of demand per worker. Eight sessions under the old cap averaged only about 5.6 slots, so the new cap is looser and LLM P50 rose from 5.6 to 7.2 s.
   - The overcommit should track how saturated the GPU actually is: adaptive, from vLLM's `num_requests_waiting`, which the router already scrapes. A fixed value of about 1.4 would match the old cap's effective budget. This is the next D2 step.
3. **Data-aware placement removes staging entirely, but the latency gain is small on this workload.**
   - `regal` placed all 18 scan sessions next to their data, with zero uploads. The baselines staged 8–9 datasets (22–27 s of transfer).
   - `regal_nodata` staged 4, because the cache spreads copies over time.
   - Scan latency improved only slightly (P50 49 vs 50 s, P90 77 vs 74 s), because staging costs about 2.7 s against sessions of about 50 s that are dominated by queueing and the LLM.
   - The benefit grows with dataset size relative to the link, and with cache pressure. A 300 MB dataset at 1 Gb/s is small, and repository-scale or model-weight datasets are not.
   - Avoided transfer (bytes and seconds) is the robust metric to report for D3b, like redundant prefill for D3a.
4. **The D1 signals made no measurable difference on this benchmark.**
   - `regal` and `regal_nod1` match within noise on every metric (CPU-overloaded P90 34.3 vs 34.4 s, burst P90 5.39 vs 5.40 s).
   - Why: the benchmark's tool steps are long, steady CPU bursts. The 5 s measurement window catches them about as fast as the predictions do. Approach B's work CPU differs little from the container's own CPU here, since harness CPU is about 60 ms per call against multi-second bursts.
   - D1 should matter where steps are short and bursty, or where harness CPU is a large share (many short `ls`/`cat` steps). The benchmark does not exercise that yet.
   - For the report: D1 now *feeds* D2, but on this testbed its value is the labels themselves (per-workload regime and I/O mix), not better placement decisions. That stays the case until a workload shows otherwise.

**Next:** seeds 1–2 for all three regimes; adaptive GPU overcommit; a short-step, harness-heavy workload to test whether D1's in-flight predictions earn their place; larger datasets (or a slower link) to size the data-locality effect.

## 9. Step 4: tool-call-level admission and placement (`regal_calls`)

**Branch:** `tool-call-placement` (from `promise-testing`, which is from `b9c5610`) · **Status:** implemented, uncommitted. Unit and Podman integration tests pass (152). No benchmark or live-agent runs yet.

### 9.1 Why

The scheduler places a session once, from its *average* demand. D1 already predicts each tool call at dispatch: approach C gives its cores and duration. But that prediction only raised a node's busy-core estimate for the *next session*. A ReAct session is bursty: a build alternates 4-core bursts with idle `ls`/`cat` steps and LLM turns. At session granularity, the scheduler can only reserve the average or the peak. At call granularity, a burst can wait for CPU (admission) or run where the CPU is (placement) exactly when it happens.

### 9.2 The constraint: a session's state lives on its home node

A tool call is not stateless. It reads and writes the session's files. So call placement keeps session placement and adds to it:

- **Session placement (unchanged)** picks the *home* node (sandbox and files) and the inference worker (KV cache). GPU-side balancing is unchanged, as agreed: pinning plus cache-aware routing already handle it.
- **Call placement** decides, for each call D1 predicts to be heavy, among three options:
  - run it at home now;
  - make it wait for CPU at home;
  - run it in a **satellite** sandbox on another node.

  A satellite has the same image, limits, environment and dataset mounts as the home sandbox. It is created the first time one of the session's calls goes to that node and is deleted with the home sandbox.
- **Working directory sync.** Each call is a fresh `bash -lc`, so the only state that carries between calls is the filesystem. Before an offloaded call, the home tool node compares `find` manifests (path, size, mtime) of the sandbox's `cwd` with what the satellite last held. It ships only the changed files as a POSIX tar, which keeps sub-second mtimes, and deletes removed ones. After the call the same happens in reverse. A session's calls run one at a time (per-sandbox lock), so the two copies never change concurrently.
- **Sandbox opt-in.** A sandbox takes part only if its creator sets `offload: true` (`run_mswea --offload`). That flag is the creator's promise that what later calls depend on lives under `cwd`.
- **Calls that always stay home:**
  - calls whose command installs or removes packages (`pip install`, `apt-get install`, …);
  - calls that work in a directory outside `cwd`.
- **Fallback.** If anything fails before the call is forwarded (satellite creation, push), the call runs at home.

### 9.3 Data locality (D3b) at call granularity

A call never moves data; the call moves to the data. A node is a candidate for a session's call only if it already **holds every dataset the session mounts**. Data that is only on its way (`incoming`) does not count. Staging hundreds of MB for one call of a few seconds never pays off, while the session-level rule (§8.2) still decides where data-heavy sessions live. The working-directory transfer is priced separately: changed bytes / `link_bps`.

### 9.4 Decision rule (`CallPlacer`, `src/regal/sched/policy.py`)

**Prediction (tool node).** The tool node predicts a call's cores *c* and idle-node duration *d* from:
- this session's own history of the call's profile key (EWMA of container CPU s / wall s, and of wall s), which separates calls that approach C's shared key lumps together, such as `python -c` one-liners;
- otherwise, the shared approach-C profile.

A call is heavy at ≥ `--offload-min-cores` (1.5) and ≥ `--offload-min-s` (0.5 s). Only heavy calls ask the scheduler (`POST /v1/calls`, then `DELETE /v1/calls/{id}` when done). Light calls run at home and show up in D1's in-flight prediction.

**Node load.** For node *n*:

load(*n*) = max(Σ cores of calls the scheduler admitted there and not yet finished, D1 predicted in-flight cores)

The ledger is exact and updated immediately; the 5 s measurement is used only without D1.

**Expected completion time.** With *cap* the node's cores minus the inference reserve:

est(*n*) = *d* · max(1, (load + *c*) / *cap*) + [*n* ≠ home] · (create_s if no satellite yet + sync overhead + changed bytes / `link_bps`)

**Choice.**
1. If home has room (load + *c* ≤ *cap* × overcommit), run at home.
2. Otherwise, if a candidate with room beats home by `offload_margin` × *d*, offload to the best such candidate.
3. Otherwise, **wait**, for at most min(est) − *d*. That is the slowdown the call would suffer running now; the same ski-rental rule as data. The wait is capped at `--max-call-wait-s`. Then run at the best candidate (`call_*_overcommit`).
   - A call waits only if room is expected within that budget: the scheduler records each admitted call's expected end (admission + est), and a candidate has room once enough of its tracked calls are due to finish (`CallPlacer.room_in_s`). Otherwise the call runs now (`call_home_overcommit`); a wait that ends in running on the same busy node anyway is pure loss.

**Transfer size.** The tool node does not list the working directory to ask: most heavy calls stay home, and a listing is a runtime exec (see §9.8). The request is sized from the listing taken at the last copy, so it misses changes made at home since; the copy itself lists afresh.

Waiting calls are re-examined whenever a call or session ends and after every poll. A call that cannot run yet does not block calls with other homes or candidates.

### 9.5 What the tool node and scheduler added

**Tool node** (`src/regal/tools/offload.py`; `regal-tool-node --scheduler URL [--advertise URL]`):
- new peer endpoints `GET .../manifest`, `POST .../pack`, `PUT .../tree`, `POST .../remove`, all executed inside the sandbox container;
- response headers `x-regal-call-cpu-s` and `x-regal-ran-on`;
- per-sandbox `offloads` (calls, satellites, bytes pushed and pulled, sync s, fallbacks);
- a satellite's CPU and D1 summary are folded into the home sandbox's usage at delete, so demand learning sees the whole session.

**Scheduler:**
- policy `regal_calls`: `regal` plus call placement;
- `GET /v1/cluster` `calls`, and Prometheus `regal_sched_calls_*`;
- decision log events `call_queued`, `call_admit` and `call_done` (`call_done` records observed CPU and wall time against the prediction);
- flags `--offload-margin`, `--satellite-create-s`, `--max-call-wait-s`.

**Benchmark:** `place_bench.py --policies ...,regal_calls` starts tool nodes with `--scheduler` and creates sandboxes with `offload: true`. The report gets a "Tool calls placed by the scheduler" section (reasons, offloaded calls, sync time).

### 9.6 Verification so far

- Unit tests (`tests/test_scheduler.py`):
  - home first;
  - the move must pay for satellite creation and for the bytes;
  - data must already be held;
  - the ledger beats the stale measurement;
  - waiting calls are released in order;
  - the ski-rental budget;
  - no wait when the tracked calls won't free room within the budget;
  - other policies leave calls untracked;
  - the HTTP API.
- Podman (`tests/test_tool_node.py`): a call offloaded to a second tool node.
  - The call runs in the satellite.
  - New and deleted files come back.
  - A later home edit ships alone (the request's estimate, from the last copy, is 0 bytes; the copy sends the 4 changed bytes).
  - The satellite is deleted with the session, and its D1 steps and CPU are counted at home.
- End to end with the real scheduler and two real 2-core tool nodes: while one session's 2-core burst fills node a, another session's burst on a is placed on idle node b.

### 9.7 Limits and open questions

- **The state contract is the main limitation.** Writes outside `cwd` made by offloaded calls are lost, for example to `/tmp`, or by a build that installs into site-packages without `pip install`. Sessions opt in for this reason. A safer variant would snapshot the container's writable layer (`podman diff`) instead of `cwd` only.
- The first call of a kind in a session has no session history. It uses the shared profile, whose `bash:python -c` key mixes 1-core and 4-core one-liners.
- Satellite creation (~1–2 s: `podman run` plus proxy start) makes offload worthwhile only for calls of a few seconds or more on a saturated home. Pre-creating satellites on idle nodes for sessions that are heavy (by demand class) would remove that cost.
- Calls on a busy node overrun their idle-node prediction, so the expected-end ledger is optimistic: tracked calls look "due now" and the waiting call holds for its whole budget. §9.8 measures the effect.

### 9.8 Results (`place_bench.py`, 40 sessions, seeds 0–2)

Three settings from `docs/mvp-status.md` §2 (`scripts/promise_sweep.sh` flags): CPU-overloaded (`cpu09`), short spiky bursts (`spiky14`), data-heavy on a 0.25 Gb/s link (`dataslow`). Median over seeds of each seed's value (range in brackets). Baselines: `traces/sweep-calls/`. `regal_calls` v1 is the first implementation (same directory). v2 adds the two fixes in §9.4 (`traces/sweep-calls-v2/`). "no wait" is v2 with `--max-call-wait-s 0` (`traces/sweep-calls-nowait/`).

| Setting | Policy | Session P50 | Session P90 | Burst P90 |
|---|---|---|---|---|
| cpu09 | `least_load` | 23.2 (22.6–23.5) | 34.7 | 6.31 |
| | `regal` | 22.4 (21.1–23.8) | 35.2 | 4.78 |
| | `regal_calls` v1 | 25.2 (24.2–26.3) | 35.5 | 5.86 |
| | `regal_calls` v2 | 23.1 (21.3–26.2) | 35.4 | 5.73 |
| | `regal_calls` no wait | 22.2 (21.4–22.8) | 37.5 | 5.37 |
| spiky14 | `least_load` | 18.3 | 36.3 | 1.12 |
| | `regal` | 18.5 | 36.4 | 1.26 |
| | `regal_calls` v1 | 21.9 (19.5–23.4) | 37.9 | 2.22 |
| | `regal_calls` v2 | 18.8 (16.8–20.9) | 36.5 | 1.40 |
| | `regal_calls` no wait | 19.4 (16.7–22.1) | 36.7 | 1.25 |
| dataslow | `least_load` | 71.5 | 95.2 | 1.69 |
| | `regal` | 55.3 | 87.0 | 1.98 |
| | `regal_calls` v1 | 54.2 | 85.4 | 2.05 |
| | `regal_calls` v2 | 56.1 | 83.4 | 1.87 |

All times are in seconds.

The runs above shared the host with an unrelated GPU benchmark, and v2 and "no wait" ran after their baselines, not alongside them. A clean rerun on an otherwise idle host, with all three policies back to back for each seed (`traces/sweep-calls-clean/`), gives the same picture:

| Setting | Policy | Session P50 | Session P90 | Burst P90 | Light-call P90 (ms) |
|---|---|---|---|---|---|
| cpu09 | `least_load` | 22.5 (20.2–25.7) | 35.8 | 6.37 | 230 |
| | `regal` | 21.2 (20.2–22.0) | 34.2 | 5.03 | 232 |
| | `regal_calls` v2 | 22.8 (21.7–24.5) | 34.3 | 5.93 | 270 |
| spiky14 | `least_load` | 18.4 (17.1–21.0) | 36.1 | 1.19 | 440 |
| | `regal` | 19.1 (16.3–21.6) | 35.6 | 1.35 | 432 |
| | `regal_calls` v2 | 18.6 (16.4–21.1) | 36.1 | 1.40 | 463 |

Light-call P90 is over `ls`, `echo` and `cat`, in milliseconds. In the clean run, 24 calls moved over the 3 cpu09 seeds and none in spiky14.

**What the runs show:**

- **v1 was slower than `regal`.** It listed the working directory before every heavy call, even though about 90% of them stayed home. Each listing is one more `podman exec`, and every bash call is one too, so they contend on the host. Light calls (`ls`, `echo`) slowed down on every node, idle ones included: spiky P90 900 ms against 382 ms under `regal`. v2 asks first and lists only for an offload, and light calls are back to 397 ms.
- **Waiting does not pay.**
  - v2's room check barely changed total waiting: 129 s against 130 s over all runs, because overrunning calls keep room looking imminent (§9.7).
  - Turning waiting off ties `regal` at P50 and is worse at P90 in cpu09.
  - On a node whose CPU is shared among its calls, holding one call back speeds the others up by about as much, so the totals barely change.
- **Offloads are rare.** 20 calls moved in 9 v2 runs and 15 in 6 no-wait runs, about 0.2 s of copying each. With 4 nodes all carrying sessions there is seldom an idle node. The cost model adds ~2 s to create a satellite, against bursts of 1–3 s.
- **Data locality held.** No call moved off its data. In `dataslow` both `regal` and `regal_calls` kept all scan sessions on nodes holding their dataset; one v1 seed staged a dataset once, at session placement; calls never moved data.
- **Net result:** call-level placement ties session-level `regal` here and does not beat it. These runs give no case for making `regal_calls` the default policy. It would pay off where calls are long relative to satellite creation, and with idle capacity next to a saturated home:
  - pre-created satellites (§9.7);
  - or heterogeneous nodes, where an idle CPU-heavy node sits next to a busy GPU node.
