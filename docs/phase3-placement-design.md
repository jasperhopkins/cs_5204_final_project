# REGAL Phase 3 design: tool placement, admission, and what DistServe teaches

**Date:** 2026-11-17 · **Branch:** `node-agent` · **Status:** design note; step 1 implemented (§6)

## 1. Where the project stands (stretch goal excluded)

| Deliverable | State | Remaining |
|---|---|---|
| **D1** regime classifier | Approaches A, B, C, E and the bandwidth class (`light`/`disk`/`net`) work end to end. E predicts the next tool one LLM call before dispatch. | A second harness (the deliverable claims framework-agnostic), eBPF ground truth (needs root), workloads beyond `toy_primes`. |
| **D2** distributed admission and placement | Inputs exist (node-agent headroom and in-flight tool load, approach C duration estimates, the router's candidate filter). Nothing consumes them. | Queues by request type and node class, admission caps, the cluster-wide anti-starvation policy, comparison with load-only placement. **Largest gap.** |
| **D3a** KV/session affinity | `session` and `cache_aware` routing, benchmarked (2.4–2.9× less prefill recompute than locality-blind). | A capacity-aware, marginal-locality policy that fixes SGLang's herding (phase 2 §7); KV retention across tool calls (§3.4). |
| **D3b** tool/data co-location | Before this note: every tool ran on the harness's own node. | Remote sandboxes (step 1, done), then a placement policy (step 2). |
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
2. **Placement service** for D2 + D3b: session pairing at admission (§3.2), regime-aware sandbox placement (§3.3), per-node-class admission caps; compared with `least_load`/`round_robin` placement.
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
