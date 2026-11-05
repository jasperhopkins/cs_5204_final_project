# REGAL Phase 2 groundwork: inference routing layer, cluster deployment, I/O bandwidth classes

**Date:** 2026-11-05 · **Branch:** `node-agent` (on `8b6cec2`) · **Status:** uncommitted, ready for review

This builds the layer that Deliverables 2 and 3 will extend. It is a cluster inference router with locality-blind baselines and SGLang's cache-aware policy, plus Kubernetes manifests that deploy the control plane. It also splits I/O-bound tool work by how much bandwidth it uses. Tool/inference co-location (D3b) and governance are deliberately left out, but the router has a slot for each (§3.2).

## 1. Summary

- **`regal-router`** is an OpenAI-compatible gateway in front of a pool of inference workers. It has four policies: `round_robin` and `least_load` (the evaluation's locality-blind baselines), `session` (session-affinity hashing), and `cache_aware` (SGLang's approximate radix tree over prompt text). Workers come from static URLs or from a Kubernetes headless Service through DNS. The router checks health and scrapes vLLM's `/metrics`, retries once on a refused connection, and writes a decision log plus Prometheus metrics.
- **LLM proxy integration:** with `--forward-session`, the LLM proxy forwards the session id, and every `StepEvent` records which worker served the call (`llm.worker`).
- **The mock LLM is now a usable vLLM stand-in for routing work.** It has a token-bounded LRU prefix cache, a cap on concurrent decodes with a waiting queue, and vLLM-named `/metrics`.
- **`scripts/route_bench.py`** runs the same open-loop, agent-shaped workload through every policy on fresh mock workers (§4).
- **Kubernetes:** a control-plane image (`deploy/Containerfile`) and a kustomize base. The base holds the router (Deployment + Services) and a node DaemonSet (node agent + collector). Two overlays add workers: `mock` (CPU-only, for kind) and `gpu` (vLLM on `regal.io/node-class=gpu` nodes). There is also a kind config and `scripts/k8s.sh`.
- **I/O bandwidth class:** each tool step now carries `io_class` (`light`, `disk`, or `net`) and its disk/network bytes and I/O stall time. Approach C learns the class per command key and predicts it at dispatch, along with expected disk and network throughput. The node agent sums that expected bandwidth over in-flight calls.

Tests: 60 → **102**, all passing; `ruff` clean. Mock deployment: **28/28 checks pass**, including two new ones (bandwidth class 55/55 vs ground truth; approach C predicts it 33/33 at dispatch).

## 2. Assessment of the proposed direction

| Suggestion | Verdict | What changed relative to the suggestion |
|---|---|---|
| Build locality routing on existing cache-aware routing (SGLang, KV-aware runtimes) | **Agree** | Implemented SGLang's algorithm inside a thin Python router instead of deploying `sgl-router` or llm-d. `sgl-router` (Rust) can't take REGAL's filters (governance feasible set, D2 admission) or REGAL's signals without a fork. llm-d's endpoint picker is Go, built around vLLM KV events. The router follows the Gateway API Inference Extension's filter → score → pick structure, so moving to an llm-d scorer plugin later is mechanical. Those systems remain external baselines. |
| Kubernetes for cluster management | **Agree, with a boundary** | Kubernetes deploys and heals the *long-lived* components: router, inference workers, node services. It does **not** place agent steps, because pod startup takes seconds and steps take 0.1–10 s. Per-request placement is REGAL's job, the same split llm-d makes. Target: **k3s** on the real nodes (one binary, easy joins, NVIDIA device plugin) and **kind** on rootless Podman for local and CI work. |
| Separate bulk I/O (`pip install`) from trivial I/O (`ls`) | **Agree, as a second axis** | Measurements (§5.1) show bulk copies on NVMe often run *CPU-bound*. A 300 MB `dd oflag=direct` has a CPU ratio of 0.66. So "uses bandwidth" can't be a sub-case of `IO_TOOL`. It is a separate `io_class` on every tool step, next to the regime. |

## 3. Inference routing layer

### 3.1 Topology

```
 agent harness ──► regal-llm-proxy --forward-session ──► regal-router ──► worker pool
 (per node)         StepEvents, llm.worker                 policy           vLLM pods (gpu overlay)
                                                          decision log     mock pods (mock overlay)
                                                          /metrics         static URLs (bare metal)
```

The proxy stays the per-harness observer. The router is the cluster's single inference entry point. The two can be used independently, and an unchanged harness can point straight at the router.

### 3.2 Request path and extension points

1. **Candidates:** healthy workers that list the requested model (if none list it, all healthy workers are candidates, and the server answers itself). *This is where the governance filter will narrow the set to the feasible nodes, and where D2's admission control will drop or queue.*
2. **Policy** (`router/policy.py`): picks one candidate and gives a reason (`rr`, `least_load`, `session`, `prefix`, `cold`, `imbalanced`). *D3 adds its scorers here.*
3. **Relay:** the request is forwarded unchanged; SSE streams pass through. A refused connection marks the worker down, the policy forgets it, and the request is retried once elsewhere. Nothing is retried after a worker accepts the request, because completions aren't idempotent.
4. **Record:** the response gets `x-regal-worker` and `x-regal-route` headers. One decision-log line records the policy, reason, worker, matched prefix, loads at decision time, status, TTFT, duration, and prompt and cached tokens.

### 3.3 Policies

| Policy | Rule | Role |
|---|---|---|
| `round_robin` | cycle over candidates | locality-blind baseline |
| `least_load` | fewest requests in flight through the router | load-only baseline from the proposal |
| `session` | rendezvous hash of the session id | session affinity (vLLM production stack); when a worker leaves, only its own sessions move (tested) |
| `cache_aware` | SGLang: if the pool is imbalanced (max − min load > `balance_abs` and max > `balance_rel` · min), pick the least-loaded worker. Otherwise, if the longest cached prefix covers more than `cache_threshold` of the prompt, pick its most recent holder. Otherwise pick the worker with the smallest tree (most free cache). Each worker's share of the tree is capped at `max_chars` (≈ 4 × KV tokens) by LRU eviction. | KV-locality basis for D3 |

The radix tree (`router/radix.py`) is shared across workers and edge-compressed. It compares text with `str.startswith` and a binary search on mismatch, so a lookup on a 200k-character prompt stays at C speed. It works on text rather than tokens because the router doesn't tokenize; for a fixed model and chat template, a matching text prefix implies a matching token prefix. A worker that leaves DNS, or that recovers after a failure, is *forgotten*: its cache may be gone.

Defaults differ from SGLang's on purpose. SGLang sizes its balance thresholds for servers that batch hundreds of requests. Our default `balance_abs = 4` fits a worker that serves ~2–8 concurrent agent requests (the laptop GPU fits about 2 at 16k context).

### 3.4 Discovery and health

`--discover dns://inference.regal.svc.cluster.local:8000` re-resolves the name on every poll (1 s), and each A record is a worker. In Kubernetes that name is a headless Service, so the router needs no API access or RBAC, and any OpenAI-compatible server works behind it. Every poll checks `/health` and scrapes `/metrics` (vLLM names, through `node/vllm_metrics.py`); every 10th poll refreshes `/v1/models`. `/v1/router` shows the pool as the router sees it.

## 4. Routing benchmark (mock workers)

`scripts/route_bench.py`: 3 workers, each with a 33k-token KV cache (about what Qwen2.5-Coder-7B-AWQ gets on the 12 GB laptop GPU) and 4 decode slots. 24 sessions arrive as a Poisson process at 0.5/s, each with 12 LLM calls. Every prompt is a shared 1.5k-token system prompt, a unique 300-token task, and the growing history; tool outputs are 100–1200 tokens, and tool time between calls averages 0.3 s. Every policy sees the identical workload on fresh workers.

Three seeds (`--seed 0/1/2`, shown as seed0/seed1/seed2). There were 288 LLM calls per policy per seed, and no errors in any run. Seed 2 ran while other tests were using the same machine, so its latencies are a little noisier.

| Policy | Prompt tokens from cache | Prefill recomputed (tokens) | TTFT P50 / P90 (ms) | Call latency P50 / P90 (ms) | Session P90 (s) | Workers per session | Busiest worker's share |
|---|---|---|---|---|---|---|---|
| `round_robin` | 64 / 66 / 63% | 583k / 583k / 595k | 85 / 232 · 86 / 205 · 80 / 264 | 830 / 997 · 835 / 966 · 878 / 1060 | 15.4 / 16.0 / 17.3 | 3.00 | 33% |
| `least_load` | 67 / 69 / 65% | 545k / 532k / 567k | 84 / 209 · 77 / 190 · 78 / 235 | 833 / 953 · 829 / 952 · 879 / 1019 | 15.2 / 15.7 / 17.1 | 2.96 | 33% |
| `session` | **88 / 88 / 88%** | **200k / 207k / 201k** | **58 / 77 · 59 / 78** · 61 / 186 | **819 / 912 · 828 / 946** · 929 / 1139 | **14.8 / 16.3** / 17.6 | 1.00 | 38–46% |
| `cache_aware` | 86 / 87 / 85% | 223k / 230k / 240k | 63 / 173 · 61 / 122 · 64 / 261 | 936 / 1095 · 910 / 1044 · 924 / 1219 | 17.0 / 17.3 / 17.7 | 1.21–1.38 | 52–55% |

Findings:

1. **KV locality pays off in agent loops, even with a shared system prompt cached everywhere.** Both locality-aware policies recompute 2.4–2.9× fewer prompt tokens than the blind baselines. Their median TTFT is about 25% lower. The blind baselines still get 63–69% from cache, because every worker soon holds the system prompt; what they lose is each session's own history, which is the part that keeps growing.
2. **SGLang's rule herds sessions on this workload, and it lost to plain session affinity.** A new session's first prompt is mostly the shared system prompt, so it clears `cache_threshold` and joins the worker that served the system prompt most recently. Sessions spread only once in-flight imbalance exceeds `balance_abs`, and each such move (11–16 per run, reason `imbalanced`) costs a full re-prefill. Result: 52–55% of calls on one worker, 1.2–1.4 workers per session, and the worst call latency and session P90 of all four policies. That's an argument for D3 to score the *marginal* locality, meaning what a worker holds beyond what the others hold, instead of the absolute match (§7). The unit tests pin this behavior down (`test_cache_aware_follows_the_prefix_until_the_pool_is_imbalanced`).
3. **`least_load` is barely better than `round_robin`** at this load (4 decode slots per worker, ~2 calls in flight per worker). Load-only placement has little to balance until the pool saturates; locality is what moves the numbers.

**Caveats.** The mock charges prefill only for uncached tokens, but prefill doesn't delay other requests' decode the way it does on a GPU, and there's no chunked prefill or preemption. Treat the latencies as indicative; the cache-reuse numbers are the robust result. Real-vLLM runs on one GPU can't show cross-worker effects, so the next step for D3 numbers is two or more GPU nodes.

## 5. I/O bandwidth classes

### 5.1 What the kernel reports (measured on the laptop node: btrfs with zstd, NVMe)

| Step in the sandbox | Device bytes during step (`io.stat`) | Members' `/proc/<pid>/io` | CPU ratio | `io.pressure` stall |
|---|---|---|---|---|
| `ls -la /` | 0 | ~0 | n/a | 0 |
| `dd` 300 MB random, `oflag=direct` | +315 MB | yes | **0.66** | 9% |
| `tar cf /usr.tar /usr` | +28 MB read; writes land later | yes | 0.46 | 20% |
| `dd` 48 MB buffered (`bs=1M`) | **0**, then partial writeback seconds later | 25 of 48 MB (the process exits between samples) | n/a | n/a |
| `cp` 48 MB | 0 | 0 | n/a | n/a (reflink: no data moves) |

Lessons that shaped the implementation:

- **Bulk I/O is not "low CPU".** Copies, checksums, and decompression keep a core busy on fast SSDs. So bandwidth is classified separately from the regime.
- **Buffered writes reach `io.stat` only at writeback**, often after the step and inside a later step's delta. The members' `/proc/<pid>/io` counts writes when pages are dirtied, but that counter disappears when the process exits. Features therefore sum only the *rises* of the per-process counter between samples and take the larger of that and the device delta. That avoids double counting and doesn't produce negative work when a process exits.
- **`memory.stat` `file_dirty` is not usable per step.** The kernel flushes memcg stats lazily, so it stayed stale across a 130 ms 48 MB write. It isn't used.
- **The test environment lies in two ways.** btrfs compresses zeros to almost nothing (200 MB from `/dev/zero` became 6.5 MB on disk), and coreutils `cp` reflinks. Tests use `/dev/urandom` and real copies.

### 5.2 Classification (approach B)

A step is **bulk** on a resource when it moves at least `bulk_bytes` (16 MiB) at an average of at least `bulk_bps` (4 MiB/s). Both conditions are needed: a slow trickle or a single 2 MB file read contends for nothing. If both resources are bulk, `NET` wins over `DISK`, since the link is the scarcer, cluster-shared resource; both byte counts are kept either way. Network bytes are rx+tx on the sandbox's own network namespace (read through any member's `/proc/<pid>/net/dev`, with `lo` excluded). Stall time comes from the sandbox cgroup's `io.pressure`. It is recorded as a contention signal; it isn't used for the label yet.

Command keys now keep the subcommand for package managers and VCS tools (`pip install` and `pip list`, `git clone` and `git status`), so approach C doesn't mix bulk and trivial calls of the same program.

### 5.3 Prediction and node accounting

- **Approach C** keeps decayed votes for the class and EWMAs of disk and network bytes/s per key. After `MIN_N` observations, it predicts `io_class`, `est_disk_bps`, and `est_net_bps` at dispatch. Old profile-log lines (with no bandwidth fields) still load.
- **Node agent:** `tool_start` carries the predicted class and throughput, and `tool_end` carries observed class and bytes. New metrics: `regal_tool_inflight_by_io_class`, `regal_tool_inflight_expected_{disk,net}_bytes_per_second`, `regal_tool_calls_by_io_class_total`, and `regal_tool_{disk,net}_bytes_total`. Next to the measured disk and NIC rates the agent already exports, this is the bandwidth headroom D2 needs. A node already running two predicted-`DISK` steps is a poor place for a third, even if it has free cores.

### 5.4 Verification

- `tests/test_io_class.py` (14 tests) covers thresholds, buffered-write accounting, profiles, the log round trip, and **real sandboxes**: `ls` and `sleep` are light; direct and long-running buffered writes are `DISK`; a reflinked `cp` moves nothing. A 48 MB HTTP transfer between two sandboxes on an internal-only Podman network is `NET`. The sandbox tests passed 5 of 5 repeated runs.
- **Mock deployment:** I added a rate-limited 32 MB "fixture download" step and an `expect_io` ground truth to every scripted step. Results: B 55/55, C 33/33 at dispatch, including two concurrent sessions.

**Known gap:** a buffered writer that lives for less than one 20 ms sample interval is undercounted, because its counters leave with it and its parent (`podman exec`'s runtime) is outside the container. The cases that matter for placement (`pip install`, clones, dataset copies) run for seconds and are caught. The exact fix is the eBPF tracer the plan already lists (block-request or `vfs_write` accounting keyed by cgroup id).

## 6. Kubernetes deployment

```
deploy/
  Containerfile               control-plane image (uv-locked deps, non-root); vLLM uses its own image
  kind/cluster.yaml           1 control plane + 2 workers labeled regal.io/node-class=cpu|gpu
  k8s/base/                   namespace regal; router Deployment + ClusterIP + NodePort 30080;
                              regal-node DaemonSet (node agent :9100 + collector, hostNetwork,
                              host /proc and /sys read-only, sockets in hostPath /run/regal)
  k8s/overlays/mock/          3 mock workers (spread over nodes) + headless Service `inference`
  k8s/overlays/gpu/           vLLM DaemonSet on gpu-class nodes (nvidia.com/gpu: 1, startup probe
                              for the model download, HF cache in hostPath) + headless `inference`
scripts/k8s.sh                build | load kind|k3s | up mock|gpu | down | status
```

Decisions worth reviewing:

- **One router replica.** The prefix tree lives in the process, as in SGLang's router. Running several replicas needs shared state or partitioning by session; that is deferred.
- **Agent harnesses and tool sandboxes stay outside Kubernetes for now.** They keep running rootless Podman on the nodes, reach the router on NodePort 30080, and share `/run/regal` sockets with the node DaemonSet. Moving sandboxes into pods changes cgroup attribution (pod cgroups instead of `libpod-*.scope`), and that belongs with D3's tool placement.
- **The node DaemonSet runs as uid 1000.** That matches the harness user, so both sides can use the 0660 sockets; an init container fixes ownership of the hostPath directories. Change it per site.
- **vLLM runs as a DaemonSet over the GPU node class** (one replica per GPU node), not as a Deployment with a replica count. `runtimeClassName: nvidia` follows k3s's convention when the NVIDIA toolkit is installed.

**What was verified:** the image builds with Podman. In a Podman network that mimics a headless Service (two worker containers sharing the alias `inference`), the containerized router found both workers through `dns://inference:8000`, served a 3-turn session with prefix hits (cached 420/624, then 624/837 tokens), and reported both workers healthy with their models. The containerized node agent read the host's `/proc` and `/sys` through read-only mounts. `tests/test_deploy.py` renders both overlays and checks that every resource exists, every image is rewritten, and every REGAL container runs a real console script with flags it accepts (it caught a deliberately misspelled flag). It also checks that the router's discovery target matches each overlay's headless Service and port.

**What was not verified:** nothing has run on an actual Kubernetes cluster. kind, k3s, and kubectl aren't installed on this machine, and installing k3s needs root. Applying `overlays/mock` on kind is the next check.

```bash
# Local (rootless Podman, no GPU); needs the kind and kubectl binaries
KIND_EXPERIMENTAL_PROVIDER=podman kind create cluster --config deploy/kind/cluster.yaml
scripts/k8s.sh build && scripts/k8s.sh load kind && scripts/k8s.sh up mock
scripts/k8s.sh status
uv run regal-llm-proxy --upstream http://127.0.0.1:30080 --forward-session --events traces/k8s/llm.jsonl &

# Real nodes (root): install k3s on the server, join agents, install the NVIDIA device plugin
kubectl label node <gpu-node> regal.io/node-class=gpu
scripts/k8s.sh build && scripts/k8s.sh load k3s      # prints the per-node import command
scripts/k8s.sh up gpu
```

## 7. Limitations and next steps

- **Herding under SGLang's rule (§4)** is the first concrete D3 research target. Two candidates: (1) score locality by the *marginal* prefix a worker holds beyond what the alternative holds, so a system prompt every worker has doesn't attract sessions; (2) account for cache *capacity* pressure, not just in-flight load. Both fit into the policy slot and can be compared against `session` and `cache_aware` on the same benchmark.
- **The router's view of each worker's cache is a guess.** The "precise" alternative is vLLM's KV events (`--kv-events-config`, block stored/removed over ZMQ), which llm-d's KV-cache indexer consumes. It needs the model's tokenizer and vLLM's block hashing in the router.
- **Load is the router's own in-flight count.** Scraped `waiting` and KV usage are collected but not used for decisions yet. D2's admission control is the natural consumer.
- **Cross-node event transport:** the bus is still per-node Unix sockets. The router's decision log and the per-node collectors aren't joined yet; `llm.worker` in StepEvents is the join key.
- **The new fields aren't in the offline reports yet.** `predict_eval` and `batch` don't report the bandwidth class. Old traces lack the fields, and the mock deployment checks them online.

## 8. Changes

| Area | Files |
|---|---|
| Router (new) | `src/regal/router/{radix,policy,pool,gateway}.py`, `regal-router` entry point |
| LLM proxy | `proxy/llm_proxy.py` (`--forward-session`, records `x-regal-worker`; helpers made public for the router), `proxy/__main__.py` |
| Mock LLM | `harness/mock_llm.py`: `--cache-tokens` (token-bounded LRU), `--max-num-seqs` (decode slots, waiting queue), `GET /metrics` |
| Schema (additive) | `events.py`: `IoClass`; `Observation.{net_bytes, io_stall_s, io_class}`; `Prediction.{io_class, est_disk_bps, est_net_bps}`; `LlmInfo.worker` |
| I/O measurement | `node/procfs.py` (`task_disk_bytes`, `net_bytes`, `io_stall_us`), `node/cgroup.py` (netns bytes, cgroup `io.pressure`), `node/host.py` (`parse_net_dev`), `classify/join.py` (`classify_io`, rise-summed counters) |
| Approach C | `classify/profile.py`: bandwidth votes and EWMAs, log fields `io`/`dbps`/`nbps`, subcommand-aware keys |
| Node agent | `node/agent.py`: in-flight bandwidth demand, completed bytes by class; `proxy/mcp_proxy.py` reports them |
| Deployment (new) | `deploy/Containerfile`, `.containerignore`, `deploy/k8s/**`, `deploy/kind/cluster.yaml`, `scripts/k8s.sh` |
| Evaluation | `scripts/route_bench.py` (new); `scripts/mock_deploy.py` + `scripts/mock/toy_primes.json` (bulk step, `expect_io`, two checks) |
| Tests | `tests/test_router.py` (19, including a reproduced client-disconnect race that leaked in-flight counts), `tests/test_io_class.py` (14), `tests/test_deploy.py` (6), additions to `test_mock_llm.py` and `test_node_agent.py` |
