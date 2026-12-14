# REGAL MVP status and local evaluation

**Date:** 2026-12-02, updated 2026-12-05 · **Branch:** `tool-call-placement` (from `b9c5610`; includes the `promise-testing` work) · **Scope:** the proposal's three deliverables; the compliance stretch goal is not started.

All numbers come from one laptop: Core Ultra 9 275HX (24 cores) and an RTX 5070 Ti 12 GB. Multi-node results run on an *emulated* cluster: four 4-core "nodes" on disjoint CPU sets, with mock inference workers that burn real host CPU per engine step. The tables in §2.1–2.3 are **one seed**. §2.5 has 3-seed results for the CPU-overloaded, spiky and data-heavy regimes. Seeds vary by up to ~20%, so treat differences under ~10% as noise. **§5 lists what to change in the slide deck.**

## 1. Does the MVP deliver what the proposal promised?

| Deliverable (proposal) | Built | Shown locally | Not yet shown |
|---|---|---|---|
| **D1** Runtime regime classifier: labels each step CPU-tool / GPU-inference / I/O from generic signals, in front of unmodified harnesses | LLM proxy (OpenAI API) and MCP proxy (tool calls) observe the agent at protocol boundaries. Approach A (call type), B (cgroup/`/proc` sampling), C (per-command profiles, prediction at dispatch), E (next-step sequence model), plus a bandwidth class (`light`/`disk`/`net`). | Mock deployment: B matches ground truth 50/50, C 30/30 once warm. Real vLLM runs: C 84/84 correct, E 80/84, all before dispatch. Proxy overhead < 0.5 ms. | A second harness (only mini-SWE-agent so far); eBPF ground truth. |
| **D2** Distributed CPU/GPU-aware admission and placement: per-type queues, cluster-wide concurrency policy | `regal-scheduler`: heavy/light admission queues, demand learned per workload from D1 labels, GPU-side admission by expected decode-slot demand, regime-aware placement, `central_fifo` centralized baseline. | Beats load-only and centralized baselines in the inference-bound and CPU-overloaded regimes (§2). | Real multi-node hardware; adaptive GPU overcommit. |
| **D3a** KV/session affinity | `regal-router` with `session` and SGLang-style `cache_aware` policies; scheduler pins each session to a worker. | 2.4–2.9× less prefill recompute than locality-blind routing, about 25% lower median TTFT (3 seeds). | Two real GPU workers. |
| **D3b** Tool/data co-location | `regal-tool-node` remote sandboxes; datasets pinned or staged per node; the scheduler prices missing bytes and waits briefly for the node holding the data. | The node holding the data is chosen 18/18 times, with no staging; the baselines staged 7–9 datasets (§2.3). | Larger, real datasets. |

**Verdict:** every non-stretch deliverable has a working implementation, end-to-end tests (153 pass) and a local experiment that shows its effect. The open items are scale and realism: real nodes, more seeds and more workloads. No feature is missing.

## 2. Placement results (emulated 4-node cluster, 40 open-loop sessions per policy)

Policies:
- `least_load`: fewest sessions; the load-only baseline.
- `central_fifo`: one global FIFO queue with admission, no regime or locality signals; the centralized baseline.
- `regal_sesscap`: REGAL with the old session-count GPU cap.
- `regal`: full REGAL.

Every policy sees the same arrival schedule. Latencies include waiting for admission. Every run finished 40/40 sessions.

### 2.1 Inference-bound (GPUs ~95% busy; `--gpu-overcommit 1.4`)

| Policy | Session P50 | Session P90 | LLM P50 / P90 | Sessions/min |
|---|---|---|---|---|
| least_load | 109.2 s | 131.0 s | 12.6 / 17.7 s | 13.9 |
| central_fifo | 89.7 | 119.9 | 5.7 / 11.3 | 13.6 |
| regal_sesscap | 78.4 | 119.2 | 6.0 / 10.0 | 13.5 |
| **regal** | **69.7** | **117.4** | **4.7 / 7.7** | 13.3 |

Against the load-only baseline, `regal` cuts session P50 by **36%**; against the centralized baseline, by **22%**. LLM P90 drops by 56%. With the looser default (`--gpu-overcommit 2.0`, previous sweep), `regal` admitted too much and trailed `regal_sesscap` (84.4 vs 76.7 s P50). The budget should therefore adapt to GPU saturation; that is the next D2 step.

### 2.2 CPU-overloaded (half the sessions run 4-process, 2 s CPU bursts)

| Policy | Session P50 | Session P90 | Tool burst P90 | Queue P90 | Sessions/min |
|---|---|---|---|---|---|
| least_load | 23.1 s | 38.4 s | 6.46 s | 0 | 32.9 |
| central_fifo | 26.5 | 36.2 | 5.94 | 10.1 | 29.3 |
| regal_sesscap | 26.0 | 35.9 | 4.43 | 9.4 | 29.8 |
| **regal** | **21.0** | **34.9** | **4.10** | 3.1 | 32.6 |

`regal` keeps the load-only baseline's throughput and cuts P90 by 9% and tool-burst P90 by **37%**; it beats `central_fifo` by 21% at P50. GPU-demand admission is what removes the queueing: builds keep only ~0.1 of a decode slot busy, chats ~0.9. The previous sweep showed the same picture: P90 34.3 vs 37.8 s, and queueing went from 13 s to 0.

**3 seeds, idle host** (`traces/sweep-calls-clean/`; median, range in brackets):

| Policy | Session P50 | Session P90 | Burst P90 |
|---|---|---|---|
| least_load | 22.5 s (20.2–25.7) | 35.8 s (32.1–38.6) | 6.37 s |
| **regal** | **21.2 (20.2–22.0)** | **34.2 (33.2–34.8)** | **5.03** |

The gain holds but is modest: −6% at P50, −4% at P90, −21% at tool-burst P90. `regal` is also more consistent across seeds (P90 range 1.6 s against 6.5 s).

### 2.3 Data-heavy (40% of sessions read one of four 300 MB datasets, one per node; 400 MB staging cache per node)

| Link | Policy | Session P50 | Session P90 | Data-reading sessions with data local | Staged | Staging time |
|---|---|---|---|---|---|---|
| 0.25 Gb/s | least_load | 76.6 s | 95.3 s | 9/18 | 7 | 84 s |
| | central_fifo | 63.2 | 88.8 | 9/18 | 8 | 92 s |
| | regal_nodata | 54.4 | 92.5 | 13/18 | 4 | 47 s |
| | **regal** | **52.7** | **85.1** | **18/18** | **0** | **0 s** |
| 1 Gb/s | least_load | 75.3 | 92.6 | 10/18 | 8 | 22 s |
| | **regal** | **50.9** | 89.9 | **18/18** | **0** | **0 s** |

**3 seeds** at 0.25 Gb/s (`traces/sweep-calls/`; the host also ran an unrelated GPU benchmark): `regal` 55.3 s (48.0–60.4) P50 and 87.0 s P90; `least_load` 71.5 s (67.0–77.3) and 95.2 s. `regal` never staged a dataset; `least_load` spent 79 s per run staging (median).

Data-aware placement removes every transfer. At 0.25 Gb/s it also lowers P90 by 8% against the same scheduler without data awareness (`regal_nodata`), and by 11% against `least_load`. The latency gain grows with the transfer cost: here staging is ~10 s against ~50 s sessions. Avoided bytes and transfer seconds are the clearest D3b metric, as avoided prefill is for D3a.

### 2.4 What did not show a gain

D1's in-flight CPU predictions (`regal` vs `regal_nod1`) made no measurable difference:
- CPU-overloaded regime: P90 34.3 vs 34.4 s.
- Short spiky bursts at moderate load (`traces/sweep-promise/spiky10-s0`, which also mixed in builds by mistake): 32.2 vs 32.6 s.

In these workloads the 5 s CPU measurement already sees the load, or nodes have headroom. D1 does feed the scheduler: demand is learned from its labels, and the per-workload regime, I/O and GPU mix comes from it. But its value here lies in those labels, not in better placement decisions. A heavier spiky run (1.4 sessions/s, spiky sessions only, `spiky14-s0`) also tied: P90 35.9 vs 35.5 vs 36.0 s for `least_load`. Even at that rate, nodes peaked at 2.6 of 4 busy cores, because short bursts don't saturate CPU. The predictions can only change a decision on a node near its limit. That calls for a dedicated burst-heavy, CPU-saturated workload, which isn't worth building before the presentation.

### 2.5 Tool-call-level placement (`regal_calls`): built and measured, no gain

**What it is.** `regal` admits and places whole sessions: a session's sandbox (its home node) and its inference worker are fixed when it starts. `regal_calls` adds a second, per-call layer for CPU tool calls. GPU routing is unchanged.
- The tool node predicts each call's cores and duration, from the session's own history of that command or else from the shared D1 profile.
- Heavy calls (≥ 1.5 cores and ≥ 0.5 s) ask the scheduler where to run: at home, after a short wait for room, or offloaded to a "satellite" copy of the sandbox on another node.
- A call may only move to a node that already holds all of the session's datasets, so data locality holds at call granularity.
- The working directory is copied to the satellite and back (only changed files).

Design and full results are in `docs/phase3-placement-design.md` §9.

**Result** (3 seeds, idle host, all three policies back to back for each seed; `traces/sweep-calls-clean/`):

| Regime | Policy | Session P50 | Session P90 | Burst P90 |
|---|---|---|---|---|
| CPU-overloaded | least_load | 22.5 s | 35.8 s | 6.37 s |
| | **regal** | **21.2** | **34.2** | **5.03** |
| | regal_calls | 22.8 | 34.3 | 5.93 |
| Spiky (1.4/s) | least_load | 18.4 | 36.1 | 1.19 |
| | regal | 19.1 | 35.6 | 1.35 |
| | regal_calls | 18.6 | 36.1 | 1.40 |

On the data-heavy regime (3 seeds, shared host) `regal_calls` tied `regal`: 56.1 vs 55.3 s at P50. `regal_calls` sits within `regal`'s spread between seeds and does not beat it, so **session-level `regal` is the approach to present.** Offloads were rare: 24 calls moved across the 3 CPU-overloaded runs and none in spiky. Each move spent about 0.2 s copying files.

**Why it did not pay off.** These are findings worth presenting in their own right:
1. **A tool call's state pins it to its session's node.** Moving a call means moving its files. That needs an opt-in contract (only the working directory is synced; writes elsewhere are lost) and ~1–2 s to create a satellite, against tool bursts of 1–3 s.
2. **Per-call control-plane work is expensive.**
   - The first version listed the working directory (one extra `podman exec`) before every heavy call, and ~90% of those calls stayed home anyway.
   - The extra execs contended on the host and slowed even trivial calls on idle nodes: `ls` at P90 went from 382 to 900 ms.
   - Asking first and listing only when a call moves fixed it (397 ms). This is the proposal's "keep the control plane thin" constraint, measured.
3. **Holding a call back gains nothing on a CPU shared by its calls.** Delaying one call speeds the others up by about as much. Predictions made on idle nodes also overrun under load, so the scheduler keeps expecting room "any moment". Turning waiting off entirely was no better.
4. **Offloading needs idle capacity next to a saturated node.** With 4 similar, evenly loaded nodes that rarely happens. It might pay off with:
   - long tool calls;
   - satellites created ahead of time for heavy sessions;
   - or heterogeneous nodes (an idle CPU box next to a busy GPU box).

   This is future work.

All 30 `regal_calls` runs (four sweeps) finished every session, and no call ever moved off its data.

## 3. Reproduce

```bash
uv run pytest                                   # 153 tests
uv run python scripts/mock_deploy.py --scheduler # full mock stack, ground-truth checks (D1 + scheduler + router)
uv run python scripts/route_bench.py --seed 0   # D3a: KV-locality routing vs locality-blind
scripts/promise_sweep.sh                        # D2/D3b: the regimes above, seed 0 (~1 h); SEEDS="1 2" for more
uv run python scripts/place_summary.py traces/sweep-promise
# §2.5: the cpu09/spiky14 flags from promise_sweep.sh with --policies least_load,regal,regal_calls
uv run python scripts/place_summary.py traces/sweep-calls-clean
```

Raw results are in `traces/sweep-promise/`, `traces/sweep-d123/` and, for §2.5, `traces/sweep-calls*/` (gitignored, this machine only). The design and earlier results are in `docs/phase3-placement-design.md` §7–8.

## 4. Before the final report

1. Seeds 1–2: done for the CPU-overloaded, spiky and data-heavy regimes (§2.2, §2.3, §2.5); still open for the inference-bound regime (§2.1).
2. Adaptive GPU overcommit (from vLLM's waiting-request count, which the router already scrapes), so one setting works in both regimes.
3. One run on two real machines (at least one GPU), to back the emulated results.
4. A second harness for D1's portability claim (a small host-orchestrated pipeline is enough).
5. An intermittent test: 1 of 10 full `uv run pytest` runs on 2026-12-05 failed once, and the failure did not reproduce in the other 9. The test was not identified; run `uv run pytest -rf` until it shows up.

## 5. Slide-deck revisions

**Framing.** Present REGAL as **session-level** admission and placement: home node, inference worker, and data co-location chosen per session. D1's per-step labels feed that decision by learning each workload's CPU and GPU demand. Present tool-call-level placement as an extension we built and measured that did not pay off (§2.5), not as part of the main design.

**Headline claims and where the numbers come from** (state "emulated 4-node cluster on one 24-core host, mock inference workers" on every results slide):

| Claim | Number | Source |
|---|---|---|
| D3b: data-aware placement removes dataset transfers | 18/18 scan sessions local, 0 staged; P50 55 vs 72 s (3 seeds) | §2.3 |
| D2: GPU-demand admission, inference-bound | P50 −36% vs least_load, −22% vs central_fifo (1 seed) | §2.1 |
| D2: CPU-overloaded | P90 34.2 vs 35.8 s, burst P90 −21% (3 seeds) | §2.2 |
| D3a: KV/session-affinity routing | 2.4–2.9× less prefill recompute, ~25% lower median TTFT (3 seeds) | §1 |
| D1: classifier | C 84/84, E 80/84 before dispatch on real vLLM runs; < 0.5 ms overhead | §1 |

**Slides to add or change:**
1. **Results, CPU-overloaded:** replace the seed-0 numbers with the 3-seed table in §2.2, and present the gain as modest but consistent.
2. **Results, data-heavy:** add the 3-seed numbers from §2.3.
3. **New slide, "Tool-call-level placement: what we tried."** Cover:
   - the idea: per-call admission and offload to satellite sandboxes, restricted to nodes that hold the data;
   - the §2.5 table;
   - the four lessons in §2.5 (state pins calls; per-call control cost; waiting is useless under processor sharing; offload needs idle capacity).
   - Suggested one-line takeaway: *"Finer-grained placement did not beat session placement: tool calls carry session state, and per-call control costs as much as it saves on short bursts."*
4. **What did not help:** keep §2.4, D1 in-flight predictions gave no placement gain. It belongs with the call-level slide, since both say the same thing: finer-grained CPU signals don't improve placement when nodes are rarely near their limit.
5. **Future work:**
   - adaptive GPU overcommit;
   - real multi-node hardware;
   - satellites created ahead of time;
   - heterogeneous CPU and GPU nodes, where call offload could pay off;
   - a second harness for D1.

**Caveats to state:**
- one host emulating 4 nodes;
- 3 seeds of 40 sessions each, with overlapping ranges;
- mock LLM workers for placement runs (real vLLM only for D1 and single-node runs).

