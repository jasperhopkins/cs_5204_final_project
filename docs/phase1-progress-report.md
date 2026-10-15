# REGAL Phase 1 Progress Report: Prediction, Event Bus, Mock Deployment

**Date:** 2026-10-05 · **Branch:** `phase1-classifier` (from `main` at `0adb10c`) · **Status:** uncommitted, ready for review

This continues the work in [`work-manifest.md`](work-manifest.md) (snapshot as of 2026-10-02) and follows the plan in [`phase1-regime-classifier-plan.md`](phase1-regime-classifier-plan.md).

## 1. Summary

Phase 1 needs to *predict* each step's regime and duration before dispatch, not just label it afterward. Deliverables 2 and 3 place steps before they run. The previous snapshot could only detect (approach B). This round adds:

- **Approach C, per-tool online profiles.** At dispatch, a tool step gets a regime and duration estimate from earlier calls of the same command. The profiles are shared across all proxy processes on a node.
- **Approach E, next-step sequence model.** An n-gram model over each session's steps predicts the *next tool step* and its regime one full LLM call before it is dispatched. Text-based agents always return `finish_reason = stop`, so this is the only next-step signal for them (plan §10c.3).
- **Event bus and collector.** Both proxies publish `StepEvent`s over a Unix socket to a collector. The collector merges each session's LLM and tool steps, runs approach E, and answers `predict` queries. This is the pull interface Phase 2 will use.
- **Mock deployment.** A scripted OpenAI-compatible LLM drives the *real* stack (proxies, collector, MCP server, Podman sandboxes, mini-SWE-agent) in sequential and concurrent sessions, with ground truth for every step. 21 automated checks.
- **Replay evaluator.** It scores predictors against recorded traces in time order, the way the online system sees them.
- **Two bug fixes found by the mock deployment.** One silently stopped all sampling for a session; the other was a test that never ran its workload.

Results on a real vLLM run (8 sessions, Qwen2.5-Coder-7B, §4.3):

| Prediction (made before dispatch) | Result | Baseline |
|---|---|---|
| Tool regime (A+C, live in the MCP proxies) | 84/92 steps covered, **84/84 correct** | majority-so-far: 54% |
| Tool duration (C) | **4% median error**, 96% within 2× | mean of all tools: 264% |
| Next tool's regime (E, live in the collector) | **80/84 correct**, all 84 ready before dispatch | same as last tool: 2% |
| Next LLM call's duration (collector: model + previous tool) | **11% median error** | per-model EWMA: 89% |

Here "correct" means agreeing with approach B's observed label, not eBPF ground truth (§6). The mock deployment passes all 23 checks, and the test suite went from 21 to 53 tests, all passing.

## 2. Changes

| Area | Files | What |
|---|---|---|
| Approach C | `src/regal/classify/profile.py` (new) | `command_key` reduces a shell command to its working programs: `cd /work && python -m unittest -v` → `python -m unittest`, `sed -i … && pytest` → `sed+pytest`, heredoc bodies ignored. `profile_key` is the command key for shell-like tools and the argument shape for other tools. `Profiles` keeps per-key EWMA duration and CPU ratio plus decayed regime votes, and trusts a key after `MIN_N = 2` observations. `refine` implements the plan's tiers: A, overridden by a confident C. `ProfileStore` shares profiles through an append-only JSONL log (below) |
| Approach E | `src/regal/classify/sequence.py` (new) | `NextStepModel`: n-gram counts with backoff to shorter contexts; `predict_next_matching` follows the most likely path to the next *tool* step |
| Event bus | `src/regal/sinks.py`, `src/regal/collector.py` (new) | `SocketSink` (fire and forget; never blocks or breaks a proxy; drops and counts while the collector is down) and `TeeSink`. `regal-collector` ingests events, keeps per-session history, and writes `merged.jsonl` records `{event, collected, next, next_tool}`. `{"op":"predict","session_id":S}` returns the latest prediction |
| Proxies | `proxy/mcp_proxy.py`, `proxy/llm_proxy.py`, `proxy/__main__.py` | Both take `--profile` and `--bus`. The MCP proxy predicts with A+C at RECV and records each observed label afterward. It skips errors, cancellations, and overlapping calls, whose samples are ambiguous. The LLM proxy attaches a per-model duration estimate |
| Schema | `events.py`, `classify/rules.py` | Additive only: `StepEvent.profile_key`, `Prediction.source` (`"A"` or `"C"`). Old traces still load |
| Harness | `harness/run_mswea.py` | `--profile` and `--bus` are forwarded to each session's MCP proxy |
| Mock LLM | `src/regal/harness/mock_llm.py` (new), `scripts/mock/toy_primes.json` (new) | `regal-mock-llm`: reply *i* goes to any conversation that already has *i* assistant turns, so concurrent sessions replay independently. Latency model: TTFT + uncached prefill + per-token decode, slowed by concurrent requests. Prefix-cache accounting by message-prefix hashing, so `cached_tokens` behaves like vLLM's |
| Mock deployment | `scripts/mock_deploy.py` (new) | Starts every component as its own process, runs N sequential then M concurrent agent sessions, validates (§4.2), checks process and container hygiene, writes `report.txt`, and exits non-zero on failure |
| Evaluation | `src/regal/analysis/predict_eval.py` (new) | Prequential replay: each step is predicted from history only, then learned. Rebuilds keys for old traces from `trajectory.json` |
| Bug fixes | `node/procfs.py`, `node/cgroup.py`, `node/sampler.py`, `tests/test_sampler_join.py` | See §3.4 |
| Tests | `tests/test_profile.py`, `tests/test_sequence_collector.py`, `tests/test_mock_llm.py` (new); additions to `test_mcp_proxy.py` and `test_sampler_join.py` | 21 → 53 tests |
| Docs | `CLAUDE.md`, plan §8/§10d, manifest pointer, this report | |

New entry points: `regal-collector`, `regal-mock-llm`, `scripts/mock_deploy.py`, `python -m regal.analysis.predict_eval`.

## 3. Design decisions

### 3.1 Profile keys for generic tools

Every mini-SWE-agent call is the same MCP tool, `bash`, so the tool name alone carries no signal. The key is the chain of programs that do the work. Setup commands (`cd`, `export`) are dropped, wrappers (`timeout`, `env`, `sudo`, `bash -c`) are unwrapped, and Python is split by `-m` module, `-c`, or script name. A chain keeps up to three programs (`sed+python -m unittest`), because a chain costs what its parts cost; keying on the first program alone mislabeled edit-then-test commands. Non-shell tools are keyed by argument shape (sorted keys and a log₂ size bucket), as the plan proposed.

### 3.2 Sharing profiles across processes

Each agent session gets its own MCP proxy process, so profiles held only in memory would cold-start every session. `ProfileStore` instead appends one JSON line per finished step to a shared log, under `flock`. Before predicting, each process replays the lines it hasn't seen yet. Every process applies the same lines in the same order, so all of them hold identical profiles. That is tested with two concurrent writer processes and a fresh reader. A torn last line is left for the next refresh. A new session starts warm without a central service on the dispatch path.

An observation is recorded after the call's closing sample, off the relay path, so a call sent the very instant the previous one returns may predict without it. In agent loops a whole LLM call separates two tool calls, so this never mattered in practice. It is documented in the test.

### 3.3 Session-level prediction lives in the collector

Only the collector sees a session's LLM *and* tool steps, so approach E runs there. When a tool step finishes, the collector predicts the next tool step two hops ahead (LLM, then tool). That prediction is ready a full inference call before the tool is dispatched (36/36 in the mock runs; §4.2). The collector also produces the best LLM duration estimate. LLM time depends mostly on reply length, and reply length follows the previous tool: after `cat` the model rewrites the file; after a test run it answers briefly. Keying the estimate on (model, previous tool) cut the median error from 75% to 5% on recorded traces (§4.4). The LLM proxy keeps a per-model fallback.

### 3.4 Bugs found by the mock deployment

1. **The sampler thread could die silently.** `/proc/<pid>/status` raises `ProcessLookupError` (ESRCH), not `FileNotFoundError`, when the process exits between `open()` and `read()`. That exception escaped `read_ctx_switches`, ended the sampler thread with only a stderr traceback, and left every later call in that session with no work samples. The second mock run caught it: a CPU-heavy test run was labeled `IO_TOOL` with `cpu = 0.0`, and the next step was `UNKNOWN`. Fixed in three places:
   - all `/proc` readers treat ENOENT/ESRCH/EACCES as "process gone"
   - cgroup readers treat any `OSError` as "cgroup gone"
   - `Sampler.sample_once` contains failures to one tick of one target and counts them in `Sampler.errors`

   A regression test fails on the old sampler and passes on the new one. The mock deployment now also fails on any traceback in any component log.
2. **`test_cpu_in_child_of_shell` never ran its workload.** It joined a multi-line busy loop with `;`, which is a Python `SyntaxError` (`…;while …:`). The grandchild died at once, and the test passed or failed on sampling noise; it failed once during this work. It now quotes the program for `sh` and asserts that the loop actually ran (≥ 550 ms).

## 4. Verification

### 4.1 Unit and integration tests

`uv run pytest`: **53 passed**, about 12 s. Lint and format are clean (`ruff check`, `ruff format --check`). The new tests cover:
- `command_key` on 15 command shapes
- EWMA, majority votes, and adaptation in the profiles
- tiered refinement
- multi-process log consistency and torn-line handling
- n-gram backoff and order effects
- two-hop next-tool prediction
- collector records and per-session history
- a real Unix-socket bus round trip plus the `predict` query
- `SocketSink` with no collector
- mock-LLM replies, prefix caching, and streaming with usage
- the MCP proxy predicting from history and a second proxy process starting warm
- sampler resilience

### 4.2 Mock deployment (full stack, scripted LLM)

`uv run python scripts/mock_deploy.py` runs 3 sequential and 2 concurrent sessions of the `toy_primes` task. Each session has 10 scripted steps whose ground-truth regimes are known: `ls`, `cat`, a heredoc rewrite, `sleep` waiting on a "mirror", and `nl | sed` are I/O; three test runs and a benchmark are CPU. Last run (`traces/mock-*/report.txt`): **RESULT: PASS, 23/23 checks.**

| Check | Result |
|---|---|
| All 5 sessions submitted and passed `check.sh` | 5/5 |
| One LLM and one tool event per scripted step; indices contiguous per proxy | 10 + 10 per session |
| Tool calls the MCP proxy saw = the scripted commands, in order (relay correctness) | yes |
| Stamps ordered RECV ≤ FORWARD ≤ FIRST_BYTE ≤ LAST_BYTE ≤ RETURN | 100/100 events |
| **Approach B vs ground truth**, including under concurrency | **50/50** |
| LLM steps: `GPU_INFER`, HTTP 200, tokens, `finish_reason`; prefix-cache hits after turn 1 | yes; median 95% cached |
| **Approach C** at dispatch, sessions 2+ (`MIN_N = 2`) | coverage 30/30, accuracy 100% |
| Approach C cold start (first session) | falls back to `UNKNOWN`; 1/10 predicted (a repeated key) |
| Duration estimates at dispatch, median error | tool 5%, LLM per-model 41% |
| Collector got every event over the bus | 100/100 |
| **Approach E**: next tool's regime | 36/36, all made before dispatch |
| Collector's next-LLM duration (model + previous tool) | 20% median error |
| Concurrent sessions overlapped | 12.1 s of overlap |
| Proxy-added latency (median RECV→FORWARD) | LLM 0.37 ms, MCP 0.11 ms |
| Runners and services exited cleanly; no leftover containers; socket removed; no bus drops; no tracebacks in any log | yes |

Mock regime shares are stable across sessions (GPU 41%, CPU 38%, I/O 20%, orchestration 0.6%) because the script is fixed. They reflect the latency model, not real inference.

**The validator was checked as well.** Re-validating a passing run with one ground-truth label flipped fails two checks (B 45/50; C accuracy 0.90), as it should. Six deployment runs were made in total. In the first, a mock-server bug (a `slots` dataclass default used as a CLI default) made every reply a 500, and the run hung in LiteLLM's retry loop. That led to the driver's preflight completion, bounded retries, and timeouts. The third exposed the sampler crash (§3.4). Every run after the fixes passed.

### 4.3 Real end-to-end run (vLLM, Qwen2.5-Coder-7B-AWQ)

Same stack with vLLM in place of the mock, on the laptop node (RTX 5070 Ti 12 GB): 6 sequential sessions, then 2 concurrent ones, on `toy_primes`. Profiles, the bus, and the collector were all live. Traces are in `traces/real1/` (gitignored).

| Metric | Value |
|---|---|
| Solved | 6/8 (2 hit the 30-step limit) |
| Wall-time share | `GPU_INFER` 75.8%, `CPU_TOOL` 20.6%, `IO_TOOL` 3.3%, orchestration 0.3% |
| Tool steps | 92: 50 `IO_TOOL`, 42 `CPU_TOOL`; median 169 ms |
| Harness CPU per tool call | median 60 ms (unchanged from §10b of the plan) |
| LLM calls | 92; median 55 completion tokens; 97% of prompt tokens from the prefix cache |
| Bus | 184/184 events reached the collector; 0 dropped; 0 tracebacks |
| **Live A+C** (the predictions stored in the events) | 84/92 covered, **84/84 correct**. First session: 25/30 covered (keys repeat within a session) |
| **Live E** (collector's `next_tool`) | **80/84 correct**, 84/84 made before the tool was dispatched |
| Collector's next-LLM duration | 11% median error |

These numbers match the offline replay of the same traces (A+C 91% coverage with 100% accuracy; E order 4 at 92%), so the online path behaves like the reference model. The only keys were `bash:cat`, `bash:echo`, `bash:ls`, and `bash:python -m unittest`.

### 4.4 Replay of recorded traces

`predict_eval` replays sessions oldest first. Results for the 8 recorded `coder3` sessions (2026-10-02, recorded before this work, keys rebuilt from trajectories):

| Predictor | Coverage | Accuracy (covered) | Macro-F1 |
|---|---|---|---|
| A alone (no tool table) | 0% | n/a | 0.00 |
| **A+C** | 94% | **100%** | **0.97** |
| Majority-so-far baseline | 99% | 52% | 0.34 |

| Duration estimate | Median APE | Within 2× |
|---|---|---|
| Tool, C (EWMA per key) | **4%** | 97% |
| Tool, mean of all tools | 184% | 48% |
| LLM, per-model EWMA | 75% | 50% |
| **LLM, model + previous tool** | **5%** | 96% |

| Next tool's regime (when the previous tool returns) | Accuracy |
|---|---|
| E, order 1 | 48% |
| **E, order 2 / order 4** | **96% / 96%** (exact next key 94%) |
| Persistence (same as last tool) | 1% |
| Global majority | 50% |

Adding the 8 older `coder2` sessions, recorded before the work/harness split and so with noisy short-step labels, lowers A+C accuracy to 90%. The misses are almost all `bash:cat`, whose old labels flip between CPU and I/O. That is evidence for the split (plan §10c.1), not against C.

## 5. Findings

1. **Per-command history settles CPU vs. I/O before dispatch.** On this workload a command's regime is stable, so approach C is right whenever it has seen the key twice. The remaining gap is cold start: about 6–9% of steps, mostly the first session. Approach F (semantic prior) or a small seeded tool table would close it.
2. **Order 1 is not enough for E; order 2 is.** Agent loops alternate LLM and tool steps, so an order-1 model only ever sees "after an LLM call" and falls to 45–48%. Order 2 sees the previous *tool* and jumps to 92–96%. Order 4 adds nothing here, but costs nothing.
3. **Agents rarely repeat the previous tool's regime.** "Same as last tool" scores 1–2%, because test runs and file reads alternate. A scheduler that assumes regime persistence would be wrong almost every step.
4. **LLM duration is predictable from session context, not from the model.** A per-model average is barely better than nothing (75–89% median error). Conditioning on the previous tool cuts that to 5–15%, because the tool result determines how long the reply will be. This needs the cross-stream view, so it belongs in the collector, and Phase 2 should read LLM estimates from there.
5. **Predictions arrive with a full LLM call to spare.** E's next-tool prediction was ready before dispatch in 84/84 real and 36/36 mock cases. The lead time is one inference call (seconds), enough for D2 to pre-place or warm a tool node.
6. **The pipeline stays cheap.** Proxy-added latency stays under 0.5 ms with profile lookups and bus publishing in place. Profile refresh reads only new log bytes, and bus sends are fire-and-forget.
7. **Long runs matter for robustness.** The sampler crash happened once in about 100 steps and silently corrupted every later step of that session. Repeated full-stack runs, checked against ground truth and against component logs, found what 21 unit tests had not.

## 6. Limitations and next steps

- **Ground truth is still approach B, not eBPF.** C and E are scored against B's labels. B itself is validated only on the scripted mock steps (50/50) and by the wide separation on real traces (plan §10b). eBPF ground truth (needs root) is still the main open item.
- **One task, repeated.** Replay and real-run accuracy come from repeats of `toy_primes`, which flatters history-based predictors. Cross-task, tool-heavier, and I/O-heavy workloads (plan §10d) are needed before quoting these numbers as general.
- **The bus is per node and best effort.** `SocketSink` drops events while the collector is down; the per-proxy JSONL files stay the durable record. Cross-node transport (the plan's ZeroMQ or Redis Streams) is a Phase 2 decision.
- **The collector orders events by arrival.** That matches sequential agent loops. An agent issuing parallel tool calls would need ordering by RECV stamp.
- **Not started:** approach D (supervised ML), approach F (semantic cold start), a second harness for the portability metric, and HTTP-transport MCP.

## 7. How to reproduce

`scripts/run_profiling.sh` runs the whole real chain below in one command and writes `traces/NAME/summary.txt`; `--mode mock` runs the mock deployment instead. The individual steps:

```bash
uv sync --all-extras
uv run pytest                                            # 53 tests
uv run python scripts/mock_deploy.py                     # no GPU; ~70 s; exit 0 = all checks pass
uv run python -m regal.analysis.predict_eval --prefix coder3   # replay recorded traces

# Real run (GPU): vLLM + collector + LLM proxy, then sessions that share profiles and the bus
scripts/vllm.sh up
uv run regal-collector --socket traces/real/regal.sock --out traces/real/merged.jsonl &
uv run regal-llm-proxy --upstream http://127.0.0.1:8000 --events traces/real/llm_events.jsonl \
    --profile traces/real/profile.jsonl --bus traces/real/regal.sock &
uv run python -m regal.harness.run_mswea --task-dir tasks/toy_primes --session real --repeat 6 \
    --out traces/real --profile traces/real/profile.jsonl --bus traces/real/regal.sock
uv run python -m regal.analysis.batch --prefix real --traces traces/real --llm-events traces/real/llm_events.jsonl
uv run python -m regal.analysis.predict_eval --prefix real --traces traces/real --llm-events traces/real/llm_events.jsonl
```
