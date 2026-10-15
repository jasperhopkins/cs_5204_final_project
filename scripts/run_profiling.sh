#!/usr/bin/env bash
# One command for a full Phase 1 profiling run: bring up the stack, run agent
# sessions through it, tear it down, and write the analysis.
#
#   scripts/run_profiling.sh                       # real: vLLM + 6 sequential + 2 concurrent
#   scripts/run_profiling.sh --sessions 3 --parallel 0 --name quick
#   scripts/run_profiling.sh --mode mock           # no GPU: scripted LLM + ground-truth checks
#
# Real mode starts, in order (each waits for the previous one to be ready):
#   1. vLLM            scripts/vllm.sh up (reused if already healthy, then left running)
#   2. collector       python -m regal.collector     event bus socket + approach E
#   3. LLM proxy       python -m regal.proxy         :9000 -> vLLM, --profile, --bus
#   4. agent sessions  python -m regal.harness.run_mswea, which per session starts a
#                      Podman sandbox and regal-mcp-proxy -> regal.tools.bash_server
# then stops 3, 2 (and 1 if this script started it) and runs the analyses:
#   regal.analysis.batch, regal.analysis.predict_eval, regal.analysis.timeline.
# Everything lands in traces/<name>/ (gitignored); summary.txt is the overview.
#
# Mock mode runs scripts/mock_deploy.py, which starts its own stack (mock LLM instead
# of vLLM) and checks every step against ground truth; exit 0 = all checks passed.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"

MODE=real
TASK=tasks/toy_primes
SESSIONS=6
PARALLEL=2
NAME=""
STEP_LIMIT=30
PROXY_PORT=9000
PROFILE=""
KEEP_VLLM=0
SYNC=1

usage() {
  sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
  cat <<EOF
Options:
  --mode real|mock     real stack with vLLM (default) or scripted mock stack
  --task DIR           task directory (default: $TASK)
  --sessions N         sequential sessions (default: $SESSIONS)
  --parallel M         concurrent sessions after the sequential ones (default: $PARALLEL)
  --name NAME          run name; traces/NAME/, sessions NAME-0.. (default: prof-<time>)
  --step-limit N       agent step limit per session (default: $STEP_LIMIT)
  --port P             LLM proxy port (default: $PROXY_PORT)
  --profile FILE       approach-C log to reuse across runs (default: traces/NAME/profile.jsonl)
  --keep-vllm          leave vLLM running even if this script started it
  --no-sync            skip 'uv sync --all-extras'
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE=$2; shift 2 ;;
    --task) TASK=$2; shift 2 ;;
    --sessions) SESSIONS=$2; shift 2 ;;
    --parallel) PARALLEL=$2; shift 2 ;;
    --name) NAME=$2; shift 2 ;;
    --step-limit) STEP_LIMIT=$2; shift 2 ;;
    --port) PROXY_PORT=$2; shift 2 ;;
    --profile) PROFILE=$2; shift 2 ;;
    --keep-vllm) KEEP_VLLM=1; shift ;;
    --no-sync) SYNC=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

log() { printf '[%s] %s\n' "$(date +%T)" "$*"; }
die() { log "ERROR: $*" >&2; exit 1; }

# --- 0. prerequisites ---------------------------------------------------------
command -v uv >/dev/null || die "uv not found (expected ~/.local/bin/uv)"
command -v podman >/dev/null || die "podman not found"
if [[ $SYNC == 1 ]]; then
  log "uv sync --all-extras"
  uv sync --all-extras -q
fi
PY=$ROOT/.venv/bin/python
[[ -x $PY ]] || die "no .venv; run without --no-sync"
SANDBOX_IMAGE=docker.io/library/python:3.12-slim
if ! podman image exists "$SANDBOX_IMAGE"; then
  log "pulling sandbox image $SANDBOX_IMAGE"
  podman pull -q "$SANDBOX_IMAGE" >/dev/null
fi
[[ -d $TASK ]] || die "task directory $TASK not found"

if [[ $MODE == mock ]]; then
  OUT=traces/${NAME:-mock-$(date +%Y%m%d-%H%M%S)}
  log "mock deployment -> $OUT"
  exec "$PY" scripts/mock_deploy.py --task-dir "$TASK" --out "$ROOT/$OUT" \
    --sequential "$SESSIONS" --parallel "$PARALLEL"
fi
[[ $MODE == real ]] || die "--mode must be real or mock"

NAME=${NAME:-prof-$(date +%Y%m%d-%H%M%S)}
OUT=traces/$NAME
[[ -e $OUT ]] && die "$OUT already exists; pick another --name"
mkdir -p "$OUT"
SOCK=$OUT/regal.sock
PROFILE=${PROFILE:-$OUT/profile.jsonl}
if ss -ltn "( sport = :$PROXY_PORT )" | grep -q LISTEN; then
  die "port $PROXY_PORT is busy (an old regal-llm-proxy? pkill -f regal.proxy), or use --port"
fi

# --- teardown (runs on exit, error, or Ctrl-C) --------------------------------
STARTED_VLLM=0
PIDS=()
BEFORE=$(podman ps -aq --filter name=minisweagent | sort)
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  log "stopping services"
  for pid in "${PIDS[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
  for pid in "${PIDS[@]}"; do wait "$pid" 2>/dev/null || true; done
  # Sandboxes created during this run. mini-SWE-agent stops its container in the
  # background (`podman stop ... &`, ~10 s), so give that time before force-removing
  # what a killed session left behind.
  local left
  for ((i = 0; i < 30; i++)); do
    left=$(comm -13 <(echo "$BEFORE") <(podman ps -aq --filter name=minisweagent | sort))
    [[ -z $left ]] && break
    sleep 1
  done
  if [[ -n $left ]]; then
    log "removing leftover sandbox containers: $(echo $left)"
    podman rm -f -t 0 $left >/dev/null 2>&1 || true
  fi
  if [[ $STARTED_VLLM == 1 && $KEEP_VLLM == 0 ]]; then
    log "stopping vLLM (started by this run; --keep-vllm to keep it)"
    scripts/vllm.sh down >/dev/null 2>&1 || true
  fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

wait_for() {  # wait_for <seconds> <description> <command...>
  local secs=$1 what=$2; shift 2
  for ((i = 0; i < secs * 5; i++)); do "$@" >/dev/null 2>&1 && return 0; sleep 0.2; done
  die "timed out waiting for $what"
}

# --- 1. vLLM ------------------------------------------------------------------
VLLM_PORT=${VLLM_PORT:-8000}
if curl -sf "http://127.0.0.1:$VLLM_PORT/health" >/dev/null; then
  log "vLLM already healthy on :$VLLM_PORT (reusing; left running)"
else
  log "starting vLLM (about 3 min; first run downloads the model)"
  STARTED_VLLM=1
  scripts/vllm.sh up > "$OUT/vllm_up.log" 2>&1 || die "vLLM failed to start; see $OUT/vllm_up.log"
fi
MODEL=$(curl -sf "http://127.0.0.1:$VLLM_PORT/v1/models" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
log "model: $MODEL"

# --- 2. collector (event bus + approach E) ------------------------------------
"$PY" -m regal.collector --socket "$SOCK" --out "$OUT/merged.jsonl" > "$OUT/collector.log" 2>&1 &
PIDS+=($!)
wait_for 10 "collector socket" test -S "$SOCK"
log "collector up ($SOCK)"

# --- 3. LLM proxy -------------------------------------------------------------
"$PY" -m regal.proxy --upstream "http://127.0.0.1:$VLLM_PORT" --port "$PROXY_PORT" \
  --events "$OUT/llm_events.jsonl" --profile "$PROFILE" --bus "$SOCK" \
  > "$OUT/llm_proxy.log" 2>&1 &
PIDS+=($!)
wait_for 20 "LLM proxy" curl -sf "http://127.0.0.1:$PROXY_PORT/v1/models"
log "LLM proxy up (:$PROXY_PORT -> :$VLLM_PORT)"

# --- 4. agent sessions --------------------------------------------------------
RUN=("$PY" -m regal.harness.run_mswea --task-dir "$TASK" --out "$OUT"
     --llm-proxy "http://127.0.0.1:$PROXY_PORT/v1" --model "$MODEL"
     --profile "$PROFILE" --bus "$SOCK" --step-limit "$STEP_LIMIT")
T0=$(date +%s)
if (( SESSIONS > 0 )); then
  log "running $SESSIONS sequential session(s): $NAME-0..$((SESSIONS - 1))"
  if (( SESSIONS == 1 )); then SEQ_ARGS=(--session "$NAME-0"); else SEQ_ARGS=(--session "$NAME" --repeat "$SESSIONS"); fi
  "${RUN[@]}" "${SEQ_ARGS[@]}" >> "$OUT/runner.log" 2>&1 || log "WARNING: sequential runner exited non-zero"
fi
if (( PARALLEL > 0 )); then
  log "running $PARALLEL concurrent session(s): $NAME-p0..$((PARALLEL - 1))"
  RUNNERS=()
  for ((i = 0; i < PARALLEL; i++)); do
    "${RUN[@]}" --session "$NAME-p$i" >> "$OUT/runner.log" 2>&1 &
    RUNNERS+=($!)
  done
  for pid in "${RUNNERS[@]}"; do wait "$pid" || log "WARNING: a concurrent runner exited non-zero"; done
fi
log "sessions done in $(( $(date +%s) - T0 )) s"

# Stop the services now so their event files are complete before analysis.
for pid in "${PIDS[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
for pid in "${PIDS[@]}"; do wait "$pid" 2>/dev/null || true; done
PIDS=()

# --- 5. analysis --------------------------------------------------------------
A=(--traces "$OUT" --llm-events "$OUT/llm_events.jsonl")
"$PY" -m regal.analysis.batch --prefix "$NAME" "${A[@]}" > "$OUT/batch.txt" 2>&1 || true
"$PY" -m regal.analysis.predict_eval --prefix "$NAME" "${A[@]}" > "$OUT/predict_eval.txt" 2>&1 || true
for d in "$OUT"/"$NAME"-*/; do
  s=$(basename "$d")
  "$PY" -m regal.analysis.timeline --session "$s" "$OUT/llm_events.jsonl" "$d/tool_events.jsonl" \
    > "$d/timeline.txt" 2>&1 || true
done
TRACEBACKS=$(grep -l Traceback "$OUT"/*.log 2>/dev/null | xargs -r -n1 basename | tr '\n' ' ' || true)
{
  echo "REGAL profiling run $NAME ($MODEL, task $TASK)"
  echo "$SESSIONS sequential + $PARALLEL concurrent sessions; traces in $OUT/"
  echo
  echo "== Outcomes and regime shares (regal.analysis.batch)"
  cat "$OUT/batch.txt"
  echo
  echo "== Dispatch-time predictions, replayed (regal.analysis.predict_eval)"
  cat "$OUT/predict_eval.txt"
  echo
  echo "== Health"
  echo "events: $(wc -l < "$OUT/llm_events.jsonl") LLM, $(cat "$OUT"/"$NAME"-*/tool_events.jsonl 2>/dev/null | wc -l) tool, $(wc -l < "$OUT/merged.jsonl") at the collector"
  echo "tracebacks in logs: ${TRACEBACKS:-none}"
} > "$OUT/summary.txt"
cat "$OUT/summary.txt"
log "done: $OUT/summary.txt (per-session timelines in $OUT/$NAME-*/timeline.txt)"
