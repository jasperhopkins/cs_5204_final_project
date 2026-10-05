#!/usr/bin/env bash
# Run vLLM's OpenAI-compatible server in a rootless Podman container.
#
#   scripts/vllm.sh up      start (or replace) the container, wait until healthy
#   scripts/vllm.sh down    stop and remove it
#   scripts/vllm.sh logs    follow the server log
#   scripts/vllm.sh status  show container state and served models
#
# Override any setting via environment, e.g.
#   VLLM_MODEL=Qwen/Qwen2.5-7B-Instruct-AWQ VLLM_MAX_LEN=8192 scripts/vllm.sh up
#
# Requires the NVIDIA Container Toolkit's CDI spec (nvidia-ctk cdi list).
set -euo pipefail

NAME=${VLLM_CONTAINER:-regal-vllm}
# vllm 0.30.0 / torch 2.13 / CUDA 13.0, pinned by digest so the team runs one build.
IMAGE=${VLLM_IMAGE:-docker.io/vllm/vllm-openai@sha256:8a69ffad015f138d7170c4ddc429e230a3bc1c1719f67e14324749df200a4b90}
MODEL=${VLLM_MODEL:-Qwen/Qwen2.5-Coder-7B-Instruct-AWQ}
PORT=${VLLM_PORT:-8000}
MAX_LEN=${VLLM_MAX_LEN:-16384}
GPU_UTIL=${VLLM_GPU_UTIL:-0.85}
TOOL_PARSER=${VLLM_TOOL_PARSER:-hermes}  # hermes fits Qwen2.5/Qwen3 tool calling
HF_CACHE=${HF_HOME:-$HOME/.cache/huggingface}

up() {
  mkdir -p "$HF_CACHE"
  local env_args=()
  [[ -n "${HF_TOKEN:-}" ]] && env_args+=(-e HF_TOKEN)
  # Bound to 127.0.0.1 only; put REGAL's LLM proxy in front for other clients.
  # label=disable: Fedora's SELinux otherwise blocks GPU device access via CDI.
  podman run -d --replace --name "$NAME" \
    --device nvidia.com/gpu=all \
    --security-opt=label=disable \
    --shm-size=8g \
    -p "127.0.0.1:${PORT}:8000" \
    -v "$HF_CACHE:/root/.cache/huggingface" \
    "${env_args[@]}" \
    "$IMAGE" \
    "$MODEL" \
    --max-model-len "$MAX_LEN" \
    --gpu-memory-utilization "$GPU_UTIL" \
    --enable-prefix-caching \
    --enable-prompt-tokens-details \
    --enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER" \
    "$@"
  echo "waiting for $NAME on :$PORT (first run downloads the model)..."
  for _ in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; then
      echo "ready: $(curl -s "http://127.0.0.1:${PORT}/v1/models" | head -c 300)"
      return 0
    fi
    if [[ "$(podman inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" != "true" ]]; then
      echo "container exited; last log lines:" >&2
      podman logs --tail 40 "$NAME" >&2
      return 1
    fi
    sleep 5
  done
  echo "timed out waiting for /health; see: scripts/vllm.sh logs" >&2
  return 1
}

case "${1:-}" in
  up) shift; up "$@" ;;
  down) podman rm -f "$NAME" ;;
  logs) podman logs -f "$NAME" ;;
  status)
    podman ps -a --filter "name=^${NAME}$" --format '{{.Names}} {{.Status}} {{.Image}}'
    curl -s "http://127.0.0.1:${PORT}/v1/models" || echo "(not serving)"
    ;;
  *) sed -n '2,12p' "$0"; exit 2 ;;
esac
