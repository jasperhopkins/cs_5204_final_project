#!/usr/bin/env bash
# Build the REGAL image and deploy the stack to Kubernetes (kind or k3s).
#
#   scripts/k8s.sh build              build localhost/regal:dev with Podman
#   scripts/k8s.sh load kind|k3s      make the image available to the cluster's nodes
#   scripts/k8s.sh up mock|gpu        apply an overlay (mock: CPU-only; gpu: vLLM)
#   scripts/k8s.sh down               delete the regal namespace
#   scripts/k8s.sh status             pods, the router's view of the pool
#
# kind (local, rootless):  KIND_EXPERIMENTAL_PROVIDER=podman kind create cluster \
#                              --config deploy/kind/cluster.yaml
# k3s (real nodes): installing k3s and importing images needs root; `load k3s` prints
# the command for each node instead of running it.
set -euo pipefail
cd "$(dirname "$0")/.."
IMAGE=${REGAL_IMAGE:-localhost/regal:dev}

case "${1:-}" in
  build) podman build -f deploy/Containerfile -t "$IMAGE" . ;;
  load)
    case "${2:-}" in
      kind)
        archive=$(mktemp --suffix=.tar)
        podman save -o "$archive" "$IMAGE"
        KIND_EXPERIMENTAL_PROVIDER=podman kind load image-archive "$archive" --name regal
        rm -f -- "$archive"
        ;;
      k3s)
        echo "on every node, as root:"
        echo "  podman save $IMAGE | k3s ctr images import -"
        echo "(or push $IMAGE to a registry the nodes can pull from)"
        ;;
      *) echo "usage: $0 load kind|k3s" >&2; exit 2 ;;
    esac
    ;;
  up)
    [[ "${2:-}" =~ ^(mock|gpu)$ ]] || { echo "usage: $0 up mock|gpu" >&2; exit 2; }
    kubectl apply -k "deploy/k8s/overlays/$2"
    kubectl -n regal rollout status deploy/router --timeout=180s
    ;;
  down) kubectl delete namespace regal --ignore-not-found ;;
  status)
    kubectl -n regal get pods -o wide
    kubectl -n regal exec deploy/router -- python -c \
      "import httpx, json; print(json.dumps(httpx.get('http://127.0.0.1:8080/v1/router').json(), indent=2))"
    ;;
  *) sed -n '2,14p' "$0"; exit 2 ;;
esac
