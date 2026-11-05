"""Run the LLM proxy: ``uv run python -m regal.proxy --upstream http://localhost:8000``."""

from __future__ import annotations

import argparse
import socket

import uvicorn

from regal.classify.profile import ProfileStore
from regal.proxy.llm_proxy import ProxyConfig, create_app
from regal.sinks import EventSink, JsonlSink, SocketSink, TeeSink


def main() -> None:
    ap = argparse.ArgumentParser(description="REGAL LLM proxy")
    ap.add_argument("--upstream", required=True, help="inference server base URL")
    ap.add_argument("--remote", action="store_true", help="upstream is outside the cluster")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--node-id", default=socket.gethostname())
    ap.add_argument("--events", default="traces/events.jsonl", help="JSONL output path")
    ap.add_argument("--inject-stream-usage", action="store_true")
    ap.add_argument(
        "--forward-session",
        action="store_true",
        help="pass x-regal-session upstream (when the upstream is regal-router)",
    )
    ap.add_argument("--profile", help="shared approach-C observation log (JSONL)")
    ap.add_argument("--bus", help="also publish events to this collector socket")
    args = ap.parse_args()

    config = ProxyConfig(
        upstream=args.upstream,
        llm_target="remote" if args.remote else "local",
        node_id=args.node_id,
        inject_stream_usage=args.inject_stream_usage,
        forward_session=args.forward_session,
    )
    sink: EventSink = JsonlSink(args.events)
    if args.bus:
        sink = TeeSink(sink, SocketSink(args.bus))
    app = create_app(config, sink, profiles=ProfileStore(args.profile))
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
