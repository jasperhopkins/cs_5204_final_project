"""Minimal MCP stdio server for tests. Each tools/call runs on its own thread.

Tools: spin (CPU busy loop), wait (sleep), big (large result), fail (isError).
"""

import json
import sys
import threading
import time

TOOLS = [
    {"name": "spin", "description": "Burn CPU", "inputSchema": {"type": "object"}},
    {"name": "wait", "description": "Sleep", "inputSchema": {"type": "object"}},
    {"name": "big", "description": "Large output", "inputSchema": {"type": "object"}},
    {"name": "fail", "description": "Always errors", "inputSchema": {"type": "object"}},
]

lock = threading.Lock()


def send(msg):
    with lock:
        sys.stdout.write(json.dumps(msg) + "\n")
        sys.stdout.flush()


def text(s, is_error=False):
    return {"content": [{"type": "text", "text": s}], "isError": is_error}


def call(rid, name, args):
    secs = float(args.get("seconds", 0.5))
    if name == "spin":
        t = time.time()
        while time.time() - t < secs:
            pass
        result = text("spun")
    elif name == "wait":
        time.sleep(secs)
        result = text("waited")
    elif name == "big":
        result = text("x" * int(args.get("size", 200_000)))
    elif name == "fail":
        result = text("boom", is_error=True)
    else:
        send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": "unknown tool"}})
        return
    send({"jsonrpc": "2.0", "id": rid, "result": result})


for line in sys.stdin:
    msg = json.loads(line)
    method, rid = msg.get("method"), msg.get("id")
    if method == "initialize":
        send(
            {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "fake", "version": "0"},
                },
            }
        )
    elif method == "tools/list":
        send({"jsonrpc": "2.0", "id": rid, "result": {"tools": TOOLS}})
    elif method == "tools/call":
        p = msg["params"]
        threading.Thread(target=call, args=(rid, p["name"], p.get("arguments") or {})).start()
