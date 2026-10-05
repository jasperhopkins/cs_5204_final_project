"""Smoke test: a two-turn tool-calling exchange through the REGAL LLM proxy.

    uv run regal-llm-proxy --upstream http://127.0.0.1:8000 --events traces/smoke.jsonl &
    uv run python scripts/smoke_llm.py --events traces/smoke.jsonl

Turn 2 resends turn 1's prompt as a prefix, so vLLM's prefix cache should report
cached tokens for it.
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path

import httpx

from regal.events import Phase, StepEvent

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the project's unit tests and return the summary line.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "test directory"}},
                "required": ["path"],
            },
        },
    }
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proxy", default="http://127.0.0.1:9000")
    ap.add_argument("--events", default="traces/smoke.jsonl")
    ap.add_argument("--stream", action="store_true")
    args = ap.parse_args()

    session = f"smoke-{uuid.uuid4().hex[:8]}"
    client = httpx.Client(base_url=args.proxy, timeout=300, headers={"x-regal-session": session})
    model = client.get("/v1/models").json()["data"][0]["id"]

    messages = [
        {"role": "system", "content": "You are a coding agent. Use tools when helpful. " * 20},
        {"role": "user", "content": "Run the tests in tests/ and report the result."},
    ]
    r1 = chat(client, model, messages, args.stream)
    call = r1["tool_calls"][0] if r1.get("tool_calls") else None
    print("turn 1:", "tool call ->", call["function"] if call else r1.get("content"))

    if call:
        messages += [
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call["id"], "content": "16 passed in 6.04s"},
        ]
    else:
        messages += [{"role": "assistant", "content": r1.get("content") or ""},
                     {"role": "user", "content": "Summarize in one sentence."}]  # fmt: skip
    time.sleep(0.5)  # visible orchestration gap between steps
    r2 = chat(client, model, messages, args.stream)
    print("turn 2:", (r2.get("content") or "")[:200])

    time.sleep(0.2)  # let the proxy flush
    lines = Path(args.events).read_text().splitlines()
    events = [StepEvent.from_dict(json.loads(x)) for x in lines]
    for ev in (e for e in events if e.session_id == session):
        t0 = ev.stamps[Phase.RECV].mono_ns
        rel = {str(p): round((s.mono_ns - t0) / 1e6, 1) for p, s in ev.stamps.items()}
        info = ev.llm
        print(
            f"step {ev.step_idx}: predicted={ev.predicted.regime} gap_ms={ev.gap_ms()} "
            f"tokens(prompt={info.prompt_tokens}, cached={info.cached_tokens}, "
            f"completion={info.completion_tokens}) finish={info.finish_reason} "
            f"tools={info.requested_tools}\n  stamps_ms={rel}"
        )


def chat(client: httpx.Client, model: str, messages: list, stream: bool) -> dict:
    body = {"model": model, "messages": messages, "tools": TOOLS, "max_tokens": 256}
    if not stream:
        r = client.post("/v1/chat/completions", json=body)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]
    body["stream"] = True
    msg: dict = {"content": "", "tool_calls": []}
    with client.stream("POST", "/v1/chat/completions", json=body) as r:
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                msg["content"] += delta.get("content") or ""
                for tc in delta.get("tool_calls") or []:
                    if tc.get("id"):
                        msg["tool_calls"].append(
                            {"id": tc["id"], "type": "function",
                             "function": {"name": tc["function"]["name"], "arguments": ""}}
                        )  # fmt: skip
                    msg["tool_calls"][-1]["function"]["arguments"] += (
                        tc.get("function", {}).get("arguments") or ""
                    )
    return msg


if __name__ == "__main__":
    main()
