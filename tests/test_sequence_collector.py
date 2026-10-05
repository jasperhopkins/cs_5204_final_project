"""Approach E (sequence model) and the collector / event bus."""

import asyncio
import json

from regal.classify.sequence import NextStepModel
from regal.collector import Collector, is_tool_token
from regal.events import LlmInfo, Observation, Phase, Prediction, Regime, Stamp, StepEvent
from regal.sinks import SocketSink

EPISODE = ["llm:m", "bash:ls", "llm:m", "bash:pytest", "llm:m", "bash:cat", "llm:m", "bash:pytest"]


def train(model: NextStepModel, seq: list[str]) -> None:
    hist: list[str] = []
    for tok in seq:
        model.update(hist, tok)
        hist.append(tok)


def test_backoff_and_order():
    order1, order4 = NextStepModel(order=1), NextStepModel(order=4)
    for m in (order1, order4):
        train(m, EPISODE)
    # After "llm:m" an order-1 model can only guess the most common tool.
    assert order1.predict(["bash:ls", "llm:m"])[0] == "bash:pytest"
    # Two tool steps of context disambiguate: (ls, pytest) -> cat.
    assert order4.predict(["bash:ls", "llm:m", "bash:pytest", "llm:m"]) == ("bash:cat", 1.0)
    # Unseen context backs off to shorter ones, down to the unigram.
    assert order4.predict(["bash:never-seen"])[0] == "llm:m"
    assert NextStepModel().predict([]) is None


def test_predict_next_matching_skips_llm():
    m = NextStepModel(order=4)
    train(m, EPISODE)
    token, prob, hops = m.predict_next_matching(["llm:m", "bash:ls"], is_tool_token)
    assert (token, hops) == ("bash:pytest", 2) and prob == 1.0


def make_event(session: str, idx: int, token: str, regime: Regime, t0: int) -> StepEvent:
    kind = "llm" if token.startswith("llm:") else "tool"
    ev = StepEvent(session, idx, "n0", kind, name=token.split(":")[0], profile_key=token)
    ev.stamps[Phase.RECV] = Stamp(t0, t0)
    ev.stamps[Phase.RETURN] = Stamp(t0 + 1_000_000, t0 + 1_000_000)
    if kind == "llm":
        ev.predicted, ev.llm = Prediction(Regime.GPU_INFER, 0.95, source="A"), LlmInfo()
    else:
        ev.observed = Observation(regime, 0.9, cpu_ratio=0.9 if regime == "CPU_TOOL" else 0.1)
    return ev


def test_collector_predicts_next_tool_regime(tmp_path):
    c = Collector(tmp_path / "merged.jsonl")
    regimes = {"bash:ls": Regime.IO_TOOL, "bash:cat": Regime.IO_TOOL}
    for s in ("a", "b"):
        for i, tok in enumerate(EPISODE):
            rec = c.ingest(make_event(s, i, tok, regimes.get(tok, Regime.CPU_TOOL), i * 10**7))
            if s == "b" and tok == "bash:ls":
                # Second session: after `ls`, the next tool is pytest, CPU-bound, 2 hops out.
                assert rec["next_tool"]["token"] == "bash:pytest"
                assert rec["next_tool"]["regime"] == "CPU_TOOL"
                assert rec["next_tool"]["hops"] == 2
                assert rec["next"]["token"] == "llm:m"
    lines = (tmp_path / "merged.jsonl").read_text().splitlines()
    assert len(lines) == 2 * len(EPISODE)
    assert StepEvent.from_dict(json.loads(lines[0])["event"]).session_id == "a"
    # Histories are per session.
    assert c.history["a"] == c.history["b"] == EPISODE


async def test_bus_roundtrip_and_query(tmp_path):
    sock = tmp_path / "bus.sock"
    c = Collector(tmp_path / "merged.jsonl")
    stop = asyncio.Event()
    server = asyncio.create_task(c.serve(sock, stop))
    for _ in range(100):
        if sock.exists():
            break
        await asyncio.sleep(0.01)
    sink = SocketSink(sock)
    for i, tok in enumerate(EPISODE):
        await asyncio.to_thread(sink.emit, make_event("s", i, tok, Regime.CPU_TOOL, i))
    sink.close()

    reader, writer = await asyncio.open_unix_connection(str(sock))
    writer.write(json.dumps({"op": "predict", "session_id": "s"}).encode() + b"\n")
    await writer.drain()
    reply = json.loads(await reader.readline())
    writer.close()
    assert c.n_events == len(EPISODE) and sink.dropped == 0
    assert reply["next"]["token"] == "llm:m"
    stop.set()
    await server
    assert not sock.exists()


def test_socket_sink_without_collector_drops_quietly(tmp_path):
    sink = SocketSink(tmp_path / "missing.sock")
    sink.emit(make_event("s", 0, "bash:ls", Regime.IO_TOOL, 0))
    sink.emit(make_event("s", 1, "bash:ls", Regime.IO_TOOL, 0))
    assert sink.dropped == 2
