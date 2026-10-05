from regal.analysis.timeline import regime_totals
from regal.events import Observation, Phase, Prediction, Regime, Stamp, StepEvent

MS = 1_000_000


def step(kind: str, t0_ms: int, t1_ms: int, regime: Regime) -> StepEvent:
    ev = StepEvent(session_id="s", step_idx=0, node_id="n", kind=kind)
    ev.stamps[Phase.RECV] = Stamp(t0_ms * MS, 0)
    ev.stamps[Phase.RETURN] = Stamp(t1_ms * MS, 0)
    if kind == "llm":
        ev.predicted = Prediction(regime, 1.0)
    else:
        ev.predicted = Prediction(Regime.UNKNOWN, 0.0)
        ev.observed = Observation(regime, 1.0)  # observed wins over predicted
    return ev


def test_regime_totals_across_streams():
    events = [
        step("llm", 0, 1000, Regime.GPU_INFER),
        step("tool", 1010, 1510, Regime.CPU_TOOL),  # 10 ms orchestration gap
        step("llm", 1530, 2030, Regime.GPU_INFER),  # 20 ms gap
        step("tool", 2030, 2230, Regime.IO_TOOL),
    ]
    totals, wall = regime_totals(events)
    assert wall == 2230
    assert totals == {
        Regime.GPU_INFER: 1500,
        Regime.CPU_TOOL: 500,
        Regime.IO_TOOL: 200,
        "ORCHESTRATION": 30,
    }


def test_empty():
    assert regime_totals([]) == ({}, 0.0)
