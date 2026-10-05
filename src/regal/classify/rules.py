"""Approach A: call-type rules. Zero-cost predictions available at dispatch time."""

from __future__ import annotations

from collections.abc import Mapping

from regal.events import LlmTarget, Prediction, Regime


def predict_llm(target: LlmTarget) -> Prediction:
    # A remote API is network wait from the cluster's point of view.
    if target == "local":
        return Prediction(Regime.GPU_INFER, confidence=0.95, source="A")
    return Prediction(Regime.IO_TOOL, confidence=0.9, source="A")


def predict_tool(tool_name: str, table: Mapping[str, Regime]) -> Prediction:
    regime = table.get(tool_name)
    if regime is None:
        return Prediction(Regime.UNKNOWN, confidence=0.0)
    return Prediction(regime, confidence=0.7, source="A")
