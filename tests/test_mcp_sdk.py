"""The official MCP SDK client talks to the official SDK server through the proxy."""

import json
import sys
from pathlib import Path

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from regal.events import Regime, StepEvent

SDK_SERVER = Path(__file__).with_name("sdk_mcp_server.py")


async def test_sdk_client_and_server_through_proxy(tmp_path):
    events_path = tmp_path / "events.jsonl"
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "regal.proxy.mcp_proxy", "--session", "sdk", "--events", str(events_path),
              "--", sys.executable, str(SDK_SERVER)],
    )  # fmt: skip
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        tools = await session.list_tools()
        assert {t.name for t in tools.tools} == {"spin", "wait"}
        r1 = await session.call_tool("spin", {"seconds": 0.5})
        r2 = await session.call_tool("wait", {"seconds": 0.5})
        assert r1.content[0].text == "spun" and r2.content[0].text == "waited"

    events = [StepEvent.from_dict(json.loads(x)) for x in events_path.read_text().splitlines()]
    by_name = {e.name: e for e in events}
    assert by_name["spin"].observed.regime == Regime.CPU_TOOL, by_name["spin"].observed
    assert by_name["wait"].observed.regime == Regime.IO_TOOL, by_name["wait"].observed
