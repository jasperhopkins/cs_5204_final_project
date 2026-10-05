"""Real MCP SDK (2.x) stdio server, used to check the proxy against the SDK's framing."""

import time

from mcp.server.mcpserver import MCPServer

server = MCPServer("sdk-test")


@server.tool(description="Burn CPU for the given seconds")
def spin(seconds: float) -> str:
    t = time.time()
    while time.time() - t < seconds:
        pass
    return "spun"


@server.tool(description="Sleep for the given seconds")
def wait(seconds: float) -> str:
    time.sleep(seconds)
    return "waited"


if __name__ == "__main__":
    server.run("stdio")
