"""MCP server exposing the price and plan tools, so any MCP client (this project's agent,
Claude Desktop, IDEs) can use them.

    python -m hpf.mcp_server            # stdio transport
"""
from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from . import tools

mcp = FastMCP("hospital-price-finder")
for fn in tools.TOOLS:
    mcp.tool()(fn)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
