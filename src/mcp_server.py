"""MCP server exposing the anime tools.

Run (stdio):        python -m src.mcp_server
Inspect / debug:    npx @modelcontextprotocol/inspector python -m src.mcp_server

Claude Desktop (claude_desktop_config.json):
{
  "mcpServers": {
    "anime-rag": {
      "command": "python",
      "args": ["-m", "src.mcp_server"],
      "cwd": "/absolute/path/to/anime-rag"
    }
  }
}
"""
from src.anime_tools import ALL_TOOLS

try:                                            # mcp >= 2.0
    from mcp.server.mcpserver import MCPServer as Server
except ImportError:                             # mcp 1.x
    from mcp.server.fastmcp import FastMCP as Server

mcp = Server("anime-rag")

for fn in ALL_TOOLS:
    mcp.tool()(fn)

if __name__ == "__main__":
    mcp.run()
