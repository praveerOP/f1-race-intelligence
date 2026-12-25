"""MCP server: use the race data from any MCP client (Claude Desktop, Claude Code, Cursor, VS Code).

Run over stdio:  PYTHONPATH=src python -m f1.ai.mcp_server
Both tools are read-only. See docs/ai-assistant.md for client configuration.
"""
from typing import Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from f1.ai.sql_tool import SqlError
from f1.ai.toolbox import Toolbox

READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)


def build_server(toolbox=None):
    toolbox = toolbox or Toolbox()
    server = MCPServer("f1-race-intelligence")

    @server.tool(annotations=READ_ONLY)
    def search_race_knowledge(
        query: str,
        years: list[int] | None = None,
        doc_types: list[Literal["race_result", "race_analysis", "driver_season", "circuit", "project"]] | None = None,
        k: int = 5,
    ) -> str:
        """Hybrid search over Formula 1 race reports, driver seasons, circuit profiles and project docs."""
        return toolbox.search(query, years=years, doc_types=doc_types, k=k)[0]

    @server.tool(annotations=READ_ONLY)
    def query_gold_tables(sql: str) -> str:
        """Run one read-only DuckDB SELECT on the Formula 1 gold tables. Read schema://gold for the columns."""
        try:
            return toolbox.sql(sql)
        except SqlError as exc:
            # Other exceptions are hidden from the client. This one is written for it.
            raise ToolError(str(exc)) from exc

    @server.resource("schema://gold")
    def gold_schema() -> str:
        """Tables and columns available to query_gold_tables."""
        return toolbox.database.schema()

    return server


if __name__ == "__main__":
    build_server().run(transport="stdio")
