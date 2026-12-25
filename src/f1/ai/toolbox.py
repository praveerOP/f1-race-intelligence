"""The two capabilities every AI client gets. The agent and the MCP server both wrap this class."""
import json

from f1.ai.retrieval import Retriever
from f1.ai.sql_tool import GoldDatabase

DOC_TYPES = ("race_result", "race_analysis", "driver_season", "circuit", "project")


class Toolbox:
    def __init__(self, retriever=None, database=None):
        self.retriever = retriever or Retriever()
        self.database = database or GoldDatabase()

    def search(self, query, years=None, doc_types=None, k=5):
        hits = self.retriever.search(query, k=max(1, min(int(k), 10)), years=years, doc_types=doc_types)
        if not hits:
            return "No documents matched. Try other words or fewer filters.", []
        return "\n\n".join(f"[{h.doc_id}] {h.title}\n{h.text}" for h in hits), hits

    def sql(self, query):
        """Raises SqlError with a message the model can act on."""
        columns, rows, truncated = self.database.query(query)
        payload = {"columns": columns, "rows": rows, "row_count": len(rows)}
        if truncated:
            payload["note"] = f"Only the first {len(rows)} rows are shown. Aggregate or add a LIMIT."
        return json.dumps(payload, default=str, ensure_ascii=False)
