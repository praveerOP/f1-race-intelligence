"""Race engineer agent: Claude decides between retrieval and SQL, and cites its sources.

The SDK's tool runner drives the loop. This module adds what the product needs
around it: streaming events for the UI, a step limit, a trace of every tool
call, token cost, and a check that every citation points at a document that was
really retrieved in this answer.
"""
import os
import re
import time
from dataclasses import dataclass, field
from typing import Literal

import anthropic
from anthropic import beta_tool
from anthropic.lib.tools import ToolError

from f1.ai.sql_tool import SqlError
from f1.ai.toolbox import Toolbox

MODEL = os.environ.get("F1_AGENT_MODEL", "claude-opus-5-6")
MAX_STEPS = 8
# USD per million tokens: input, output, cache read, cache write.
PRICES = {
    "claude-opus-5-6": (4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-6": (2.00, 10.00, 0.10, 2.50),
}

SYSTEM = """You are a Formula 1 race engineer answering questions about a race dataset.

Use the tools for every factual claim about races, drivers, teams, circuits or this project. The dataset is the source \
of truth, even where it differs from what you remember.

Choosing a tool:
- query_gold_tables for numbers: counts, rankings, averages, comparisons, "most", "fastest", trends over seasons.
- search_race_knowledge for what happened in a race or season, a circuit's history, or how this project works.
- Use both when a question needs an exact number and its context.

Answering:
- Lead with the answer, then the evidence that matters. Keep it short.
- Cite retrieved documents inline by id in square brackets, for example [race-1073-result]. Cite only ids returned by \
a search in this conversation turn. For SQL results, say which table the number comes from.
- If the data cannot answer the question, say so plainly and say what is missing. Tyre compounds, weather, telemetry \
and qualifying times are not in this dataset.
- Points exclude sprint races and dropped-score rules, so do not call someone champion on the basis of points_rank.

The dataset covers races from {first} to {last}. Lap data starts in {first_lap}.

Tables for query_gold_tables (DuckDB SQL):
{schema}"""


@dataclass
class ToolCall:
    name: str
    input: dict
    output: str
    ms: float
    ok: bool = True


@dataclass
class Answer:
    text: str = ""
    calls: list = field(default_factory=list)
    sources: dict = field(default_factory=dict)
    usage: dict = field(default_factory=lambda: {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0})
    model: str = MODEL
    stop_reason: str | None = None
    seconds: float = 0.0

    @property
    def cited(self):
        return list(dict.fromkeys(re.findall(r"\[((?:race|season|circuit|project)-[\w-]+)\]", self.text)))

    @property
    def unsupported_citations(self):
        """Ids the model cited but never retrieved. Should always be empty."""
        return [c for c in self.cited if c not in self.sources]

    @property
    def cost_usd(self):
        price = PRICES.get(self.model)
        if price is None:
            return None
        return sum(self.usage[k] * p for k, p in zip(("input", "output", "cache_read", "cache_write"), price)) / 1e6


class RaceEngineer:
    def __init__(self, toolbox=None, client=None, model=MODEL):
        self.toolbox = toolbox or Toolbox()
        self.client = client or anthropic.Anthropic()
        self.model = model
        db = self.toolbox.database
        first, last = db.query("SELECT min(year), max(year) FROM race_results")[1][0]
        first_lap = db.query("SELECT min(year) FROM driver_race_pace")[1][0][0]
        self.system = SYSTEM.format(first=first, last=last, first_lap=first_lap, schema=db.schema())

    def _tools(self, answer):
        def record(name, args, run):
            start = time.perf_counter()
            try:
                output, ok = run(), True
            except SqlError as exc:
                output, ok = str(exc), False
            answer.calls.append(ToolCall(name, args, output, (time.perf_counter() - start) * 1000, ok))
            if not ok:
                raise ToolError(output)
            return output

        @beta_tool(eager_input_streaming=True)
        def search_race_knowledge(
            query: str,
            years: list[int] | None = None,
            doc_types: list[Literal["race_result", "race_analysis", "driver_season", "circuit", "project"]] | None = None,
        ) -> str:
            """Search race reports, driver seasons, circuit profiles and project documentation.

            Args:
                query: What to look for, in natural language. Include names of drivers, races or circuits.
                years: Only documents from these seasons. Leave out when the season is unknown.
                doc_types: Only these kinds of document. Leave out to search everything.
            """
            def run():
                text, hits = self.toolbox.search(query, years=years, doc_types=doc_types)
                answer.sources.update({h.doc_id: h for h in hits})
                return text
            return record("search_race_knowledge", {"query": query, "years": years, "doc_types": doc_types}, run)

        @beta_tool(eager_input_streaming=True)
        def query_gold_tables(sql: str) -> str:
            """Run one read-only DuckDB SELECT on the gold tables. At most 50 rows come back.

            Args:
                sql: A single SELECT statement. Names include accents (Sergio Pérez), so match with
                    strip_accents(driver_name) ILIKE '%perez%'.
            """
            return record("query_gold_tables", {"sql": sql}, lambda: self.toolbox.sql(sql))

        return [search_race_knowledge, query_gold_tables]

    def stream(self, question, history=()):
        """Yield ("text", str), ("tool", ToolCall) and finally ("done", Answer).

        history: earlier (question, answer text) pairs of the chat.
        """
        answer, start, shown = Answer(model=self.model), time.perf_counter(), 0
        messages = []
        for q, a in history:
            messages += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        messages.append({"role": "user", "content": question})

        runner = self.client.beta.messages.tool_runner(
            model=self.model,
            max_tokens=16000,
            max_iterations=MAX_STEPS,
            system=self.system,
            tools=self._tools(answer),
            messages=messages,
            output_config={"effort": "medium"},
            cache_control={"type": "ephemeral"},  # system prompt and tools repeat on every step
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            thread=False,
            stream=True,
        )
        for turn in runner:
            while shown < len(answer.calls):
                yield "tool", answer.calls[shown]
                shown += 1
            text = ""
            for event in turn:
                if event.type == "text":
                    text += event.text
                    yield "text", event.text
            message = turn.get_final_message()
            answer.stop_reason = message.stop_reason
            answer.model = message.model
            usage = message.usage
            answer.usage["input"] += usage.input_tokens
            answer.usage["output"] += usage.output_tokens
            answer.usage["cache_read"] += usage.cache_read_input_tokens or 0
            answer.usage["cache_write"] += usage.cache_creation_input_tokens or 0
            answer.text = text or answer.text
        while shown < len(answer.calls):
            yield "tool", answer.calls[shown]
            shown += 1
        answer.seconds = time.perf_counter() - start
        yield "done", answer

    def ask(self, question, history=()):
        for kind, value in self.stream(question, history):
            if kind == "done":
                return value


def explain_error(exc):
    """Short message for the UI. Most specific error first."""
    if isinstance(exc, anthropic.AuthenticationError):
        return "The Anthropic API key was not accepted."
    if isinstance(exc, anthropic.PermissionDeniedError):
        return "This API key has no access to the model."
    if isinstance(exc, anthropic.RateLimitError):
        return "Rate limit reached. Wait a moment and try again."
    if isinstance(exc, anthropic.APIStatusError):
        return f"The model API returned an error ({exc.status_code})."
    if isinstance(exc, anthropic.APIConnectionError):
        return "Could not reach the model API."
    if isinstance(exc, ValueError):
        return "The model sent a tool request that could not be read. Please ask again."
    raise exc
