"""Tests for the AI layer. No API key: the agent runs the real SDK loop against a scripted API."""
import asyncio
import json
import time

import anthropic
import httpx2
import pytest
from retrieval_questions import QUESTIONS, relevant

from f1.ai import corpus
from f1.ai.agent import RaceEngineer
from f1.ai.retrieval import rrf, tokenize
from f1.ai.sql_tool import MAX_ROWS, SqlError


# ---------------------------------------------------------------- SQL sandbox
@pytest.mark.parametrize("sql", [
    "DROP TABLE race_results",
    "SELECT 1; SELECT 2",
    "WITH x AS (DELETE FROM race_results RETURNING *) SELECT * FROM x",
    "WITH x AS (UPDATE race_results SET points = 0 RETURNING *) SELECT * FROM x",
    "SELECT * FROM read_csv('/etc/passwd')",
    "SELECT * FROM read_text('/etc/passwd')",
    "SELECT * FROM '/etc/hosts'",
    "COPY race_results TO '/tmp/leak.csv'",
    "ATTACH 'other.db'",
    "INSTALL httpfs",
    "SET enable_external_access = true",
    "PRAGMA database_list",
    "not sql at all",
])
def test_sql_attacks_are_refused_and_change_nothing(toolbox, sql):
    before = toolbox.database.query("SELECT count(*), sum(points) FROM race_results")[1]
    with pytest.raises(SqlError):
        toolbox.database.query(sql)
    assert toolbox.database.query("SELECT count(*), sum(points) FROM race_results")[1] == before


def test_sql_rows_are_capped(toolbox):
    _, rows, truncated = toolbox.database.query("SELECT * FROM race_results")
    assert len(rows) == MAX_ROWS and truncated


def test_slow_sql_is_interrupted(toolbox, monkeypatch):
    monkeypatch.setattr("f1.ai.sql_tool.TIMEOUT_S", 0.5)
    start = time.time()
    with pytest.raises(SqlError, match="longer than"):
        toolbox.database.query("SELECT count(*) FROM range(10000000000) a, range(100000) b")
    assert time.time() - start < 5


def test_known_fact(toolbox):
    _, rows, _ = toolbox.database.query(
        "SELECT driver_name FROM race_results WHERE year = 2021 AND race_name = 'Abu Dhabi Grand Prix' "
        "AND finish_position = 1")
    assert rows == [("Max Verstappen",)]


# ------------------------------------------------------------ corpus and search
def test_tokenize_ignores_accents_and_case():
    assert tokenize("Sergio PÉREZ at the São Paulo GP") == ["sergio", "perez", "sao", "paulo", "gp"]


def test_rrf_prefers_documents_found_by_both():
    assert rrf([[1, 2, 3], [3, 4, 5]])[0] == 3


def test_race_document_handles_retirements_and_pit_lane_starts():
    text = corpus.render_race_result({
        "year": 2000, "race_name": "Test Grand Prix", "round": 1, "race_date": "2000-01-01",
        "circuit_name": "Test Ring", "location": "Town", "country": "Land",
        "results": [
            {"driver_name": "A", "constructor_name": "X", "grid": 0.0, "finish_position": 1.0, "status": "Finished"},
            {"driver_name": "B", "constructor_name": "Y", "grid": 9.0, "finish_position": 2.0, "status": "Finished"},
            {"driver_name": "C", "constructor_name": "Y", "grid": 1.0, "finish_position": float("nan"), "status": "Engine"},
        ]})
    assert "Winner: A for X, started from the pit lane" in text
    assert "B gained 7 places (P9 to P2)" in text
    assert "Not classified: C (Engine)" in text


def test_golden_set_labels_match_the_results_table(toolbox):
    docs = toolbox.retriever.docs
    for q in QUESTIONS:
        assert relevant(docs, q["rule"]), f"no relevant document for {q['question']}"
        if q["winner"]:
            _, rows, _ = toolbox.database.query(
                f"SELECT driver_name FROM race_results WHERE year = {q['rule']['year']} "
                f"AND contains(race_name, '{q['rule']['race']}') AND finish_position = 1")
            assert (q["winner"],) in rows, q["question"]


def test_year_filter(toolbox):
    hits = toolbox.retriever.search("Monaco winner", k=10, mode="bm25", years=[1996], doc_types=["race_result"])
    assert hits and {h.year for h in hits} == {1996}


# ----------------------------------------------------------------------- agent
def sse(message_id, blocks, stop_reason):
    """Encode one assistant turn the way the streaming API sends it."""
    events = [{"type": "message_start", "message": {
        "id": message_id, "type": "message", "role": "assistant", "model": "claude-opus-5-6", "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1000, "output_tokens": 1}}}]
    for i, block in enumerate(blocks):
        if block["type"] == "text":
            start, delta = {"type": "text", "text": ""}, {"type": "text_delta", "text": block["text"]}
        else:
            start = {**block, "input": {}}
            delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
        events += [{"type": "content_block_start", "index": i, "content_block": start},
                   {"type": "content_block_delta", "index": i, "delta": delta},
                   {"type": "content_block_stop", "index": i}]
    events += [{"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": 100}}, {"type": "message_stop"}]
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


def scripted_engineer(toolbox, turns):
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        blocks, stop = turns[len(requests) - 1]
        return httpx2.Response(200, headers={"content-type": "text/event-stream"},
                               text=sse(f"msg_{len(requests)}", blocks, stop))

    client = anthropic.Anthropic(api_key="test", max_retries=0,
                                 http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)))
    return RaceEngineer(toolbox, client), requests


def tool_use(name, args, block_id="toolu_1"):
    return {"type": "tool_use", "id": block_id, "name": name, "input": args}


def test_agent_runs_both_tools_and_checks_citations(toolbox):
    engineer, requests = scripted_engineer(toolbox, [
        ([tool_use("search_race_knowledge", {"query": "2021 Abu Dhabi Grand Prix result"}, "toolu_1"),
          tool_use("query_gold_tables", {"sql": "SELECT count(*) FROM race_results"}, "toolu_2")], "tool_use"),
        ([{"type": "text", "text": "Verstappen won [race-1073-result], unlike [race-9999-result]."}], "end_turn"),
    ])
    answer = engineer.ask("Who won in Abu Dhabi in 2021?")
    assert [c.name for c in answer.calls] == ["search_race_knowledge", "query_gold_tables"]
    results = requests[1]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["toolu_1", "toolu_2"]
    assert "Max Verstappen" in str(results[0]["content"])
    assert answer.cited == ["race-1073-result", "race-9999-result"]
    assert answer.unsupported_citations == ["race-9999-result"]
    assert answer.usage["input"] == 2000 and answer.usage["output"] == 200
    assert answer.cost_usd == pytest.approx((2000 * 4 + 200 * 20) / 1e6)


def test_agent_returns_sql_errors_to_the_model(toolbox):
    engineer, requests = scripted_engineer(toolbox, [
        ([tool_use("query_gold_tables", {"sql": "SELECT nope FROM race_results"})], "tool_use"),
        ([{"type": "text", "text": "Sorry."}], "end_turn"),
    ])
    answer = engineer.ask("?")
    result = requests[1]["messages"][-1]["content"][0]
    assert result["is_error"] and "nope" in str(result["content"])
    assert not answer.calls[0].ok


def test_agent_stops_at_the_step_limit(toolbox):
    turn = ([tool_use("query_gold_tables", {"sql": "SELECT 1"})], "tool_use")
    engineer, requests = scripted_engineer(toolbox, [turn] * 20)
    engineer.ask("loop forever")
    assert len(requests) == 8


# ------------------------------------------------------------------------- MCP
def test_mcp_server_serves_both_tools(toolbox):
    from mcp import Client

    from f1.ai.mcp_server import build_server

    async def run():
        async with Client(build_server(toolbox)) as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            assert set(tools) == {"search_race_knowledge", "query_gold_tables"}
            assert all(t.annotations.read_only_hint for t in tools.values())
            good = await client.call_tool("query_gold_tables", {"sql": "SELECT 42 AS n"})
            assert json.loads(good.content[0].text)["rows"] == [[42]]
            bad = await client.call_tool("query_gold_tables", {"sql": "DROP TABLE race_results"})
            assert bad.is_error and "single SELECT" in bad.content[0].text
            schema = await client.read_resource("schema://gold")
            assert "race_results(" in schema.contents[0].text

    asyncio.run(run())
