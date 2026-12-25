"""Ask the race engineer: chat page over the RAG corpus and the gold tables.

With an Anthropic API key (Streamlit secret, or pasted by the visitor for this
session) the Claude agent answers. Without one the page still works as a
semantic search engine, because retrieval runs locally.
"""
import datetime
import json
import os
import re
import sys

import streamlit as st

ROOT = os.environ.get("PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.join(ROOT, "src"))

SESSION_LIMIT = 5   # questions per visitor on the site owner's key
DAILY_LIMIT = 50    # questions per day for all visitors on the site owner's key
AVATARS = {"user": "👤", "assistant": "🏎️"}
SEARCH_EXAMPLES = [
    "The race where Pastor Maldonado won",
    "Lewis Hamilton's 2020 season",
    "Who wins most often at Monaco?",
    "How are safety car laps removed?",
]
AGENT_EXAMPLES = [
    "Who has the most podiums ever?",
    "Hardest circuits on tyres in 2023?",
    "The race where Pastor Maldonado won",
    "Did pole matter at Monaco since 2010?",
]


@st.cache_resource(show_spinner="Loading the search index and models (first visit only)...")
def load_toolbox():
    from f1.ai.toolbox import Toolbox
    toolbox = Toolbox()
    toolbox.retriever.search("warm up")
    return toolbox


@st.cache_resource
def daily_usage():
    return {"day": None, "count": 0}


def owner_key():
    try:
        return st.secrets.get("ANTHROPIC_API_KEY")
    except FileNotFoundError:  # no secrets file
        return None


def within_limits():
    usage, today = daily_usage(), datetime.date.today()
    if usage["day"] != today:
        usage.update(day=today, count=0)
    if st.session_state.get("asked", 0) >= SESSION_LIMIT:
        return f"This demo allows {SESSION_LIMIT} questions per visit. Paste your own API key to continue."
    if usage["count"] >= DAILY_LIMIT:
        return "The demo reached its daily limit. Paste your own API key, or come back tomorrow."
    usage["count"] += 1
    st.session_state["asked"] = st.session_state.get("asked", 0) + 1
    return None


def md(text):
    return text.replace("$", "\\$")  # Streamlit would read $...$ as LaTeX


def show_sources(hits, label):
    with st.expander(label):
        for h in hits:
            st.markdown(f"**{md(h['title'])}** `{h['doc_id']}`")
            st.caption(md(h["text"]))


def show_trace(trace):
    with st.expander(trace["summary"]):
        for c in trace["calls"]:
            st.markdown(f"`{c['name']}` in {c['ms']:.0f} ms" + ("" if c["ok"] else ", returned an error to the model"))
            if "sql" in c["input"]:
                st.code(c["input"]["sql"], language="sql")
            else:
                st.code(json.dumps({k: v for k, v in c["input"].items() if v}, ensure_ascii=False), language="json")


def show_extras(m):
    if m.get("sources"):
        show_sources(m["sources"], m["source_label"])
    if m.get("trace"):
        show_trace(m["trace"])
    if m.get("warning"):
        st.warning(m["warning"])


def as_dicts(hits):
    return [{"doc_id": h.doc_id, "title": h.title, "text": h.text} for h in hits]


def answer_with_agent(toolbox, key, question, history):
    import anthropic

    from f1.ai.agent import RaceEngineer, explain_error

    status, slot, text, answer = st.status("Thinking...", expanded=False), st.empty(), "", None
    try:
        for kind, value in RaceEngineer(toolbox, anthropic.Anthropic(api_key=key)).stream(question, history):
            if kind == "text":
                text += value
                slot.markdown(md(text))
            elif kind == "tool":
                status.update(label="Searching race reports..." if value.name.startswith("search") else "Querying the data...")
                text = ""  # text before a tool call was a progress note, not the answer
            else:
                answer = value
    except (anthropic.AnthropicError, ValueError) as exc:
        status.update(label="Stopped", state="error")
        return {"role": "assistant", "content": explain_error(exc), "failed": True}
    status.update(label="Done", state="complete")
    slot.markdown(md(answer.text))
    cited = [answer.sources[c] for c in answer.cited if c in answer.sources]
    cost = f", ${answer.cost_usd:.3f}" if answer.cost_usd is not None else ""
    message = {
        "role": "assistant", "content": answer.text or "The model did not return an answer.",
        "sources": as_dicts(cited), "source_label": f"Sources ({len(cited)})",
        "trace": {"summary": f"How it was answered: {len(answer.calls)} tool calls, {answer.seconds:.0f} s{cost}",
                  "calls": [{"name": c.name, "input": c.input, "ms": c.ms, "ok": c.ok} for c in answer.calls]},
    }
    if answer.unsupported_citations:
        message["warning"] = "Not verified, cited but never retrieved: " + ", ".join(answer.unsupported_citations)
    return message


def readable(text):
    """Reports are written as one paragraph for the search model. Give people one fact per line."""
    labels = ("Winner:|Top 10:|Biggest climb:|Not classified:|Fastest race pace|Fastest clean lap:|Tyre degradation:|"
              "Longest clean stint:|Pit stops|The winner|Won:|Average race pace|Points are|Most wins, |Recent winners:|"
              "Typical tyre")
    return re.sub(rf"(?<=[.:]) (?=(?:{labels}))", "\n\n", text)


def answer_with_search(toolbox, question):
    hits = toolbox.retriever.search(question, k=5)
    top = hits[0]
    text = f"**{top.title}**\n\n{readable(top.text)}"
    st.markdown(md(text))
    return {"role": "assistant", "content": text, "sources": as_dicts(hits[1:]), "source_label": "Other matches"}


def page():
    st.title("Ask the race engineer")
    shared = owner_key()
    own = st.session_state.get("own_key", "")
    key = own or shared
    left, right = st.columns([3, 1], vertical_alignment="center")
    left.caption("Answers come from the race data, with sources." if key else
                 "Finds the matching race report. Add an API key for written answers.")
    with right.popover("API key", width="stretch"):
        st.text_input("Anthropic API key", type="password", key="own_key",
                      help="Used for this session only. It is not stored or logged.")

    chat = st.session_state.setdefault("chat", [])
    for m in chat:
        with st.chat_message(m["role"], avatar=AVATARS[m["role"]]):
            st.markdown(md(m["content"]))
            show_extras(m)

    question = None
    if not chat:
        cols = st.columns(2)
        for i, example in enumerate(AGENT_EXAMPLES if key else SEARCH_EXAMPLES):
            if cols[i % 2].button(example, width="stretch"):
                question = example
    question = st.chat_input("Ask about a race, driver, circuit or this project", max_chars=500) or question
    if not question:
        return

    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(md(question))
    history = [(q["content"], a["content"]) for q, a in zip(chat[::2], chat[1::2]) if not a.get("failed")][-4:]
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        blocked = within_limits() if key and not own else None
        toolbox = load_toolbox()
        if blocked:
            message = {"role": "assistant", "content": blocked, "failed": True}
        elif key:
            message = answer_with_agent(toolbox, key, question, history)
        else:
            message = answer_with_search(toolbox, question)
        if message.get("failed"):
            st.warning(message["content"])
        show_extras(message)
    chat += [{"role": "user", "content": question}, message]
