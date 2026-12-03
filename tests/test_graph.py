import uuid

import pytest
from langchain_core.messages import HumanMessage

from agent import memory
from agent.graph import build_graph, reject_pending_action
from agent.llm import ScriptedChatModel


@pytest.fixture(autouse=True)
def temp_memory(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "MEMORY_FILE", tmp_path / "memory.json")


def run(graph, text, thread):
    cfg = {"configurable": {"thread_id": thread}}
    graph.invoke({"messages": [HumanMessage(text)], "steps": 0}, cfg)
    return graph.get_state(cfg), cfg


def test_tool_loop_answers_math():
    g = build_graph(ScriptedChatModel())
    state, _ = run(g, "What is (120 * 3) / 4 ?", "t1")
    assert "90" in state.values["messages"][-1].content
    assert state.values["steps"] == 2  # reason -> act -> observe -> answer


def test_persistent_memory_survives_new_thread():
    g = build_graph(ScriptedChatModel())
    run(g, "Remember that my favourite framework is LangGraph", "t1")
    state, _ = run(g, "What do you remember?", "t2")
    assert "LangGraph" in state.values["messages"][-1].content


def test_thread_memory_keeps_history():
    g = build_graph(ScriptedChatModel())
    run(g, "explain rag", "same")
    state, _ = run(g, "explain langsmith", "same")
    assert len(state.values["messages"]) == 8  # 2 turns x (human, call, tool, answer)


def test_sensitive_tool_pauses_and_can_be_approved():
    g = build_graph(ScriptedChatModel())
    state, cfg = run(g, "Email a status update to pm@example.com", str(uuid.uuid4()))
    assert state.next == ("human_review",)
    g.invoke(None, cfg)
    assert "queued" in g.get_state(cfg).values["messages"][-1].content


def test_sensitive_tool_can_be_rejected():
    g = build_graph(ScriptedChatModel())
    state, cfg = run(g, "Email the team", str(uuid.uuid4()))
    reject_pending_action(g, cfg)
    g.invoke(None, cfg)
    assert "Rejected" in g.get_state(cfg).values["messages"][-1].content


def test_tool_error_is_recovered():
    g = build_graph(ScriptedChatModel())
    state, _ = run(g, "calculate 10 / 0", "err")
    assert state.values["last_error"]
    assert "ERROR" in state.values["messages"][-1].content


def test_step_budget_resets_each_turn():
    g = build_graph(ScriptedChatModel())
    for q in ["what is 1 + 1", "what is 2 + 2", "what is 3 + 3", "what is 4 + 4"]:
        state, _ = run(g, q, "budget")
    assert "8" in state.values["messages"][-1].content
