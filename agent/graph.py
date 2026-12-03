"""The agent as a LangGraph StateGraph.

    START -> agent --(no tool call)--------------------------> END
               |  --(sensitive tool)--> human_review --> tools
               |  --(other tool)--------------------> tools
             tools --> agent        (ReAct loop: reason -> act -> observe)

- State management: messages plus a step counter and the last tool error.
- Short-term memory: a checkpointer keeps each conversation thread's state.
- Human-in-the-loop: the graph pauses before `human_review`; a person can
  approve, edit, or reject the pending tool call and then resume.
- Recovery: tool errors are retried, then returned to the model as a message
  so it can try another approach instead of crashing the run.
"""
import time
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from .llm import SYSTEM_PROMPT, get_llm
from .tools import SENSITIVE_TOOLS, TOOLS

MAX_STEPS = 6
TOOL_RETRIES = 2
TOOLS_BY_NAME = {t.name: t for t in TOOLS}


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    steps: int
    last_error: str | None


def build_graph(llm=None, checkpointer=None):
    model = (llm or get_llm()).bind_tools(TOOLS)

    def agent_node(state: AgentState) -> AgentState:
        reply = model.invoke([SystemMessage(SYSTEM_PROMPT), *state["messages"]])
        return {"messages": [reply], "steps": state.get("steps", 0) + 1}

    def tools_node(state: AgentState) -> AgentState:
        results, error = [], None
        for call in state["messages"][-1].tool_calls:
            tool = TOOLS_BY_NAME.get(call["name"])
            for attempt in range(TOOL_RETRIES + 1):
                try:
                    if tool is None:
                        raise KeyError(f"Unknown tool {call['name']}")
                    output = tool.invoke(call["args"])
                    break
                except Exception as exc:  # noqa: BLE001 - surface any tool failure to the model
                    error = f"{call['name']} failed: {exc}"
                    output = f"ERROR: {error}"
                    if attempt < TOOL_RETRIES:
                        time.sleep(0.1 * (attempt + 1))
            results.append(ToolMessage(content=str(output), tool_call_id=call["id"], name=call["name"]))
        return {"messages": results, "last_error": error}

    def human_review_node(state: AgentState) -> AgentState:
        return {}  # the graph pauses *before* this node; resuming means "approved"

    def route_after_agent(state: AgentState) -> str:
        last = state["messages"][-1]
        if not getattr(last, "tool_calls", None) or state.get("steps", 0) >= MAX_STEPS:
            return END
        if any(c["name"] in SENSITIVE_TOOLS for c in last.tool_calls):
            return "human_review"
        return "tools"

    g = StateGraph(AgentState)
    g.add_node("agent", agent_node)
    g.add_node("tools", tools_node)
    g.add_node("human_review", human_review_node)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route_after_agent, {"tools": "tools", "human_review": "human_review", END: END})
    g.add_edge("human_review", "tools")
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=checkpointer or MemorySaver(), interrupt_before=["human_review"])


def reject_pending_action(graph, config, reason: str = "Rejected by reviewer") -> None:
    """Human-in-the-loop: answer the pending tool call(s) with a rejection so the
    agent continues without running them."""
    pending = graph.get_state(config).values["messages"][-1]
    graph.update_state(
        config,
        {"messages": [ToolMessage(content=reason, tool_call_id=c["id"], name=c["name"]) for c in pending.tool_calls]},
        as_node="tools",
    )
