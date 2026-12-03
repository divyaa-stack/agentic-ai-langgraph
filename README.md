# Agentic AI System with LangGraph

A stateful, tool-using AI agent built as a **LangGraph `StateGraph`**. It runs a ReAct loop (reason → act → observe), keeps **short-term memory** per conversation and **long-term memory** across sessions, pauses for **human approval** before sensitive actions, and **recovers from tool errors** instead of crashing.

## Graph

```
START ──► agent ──(no tool call)──────────────────────────► END
            │ ──(sensitive tool)──► human_review ──► tools
            │ ──(other tool)───────────────────────► tools
          tools ──► agent
```

| Feature | How it works |
|---|---|
| State management | `AgentState` holds messages (merged with `add_messages`), a per-turn step counter, and the last tool error |
| Conditional routing | `route_after_agent` sends the run to `tools`, `human_review`, or `END` |
| Tool calling | Calculator (safe AST eval, no `eval()`), knowledge search, save/recall notes, draft email |
| Short-term memory | `MemorySaver` checkpointer keeps each `thread_id`'s full history |
| Long-term memory | `save_note` / `recall_notes` persist facts to `memory.json` across sessions |
| Human-in-the-loop | Graph compiles with `interrupt_before=["human_review"]`; a reviewer approves (resume) or rejects (`update_state` with a rejection message) |
| Error recovery | Each tool call retries with backoff, then the error goes back to the model as a `ToolMessage` |
| Guardrail | Max steps per turn so a looping agent always terminates |
| Tracing | Set `LANGCHAIN_TRACING_V2=true` + `LANGCHAIN_API_KEY` to see every run in LangSmith |

## Run

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=...        # optional: without it a scripted model drives the graph offline
python main.py
pytest -q                       # 7 tests
```

Example session:

```
You: What is 15 * 4 + 2
Agent: 62
You: remember that my interview is Friday
Agent: Saved to memory: my interview is Friday
You: email pm@example.com the update
[Approval needed] draft_email {...}
Approve? (y/n): y
Agent: Email to pm@example.com queued.
```

## Layout

```
agent/graph.py    StateGraph, routing, tools node with retries, HITL helpers
agent/tools.py    LangChain @tool definitions + which ones need approval
agent/llm.py      ChatOpenAI when a key is set, scripted tool-calling model otherwise
agent/memory.py   persistent JSON memory
main.py           interactive CLI with approve/reject prompts
tests/            pytest suite
```
