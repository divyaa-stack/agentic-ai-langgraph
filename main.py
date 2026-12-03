"""Interactive CLI. Run: python main.py

Set OPENAI_API_KEY to use a real LLM. Set LANGCHAIN_TRACING_V2=true and
LANGCHAIN_API_KEY to trace every run in LangSmith."""
import uuid

from langchain_core.messages import HumanMessage

from agent.graph import build_graph, reject_pending_action


def main() -> None:
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    print("Agent ready. Type 'quit' to exit.")
    while (text := input("\nYou: ").strip()).lower() not in {"quit", "exit"}:
        graph.invoke({"messages": [HumanMessage(text)], "steps": 0}, config)  # step budget is per turn
        state = graph.get_state(config)
        while state.next == ("human_review",):  # paused for approval
            call = state.values["messages"][-1].tool_calls[0]
            print(f"\n[Approval needed] {call['name']} {call['args']}")
            if input("Approve? (y/n): ").strip().lower() == "y":
                graph.invoke(None, config)
            else:
                reject_pending_action(graph, config)
                graph.invoke(None, config)
            state = graph.get_state(config)
        print(f"Agent: {state.values['messages'][-1].content}")


if __name__ == "__main__":
    main()
