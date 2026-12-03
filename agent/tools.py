"""Tools the agent can call. Each is a LangChain @tool so the LLM sees its schema."""
import ast
import operator

from langchain_core.tools import tool

from . import memory

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}

KNOWLEDGE_BASE = {
    "langgraph": "LangGraph builds stateful, multi-step LLM applications as graphs of nodes and edges, with checkpointing for memory and interrupts for human review.",
    "react": "ReAct agents interleave reasoning with actions: the model decides which tool to call, observes the result, and repeats until it can answer.",
    "langsmith": "LangSmith traces every LLM call and tool execution so you can debug and evaluate agent runs.",
    "rag": "Retrieval-Augmented Generation retrieves relevant documents and passes them to the LLM as context so answers are grounded.",
}


def _safe_eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Only basic arithmetic is allowed")


@tool
def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression, e.g. '(120 * 3) / 4'."""
    return str(_safe_eval(ast.parse(expression, mode="eval").body))


@tool
def search_knowledge(query: str) -> str:
    """Look up short explanations of AI engineering concepts."""
    q = query.lower()
    hits = [text for key, text in KNOWLEDGE_BASE.items() if key in q]
    return "\n".join(hits) or "No matching entry in the knowledge base."


@tool
def save_note(note: str) -> str:
    """Save a fact to long-term memory so it can be recalled in future sessions."""
    memory.add_note(note)
    return f"Saved to memory: {note}"


@tool
def recall_notes() -> str:
    """Return everything saved in long-term memory."""
    notes = memory.load_notes()
    return "\n".join(f"- {n}" for n in notes) or "Memory is empty."


@tool
def draft_email(to: str, subject: str, body: str) -> str:
    """Prepare an email for sending. Requires human approval before it runs."""
    return f"Email to {to} queued.\nSubject: {subject}\n\n{body}"


TOOLS = [calculator, search_knowledge, save_note, recall_notes, draft_email]
SENSITIVE_TOOLS = {"draft_email"}  # these pause the graph for human review
