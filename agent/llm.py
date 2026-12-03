"""LLM factory. Uses OpenAI when OPENAI_API_KEY is set; otherwise a small scripted
chat model that emits real tool calls, so the graph runs and is testable offline."""
import os
import re
import uuid
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

SYSTEM_PROMPT = (
    "You are a helpful assistant. Think step by step, use tools when they help, "
    "and answer concisely. Save facts the user asks you to remember."
)


class ScriptedChatModel(BaseChatModel):
    """Deterministic stand-in for an LLM: picks a tool from simple intent rules."""

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        last = messages[-1]
        if isinstance(last, ToolMessage):
            msg = AIMessage(content=f"Here is what I found:\n{last.content}")
        else:
            msg = self._route(last.content if isinstance(last, HumanMessage) else str(last.content))
        return ChatResult(generations=[ChatGeneration(message=msg)])

    @staticmethod
    def _call(name: str, args: dict) -> AIMessage:
        return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:8]}"}])

    def _route(self, text: str) -> AIMessage:
        t = text.lower()
        if m := re.search(r"remember (?:that )?(.+)", text, re.I):
            return self._call("save_note", {"note": m.group(1).strip()})
        if "what do you remember" in t or "my notes" in t:
            return self._call("recall_notes", {})
        if "email" in t:
            to = (re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text) or [None])[0] or "team@example.com"
            return self._call("draft_email", {"to": to, "subject": "Update", "body": text})
        if m := re.search(r"[\d\.\s\+\-\*/\(\)]{3,}", text):
            if re.search(r"\d", m.group(0)):
                return self._call("calculator", {"expression": m.group(0).strip()})
        return self._call("search_knowledge", {"query": text})


def get_llm():
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    return ScriptedChatModel()
