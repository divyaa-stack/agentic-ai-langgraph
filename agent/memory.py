"""Persistent long-term memory: notes saved to a JSON file so they survive restarts.
(Short-term, per-conversation memory is handled by the LangGraph checkpointer.)"""
import json
import os
from pathlib import Path

MEMORY_FILE = Path(os.getenv("AGENT_MEMORY_FILE", "memory.json"))


def load_notes() -> list[str]:
    if MEMORY_FILE.exists():
        return json.loads(MEMORY_FILE.read_text())
    return []


def add_note(note: str) -> None:
    notes = load_notes()
    notes.append(note)
    MEMORY_FILE.write_text(json.dumps(notes, indent=2))
