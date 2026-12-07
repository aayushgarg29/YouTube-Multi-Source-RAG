"""
memory.py - Conversation Memory
=================================
Manages chat history for multi-turn conversations.
Keeps a rolling window of recent turns to pass as
context to the LLM, enabling follow-up questions.
"""

import os
import sys
from typing import List
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ---------------------------------------------------------
# MEMORY MANAGER CLASS
# ---------------------------------------------------------

class ConversationMemory:
    """
    Stores and manages the conversation history.
    Provides a rolling context window for the LLM.
    """

    def __init__(self, max_turns: int = None):
        """
        Initialise the conversation memory.

        Args:
            max_turns: Maximum number of Q&A turns to keep in context.
                       Defaults to config.MAX_MEMORY_TURNS.
        """
        self.max_turns: int = max_turns or config.MAX_MEMORY_TURNS
        self.history: List[dict] = []  # Full history for export
        self.turn_count: int = 0

    def add_turn(
        self,
        question: str,
        answer: str,
        sources: List[dict] = None,
    ) -> None:
        """
        Add a completed Q&A turn to memory.

        Args:
            question: The user's question.
            answer:   The AI's response.
            sources:  List of source dicts cited in the answer.
        """
        turn = {
            "turn":      self.turn_count + 1,
            "question":  question,
            "answer":    answer,
            "sources":   sources or [],
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.history.append(turn)
        self.turn_count += 1

    def get_context_window(self) -> List[dict]:
        """
        Return the most recent turns for LLM context.
        Trims to max_turns to stay within token limits.

        Returns:
            List of recent turn dicts.
        """
        return self.history[-self.max_turns:]

    def format_history_for_prompt(self) -> str:
        """
        Format recent conversation turns as a readable string
        to inject into the LLM prompt as conversation context.

        Returns:
            Formatted string of recent Q&A exchanges,
            or empty string if no history exists.
        """
        window = self.get_context_window()
        if not window:
            return ""

        lines = ["Previous conversation:"]
        for turn in window:
            lines.append("User: " + turn["question"])
            lines.append("Assistant: " + turn["answer"])
            lines.append("")

        return "\n".join(lines).strip()

    def get_full_history(self) -> List[dict]:
        """
        Return the complete conversation history.
        Used for PDF/Markdown export.

        Returns:
            Full list of all turn dicts.
        """
        return self.history

    def clear(self) -> None:
        """Clear all conversation history and reset turn count."""
        self.history = []
        self.turn_count = 0
        print("Conversation memory cleared.")

    def is_empty(self) -> bool:
        """Return True if no conversation turns have been recorded."""
        return len(self.history) == 0

    def get_stats(self) -> dict:
        """
        Return basic stats about the current conversation.

        Returns:
            Dict with total_turns and unique_sources count.
        """
        all_source_ids = set()
        for turn in self.history:
            for src in turn.get("sources", []):
                all_source_ids.add(src.get("video_id", ""))

        return {
            "total_turns":    len(self.history),
            "unique_sources": len(all_source_ids),
        }
