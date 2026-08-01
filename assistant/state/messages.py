"""Canonical chat_history access.

A message in chat_history can arrive in three shapes: the plain dict the
API sends (``{"role": "user", "content": ...}``), the LangChain dict form
(``{"type": "human", ...}``), or a LangChain message object with ``.type``
and ``.content``. Before this module, every node that scanned history
re-derived that logic inline — 40+ copies, each with its own idea of which
shapes to handle and which role names counted as "assistant".

Read history through these helpers instead. Roles are normalized to
"user" / "assistant", so callers compare against one vocabulary.
"""

from __future__ import annotations

from typing import Any, Iterable, Iterator

__all__ = [
    "USER",
    "ASSISTANT",
    "iter_messages",
    "user_messages",
    "assistant_messages",
    "last_assistant_message",
    "last_user_message",
    "count_user_messages",
    "format_history_for_prompt",
]

USER = "user"
ASSISTANT = "assistant"

# LangChain uses human/ai; the API uses user/assistant.
_ROLE_ALIASES = {
    "user": USER,
    "human": USER,
    "assistant": ASSISTANT,
    "ai": ASSISTANT,
}


def _normalize(message: Any) -> tuple[str, str] | None:
    """Return (role, content) for a message, or None if it has neither."""
    if isinstance(message, dict):
        raw_role = message.get("role") or message.get("type") or ""
        content = message.get("content") or ""
    else:
        raw_role = getattr(message, "type", None) or getattr(message, "role", None) or ""
        content = getattr(message, "content", None) or ""

    if not isinstance(content, str):
        content = str(content)

    role = _ROLE_ALIASES.get(str(raw_role).lower())
    if role is None:
        return None
    return role, content


def iter_messages(chat_history: Iterable[Any] | None) -> Iterator[tuple[str, str]]:
    """Yield (role, content) for each recognizable message, oldest first.

    Messages whose role cannot be determined are skipped rather than
    guessed at — a mislabeled message reads as the wrong speaker, which is
    worse than an absent one.
    """
    for message in chat_history or []:
        normalized = _normalize(message)
        if normalized is not None:
            yield normalized


def user_messages(chat_history: Iterable[Any] | None) -> list[str]:
    """Contents of every user message, oldest first."""
    return [content for role, content in iter_messages(chat_history) if role == USER]


def assistant_messages(chat_history: Iterable[Any] | None) -> list[str]:
    """Contents of every assistant message, oldest first."""
    return [content for role, content in iter_messages(chat_history) if role == ASSISTANT]


def last_assistant_message(chat_history: Iterable[Any] | None) -> str:
    """Most recent assistant message, or "" if there is none.

    This is the one the capture state machines scan for their markers.
    """
    messages = assistant_messages(chat_history)
    return messages[-1] if messages else ""


def last_user_message(chat_history: Iterable[Any] | None) -> str:
    """Most recent user message, or "" if there is none."""
    messages = user_messages(chat_history)
    return messages[-1] if messages else ""


def count_user_messages(chat_history: Iterable[Any] | None) -> int:
    """Number of user turns — the engagement counter used across the pipeline."""
    return sum(1 for role, _ in iter_messages(chat_history) if role == USER)


def format_history_for_prompt(
    chat_history: Iterable[Any] | None,
    *,
    limit: int = 6,
    truncate: int = 200,
) -> str:
    """Render recent history as "USER: …" / "ASSISTANT: …" lines for a prompt.

    Args:
        limit: How many of the most recent messages to include.
        truncate: Per-message character cap; longer messages get an ellipsis.
            Prompts pay for every character, and older turns are context
            rather than content.

    Returns:
        Newline-joined transcript, or "" when there is nothing to show.
    """
    messages = list(iter_messages(chat_history))[-limit:] if limit else list(iter_messages(chat_history))
    lines = []
    for role, content in messages:
        if not content:
            continue
        shown = f"{content[:truncate]}..." if len(content) > truncate else content
        lines.append(f"{role.upper()}: {shown}")
    return "\n".join(lines)
