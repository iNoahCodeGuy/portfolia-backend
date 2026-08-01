"""Session management: the pipeline's first node.

initialize_conversation_state normalizes an incoming request into a full
ConversationState — structured containers get empty defaults, and every
per-turn field is reset from PER_TURN_FIELDS.

That reset is what makes the stateless design safe: a caller may hand the
same dict back for the next turn, and a leftover pipeline_halt or a stale
retrieved_chunks list would otherwise corrupt it.
"""

from __future__ import annotations

import logging
from textwrap import dedent

from assistant.state.conversation_state import PER_TURN_FIELDS, ConversationState
from assistant.observability.langsmith_tracer import create_custom_span

logger = logging.getLogger(__name__)


# ============================================================================
# Stage 1: State Initialization
# ============================================================================

def initialize_conversation_state(state: ConversationState) -> ConversationState:
    """Populate the ConversationState with safe defaults.

    The frontend guarantees ``query``, ``role``, ``session_id`` and
    ``chat_history``, but Studio testing may provide empty state.
    Downstream nodes expect structured containers to exist,
    so this initializer normalizes the state and provides empty defaults.
    """
    with create_custom_span(
        name="initialize_state",
        inputs={"session_id": state.get("session_id"), "role": state.get("role")}
    ):
        # Core fields (required by all nodes)
        state.setdefault("query", "")
        state.setdefault("original_query", "")  # Backup of query for fallback
        state.setdefault("role", "")
        state.setdefault("session_id", "")
        chat_history = state.setdefault("chat_history", [])

        # Preserve original query for fallback scenarios (defensive programming)
        # Some nodes may modify or lose the query field, so we keep a backup
        query_val = state.get("query", "")
        if query_val and not state.get("original_query"):
            state["original_query"] = query_val
            logger.debug(f"Preserved original_query: '{query_val[:50]}'")

        # Structured containers
        state.setdefault("analytics_metadata", {})
        state.setdefault("pending_actions", [])
        state.setdefault("planned_actions", [])
        state.setdefault("executed_actions", [])
        state.setdefault("retrieved_chunks", [])
        state.setdefault("retrieval_scores", [])
        state.setdefault("code_snippets", [])
        state.setdefault("hiring_signals", [])
        session_memory = state.setdefault("session_memory", {})

        # Restore chat_history from session_memory backup if empty (for StateGraph/LangGraph Studio)
        # This ensures conversation context is available for nodes like generate_draft() that need it
        # IMPORTANT: Must happen AFTER session_memory is setdefault'd above
        if not chat_history and session_memory.get("chat_history_backup"):
            state["chat_history"] = session_memory["chat_history_backup"].copy()
            logger.debug(
                f"Restored chat_history from backup: {len(state['chat_history'])} messages"
            )

        state.setdefault("entities", {})
        state.setdefault("job_details", {})
        state.setdefault("followup_prompts", [])
        state.setdefault("topic_focus", "general")
        state.setdefault("relate_to_enterprise", False)
        state.setdefault("grounding_status", "unknown")
        state.setdefault("hallucination_safe", True)
        state.setdefault("clarification_needed", False)
        state.setdefault("clarifying_question", "")

        # Visitor detection & engagement pacing
        state.setdefault("visitor_type", "unknown")
        state.setdefault("message_count", 0)
        state.setdefault("questions_asked_about_visitor", 0)
        state.setdefault("buying_signals_count", 0)
        state.setdefault("hm_capture_step", None)

        # Reset every per-turn field from the single declared registry.
        # Hand-maintaining this list is how retrieved_chunks/retrieval_scores
        # came to survive into the next turn.
        for field, reset_value in PER_TURN_FIELDS.items():
            state[field] = list(reset_value) if isinstance(reset_value, list) else reset_value
        state["_discovery_injected"] = False

    return state


# ============================================================================
# Stage 2: First Message & Role Selection
# ============================================================================

_INITIAL_GREETING = dedent(
    """\
    Hey, I'm Portfolia -- Noah's AI assistant.

    What brings you here?
    1️⃣ Learn more about Noah
    2️⃣ See what Noah has built
    3️⃣ Just looking around
    4️⃣ Confess a crush 💌
    """
)


def prompt_for_role_selection(state: ConversationState) -> ConversationState:
    """Show initial greeting if no role is set yet; infer role from first response.

    Flow:
        1. If role exists → Skip (already classified)
        2. First turn, no greeting shown → Show _INITIAL_GREETING, halt pipeline
        3. User responds → Clear halt flag, continue to classify_role_mode

    This ensures Portfolia always messages first with a conversational greeting,
    then the user's natural response is analyzed for role inference.
    """
    persona_hints = state.setdefault("session_memory", {}).setdefault("persona_hints", {})

    # Case 1: Role already set (skip greeting)
    if state.get("role"):
        persona_hints["initial_greeting_shown"] = True
        return state

    # Case 2: First turn (show greeting, halt pipeline)
    if not persona_hints.get("initial_greeting_shown"):
        persona_hints["initial_greeting_shown"] = True
        state["answer"] = _INITIAL_GREETING
        state["pipeline_halt"] = True  # Wait for user response
        state["is_greeting"] = True
        return state

    # Case 3: User responded (clear halt, continue to role classification)
    state.pop("pipeline_halt", None)
    if state.get("is_greeting"):
        state["is_greeting"] = False
    return state
