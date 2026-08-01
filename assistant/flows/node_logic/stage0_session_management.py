"""Session management helpers for the LangGraph pipeline.

This module handles the initial conversation setup in two stages:

1. initialize_conversation_state (Node 1): Sets up default state structure
   - Ensures all required fields exist with safe defaults
    Before we dive in, which of these feels closest to you?
    1️⃣ Hiring Manager (Nontechnical)
    2️⃣ Hiring Manager (Technical)
    3️⃣ Software Developer
    4️⃣ Just Looking Around
    5️⃣ Looking to Confess Crush 💌

    I can go deep on architecture and code, talk through business value and ROI, share career insights about Noah, or just hang out and be a fun demo. What would you like to explore first?

Design: Portfolia messages first, no explicit role selector menu.
Role is inferred from natural conversation in classify_role_mode (Node 3).
"""

from __future__ import annotations

from textwrap import dedent

from assistant.state.conversation_state import ConversationState
from assistant.observability.langsmith_tracer import create_custom_span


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
            logger = __import__("logging").getLogger(__name__)
            logger.info(f"💾 Preserved original_query: '{query_val[:50]}'")
        elif not query_val:
            logger = __import__("logging").getLogger(__name__)
            logger.warning(f"⚠️ No query to preserve: query_val='{query_val}'")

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
            logger = __import__("logging").getLogger(__name__)
            logger.debug(f"Restored chat_history from backup at initialization: {len(state['chat_history'])} messages")

            # Validate chat_history restoration
            restored_len = len(state["chat_history"])
            backup_len = len(session_memory["chat_history_backup"])
            if restored_len != backup_len:
                logger.warning(
                    f"Chat history restoration mismatch: restored={restored_len}, backup={backup_len}. "
                    f"This may indicate a serialization/deserialization issue."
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

        # CRITICAL: Clear volatile per-turn fields from previous turns.
        # These must be re-computed each turn. Without this, flags like
        # pipeline_halt or clarification_needed persist and cause the
        # pipeline to short-circuit with stale data on subsequent turns.
        state["query_type"] = None  # Will be set by classify_intent
        state["menu_choice"] = None  # Will be set if menu selection detected
        state["is_repeated_menu_selection"] = False  # Reset per turn
        state["edge_case_type"] = None  # Will be set by edge case detection
        state["edge_case_detected"] = False  # Will be set by edge case detection
        state["pipeline_halt"] = False  # Re-set by nodes that need to halt
        state["skip_rag"] = False  # Re-set by classify_message_intent
        state["message_intent"] = None  # Re-set by classify_message_intent
        state["is_greeting"] = False  # Re-set by handle_greeting
        state["is_continuation"] = False  # Re-set by classify_intent
        state["is_self_referential"] = False  # Re-set by classify_intent
        state["clarification_needed"] = False  # Re-set by assess_clarification_need
        state["clarifying_question"] = ""  # Re-set by ask_clarifying_question
        state["answer"] = ""  # Will be set by generation or short-circuit
        state["draft_answer"] = ""  # Will be set by generate_draft
        state["_discovery_injected"] = False  # Re-set per turn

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
