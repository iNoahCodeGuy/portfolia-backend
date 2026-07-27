"""Central import hub for the conversation pipeline nodes.

Node implementations live in assistant/flows/node_logic/ as stage-prefixed
modules (stage0_session_management … stage7_logging_nodes plus util_*
helpers). This file re-exports them so callers — conversation_flow.py and
the tests — can import everything from one place.

The pipeline order and stage map are documented in
assistant/flows/conversation_flow.py's module docstring.
"""

from __future__ import annotations

# Import all conversation nodes from the node_logic package (stage-prefixed for pipeline visibility)
from assistant.flows.node_logic.stage0_session_management import (
    initialize_conversation_state,
    prompt_for_role_selection,
)
from assistant.flows.node_logic.stage2_role_routing import classify_role_mode, detect_repeated_query
from assistant.flows.node_logic.stage2_query_classification import classify_intent, classify_query
from assistant.flows.node_logic.stage2_entity_extraction import extract_entities
from assistant.flows.node_logic.stage3_clarification import assess_clarification_need, ask_clarifying_question
from assistant.flows.node_logic.stage3_query_composition import compose_query
from assistant.flows.node_logic.stage3_presentation_control import (
    presentation_controller,
    depth_controller,  # Deprecated alias
    display_controller,  # Deprecated no-op
)
from assistant.flows.node_logic.util_core_nodes import (
    retrieve_chunks,
    re_rank_and_dedup,
    validate_grounding,
    handle_grounding_gap,
    generate_draft,
    generate_answer,
    hallucination_check,
    format_answer,
    apply_role_context,
    log_and_notify,
    suggest_followups,
    update_memory,
)
from assistant.flows.node_logic.stage6_action_planning import plan_actions
from assistant.flows.node_logic.stage7_action_execution import execute_actions
from assistant.flows.node_logic.util_code_validation import (
    is_valid_code_snippet,
    sanitize_generated_answer
)
from assistant.flows.node_logic.stage1_greetings import should_show_greeting, is_first_turn
from assistant.flows.node_logic.stage1_intent_router import (
    classify_message_intent,
    handle_non_knowledge_intent,
    handle_crush_confession,
    handle_crush_flow_continuation,
)
from assistant.flows.node_logic.util_resume_distribution import (
    detect_hiring_signals,
    handle_resume_request,
    should_add_availability_mention,
    extract_email_from_query,
    extract_name_from_query,
    should_gather_job_details,
    get_job_details_prompt,
    extract_job_details_from_query
)


def handle_greeting(state, rag_engine):
    """Check if this is a first-turn greeting and respond appropriately.

    If the user's first query is a simple greeting (hi/hello/hey), we respond
    with a warm, role-specific introduction per CONVERSATION_PERSONALITY.md.

    Design Principles:
    - Defensibility (#6): Uses .get() for optional chat_history field
    - Performance: Short-circuits RAG pipeline for greetings (no LLM call)
    - Clarity: Single responsibility (greeting detection only)

    Args:
        state: ConversationState with query and role
        rag_engine: RAG engine (not used for greetings, but part of node signature)

    Returns:
        Updated state with greeting as answer, or unchanged if not a greeting

    Performance:
        - Greeting response: <50ms (no LLM calls)
        - Non-greeting: Pass through to next node (~0ms overhead)
    """
    # Defensive access: chat_history and query may be optional in test scenarios
    query = state.get("query", "")
    if query and should_show_greeting(query, state.get("chat_history", [])):
        # Simple acknowledgment for mid-conversation greetings
        state["answer"] = "Hey there! What would you like to explore?"
        state["is_greeting"] = True
    return state


# Export all nodes for use in conversation_flow.py (22-node consolidated pipeline)
__all__ = [
    # Core pipeline nodes (22 active)
    "initialize_conversation_state",
    "prompt_for_role_selection",
    "classify_role_mode",  # Now includes HM technical routing
    "detect_repeated_query",  # Detect user asking same question twice
    "classify_intent",
    "presentation_controller",  # NEW: Merged depth + display
    "extract_entities",
    "assess_clarification_need",
    "ask_clarifying_question",
    "compose_query",
    "retrieve_chunks",  # Now includes MMR dedup
    "validate_grounding",
    "handle_grounding_gap",
    "generate_draft",
    "hallucination_check",
    "format_answer",  # Now includes followup generation
    "plan_actions",  # Now includes hiring detection
    "execute_actions",
    "update_memory",  # Now includes affinity tracking
    "log_and_notify",

    # Backward-compatible aliases (deprecated but kept for imports)
    "classify_query",  # alias for classify_intent
    "depth_controller",  # alias for presentation_controller
    "display_controller",  # no-op, logic merged
    "re_rank_and_dedup",  # no-op, logic merged
    "suggest_followups",  # no-op, logic merged
    "generate_answer",  # alias for generate_draft
    "apply_role_context",  # alias for format_answer

    # Helper functions (still exported for utilities)
    "handle_greeting",
    "is_first_turn",
    "should_show_greeting",
    "is_valid_code_snippet",
    "sanitize_generated_answer",
    "should_add_availability_mention",
    "extract_email_from_query",
    "extract_name_from_query",
    "should_gather_job_details",
    "get_job_details_prompt",
    "extract_job_details_from_query",

    # Removed from pipeline (merged into other nodes)
    # - route_hiring_manager_technical → classify_role_mode
    # - update_enterprise_affinity → update_memory
    # - update_technical_affinity → update_memory
    # - detect_hiring_signals → plan_actions
    # - handle_resume_request → plan_actions
]
