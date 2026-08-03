"""Node logic package - contains all conversation pipeline node implementations.

This package organizes node modules by responsibility:
- stage0_session_management: State initialization and session tracking
- stage1_greetings / stage1_intent_router: First contact and intent routing
- stage2_*: Role classification, query classification, entity extraction
- stage3_*: Clarification, query composition, presentation control
- stage4_retrieval_nodes: Retrieval and grounding
- stage5_generation_nodes: Generation and hallucination checking
- stage6_*: Action planning and answer formatting
- stage7_*: Side effects, memory, analytics logging
- util_*: Shared helpers (voice rules, links, code validation, …)

All node functions are re-exported through assistant/flows/conversation_nodes.py
for a stable public API.
"""

from __future__ import annotations

from assistant.flows.node_logic.stage0_session_management import initialize_conversation_state
from assistant.flows.node_logic.stage2_role_routing import classify_role_mode
from assistant.flows.node_logic.stage2_query_classification import classify_intent, classify_query
from assistant.flows.node_logic.stage2_entity_extraction import extract_entities
from assistant.flows.node_logic.stage3_clarification import assess_clarification_need, ask_clarifying_question
from assistant.flows.node_logic.stage3_query_composition import compose_query
from assistant.flows.node_logic.stage3_presentation_control import presentation_controller
from assistant.flows.node_logic.stage4_retrieval_nodes import (
    retrieve_chunks,
    validate_grounding,
    handle_grounding_gap,
)
from assistant.flows.node_logic.stage5_generation_nodes import (
    generate_draft,
    hallucination_check,
)
from assistant.flows.node_logic.stage6_formatting_nodes import format_answer
from assistant.flows.node_logic.stage7_logging_nodes import (
    log_and_notify,
    update_memory,
)
from assistant.flows.node_logic.stage6_action_planning import plan_actions
from assistant.flows.node_logic.stage7_action_execution import execute_actions
from assistant.flows.node_logic.util_code_validation import (
    is_valid_code_snippet,
    sanitize_generated_answer
)
from assistant.flows.node_logic.stage1_greetings import should_show_greeting, is_first_turn

__all__ = [
    "initialize_conversation_state",
    "classify_role_mode",
    "classify_intent",
    "classify_query",
    "extract_entities",
    "assess_clarification_need",
    "ask_clarifying_question",
    "compose_query",
    "presentation_controller",
    "retrieve_chunks",
    "validate_grounding",
    "handle_grounding_gap",
    "generate_draft",
    "hallucination_check",
    "format_answer",
    "log_and_notify",
    "update_memory",
    "plan_actions",
    "execute_actions",
    "is_valid_code_snippet",
    "sanitize_generated_answer",
    "should_show_greeting",
    "is_first_turn",
]
