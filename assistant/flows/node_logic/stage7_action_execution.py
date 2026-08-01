"""Action execution for conversation side effects.

Real side effects (Supabase writes, Twilio SMS, Resend email) are owned by
the capture state machines in assistant/flows/capture/ — the pipeline, not
the LLM, decides when they fire. What remains here is analytics bookkeeping
for planned actions that format_answer already rendered.
"""

import logging

from assistant.state.conversation_state import ConversationState

logger = logging.getLogger(__name__)


def execute_actions(state: ConversationState) -> ConversationState:
    """Record analytics for executed actions.

    Args:
        state: Conversation state with pending_actions list

    Returns:
        Updated conversation state
    """
    for action in state.get("pending_actions", []):
        if action.get("type") == "send_linkedin":
            state.setdefault("analytics_metadata", {})["linkedin_offer"] = True

    return state
