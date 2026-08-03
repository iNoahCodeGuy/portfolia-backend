"""Quality validation for answer relevance, novelty, and conversation guidance.

This module provides quality gates to ensure:
1. Answers are relevant to the query (key term overlap)
2. Answers are not repetitive (novelty check)
3. Conversations are guided naturally (progression patterns)

Scalability features for indefinite conversations (100+ turns):
- Novelty check: Only compares with last 4 responses (not entire history)
- Conversation flow: Only analyzes last 6 messages (3 exchanges)
- Topic tracking: Uses sliding window (last 10 topics)
- All checks are O(1) or O(recent_history), not O(full_history)

Design Principles:
- SRP: Each function handles one quality concern
- Defensibility: Graceful degradation on edge cases
- Observability: Logs quality issues for debugging
- Scalability: Bounded memory usage regardless of conversation length
"""

import logging
import re
from typing import Dict, Any, List, Set

from assistant.state.conversation_state import ConversationState

logger = logging.getLogger(__name__)


def detect_conversation_phase(state: ConversationState) -> ConversationState:
    """Determine conversation phase based on turn count and topic accumulation.

    Phases help guide conversation progression and influence followup suggestions:
    - discovery: Turns 1-3, user is exploring/getting oriented
    - exploration: Turns 4-8, user diving into specific areas
    - synthesis: Turns 8+ with 4+ topics, ready for connections
    - extended: Turns 15+, long-running conversation

    Args:
        state: ConversationState with conversation_turn and session_memory

    Returns:
        Updated state with conversation_phase set

    Example:
        >>> state = {"conversation_turn": 5, "session_memory": {"topics": ["orchestration", "architecture"]}}
        >>> detect_conversation_phase(state)
        >>> state.get("conversation_phase")
        "exploration"
    """
    conversation_turn = state.get("conversation_turn", 0)
    session_memory = state.get("session_memory", {})
    topics = session_memory.get("topics", [])

    # Determine phase based on turn count and topic accumulation
    if conversation_turn >= 15:
        phase = "extended"
    elif conversation_turn >= 8 and len(topics) >= 4:
        phase = "synthesis"
    elif conversation_turn >= 4:
        phase = "exploration"
    else:
        phase = "discovery"

    state["conversation_phase"] = phase
    logger.debug(f"Conversation phase: {phase} (turn={conversation_turn}, topics={len(topics)})")

    return state
