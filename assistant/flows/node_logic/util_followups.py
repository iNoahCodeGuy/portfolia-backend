"""Conversation-flow analysis helpers.

Historical note: this module used to hold the follow-up-chip subsystem
(CONVERSATION_ARCS, MAIN_PILLARS, _build_followups). Its output was never
part of the API response contract, so the whole subsystem was deleted.
What survives is the two helpers with live consumers:

- _analyze_conversation_flow: pattern detection used by compose_query
  (stage 3) to enrich the retrieval query on multi-turn progressions.
- _extract_current_topic_from_query: pillar detection used by
  format_answer (stage 6) to track explored_pillars in session_memory,
  which log_and_notify reports as projects_asked_about analytics.
"""

import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


def _analyze_conversation_flow(chat_history: List[Dict], session_memory: Dict) -> Dict:
    """Analyze conversation pattern to infer progression.

    Detects conversation patterns like:
    - orchestration → enterprise (Turn 3: orchestration, Turn 4: enterprise)
    - architecture → implementation (architectural discussion → code details)
    - general → specific (broad question → specific follow-up)

    Args:
        chat_history: List of message dicts with 'role' and 'content' keys
        session_memory: Dict with topics, entities, persona_hints, etc.

    Returns:
        Dict with:
        - pattern: Detected pattern name (or None)
        - topics: List of accumulated topics
        - has_progression: Boolean indicating if progression detected
    """
    patterns = []
    topics = session_memory.get("topics", []) if session_memory else []
    topics_text = " ".join(topics).lower() if topics else ""

    # Need at least 2 messages to detect patterns
    if not chat_history or len(chat_history) < 2:
        return {
            "pattern": None,
            "topics": topics,
            "has_progression": False
        }

    # Get last few messages for pattern analysis
    recent_messages = chat_history[-4:] if len(chat_history) > 4 else chat_history
    # Extract content from messages (support both dict format and LangGraph message objects)
    recent_contents = []
    for msg in recent_messages:
        if isinstance(msg, dict):
            content = msg.get("content", "")
        elif hasattr(msg, "content"):
            content = msg.content
        else:
            content = ""
        recent_contents.append(content.lower())
    recent_content = " ".join(recent_contents)

    # Detect pattern: orchestration → enterprise
    if "orchestration" in topics_text or "orchestration" in recent_content:
        enterprise_keywords = ["enterprise", "customer support", "adapt", "use case", "production", "scales"]
        enterprise_mentioned = False
        for msg in recent_messages[-2:]:
            if isinstance(msg, dict):
                content = msg.get("content", "").lower()
            elif hasattr(msg, "content"):
                content = msg.content.lower()
            else:
                content = ""
            if any(kw in content for kw in enterprise_keywords):
                enterprise_mentioned = True
                break
        if enterprise_mentioned:
            patterns.append("orchestration_to_enterprise")

    # Detect pattern: architecture → implementation
    if "architecture" in recent_content or "architecture" in topics_text:
        if any(kw in recent_content for kw in ["code", "implementation", "how is this built", "show me"]):
            patterns.append("architecture_to_implementation")

    # Detect pattern: general → specific
    if len(chat_history) >= 4:
        first_msg = chat_history[0]
        recent_msg = chat_history[-1]

        if isinstance(first_msg, dict):
            first_content = first_msg.get("content", "")
            first_role = first_msg.get("role", "") or first_msg.get("type", "")
        else:
            first_content = getattr(first_msg, "content", "")
            first_role = getattr(first_msg, "role", "") or getattr(first_msg, "type", "")
        first_query = first_content.lower() if first_role in ("user", "human") else ""

        if isinstance(recent_msg, dict):
            recent_msg_content = recent_msg.get("content", "")
            recent_role = recent_msg.get("role", "") or recent_msg.get("type", "")
        else:
            recent_msg_content = getattr(recent_msg, "content", "")
            recent_role = getattr(recent_msg, "role", "") or getattr(recent_msg, "type", "")
        recent_query = recent_msg_content.lower() if recent_role in ("user", "human") else ""

        # First query is general (short, simple), recent query is specific (longer)
        if first_query and recent_query:
            if len(first_query.split()) <= 5 and len(recent_query.split()) > 5:
                patterns.append("general_to_specific")

    return {
        "pattern": patterns[0] if patterns else None,
        "topics": topics,
        "has_progression": len(patterns) > 0
    }


def _extract_current_topic_from_query(query: str, role_mode: str = "explorer") -> Optional[str]:
    """Extract the pillar being discussed in the current query.

    Used by format_answer to mark the current pillar as explored in
    session_memory (feeds the projects_asked_about analytics field).

    Args:
        query: User's current query
        role_mode: User's role mode for context

    Returns:
        Pillar key if detected (noahs_background, orchestration, data_pipeline,
        tech_stack, enterprise, implementation, debugging), None otherwise
    """
    query_lower = query.lower()

    # Noah's background pillar keywords
    if any(kw in query_lower for kw in [
        "noah", "background", "career", "resume", "tesla", "experience",
        "skills", "certifications", "projects", "github", "linkedin",
        "who built", "about noah", "noah's"
    ]):
        return "noahs_background"

    # Orchestration pillar keywords
    if any(kw in query_lower for kw in [
        "orchestration", "nodes", "state management", "memory", "langgraph",
        "pipeline", "flow", "safeguards", "conversation flow", "state graph",
        "how do you think", "how does the pipeline"
    ]):
        return "orchestration"

    # Data pipeline pillar keywords (separate from tech_stack)
    if any(kw in query_lower for kw in [
        "data pipeline", "embedding", "embeddings", "vector", "pgvector",
        "data flow", "chunking", "analytics", "ingestion", "ingest",
        "knowledge base", "migration", "metrics", "logging", "tracking"
    ]):
        return "data_pipeline"

    # Tech stack pillar keywords (architecture, frontend, backend, observability)
    if any(kw in query_lower for kw in [
        "tech stack", "architecture", "frontend", "backend", "rag",
        "supabase", "observability", "langsmith", "full stack", "retrieval"
    ]):
        return "tech_stack"

    # Enterprise pillar keywords
    if any(kw in query_lower for kw in [
        "enterprise", "adapt", "customer support", "scaling", "production",
        "deployment", "cost", "internal docs", "sales enablement",
        "how would this scale", "enterprise use"
    ]):
        return "enterprise"

    # For software_developer role, check implementation-specific keywords
    if role_mode == "software_developer":
        if any(kw in query_lower for kw in ["code", "implementation", "show me the code"]):
            return "implementation"
        if any(kw in query_lower for kw in ["debug", "test", "error"]):
            return "debugging"

    return None
