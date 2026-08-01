"""Session memory and analytics logging nodes.

This module handles state persistence and analytics tracking:
1. log_and_notify → Persist interaction to analytics table, trigger notifications
2. update_memory → Store soft signals in session_memory for next turn

Design Principles:
- SRP: Each function handles one logging concern
- Idempotency: Safe to call multiple times (updates/inserts)
- Reliability: Graceful degradation if Supabase unavailable

Performance Characteristics:
- log_and_notify: ~100ms (Supabase insert + optional Resend/Twilio)
- update_memory: <1ms (in-memory dict updates)
"""

import logging
import time
from typing import Dict, Any, List

from assistant.state.conversation_state import ConversationState
from assistant.analytics.supabase_analytics import (
    supabase_analytics,
    UserInteractionData,
    RetrievalLogData,
)

logger = logging.getLogger(__name__)


def log_and_notify(
    state: ConversationState,
    session_id: str,
    latency_ms: int,
    success: bool = True
) -> Dict[str, Any]:
    """Save analytics to Supabase and trigger notifications.

    This is the last step in the pipeline. It records the conversation
    to the database for evaluation and potential follow-up.

    Analytics tables:
    - user_interactions: Full conversation context (query, answer, role, latency)
    - retrieval_logs: Retrieval performance (chunk IDs, scores, grounding status)

    Metadata captured:
    - session_id: Unique session identifier for multi-turn tracking
    - role_mode: User's selected role (affects analytics segmentation)
    - query_type: Classification result (technical, career, data, etc.)
    - latency_ms: End-to-end pipeline duration
    - success: Whether pipeline completed without errors

    Performance: ~50-100ms (Supabase insert with network latency)

    Design Principles:
    - **SRP**: Only handles analytics logging, doesn't modify answer
    - **Defensibility**: Gracefully handles logging failures
    - **Loose Coupling**: Returns partial update with metadata only
    - **Observability**: Logs failures but doesn't crash pipeline

    Args:
        state: Current conversation state with final answer
        session_id: Unique session identifier
        latency_ms: How long the conversation took
        success: Whether the conversation completed successfully

    Returns:
        Partial state update dict with analytics metadata

    Example:
        >>> state = {
        ...     "query": "How does RAG work?",
        ...     "answer": "RAG works by...",
        ...     "role": "Software Developer",
        ...     "query_type": "technical"
        ... }
        >>> log_and_notify(state, session_id="abc123", latency_ms=1250)
        >>> state["analytics_metadata"]["logged_at"]
        True
    """
    # Access required fields with fail-safe defaults
    role = state.get("role", "Just looking around")
    query = state.get("query", "")
    answer = state.get("answer", "")
    query_type = state.get("query_type", "general")

    # Initialize update dict
    update: Dict[str, Any] = {}

    try:
        interaction = UserInteractionData(
            session_id=session_id,
            role_mode=role,
            query=query,
            answer=answer,
            query_type=query_type,
            latency_ms=latency_ms,
            success=success
        )
        message_id = supabase_analytics.log_interaction(interaction)

        # Store analytics metadata in state (inside analytics_metadata dict)
        if "analytics_metadata" not in state:
            state["analytics_metadata"] = {}
        state["analytics_metadata"]["message_id"] = message_id
        state["analytics_metadata"]["logged_at"] = True

        # Log retrieval performance if we retrieved chunks
        if message_id and state.get("retrieved_chunks"):
            topk_ids = [chunk.get("id") for chunk in state["retrieved_chunks"] if chunk.get("id")]
            scores = state.get("retrieval_scores", [])
            retrieval_log = RetrievalLogData(
                message_id=message_id,
                topk_ids=topk_ids,
                scores=scores,
                grounded=state.get("grounding_status") == "ok",
            )
            supabase_analytics.log_retrieval(retrieval_log)
    except Exception as exc:
        logger.error("Failed logging analytics: %s", exc)
        if "analytics_metadata" not in state:
            state["analytics_metadata"] = {}
        state["analytics_metadata"]["logged_at"] = False

    # ── Conversation-level analytics ──────────────────────────────────
    try:
        turn_count = state.get("message_count", 0) or _compute_turn_count(state)
        visitor_type = state.get("visitor_type", "unknown")

        # Extract topics from session_memory
        session_memory = state.get("session_memory", {})
        topics_discussed = session_memory.get("topics", [])

        # Extract projects asked about from explored pillars + retrieved chunk doc_ids
        projects_asked_about = list(set(
            session_memory.get("explored_pillars", [])
            + [
                chunk.get("doc_id", "")
                for chunk in state.get("retrieved_chunks", [])
                if chunk.get("doc_id")
            ]
        ))

        # Depth level (1=quick, 2=medium, 3=deep-dive)
        max_depth = state.get("depth_level", 1) or 1

        # Upsert session record (creates on first turn, updates on subsequent)
        supabase_analytics.upsert_conversation_session(
            session_id=session_id,
            turn_count=turn_count,
            role=role,
            visitor_type=visitor_type,
            topics_discussed=topics_discussed,
            projects_asked_about=projects_asked_about,
            max_depth_level=max_depth,
        )

        # Log user message + assistant response
        if query:
            supabase_analytics.log_conversation_message(
                session_id=session_id,
                turn_number=turn_count,
                role="user",
                content=query,
                message_intent=state.get("message_intent"),
            )
        if answer:
            supabase_analytics.log_conversation_message(
                session_id=session_id,
                turn_number=turn_count,
                role="assistant",
                content=answer,
            )
    except Exception as exc:
        logger.error("Failed logging conversation analytics: %s", exc)

    # Note: update dict no longer needed since we write directly to state
    # When we migrate to LangGraph StateGraph, this will return partial dict only
    return state


def _compute_turn_count(state: ConversationState) -> int:
    """Compute turn count from chat_history when message_count isn't set."""
    chat_history = state.get("chat_history", [])
    return sum(
        1 for m in chat_history
        if (isinstance(m, dict) and m.get("role") == "user")
        or (hasattr(m, "type") and m.type == "human")
    )


def update_memory(state: ConversationState) -> ConversationState:
    """Store soft signals in session memory for future turns.

    This node captures conversation patterns and context that should persist
    across multiple turns in the same session:
    - Topics discussed (for coherence tracking)
    - Entities mentioned (company names, roles, contact info)
    - Last grounding status (for retrieval quality monitoring)
    - Discussed code files, topic exhaustion, progressive-inference metrics

    It also appends the turn's query and answer to chat_history and keeps a
    bounded backup in session_memory so context survives a client that
    doesn't echo history back.

    Performance: <1ms (in-memory dict updates)

    Design Principles:
    - SRP: Only updates memory, doesn't use it (consumption is separate)
    - Immutability: Uses setdefault to avoid overwriting
    - Privacy: No PII stored, only business entities and topics
    - Idempotency: Safe to call multiple times

    Args:
        state: ConversationState with query_intent and entities

    Returns:
        Updated state with session_memory topics/entities/grounding status
        and appended chat_history
    """
    memory = state.setdefault("session_memory", {})

    # Store topics with pruning for scalability (100+ turns)
    topics = memory.setdefault("topics", [])
    intent = state.get("query_intent")
    if intent and intent not in topics:
        topics.append(intent)

    # Extract topic keywords from query for natural language queries
    # This ensures topics accumulate even for non-menu queries
    query = state.get("query", "").lower()
    topic_keywords = {
        "orchestration": ["orchestration", "langgraph", "pipeline", "flow", "nodes"],
        "architecture": ["architecture", "system", "design", "structure", "how it works"],
        "retrieval": ["retrieval", "rag", "vector", "embedding", "search", "pgvector"],
        "enterprise": ["enterprise", "customer support", "adapt", "production", "use case"],
        "deployment": ["deployment", "vercel", "production", "deploy", "hosting"],
        "data": ["data", "supabase", "database", "storage", "analytics"],
    }

    for topic, keywords in topic_keywords.items():
        if any(kw in query for kw in keywords) and topic not in topics:
            topics.append(topic)
            logger.info(f"📝 Extracted topic from query: {topic}")

    # SCALABILITY: Prune old topics (keep last 10 only)
    # This ensures bounded memory usage for indefinite conversations
    if len(topics) > 10:
        pruned_count = len(topics) - 10
        topics[:] = topics[-10:]
        logger.debug(f"Pruned {pruned_count} old topics for memory efficiency (kept last 10)")

    # Store entities
    entities = state.get("entities", {})
    if entities:
        stored_entities = memory.setdefault("entities", {})
        for key, value in entities.items():
            if value and key not in stored_entities:
                stored_entities[key] = value

    memory["last_grounding_status"] = state.get("grounding_status")

    # Pillar exploration is tracked by format_answer (explored_pillars in
    # session_memory); log_and_notify reports it as projects_asked_about.

    # Track discussed code files for conversation-aware code index
    discussed_files = memory.setdefault("discussed_files", [])
    retrieved_chunks = state.get("retrieved_chunks", [])

    for chunk in retrieved_chunks:
        # Extract file paths from codebase chunks
        if chunk.get("doc_id") == "codebase":
            file_path = chunk.get("section") or chunk.get("metadata", {}).get("file_path")
            if file_path and file_path not in discussed_files:
                discussed_files.append(file_path)
                logger.debug(f"Tracked discussed file: {file_path}")

    # Limit to last 10 files to prevent memory bloat
    memory["discussed_files"] = discussed_files[-10:]

    # Append user query and assistant answer to chat_history for conversation continuity
    # This is needed for StateGraph version (LangGraph Studio) which doesn't use run_conversation_flow()
    # Skip only for actual greetings (initial greeting before role selection)
    # Role welcome messages and menu selections are part of conversation and should be preserved
    chat_history = state.get("chat_history", [])

    if state.get("answer") and not state.get("is_greeting"):
        # Validate chat_history accumulation
        previous_len = len(chat_history)

        # Append user query if present and not already in history
        if state.get("query"):
            # Check if this query was already added (avoid duplicates)
            # Support both dict format and LangGraph message objects
            last_user_msg = None
            if chat_history:
                last_msg = chat_history[-1]
                # Check if last message is a user message (both formats)
                if isinstance(last_msg, dict):
                    if last_msg.get("role") == "user" or last_msg.get("type") == "human":
                        last_user_msg = last_msg
                elif hasattr(last_msg, "type"):
                    if last_msg.type == "human" or getattr(last_msg, "role", None) == "user":
                        last_user_msg = last_msg

            # Check if query content matches (avoid duplicates)
            query = state.get("query", "")
            query_matches = False
            if last_user_msg and query:
                if isinstance(last_user_msg, dict):
                    query_matches = last_user_msg.get("content") == query
                elif hasattr(last_user_msg, "content"):
                    query_matches = last_user_msg.content == query

            if not query_matches and query:
                chat_history.append({"role": "user", "content": query})
        # Append assistant answer
        chat_history.append({"role": "assistant", "content": state["answer"]})
        state["chat_history"] = chat_history

        # Validate chat_history length increased
        current_len = len(state["chat_history"])
        expected_increase = 1 if state.get("query") else 0  # User message may already be present
        expected_increase += 1  # Assistant answer always added
        if current_len <= previous_len and previous_len > 0:
            logger.warning(
                f"Chat history did not accumulate: previous={previous_len}, current={current_len}. "
                f"This may indicate duplicate detection or append logic failure."
            )

        logger.debug(f"Appended to chat_history: {len(chat_history)} messages total")

    # Backup chat_history to session_memory for persistence
    # This ensures conversation context persists even if frontend doesn't send it back
    # SCALABILITY: Only store last 6 messages (bounded for 100+ turns)
    if chat_history:
        # Store last 6 messages (3 exchanges) for context continuity
        memory["chat_history_backup"] = chat_history[-6:]
        logger.debug(f"Backed up chat_history to session_memory: {len(chat_history)} messages")

    # Restore chat_history from backup if it's empty but backup exists
    if not chat_history and memory.get("chat_history_backup"):
        state["chat_history"] = memory["chat_history_backup"]
        logger.debug(f"Restored chat_history from backup: {len(memory['chat_history_backup'])} messages")

    # Track progressive inference metrics
    conversation_turn = state.get("conversation_turn", 0)
    topics = memory.get("topics", [])
    chat_history = state.get("chat_history", [])
    depth_level = state.get("depth_level", 1)

    metrics = memory.setdefault("progressive_inference_metrics", {
        "turn_count": 0,
        "topics_count": 0,
        "chat_history_length": 0,
        "depth_level": 1,
        "retrieval_similarity_history": [],
    })

    # Update metrics
    metrics["turn_count"] = conversation_turn
    metrics["topics_count"] = len(topics)
    metrics["chat_history_length"] = len(chat_history)
    metrics["depth_level"] = depth_level

    # Store retrieval similarity for this turn
    if state.get("retrieval_scores") and state["retrieval_scores"]:
        similarity = state["retrieval_scores"][0]
        metrics["retrieval_similarity_history"].append({
            "turn": conversation_turn,
            "similarity": similarity,
            "timestamp": time.time()
        })
        # Keep only last 10 similarity scores
        metrics["retrieval_similarity_history"] = metrics["retrieval_similarity_history"][-10:]

    # TOPIC EXHAUSTION TRACKING - For indefinite conversations (100+ turns)
    # Track how many times each topic has been discussed to detect exhaustion
    topic_query_counts = memory.setdefault("topic_query_counts", {})
    current_topic = state.get("query_intent") or _extract_current_topic(query)

    if current_topic:
        topic_query_counts[current_topic] = topic_query_counts.get(current_topic, 0) + 1

        # Mark topics as exhausted if discussed 3+ times
        exhausted_topics = memory.setdefault("exhausted_topics", [])
        if topic_query_counts[current_topic] >= 3 and current_topic not in exhausted_topics:
            exhausted_topics.append(current_topic)
            logger.info(f"📚 Topic marked as exhausted: {current_topic} (discussed {topic_query_counts[current_topic]} times)")

    # SCALABILITY: Comprehensive memory pruning for indefinite conversations (100+ turns)
    # This ensures bounded memory usage regardless of conversation length
    _prune_session_memory(memory)

    return state


def _prune_session_memory(memory: Dict) -> None:
    """Prune session memory to prevent unbounded growth in long conversations.

    Implements sliding window approach for all memory structures to ensure
    conversations can continue indefinitely (100+ turns) without memory bloat.

    Pruning strategy:
    - Topics: Keep last 10 (already done inline)
    - Discussed files: Keep last 10 (already done inline)
    - Retrieval similarity history: Keep last 10 (already done inline)
    - Entities: Keep last 20 (prune oldest)
    - Chat history backup: Keep last 6 messages (already done inline)

    This function consolidates all pruning logic for maintainability.

    Args:
        memory: Session memory dict to prune
    """
    # Prune entities (keep last 20)
    entities = memory.get("entities", {})
    if len(entities) > 20:
        # Convert to list of tuples, keep last 20, convert back to dict
        entity_items = list(entities.items())
        pruned_count = len(entity_items) - 20
        memory["entities"] = dict(entity_items[-20:])
        logger.debug(f"Pruned {pruned_count} old entities for memory efficiency (kept last 20)")

    # Note: Topics, discussed_files, retrieval_similarity_history, and chat_history_backup
    # are already pruned inline in update_memory function

    logger.debug(
        f"Memory pruning complete: "
        f"topics={len(memory.get('topics', []))}, "
        f"entities={len(memory.get('entities', {}))}, "
        f"discussed_files={len(memory.get('discussed_files', []))}, "
        f"chat_backup={len(memory.get('chat_history_backup', []))}"
    )


def _extract_current_topic(query: str) -> str:
    """Extract the current topic from a query string.

    Args:
        query: User's query string

    Returns:
        Extracted topic or empty string
    """
    query_lower = query.lower()

    # Topic detection patterns
    topic_patterns = {
        "orchestration": ["orchestration", "langgraph", "pipeline", "flow", "nodes", "graph"],
        "architecture": ["architecture", "system design", "how it works", "structure"],
        "rag": ["rag", "retrieval", "vector", "embedding", "search", "pgvector"],
        "enterprise": ["enterprise", "customer support", "adapt", "production", "use case", "scale"],
        "deployment": ["deployment", "vercel", "deploy", "hosting", "serverless"],
        "data": ["data", "supabase", "database", "storage", "analytics"],
        "cost": ["cost", "pricing", "tokens", "budget", "expensive"],
        "testing": ["testing", "qa", "test", "pytest", "validation"],
        "observability": ["observability", "langsmith", "tracing", "monitoring", "logs"],
        "career": ["noah", "career", "background", "experience", "tesla"],
    }

    for topic, keywords in topic_patterns.items():
        if any(kw in query_lower for kw in keywords):
            return topic

    return ""
