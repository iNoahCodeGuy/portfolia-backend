"""Functional orchestrator for the 22-node conversation pipeline.

The runtime pipeline is a plain function loop (`state = node(state)` with
partial-dict merging), LangGraph-style in structure but with no graph engine
in the hot path. The order below is documentation; the module-level PIPELINE
constant is the single source of truth for node order, count, and names:

Stage 0 — initialization
 1. initialize_conversation_state → defaults + clear volatile per-turn fields

Stage 1 — first contact
 2. prompt_for_role_selection → first-turn menu prompt
 3. handle_greeting → deterministic hello handling, no LLM cost

Stage 1.5 — intent routing (classify before you retrieve)
 4. classify_message_intent → Claude Haiku intent + capture/crush FSM steps
 5. handle_non_knowledge_intent → answers greeting/small-talk/off-topic/crush

Stage 2 — understanding
 6. classify_role_mode → welcome-message routing (universal pipeline after)
 7. classify_intent → query type + topic focus (regex/keywords, no LLM)
 8. detect_conversation_phase → discovery/exploration/synthesis/extended
 9. extract_entities → company, role, timeline, contact hints

Stage 3 — query preparation
10. assess_clarification_need → flag vague queries
11. ask_clarifying_question → short-circuit with a question when too vague
12. presentation_controller → depth level + display toggles
13. compose_query → retrieval-ready prompt

Stage 4 — retrieval
14. retrieve_chunks → pgvector search (permissive 0.30 floor) + MMR
15. validate_grounding → similarity threshold gate before generation
16. handle_grounding_gap → self-knowledge injection or graceful degradation

Stage 5 — generation
17. generate_draft → Claude Sonnet 4.5 generation (+ verbatim-copy detection)
18. hallucination_check → deterministic claim verification vs sources
    (HALLUCINATION_GATE=log|enforce|off)

Stage 6 — enrichment
19. plan_actions → queue side effects + hiring-signal detection
20. format_answer → voice enforcement, followups, link throttling

Stage 7 — finalization
21. execute_actions → fire queued side effects (Supabase/Twilio/Resend)
22. update_memory → session memory + affinity tracking + pruning

Post-loop (always runs, even on short-circuit):
    log_and_notify → Supabase analytics + latency metadata

Memory is bounded for long conversations: quality checks use sliding
windows, and pruning caps topics (10), entities (20), and chat backup (6).

Latency is dominated by the LLM calls (Haiku classification, then Sonnet
generation for knowledge queries); everything else is in-memory or a single
pgvector RPC. Real per-stage timings are visible in LangSmith traces.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Callable, Optional, Sequence

from assistant.flows.node_logic.util_discovery_hooks import (
    _maybe_append_discovery_question,
)

logger = logging.getLogger(__name__)

from assistant.core.rag_engine import RagEngine
from assistant.state.conversation_state import ConversationState
from assistant.state.messages import USER, iter_messages
from assistant.flows.node_logic.util_voice import _strip_em_dashes
from assistant.flows.conversation_nodes import (
    initialize_conversation_state,
    prompt_for_role_selection,
    handle_greeting,
    classify_message_intent,  # NEW: Intent router before RAG
    handle_non_knowledge_intent,  # NEW: Handler for non-RAG intents
    classify_role_mode,
    classify_intent,
    presentation_controller,  # Merged depth_controller + display_controller
    extract_entities,
    assess_clarification_need,
    ask_clarifying_question,
    compose_query,
    retrieve_chunks,  # Now includes re_rank_and_dedup logic
    validate_grounding,
    handle_grounding_gap,
    generate_draft,
    hallucination_check,
    plan_actions,  # Now includes hiring detection logic
    format_answer,  # Now includes followup generation
    execute_actions,
    update_memory,  # Now includes affinity tracking
    log_and_notify,
)

from assistant.flows.node_logic.stage5_quality_validation import (
    detect_conversation_phase,
)


Node = Callable[[ConversationState], ConversationState]


# ═══════════════════════════════════════════════════════════════════════════
# The pipeline, as data. Single source of truth for node order, count, and
# names — the self-report module and the truth guards read this constant, so
# visitor-facing "N nodes" claims can be derived instead of hardcoded.
# Stage-by-stage commentary lives in the module docstring above.
# The post-loop log_and_notify node runs after the loop and is NOT part of
# the advertised count.
# ═══════════════════════════════════════════════════════════════════════════
PIPELINE: tuple[Node, ...] = (
    # Stage 0 — initialization
    initialize_conversation_state,
    # Stage 1 — first contact
    prompt_for_role_selection,
    handle_greeting,
    # Stage 1.5 — intent routing
    classify_message_intent,
    handle_non_knowledge_intent,
    # Stage 2 — understanding
    classify_role_mode,
    classify_intent,
    detect_conversation_phase,
    extract_entities,
    # Stage 3 — query preparation
    assess_clarification_need,
    ask_clarifying_question,
    presentation_controller,
    compose_query,
    # Stage 4 — retrieval
    retrieve_chunks,
    validate_grounding,
    handle_grounding_gap,
    # Stage 5 — generation
    generate_draft,
    hallucination_check,
    # Stage 6 — enrichment
    plan_actions,
    format_answer,
    # Stage 7 — finalization
    execute_actions,
    update_memory,
)

# Nodes that take the RagEngine as a second argument. Membership is checked
# by identity in the run loop, so a custom `nodes` sequence containing these
# same functions gets the engine too; sequences of other callables don't.
_RAG_ENGINE_NODES = frozenset(
    {handle_greeting, handle_non_knowledge_intent, retrieve_chunks,
     generate_draft, format_answer}
)

PIPELINE_NODE_NAMES: tuple[str, ...] = tuple(n.__name__ for n in PIPELINE)


def _last_message_is(chat_history: list, role: str, content: str) -> bool:
    """Whether the newest message has this role and exactly this content."""
    messages = list(iter_messages(chat_history))
    return bool(messages) and messages[-1] == (role, content)


def _finalize_answer(state: ConversationState) -> None:
    """Apply every remaining answer transform, in order.

    Runs for both the full-pipeline and short-circuit paths, so a crush
    form and a generated answer get the same treatment.
    """
    answer = state.get("answer") or ""
    if answer:
        # Guard against the LLM emitting its own "Sources: 1. ..." trailer
        # (prompt-driven; nothing in the pipeline appends citations).
        state["answer"] = re.sub(
            r"\n*Sources:\s*[\d].*$", "", answer, flags=re.DOTALL
        ).rstrip()

    # Discovery question / reach-out offer.
    _maybe_append_discovery_question(state)

    # Voice gate, last: em-dashes must not reach the user no matter which
    # branch produced the answer or what the hook appended.
    final_answer = state.get("answer") or ""
    if final_answer:
        state["answer"] = _strip_em_dashes(final_answer)


def _append_turn_to_history(state: ConversationState) -> None:
    """Record this turn's query and final answer in chat_history.

    The single place the pipeline writes conversation history. Skipped for
    greetings, which precede the conversation proper.
    """
    answer = state.get("answer")
    if not answer or state.get("is_greeting"):
        return

    chat_history = state.setdefault("chat_history", [])
    query = state.get("query", "")
    # Callers may send history that already includes the current query.
    already_present = bool(query) and _last_message_is(chat_history, USER, query)
    if query and not already_present:
        chat_history.append({"role": "user", "content": query})
    chat_history.append({"role": "assistant", "content": answer})

    # Bounded backup so context survives a client that doesn't echo history.
    memory = state.setdefault("session_memory", {})
    memory["chat_history_backup"] = chat_history[-6:]


def run_conversation_flow(
    state: ConversationState,
    rag_engine: RagEngine,
    session_id: str,
    nodes: Optional[Sequence[Callable[[ConversationState], ConversationState]]] = None
) -> ConversationState:
    """Orchestrate the functional pipeline for conversation processing.

    Design Pattern: functional pipeline. Each node receives the full state
    and returns a partial update that the loop merges via state.update().

    Args:
        state: Initial conversation state (requires role, query, session_id)
        rag_engine: RAG engine instance for retrieval & generation
        session_id: Unique session identifier for analytics logging
        nodes: Optional custom node sequence (for testing/customization)

    Returns:
        Updated ConversationState with:
        - answer: Generated response (str)
        - retrieved_chunks: Context used for generation (list)
        - analytics_metadata: Latency, tokens, retrieval stats (dict)
        - pending_actions: Actions taken (list)

    Raises:
        None - errors are handled gracefully; services that fail return None
        and the conversation continues with degraded functionality.

    Example:
        >>> state = ConversationState(role="Software Developer", query="How does RAG work?")
        >>> result = run_conversation_flow(state, rag_engine, session_id="demo123")
        >>> print(result["answer"])  # Grounded explanation from KB
        >>> print(len(result["retrieved_chunks"]))  # Should be 1-4 chunks
    """
    pipeline = nodes or PIPELINE

    start = time.time()
    for node in pipeline:
        if node in _RAG_ENGINE_NODES:
            result = node(state, rag_engine)
        else:
            result = node(state)
        # Some nodes return partial update dicts (designed for LangGraph StateGraph merging).
        # The functional pipeline needs to merge these into the full state.
        if result is not state and isinstance(result, dict):
            state.update(result)
        else:
            state = result
        # Short-circuit conditions: greeting, pipeline halt, or skip_rag (non-knowledge intent)
        if state.get("pipeline_halt") or state.get("is_greeting"):
            break

    # ── Finalize the answer, THEN record the turn ──────────────────────
    # Order matters and is the whole point: every mutation of the answer
    # happens before it is written to chat_history. Appending first (which
    # update_memory used to do) meant each later edit needed its own
    # "walk backwards and rewrite the last assistant message" pass.
    _finalize_answer(state)
    _append_turn_to_history(state)

    elapsed_ms = int((time.time() - start) * 1000)
    state = log_and_notify(state, session_id=session_id, latency_ms=elapsed_ms)
    return state
