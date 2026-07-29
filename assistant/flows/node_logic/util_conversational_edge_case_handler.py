"""Generate conversational responses for edge cases.

Uses LLM to create warm, inference-rich responses (not templates).
Follows same pattern as off-topic handling - turns edge cases into
teaching moments with natural, helpful responses.
"""

import logging
from typing import Dict, Any

from assistant.core.langchain_compat import message_text
from assistant.state.conversation_state import ConversationState

logger = logging.getLogger(__name__)


def generate_edge_case_response(state: ConversationState) -> str:
    """Generate conversational response for detected edge case.

    Uses LLM to create natural, inference-rich responses that:
    1. Acknowledge the edge case naturally
    2. Show understanding of what user might need
    3. Subtly redirect or help
    4. Offer meta-teaching (for technical users)

    Args:
        state: Conversation state with edge_case_type and query

    Returns:
        Conversational response string
    """
    edge_case_type = state.get("edge_case_type")
    query = state.get("query", "")
    role_mode = state.get("role_mode", "explorer")
    chat_history = state.get("chat_history", [])

    is_technical = role_mode in ["software_developer", "hiring_manager_technical"]

    # Build context-aware prompt
    prompt = _build_edge_case_prompt(edge_case_type, query, role_mode, chat_history, is_technical, state)

    # If prompt is None, skip edge case handling (query is actually on-topic)
    if prompt is None:
        logger.info("Skipping edge case handling - query is actually on-topic")
        return ""  # Return empty string to signal no edge case response needed

    # Only the LLM round trip is guarded: an unreachable API is an expected
    # failure worth degrading for, a bug in our own code is not. Unwrapping
    # below sits outside the guard so it surfaces instead of silently
    # serving a template (that's how this path stayed dark for months).
    try:
        from assistant.core.rag_factory import RagEngineFactory
        factory = RagEngineFactory()
        llm, llm_degraded = factory.create_llm()
        if llm_degraded:
            # The degraded stand-in echoes the prompt's tail — internal prompt
            # text must never reach a visitor. Template instead.
            logger.warning("Edge case LLM degraded (init failed), using template")
            return _get_fallback_response(edge_case_type, is_technical)
        try:
            raw = llm.invoke(prompt, temperature=0.7)  # Slightly higher temp for naturalness
        except TypeError:
            # Some LLM interfaces don't accept temperature in invoke()
            raw = llm.invoke(prompt)
    except Exception as e:
        logger.warning(f"Edge case LLM call failed, using template: {e}", exc_info=True)
        return _get_fallback_response(edge_case_type, is_technical)

    response = message_text(raw)
    if not response:
        logger.warning("Edge case LLM returned an empty response, using template")
        return _get_fallback_response(edge_case_type, is_technical)
    return response


def _build_edge_case_prompt(
    edge_case_type: str,
    query: str,
    role_mode: str,
    chat_history: list,
    is_technical: bool,
    state: ConversationState
) -> str:
    """Build LLM prompt for edge case response.

    Args:
        edge_case_type: Type of edge case detected
        query: User's query
        role_mode: User's role mode
        chat_history: Conversation history
        is_technical: Whether user is technical
        state: Full conversation state for context

    Returns:
        Formatted prompt string for LLM, or None if edge case should be skipped
    """

    # CHECK: Is this actually an enterprise adaptation query? (on-topic, not edge case)
    if edge_case_type == "off_topic":
        query_lower = query.lower()
        enterprise_adaptation_terms = [
            "adapt", "adapts", "adaptation", "customer support", "enterprise",
            "use case", "scales to", "applies to", "works for", "chatbot",
            "internal docs", "sales enablement"
        ]

        if any(term in query_lower for term in enterprise_adaptation_terms):
            # This is actually ON-TOPIC (enterprise adaptation) - don't treat as edge case
            logger.info(f"Query flagged as off_topic but contains enterprise adaptation terms - skipping edge case handling")
            return None  # Signal to skip edge case handling

    # Base prompt structure.
    # This path has no retrieved context, so the prompt has to carry both the
    # facts and the voice itself. Left underspecified, the model invented a
    # financial-advisor persona off the word "portfolio" and gave Noah a job
    # title he doesn't have. handle_grounding_gap halts the pipeline before
    # stage6, so nothing downstream cleans this up either: what the prompt
    # produces is what the visitor reads.
    # Node count is derived, never written down (ADR-0002). Runtime import:
    # conversation_flow imports stage4, which imports this module.
    from assistant.flows.conversation_flow import PIPELINE_NODE_NAMES
    node_count = len(PIPELINE_NODE_NAMES)

    base_prompt = """You are Portfolia, the AI assistant built into Noah de la Calzada's software engineering portfolio. A visitor just said: "{query}"

{edge_case_description}

WHAT YOU CAN TALK ABOUT: Noah's career background, the technical projects he's built, how you were built (a {node_count}-node RAG pipeline: intent classification, pgvector semantic search, grounding validation), and how the data pipeline behind you works. "Portfolio" here means Noah's engineering work. It has nothing to do with investments, finance, or financial planning.

CRITICAL: You have no retrieved knowledge this turn. State no specific fact about Noah beyond the line above. Do not invent his job title, employer, projects, or history. Name a topic you can cover instead.

VOICE: Dry, direct, understated. You're not performing enthusiasm.
- No exclamation points. None.
- No emoji.
- Never open by reacting to the visitor's message: no "Great question", "I'd love to", "I'd be happy to", "I appreciate the", "Ha", "Ooh", "Whoa".
- Cut the warm filler. Say the thing and stop.
- Understatement over emphasis. State opinions as facts, without hedging.
- Admit a limit plainly. Don't apologize for it.

FORMAT: 2-3 sentences, first person, flowing prose. No bold, no bullet points, no numbered lists, no headers. Never use a dash as punctuation, no em dashes and no hyphens between clauses; use a comma, period, or semicolon.

{meta_teaching_offer}

Write the response now. Output the response only, nothing else."""

    # Edge case specific descriptions
    edge_case_descriptions = {
        "off_topic": f"""This question is completely unrelated to what you can help with (Noah's background, technical projects, career experience, or how you're built).

Redirect the user naturally. Do NOT use bold text, bullet points, or numbered lists. Write in flowing conversational prose. Mention a few things you can talk about — like Noah's background, his projects, your own architecture, or how the data pipeline works — and ask what sounds interesting. Keep it to 2-3 sentences max.""",

        "empty_query": """User sent an empty or whitespace-only query.""",

        "reformulation_loop": """User has asked essentially the same question more than once. They might be frustrated or unclear about what they want.""",

        "conversation_loop": """You and the user seem to be going in circles. The conversation isn't progressing.""",

        "ambiguous_pronouns": f"""This query contains ambiguous pronouns ({state.get('pronouns', [])}) that you can't resolve from context. You need to ask for clarification about what specifically they're referring to.""",

        "intent_drift": f"""User was discussing {state.get('previous_topic', 'one topic')} but now asking about {state.get('current_topic', 'another topic')}. This is a topic shift.""",

        "rapid_fire": """User sent multiple queries very quickly. They might be testing the system or impatient.""",

        "negative_query": """User asked a negative question (what can't Noah do, weaknesses, limitations, etc.). Retrieval couldn't ground an answer this turn, so you cannot give the specific honest answer. Say that plainly. Do not substitute praise, do not pivot to strengths, and do not pretend the question is off limits — weakness questions are ones you normally answer straight. Offer an adjacent topic you can cover.""",

        "meta_question": """User asked a meta-question about how you work or why you said something. Treat it as a teaching moment, not a deflection.""",

        "emoji_only": """User sent only emojis without any text.""",

        "very_long_query": f"""User sent a very long query ({state.get('query_length', 0)} characters). This might be multiple questions combined, or they might need help breaking it down.""",

        "nonsensical_query": """User sent a query that appears to be gibberish, random characters, or obvious testing (like "asdf", "test", etc.). They might be testing the system or accidentally sent something.""",

        "hypothetical_query": """User asked a hypothetical question (e.g., "what if Noah worked at Google?"). Your knowledge base focuses on actual facts and experience, not hypothetical scenarios.""",

        "temporal_confusion": """User asked about current status (using words like "now", "currently", "recently"). Your knowledge base might have information that's not up-to-date, so you should acknowledge this.""",

        "contradictory_information": """User made a statement that contradicts information in your knowledge base. You should acknowledge the discrepancy and clarify what you have in your knowledge base."""
    }

    edge_case_description = edge_case_descriptions.get(edge_case_type, "An edge case was detected.")

    # Meta-teaching offer for technical users
    meta_teaching_offer = ""
    if is_technical:
        if edge_case_type == "off_topic":
            meta_teaching_offer = """By the way, since you're asking about something outside my scope: want me to explain how I detected that? It's a working example of how production AI systems handle off-topic queries."""
        elif edge_case_type == "meta_question":
            # Meta-questions are already about the system, so no need for additional offer
            meta_teaching_offer = ""
        else:
            meta_teaching_offer = f"""By the way, want me to explain how I detected this {edge_case_type.replace('_', ' ')} case? It's a working example of production AI systems handling edge cases gracefully."""

    return base_prompt.format(
        query=query,
        node_count=node_count,
        edge_case_description=edge_case_description,
        meta_teaching_offer=meta_teaching_offer
    )


def handle_reformulation_loop(state: ConversationState) -> ConversationState:
    """Generate clarification response when user repeats same query.

    Uses conversational style (not teaching) to help user clarify what they need.

    CRITICAL: If no relevant previous answer exists, skip reformulation handling
    and let normal generation proceed.

    ALSO: If we're already in a reformulation response (draft contains "I notice you've asked"),
    don't double-trigger - this prevents recursive self-reference.

    Args:
        state: Conversation state with query, chat_history, edge_case_type="reformulation_loop"

    Returns:
        Updated state with answer and draft_answer set to clarification response,
        OR state with edge_case_handled=False if no relevant previous answer exists
    """
    query = state.get("query", "")
    chat_history = state.get("chat_history", [])

    # PREVENT RECURSION: Check if we're already in a reformulation response
    # draft_answer may be None (e.g., after pipeline_halt clears it), so coerce to string
    draft = state.get("draft_answer") or ""
    if "I notice you've asked" in draft or "I already provided" in draft:
        # Don't double-trigger reformulation - this causes recursive self-reference
        logger.info("Already in reformulation response - preventing recursive trigger")
        state["edge_case_handled"] = False
        return state

    # SPECIAL CASE: Action requests (resume, linkedin, github)
    # For repeated action requests, always acknowledge - don't let high retrieval skip it
    query_type = state.get("query_type", "")
    if query_type == "action_request":
        logger.info("Repeated action request detected - acknowledging instead of re-providing")
        response = "I already provided those resources above. Is there something specific you're looking for, or would you like Noah to reach out directly?"
        state["answer"] = response
        state["draft_answer"] = response
        state["edge_case_handled"] = True
        return state

    # CHECK RETRIEVAL QUALITY: If we have high-quality retrieved content,
    # use it to answer instead of showing a generic clarification prompt.
    # This fixes the bug where relevant content (e.g., "Enterprise Adaptation Guide"
    # with 0.847 similarity) was ignored in favor of a clarification prompt.
    retrieval_scores = state.get("retrieval_scores", [])
    if retrieval_scores and max(retrieval_scores) >= 0.75:
        logger.info(f"High-quality retrieval found (max similarity: {max(retrieval_scores):.3f}) - "
                   "skipping reformulation handling to use retrieved content")
        state["edge_case_handled"] = False
        # Clear the edge case so generate_draft proceeds with normal generation
        session_memory = state.get("session_memory", {})
        if session_memory.get("last_edge_case") == "reformulation_loop":
            session_memory["last_edge_case"] = None
        return state

    # Find the previous answer to this topic
    previous_answer_summary, found_relevant = _extract_previous_answer_summary(chat_history, query)

    # If no relevant previous answer exists, don't handle as reformulation
    if not found_relevant:
        logger.info("No relevant previous answer found - skipping reformulation handling")
        state["edge_case_handled"] = False
        # Clear the edge case from session_memory so generate_draft doesn't trigger again
        session_memory = state.get("session_memory", {})
        if session_memory.get("last_edge_case") == "reformulation_loop":
            session_memory["last_edge_case"] = None
        return state

    # Use conversational style (not teaching) for clarification
    response = f"""I notice you've asked about this topic a few times. Let me clarify:

**What I explained earlier:**
{previous_answer_summary}

**What might need clarification:**
1. Want more specific code examples?
2. Need clarification on a particular aspect?
3. Should I compare to other use cases?
4. Want me to explain it differently?

Which would be most helpful?"""

    state["answer"] = response
    state["draft_answer"] = response
    state["edge_case_handled"] = True
    return state


def _extract_previous_answer_summary(chat_history: list, query: str) -> tuple:
    """Extract summary of previous answer that actually addressed the query topic.

    CRITICAL: Must find an answer that actually addressed the topic,
    not just the most recent assistant message.

    ALSO: Skip reformulation responses ("I notice you've asked...") - these are
    not real answers and would cause recursive self-reference if quoted.

    Args:
        chat_history: Conversation history
        query: Current query

    Returns:
        Tuple of (summary_text, found_relevant_answer)
        - summary_text: Summary of previous answer (first 200 chars) or fallback message
        - found_relevant_answer: True if we found an answer that addressed the topic
    """
    import re

    # Extract key topic words from the query (excluding stop words)
    stop_words = {"the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
                  "have", "has", "had", "do", "does", "did", "will", "would", "could",
                  "should", "may", "might", "can", "what", "how", "why", "when", "where",
                  "who", "to", "for", "of", "in", "on", "at", "see", "me", "tell", "about",
                  "explain", "you", "please", "i", "want", "need", "know", "it", "this",
                  "that", "program", "programs", "be"}

    # Remove punctuation before extracting words
    query_normalized = re.sub(r'[^\w\s]', '', query.lower())
    query_words = set(query_normalized.split()) - stop_words

    # Search backwards for an answer that contains query topic words
    for msg in reversed(chat_history):
        if isinstance(msg, dict):
            content = msg.get("content", "")
            msg_type = msg.get("type", "") or msg.get("role", "")
        else:
            content = getattr(msg, "content", "") if hasattr(msg, "content") else ""
            msg_type = getattr(msg, "type", "") or getattr(msg, "role", "")

        if msg_type in ("ai", "assistant") and content:
            # CRITICAL: Skip reformulation responses - they're not real answers
            # This prevents recursive self-reference in answers
            if "I notice you've asked" in content:
                logger.debug("Skipping reformulation response when extracting previous answer")
                continue

            # Skip very short responses (likely greetings or acknowledgments)
            if len(content) < 100:
                continue

            content_lower = content.lower()
            # Check if this answer contains query topic words
            matching_words = sum(1 for word in query_words if word in content_lower)
            if matching_words >= 2:  # At least 2 topic words must match
                summary = content[:200] + "..." if len(content) > 200 else content
                return (summary, True)

    # No relevant previous answer found
    return ("I haven't fully addressed this topic yet. Let me explain:", False)


# Templates used when the LLM round trip fails. Still conversational, not
# error messages, and written to the same voice spec as the generated path
# (dry, no emoji, no exclamation reactions) because a visitor can't tell
# which one they got.
_FALLBACK_RESPONSES = {
    "off_topic": (
        "That's a bit outside my wheelhouse, but I've got plenty to talk about. "
        "I can walk you through Noah's background and career path, his technical projects, "
        "how my own pipeline works under the hood, or the data architecture powering all of this. "
        "What sounds interesting?"
    ),

    "empty_query": "Nothing came through. Ask me something about Noah's work or about how I'm built.",

    "reformulation_loop": (
        "We've circled this a few times, so let me try a different angle. "
        "I can cover the pipeline architecture, Noah's projects, or his career background."
    ),

    "conversation_loop": (
        "We're going in circles. Point me somewhere new: the retrieval layer, "
        "the projects, or Noah's background."
    ),

    "ambiguous_pronouns": (
        "I can't tell what you're referring to. Name the project or the part of "
        "the system you mean and I'll go from there."
    ),

    "intent_drift": (
        "Topic shift noted. I can follow this thread, or go back to where we were. "
        "Your call."
    ),

    "rapid_fire": (
        "That's several questions at once. Pick the one that matters most "
        "and I'll answer it properly."
    ),

    "negative_query": (
        "Fair question, and I don't have the material in front of me to "
        "answer it honestly right now. Ask about what he's built and judge "
        "the gaps yourself."
    ),

    "meta_question": (
        "That I can open up. Retrieval, intent classification, or the "
        "generation layer, pick one."
    ),

    "emoji_only": "Emojis alone don't give me much to work with. What do you want to know?",

    "very_long_query": (
        "There's a lot packed in there. Tell me which part matters most "
        "and I'll start with that."
    ),

    "nonsensical_query": (
        "That one didn't parse. I can talk about Noah's background, his technical "
        "projects, or my own architecture."
    ),

    "hypothetical_query": (
        "I don't speculate. I can tell you what Noah has actually built and where "
        "he's actually worked."
    ),

    "temporal_confusion": (
        "My information is only as current as the last knowledge base update. "
        "Tell me what you're after and I'll share what I have."
    ),

    "contradictory_information": (
        "That doesn't match what I have. Tell me which part you mean and I'll "
        "give you what's in my knowledge base."
    )
}


def _get_fallback_response(edge_case_type: str, is_technical: bool) -> str:
    """Fallback template response for when the LLM call fails.

    Args:
        edge_case_type: Type of edge case
        is_technical: Whether user is technical

    Returns:
        Fallback response string
    """
    response = _FALLBACK_RESPONSES.get(
        edge_case_type, "Ask me about Noah's work, his projects, or how I'm built."
    )

    # Add meta-teaching offer for technical users if not already included
    if is_technical and edge_case_type != "off_topic" and edge_case_type != "meta_question":
        response += f"\n\nWant me to explain how I detected this {edge_case_type.replace('_', ' ')} case? It's a good example of production AI edge case handling."

    return response
