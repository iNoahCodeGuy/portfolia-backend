"""Formatting pipeline nodes - final answer assembly and voice enforcement.

This module handles the final presentation layer:
1. format_answer → cleans the draft (citations, menus, voice rules) and
   weaves in planned action content (links, code, analytics, fun facts)
2. Helper functions → source splitting, action-request formatting

Design Principles:
- SRP: Only handles presentation, doesn't generate content or retrieve
- Action integration: Renders pending_actions planned in stage 6
- Observability: Logs failures gracefully without crashing pipeline

Performance Characteristics:
- Baseline: ~20ms (string manipulation only)
- With live analytics: ~300ms (API call)
- With code retrieval: ~150ms (code index search)
"""

import re
import logging
from typing import Dict, Any, List, Set, Tuple, Optional

from assistant.state.conversation_state import ConversationState
from assistant.core.rag_engine import RagEngine
from assistant.flows import content_blocks
from assistant.flows.node_logic.util_code_validation import is_valid_code_snippet

logger = logging.getLogger(__name__)


# Moved helpers - re-exported so existing
# `from assistant.flows.node_logic.stage6_formatting_nodes import X` call sites
# (conversation_flow, stage3, stage5, stage7, tests) keep working unchanged.
from assistant.flows.node_logic.util_voice import (
    _strip_em_dashes,
    _remove_chunk_citations,
    _remove_markdown_headers,
    _strip_menu_endings,
    _strip_italic_emphasis,
    _enforce_voice_rules,
)
from assistant.flows.node_logic.util_links import (
    _throttle_links,
    RESUME_DOWNLOAD_URL,
    LINKEDIN_URL,
    GITHUB_URL,
)
from assistant.flows.node_logic.util_followups import (
    _extract_current_topic_from_query,
)


def _extract_content_from_message(msg) -> str:
    """Extract content from message (handles dict, LangChain message objects, and strings).

    Args:
        msg: Can be a dict, AIMessage/HumanMessage object, or string

    Returns:
        Content string, or empty string if msg is None/empty
    """
    if not msg:
        return ""
    if isinstance(msg, dict):
        return msg.get("content", "")
    elif hasattr(msg, "content"):
        return getattr(msg, "content", "")
    else:
        return str(msg)


# Import retriever functions with graceful fallback
try:
    from assistant.retrieval.import_retriever import (
        detect_import_in_query,
        get_import_explanation,
        search_import_explanations,
    )
    IMPORT_RETRIEVER_AVAILABLE = True
except ImportError:
    logger.warning("Import retriever not available - stack justification disabled")
    IMPORT_RETRIEVER_AVAILABLE = False

    # Stub functions for graceful degradation
    def detect_import_in_query(query: str):
        return None

    def get_import_explanation(import_name: str, role: str):
        return None

    def search_import_explanations(query: str, role: str, top_k: int = 3):
        return []


def _format_action_request_response(state: Dict[str, Any]) -> Dict[str, Any]:
    """Simple, clean format for resource requests (resume, linkedin, github).

    Returns a minimal response without Teaching Takeaways / Full Walkthrough boilerplate.

    Args:
        state: Conversation state with pending_actions

    Returns:
        Partial state update with formatted answer
    """
    pending_actions = state.get("pending_actions", [])
    action_types = {a.get("type") for a in pending_actions}

    sections = ["Here are Noah's resources:", ""]

    if "send_linkedin" in action_types:
        sections.append(f"**LinkedIn**: {LINKEDIN_URL}")

    if "send_github" in action_types:
        sections.append(f"**GitHub**: {GITHUB_URL}")

    # If only ask_reach_out without any resources, provide context
    if not any(t in action_types for t in ["send_linkedin", "send_github"]):
        sections = ["I'd be happy to help connect you with Noah."]

    if "ask_reach_out" in action_types:
        sections.append("")
        sections.append("Would you like Noah to reach out directly?")

    answer = "\n".join(sections)

    answer = _strip_em_dashes(answer)
    logger.info(f"Formatted action request response: {len(answer)} chars")
    return {"answer": answer}


def _split_answer_and_sources(answer: str) -> tuple[str, str]:
    """Extract sources section from answer if present.

    Args:
        answer: Full answer text (may contain "Sources:" section)

    Returns:
        Tuple of (body_text, sources_text)

    Example:
        >>> _split_answer_and_sources("RAG works...\n\nSources: KB section 1")
        ("RAG works...", "KB section 1")
    """
    if "Sources:" in answer:
        parts = answer.split("Sources:", 1)
        body = parts[0].strip()
        sources = parts[1].strip()
        return body, sources
    return answer.strip(), ""


# ============================================================================
# OUT-OF-SCOPE DETECTION - Detect queries outside Portfolia's knowledge base
# ============================================================================

OUT_OF_SCOPE_INDICATORS = [
    # Generic tech topics Portfolia doesn't cover in depth
    "kubernetes", "docker compose", "terraform", "ansible", "helm",
    "react native", "flutter", "swift", "kotlin", "java", "c++", "rust",
    "machine learning theory", "neural network math", "deep learning theory",
    "aws lambda", "azure functions", "gcp cloud run",
    # Personal opinions
    "what do you think about", "your opinion on", "best programming language",
    "should i use", "which is better",
    # Completely unrelated
    "weather", "sports", "news", "politics", "stock market", "crypto",
]

IN_SCOPE_BRIDGES = {
    # Map out-of-scope topics to in-scope alternatives with bridge prompts
    "kubernetes": ("tech_stack", "My deployment uses Vercel serverless rather than Kubernetes. Want to see how the deployment architecture works?"),
    "docker": ("tech_stack", "I'm deployed on Vercel Edge Functions rather than Docker containers. Want to see the serverless architecture?"),
    "machine learning": ("tech_stack", "I use RAG instead of fine-tuning - it's more cost-effective for knowledge-grounded responses. Want to see how the RAG pipeline works?"),
    "react native": ("tech_stack", "My frontend is Next.js for web. Want to see the chat interface architecture?"),
    "aws": ("tech_stack", "I'm deployed on Vercel with Supabase. Want to see how the cloud architecture works?"),
    "azure": ("tech_stack", "I'm deployed on Vercel with Supabase. Want to see the deployment architecture?"),
    "gcp": ("tech_stack", "I'm deployed on Vercel with Supabase. Want to see the cloud architecture?"),
    "fine-tuning": ("tech_stack", "I use RAG instead of fine-tuning - want to see why that's a better fit for many enterprise use cases?"),
    "best programming language": ("noahs_background", "I'm built with Python, TypeScript, and SQL. Want to learn about Noah's technical skills?"),
}

def detect_out_of_scope(query: str, role_mode: str = "explorer") -> Tuple[bool, Optional[str], Optional[str]]:
    """Detect if query is outside Portfolia's knowledge base and suggest bridge topic.

    Args:
        query: User's query string
        role_mode: User's role mode for context

    Returns:
        Tuple of (is_out_of_scope, bridge_pillar, bridge_prompt)
        - is_out_of_scope: True if query is outside knowledge base
        - bridge_pillar: Suggested pillar to redirect to (or None)
        - bridge_prompt: User-friendly prompt to redirect (or None)
    """
    query_lower = query.lower()

    # Check for out-of-scope indicators
    for indicator in OUT_OF_SCOPE_INDICATORS:
        if indicator in query_lower:
            # Check for bridge to in-scope topic
            bridge = IN_SCOPE_BRIDGES.get(indicator)
            if bridge:
                return True, bridge[0], bridge[1]

            # Generic out-of-scope response
            return True, None, (
                "That's outside my knowledge base - I'm focused on demonstrating "
                "Noah's GenAI engineering skills through my own architecture. "
                "Want to explore how I'm built instead?"
            )

    return False, None, None


def format_answer(state: ConversationState, rag_engine: RagEngine) -> Dict[str, Any]:
    """Assemble the final answer from the draft plus planned action content.

    The draft is cleaned first (chunk citations, italic emphasis, menu
    endings, voice rules), then content for pending actions is appended:
    - Live analytics snapshot
    - Code references and import explanations
    - Fun facts / MMA fight link
    - LinkedIn / GitHub links and the reach-out prompt

    Finishes with em-dash stripping and link throttling. Also marks the
    current topic as explored in session_memory (analytics).

    Performance:
    - Baseline: ~20ms (string manipulation only)
    - With live analytics: ~300ms (API call to /api/analytics)
    - With code retrieval: ~150ms (code index search)

    Args:
        state: ConversationState with draft_answer and pending_actions
        rag_engine: RAG engine for code retrieval (if needed)

    Returns:
        Partial state update with the fully formatted answer
    """
    # Extract content from draft_answer (may be an AIMessage object)
    base_answer = _extract_content_from_message(state.get("draft_answer"))

    if base_answer is None or not base_answer:
        logger.error("format_answer called without draft_answer")


        # Explicitly clear answer instead of returning empty dict
        # Returning {} means no state update, which would preserve old answer
        return {"answer": None, "draft_answer": None}

    if not base_answer:
        # Empty answer - clear it explicitly
        return {"answer": None, "draft_answer": None}

    # PRIORITY: Skip enrichments if answer is already a role welcome message
    # Prevents duplicate content when menu selection shows role-specific welcome
    # BUT: Only skip if this is actually the CURRENT turn's answer, not an old one
    # Check if draft_answer exists - if not, this is an old answer and should be cleared
    welcome_indicators = [
        "Since you selected",
        "You can choose where to start:",
        "What brings you here?",
        "I can focus on the areas most relevant to you"
    ]
    # Only skip formatting if draft_answer exists (meaning this is a new welcome message)
    # If draft_answer is None/missing, this is an old answer and should not be returned
    if state.get("draft_answer") and any(indicator in base_answer for indicator in welcome_indicators):
        # This is a welcome/menu message from generate_draft() - don't add formatting
        # Return partial update dict (not full state) to avoid preserving old fields
        return {"answer": _strip_em_dashes(base_answer)}

    # SIMPLIFIED FORMAT FOR ACTION REQUESTS (resume, linkedin, github)
    # Skip the full Teaching Takeaways / Full Walkthrough template for simple resource requests
    if state.get("query_type") == "action_request":
        is_repeated = state.get("is_repeated_action_request", False)
        # #region agent log
        debug_trace = state.get("_debug_trace", [])
        debug_trace.append({"loc": "format_answer:action_request", "is_repeated": is_repeated, "base_answer_preview": base_answer[:100] if base_answer else None})
        # #endregion

        # If this is a repeated action request, just return the acknowledgment
        if is_repeated:
            debug_trace.append({"loc": "format_answer:returning_ack", "msg": "Returning repeated action acknowledgment"})
            return {"answer": _strip_em_dashes(base_answer), "_debug_trace": debug_trace}

        result = _format_action_request_response(state)
        result["_debug_trace"] = debug_trace
        return result

    depth = state.get("depth_level", 1)
    layout_variant = state.get("layout_variant", "mixed")
    pending_actions = state.get("pending_actions", [])
    action_types = {action["type"] for action in pending_actions}
    query = state.get("query", "")
    role = state.get("role", "Just looking around")

    body_text, sources_text = _split_answer_and_sources(base_answer)
    # Remove chunk citation phrases that break first-person narrative
    body_text = _remove_chunk_citations(body_text)
    # Markdown headers preserved for frontend react-markdown renderer
    # Strip italic emphasis (*word* -> word) while preserving bold
    body_text = _strip_italic_emphasis(body_text)
    # Strip menu-style endings ("Want X or Y?")
    logger.info(
        "DIAG format_answer BEFORE _strip_menu_endings | last_120: '%s'",
        body_text[-120:] if body_text else "(empty)",
    )
    body_text = _strip_menu_endings(body_text)

    # Second pass: catch ANY trailing text with "? Or" or ", or" menu pattern.
    # The boundary-based stripper above splits on sentence boundaries and misses
    # cross-sentence patterns like "Want X? Or I can do Y."
    if body_text:
        # Find the last occurrence of "? Or " or ", or " near the end
        # and strip from the sentence start before it
        for or_pattern in [r'\?\s+[Oo]r\s', r',\s+or\s+(?:want|would|shall|should|I can|hear|see)\b']:
            or_match = re.search(or_pattern, body_text[max(0, len(body_text)-300):], re.IGNORECASE)
            if or_match:
                # Found "? Or" or ", or" in the last 300 chars
                abs_pos = max(0, len(body_text)-300) + or_match.start()
                # For "? Or", find the start of the sentence containing the "?"
                if '?' in or_pattern:
                    # Walk backward from the "?" to find the sentence start
                    q_pos = abs_pos  # position of the "?"
                    # Find the previous sentence-ending punctuation + space or newline
                    search_region = body_text[:q_pos]
                    last_boundary = max(
                        search_region.rfind('. '),
                        search_region.rfind('.\n'),
                        search_region.rfind('!\n'),
                        search_region.rfind('! '),
                    )
                    cut_pos = last_boundary + 1 if last_boundary >= 0 else q_pos
                else:
                    # For ", or", cut at the comma
                    cut_pos = abs_pos
                trimmed = body_text[:cut_pos].rstrip()
                if trimmed and len(trimmed) > 50:
                    logger.info(
                        "Cross-sentence menu stripped at pos %d: '%s'",
                        cut_pos, body_text[cut_pos:cut_pos+80],
                    )
                    body_text = trimmed
                    break

    logger.info(
        "DIAG format_answer AFTER  _strip_menu_endings | last_120: '%s'",
        body_text[-120:] if body_text else "(empty)",
    )

    # Voice compliance: strip banned openers, excess !, inline menus, polling questions
    body_text = _enforce_voice_rules(body_text)
    logger.info(
        "DIAG format_answer AFTER  _enforce_voice_rules | last_120: '%s'",
        body_text[-120:] if body_text else "(empty)",
    )

    # Clean, conversational output — no HTML wrappers or "Teaching Takeaways" template
    sections: List[str] = []
    sections.append(body_text)

    # Live analytics snapshot (data_display_requested action)
    if "render_live_analytics" in action_types:
        try:
            import requests
            from assistant.config.supabase_config import supabase_settings
            if supabase_settings.is_vercel:
                analytics_url = "https://noahsaiassistant.vercel.app/api/analytics"
            else:
                analytics_url = "http://localhost:3000/api/analytics"

            response = requests.get(analytics_url, timeout=3)
            response.raise_for_status()
            analytics_data = response.json()
            from assistant.flows.node_logic.util_analytics_renderer import render_live_analytics

            analytics_report = render_live_analytics(analytics_data, state.get("role"), focus=None)
            sections.append("")
            sections.append(f"**Live Analytics Snapshot**\n{analytics_report}")
        except Exception as exc:
            logger.error(f"Failed to fetch live analytics: {exc}")
            sections.append("")
            sections.append("Live analytics are temporarily unavailable. I can share the cached summary if you like.")

    # Code reference (retrieves from code index) - for explicit actions or general technical queries
    if "include_code_reference" in action_types:
        try:
            results = rag_engine.retrieve_with_code(query, role=role)
            snippets = results.get("code_snippets", []) if results else []
        except Exception as exc:
            logger.warning(f"Code retrieval failed: {exc}")
            snippets = []

        if snippets:
            snippet = snippets[0]
            code_content = snippet.get("content", "")
            citation = snippet.get("citation", "codebase")
            if is_valid_code_snippet(code_content):
                formatted_code = content_blocks.format_code_snippet(
                    code=code_content,
                    file_path=citation,
                    language="python",
                    description="Core logic referenced in this explanation",
                )
                sections.append("")
                sections.append(formatted_code)
        else:
            sections.append("")
            sections.append("Code index is refreshing; happy to walk through the architecture instead.")

    # Import explanations (stack justifications)
    if "explain_imports" in action_types:
        import_name = detect_import_in_query(query)
        if import_name:
            explanation_data = get_import_explanation(import_name, role)
            if explanation_data:
                formatted = content_blocks.format_import_explanation(
                    import_name=explanation_data["import"],
                    tier=explanation_data["tier"],
                    explanation=explanation_data["explanation"],
                    enterprise_concern=explanation_data.get("enterprise_concern", ""),
                    enterprise_alternative=explanation_data.get("enterprise_alternative", ""),
                    when_to_switch=explanation_data.get("when_to_switch", ""),
                )
                sections.append("")
                sections.append(f"**Why {import_name}?**\n{formatted}")
        else:
            relevant_imports = search_import_explanations(query, role, top_k=3)
            if relevant_imports:
                bullets = "\n".join(f"- **{imp_data['import']}**: {imp_data['explanation']}" for imp_data in relevant_imports)
                sections.append("")
                sections.append(f"**Stack Justifications**\n{bullets}")

    # Fun facts
    if "share_fun_facts" in action_types:
        sections.append("")
        sections.append(content_blocks.fun_facts_block())

    # MMA fight link
    if state.get("query_type") == "mma":
        sections.append("")
        sections.append(content_blocks.mma_fight_link())

    # LinkedIn link
    if "send_linkedin" in action_types:
        sections.append("")
        sections.append(f"LinkedIn profile: {LINKEDIN_URL}")

    # GitHub link
    if "send_github" in action_types:
        sections.append("")
        sections.append(f"GitHub: {GITHUB_URL}")

    # Reach out prompt
    if "ask_reach_out" in action_types:
        sections.append("")
        sections.append("Would you like Noah to reach out directly?")

    # Sources — omit from displayed answer to keep output clean.
    # The sources are still available in the retrieved_chunks state field.

    # Pillar-exploration tracking: marks the current topic as explored in
    # session_memory. log_and_notify reports this as projects_asked_about.
    role_mode = state.get("role_mode", "explorer")
    chat_history = state.get("chat_history", [])
    session_memory = state.get("session_memory", {})
    current_pillar = _extract_current_topic_from_query(query, role_mode)
    if current_pillar and session_memory:
        explored = set(session_memory.get("explored_pillars", []))
        if current_pillar not in explored:
            explored.add(current_pillar)
            session_memory["explored_pillars"] = list(explored)

        # Also update pillar depth counter
        pillar_depth = session_memory.setdefault("pillar_depth", {})
        pillar_depth[current_pillar] = pillar_depth.get(current_pillar, 0) + 1

    enriched_answer = "\n".join(section for section in sections if section is not None)

    # ── Em-dash removal ───────────────────────────────────────────────
    enriched_answer = _strip_em_dashes(enriched_answer)

    # ── Link throttling ───────────────────────────────────────────────
    # Count recent assistant responses that already contained a link.
    # If a link appeared in the last 2 responses, strip links from this one.
    # This ensures links appear on at most every 3rd–4th response.
    enriched_answer = _throttle_links(enriched_answer, chat_history)

    # Return partial update dict (not full state) to avoid preserving old fields
    return {"answer": enriched_answer.strip()}
