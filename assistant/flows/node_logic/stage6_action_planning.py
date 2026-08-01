"""Action planning logic.

Decides what follow-up content to attach to the response based on what the
user explicitly asked for (LinkedIn, GitHub, code, imports, analytics).
Actions planned here are rendered by format_answer and, for the analytics
flag, recorded by action_execution.py.

The pipeline is universal: every visitor gets the same planning. Stage 2
sets the request flags (code_display_requested, import_explanation_requested,
query_type) from the query text; this node just turns them into actions.
"""

import logging

from assistant.state.conversation_state import ConversationState

logger = logging.getLogger(__name__)
from assistant.flows.node_logic.stage2_query_classification import _is_data_display_request


def plan_actions(state: ConversationState) -> ConversationState:
    """Plan follow-up actions from explicit request signals.

    Direct contact requests ("contact noah", "reach out") never get here —
    the stage-1 intent router intercepts them with the contact form and
    halts the pipeline. What's left is resource links and display extras.

    Args:
        state: Current conversation state with query and classification flags

    Returns:
        Updated state with pending_actions list populated
    """
    state["pending_actions"] = []

    _handle_direct_requests(state)

    # Code display and import explanations: stage 2 detects the request
    # from the query text for every visitor.
    if state.get("code_display_requested") or state.get("display_toggles", {}).get("code"):
        state["pending_actions"].append({"type": "include_code_reference"})

    if state.get("import_explanation_requested"):
        state["pending_actions"].append({"type": "explain_imports"})

    # Casual visitors get a fun-facts block on the first exchange.
    # (The MMA fight link is rendered by format_answer from query_type.)
    if (
        state.get("role") == "Just looking around"
        and state.get("query_type") != "mma"
        and len(state.get("chat_history", [])) <= 2
    ):
        state["pending_actions"].append({"type": "share_fun_facts"})

    return state


def _handle_direct_requests(state: ConversationState) -> None:
    """Handle explicit user requests for Noah's resources.

    - "Can I get your resume?" → reach-out offer (Noah follows up directly;
      resume email dispatch was removed with the role-based capture system)
    - "Show me your LinkedIn" → LinkedIn link + reach-out offer
    - "Where's the code?" → GitHub link
    - "Show me the data" → live analytics snapshot
    """
    query = state.get("query", "")
    if not query:
        return

    lowered = query.lower()

    resume_requested = any(key in lowered for key in ["send resume", "email resume", "resume", "cv"])
    linkedin_requested = any(key in lowered for key in ["linkedin", "linked in", "link me", "profile"])
    github_requested = any(key in lowered for key in ["github", "git hub", "repository", "repo", "code repository"])
    data_requested = _is_data_display_request(lowered)

    if resume_requested:
        state["pending_actions"].append({"type": "ask_reach_out"})
        state["offer_sent"] = True

    if linkedin_requested:
        state["pending_actions"].append({"type": "send_linkedin"})
        if not state.get("offer_sent"):
            state["pending_actions"].append({"type": "ask_reach_out"})
            state["offer_sent"] = True

    if github_requested:
        state["pending_actions"].append({"type": "send_github"})
        logger.info("GitHub link requested - added send_github action")

    # Analytics query type OR data display keywords
    analytics_query = state.get("query_type") == "analytics"
    if data_requested or analytics_query:
        state["pending_actions"].append({"type": "render_live_analytics"})
        state["data_display_requested"] = True
        logger.info("Analytics/data display requested - added render_live_analytics action")
