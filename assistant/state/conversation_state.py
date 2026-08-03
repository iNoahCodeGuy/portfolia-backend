"""ConversationState TypedDict for LangGraph nodes.

This module defines the state structure passed between LangGraph nodes in the
conversation pipeline. Uses TypedDict with total=False to allow partial state
updates while maintaining type safety.

Design Principles Applied:
- Loose Coupling: Nodes communicate only via this state dict
- Simplicity (YAGNI): No StateHelper class - Python's dict methods are sufficient
- Maintainability: Clear type hints for all fields
- Portability: Works across all LangGraph-compatible environments

Architecture:
    LangGraph nodes receive ConversationState as input and return Dict[str, Any]
    containing partial updates. LangGraph automatically merges these updates into
    the full state before passing to the next node.

Example Usage:
    ```python
    from assistant.state.conversation_state import ConversationState
    from typing import Dict, Any

    def classify_query(state: ConversationState) -> Dict[str, Any]:
        \"\"\"Classify user query type.\"\"\"
        query = state["query"]  # Direct access for required fields
        role = state.get("role", "Developer")  # .get() for optional fields

        query_type = _determine_type(query, role)
        return {"query_type": query_type}  # Partial update
    ```

References:
    - LangGraph StateGraph documentation for state management patterns
    - QA_STRATEGY.md § Design Principles for architectural rationale
    - QA_LANGGRAPH_MIGRATION.md § Standard 2 for node signature requirements
"""

from typing import Any, Dict, List
from typing_extensions import TypedDict


class ConversationState(TypedDict, total=False):
    """State dictionary passed between pipeline nodes.

    Uses total=False to allow partial state updates from nodes. Each node
    returns a Dict[str, Any] containing only the fields it modifies, and
    run_conversation_flow merges these updates into the full state via
    state.update(result).

    Design Rationale:
        - total=False: Allows nodes to return partial updates (Principle: Modularity)
        - Type hints: Self-documenting, IDE-friendly (Principle: Maintainability)
        - No default values: Explicit initialization required (Principle: Defensibility)

    Field Categories:
        Core Conversation: query, role, session_id, chat_history
        Classification: query_type, is_greeting
        Retrieval: retrieved_chunks, code_snippets
        Generation: answer
        Actions: planned_actions, executed_actions
        Metadata: timestamp
        Resume Distribution: hiring_signals, resume_offered
        Error Tracking: error, error_message
    """

    # --- Core Conversation Fields (typically required) ---
    query: str
    """User's current query text. Required in most flows."""

    original_query: str
    """Backup of the original query text, preserved at initialization for fallback scenarios."""

    role: str
    """Selected user role: 'Software Developer', 'Hiring Manager (technical)', etc."""

    role_mode: str
    """Normalized persona mode after classification (tech HM, nontech HM, developer, explorer)."""

    role_confidence: float
    """Confidence score (0-1) for role classification."""

    session_id: str
    """Unique session identifier for analytics and conversation tracking."""

    chat_history: List[Dict[str, str]]
    """Conversation history as [{"role": "user"|"assistant", "content": ...}].

    The pipeline appends the current query and final answer in update_memory;
    nodes that need history read it directly. Callers wanting the original
    list must deep-copy before invoking the pipeline (it mutates in place).
    """

    # --- Query Classification ---
    query_type: str
    """Classified query type: 'technical', 'career', 'analytics', 'greeting', 'menu_selection', etc."""

    menu_choice: str
    """User's menu selection (e.g., '1', '2', '3', '4') when query_type is 'menu_selection'."""

    query_intent: str
    """Higher level intent grouping (engineering, business, data, action)."""

    intent_confidence: float
    """Confidence score for query intent classification."""

    message_intent: str
    """High-level message intent: 'knowledge_query', 'crush_confession', 'greeting', 'small_talk', 'off_topic'."""

    skip_rag: bool
    """True if message intent doesn't require RAG retrieval (small_talk, off_topic, etc.)."""

    awaiting_crush_choice: bool
    """True when waiting for user's crush form submission."""

    crush_flow_step: str
    """Current step in crush confession flow: 'awaiting_crush_form' or None."""

    is_greeting: bool
    """True if query is a greeting (allows pipeline short-circuit)."""

    topic_focus: str
    """Primary topical focus of the query (architecture, data, testing, etc.)."""

    relate_to_enterprise: bool
    """True when responses should explicitly tie insights back to enterprise value."""

    show_technical_depth: bool
    """True when responses should include code, architecture details, and implementation specifics."""

    # --- Entity Extraction & Memory ---
    entities: Dict[str, Any]
    """Extracted entities (company, position, timeline, technology, contact preference)."""

    session_memory: Dict[str, Any]
    """Lightweight memory store capturing soft signals across turns."""

    clarification_needed: bool
    """Whether Portfolia should pause to ask a clarifying question."""

    clarifying_question: str
    """Targeted clarifying question to ask the user when context is ambiguous."""

    composed_query: str
    """Reformulated query sent to retrieval once role and entities applied."""

    # --- Retrieval Results (RAG Pipeline) ---
    retrieved_chunks: List[Dict[str, Any]]
    """Top-k semantic search results from pgvector knowledge base.

    Each chunk contains:
        - id: UUID of kb_chunks row
        - section: KB section name
        - content: Retrieved text
        - similarity_score: Cosine similarity (0-1)
    """

    retrieval_scores: List[float]
    """Similarity scores for retrieved chunks (kept for analytics and validation)."""

    code_snippets: List[Dict[str, Any]]
    """Code examples retrieved for technical queries.

    Each snippet contains:
        - file_path: Source file location
        - code: Code content
        - language: Programming language
    """

    # --- Response Generation ---
    draft_answer: str
    """Pre-format answer returned by the LLM before role styling."""

    answer: str
    """Generated assistant response (post-LLM generation)."""

    grounding_status: str
    """Outcome of grounding validation (ok, insufficient, broaden_search)."""

    hallucination_safe: bool
    """Indicates whether hallucination check passed."""

    depth_level: int
    """Presentation depth chosen by depth_controller (1=overview, 2=guided, 3=deep dive)."""

    # --- Chain-of-Thought Reasoning ---
    cot_reasoning: Dict[str, Any]
    """Structured reasoning from Chain-of-Thought analysis phase.

    Contains:
        - user_intent: Explicit/implicit intent and confidence
        - response_plan: Depth level, style, key points, structure
        - clarification_needed: Whether to ask clarifying question
        - user_state: Confusion signals, expertise level
        - context_relevance: Chunk relevance, missing info, confidence
    """

    cot_metadata: Dict[str, Any]
    """Metadata from CoT generation.

    Contains:
        - type: 'answer' or 'clarification'
        - reasoning_time_ms: Time spent on reasoning phase
        - generation_time_ms: Time spent on generation phase
        - depth_level: Selected depth (1-3)
        - user_confused: Whether user seemed confused
    """

    cot_enabled: bool
    """Whether Chain-of-Thought was used for this turn.

    True when query triggered CoT (enterprise queries, confusion signals,
    complex questions, deep conversations, explanation requests).
    """

    conversation_phase: str
    """Current conversation phase: 'discovery' (turns 1-3), 'exploration' (turns 4-8),
    'synthesis' (turns 8-15 with 4+ topics), 'extended' (turns 15+)."""

    detail_strategy: str
    """Explanation of why the current depth level was selected (for analytics/QA)."""

    display_toggles: Dict[str, Any]
    """Flags from display_controller indicating which supporting artifacts to surface."""

    display_reasons: Dict[str, str]
    """Human-readable reasons for each display toggle (used in analytics/debugging)."""

    layout_variant: str
    """High-level layout variant: 'engineering', 'business', or 'mixed'."""

    followup_variant: str
    """Variant used to craft follow-up invitations (maps to layout variant)."""

    # --- Action Planning & Execution ---
    pending_actions: List[Dict[str, Any]]
    """Actions queued for execution (resume send, analytics display, etc.)."""

    planned_actions: List[Dict[str, Any]]
    """Actions to execute after response generation.

    Examples:
        - {"type": "send_analytics", "session_id": "..."}
        - {"type": "offer_resume", "email": "user@example.com"}
        - {"type": "send_sms", "message": "..."}
    """

    executed_actions: List[str]
    """List of action types that were successfully executed."""

    followup_prompts: List[str]
    """Persona-aware follow-up suggestions to continue the conversation."""

    # --- Metadata ---
    timestamp: str
    """ISO 8601 timestamp of conversation turn."""

    analytics_metadata: Dict[str, Any]
    """Collected analytics metrics for tracing and Supabase logging."""

    # --- Resume Distribution (Hiring Manager Flows) ---
    hiring_signals: List[str]
    """Detected hiring intent signals.

    Examples:
        - "keyword:hiring"
        - "company:TechCorp"
        - "position:Senior Engineer"
        - "timeline:immediate"
    """

    resume_offered: bool
    """True if resume has been offered in this session (prevents duplicate offers)."""

    hiring_signals_strength: int
    """Number of distinct hiring signals detected during this session."""

    hiring_signals_strong: bool
    """Whether hiring signals are strong enough to unlock resume prompts."""

    # --- Visitor Detection & Engagement Pacing ---
    visitor_type: str
    """Detected visitor type: 'unknown', 'hiring_manager', 'crush', 'casual', 'gatekeeper', 'student'."""

    message_count: int
    """Number of user messages in this session (computed from chat_history)."""

    questions_asked_about_visitor: int
    """How many times Portfolia asked about the visitor's context (computed from chat_history)."""

    buying_signals_count: int
    """Number of distinct buying signals detected across all user messages."""

    # --- Contact / Lead Capture ---
    hm_capture_step: str
    """Current step in contact capture: 'awaiting_hm_details', or None."""

    # --- Pipeline Control ---
    pipeline_halt: bool
    """True when a node has produced the final answer and the run loop should
    stop (crush form, contact form, clarification, greeting)."""

    is_continuation: bool
    """True when the query is a short continuation ('yes', 'go deeper') that
    was expanded from the previous user question."""

    is_self_referential: bool
    """True when the query is about Portfolia's own architecture."""

    expanded_query: str
    """Continuation queries expanded with their antecedent, pre-composition."""

    edge_case_detected: bool
    """True when detect_edge_cases matched something."""

    edge_case_type: str | None
    """Which edge case matched (off_topic, nonsensical_query, …), or None."""

    # --- Error Tracking (Graceful Degradation) ---
    error: str | None
    """Error type if node failed: 'classify_failed', 'retrieval_failed', etc."""

    error_message: str | None
    """Human-readable error description for logging/debugging."""


# Type alias for common node return type
NodeUpdate = Dict[str, Any]
"""Type alias for node return values (partial state updates)."""


# Fields that MUST be recomputed every turn, with the value they reset to.
#
# The pipeline is stateless: a caller may hand the same dict back for turn N+1.
# Anything left over short-circuits the next turn with stale data — a
# pipeline_halt from a completed contact form ends turn N+1 before it starts,
# and stale retrieved_chunks make turn N+1's grounding checks compare against
# turn N's evidence.
#
# initialize_conversation_state derives its reset loop from this mapping, so a
# new per-turn field cannot be added to the pipeline and forgotten here.
PER_TURN_FIELDS: Dict[str, Any] = {
    "query_type": None,
    "menu_choice": None,
    "is_repeated_menu_selection": False,
    "edge_case_type": None,
    "edge_case_detected": False,
    "pipeline_halt": False,
    "skip_rag": False,
    "message_intent": None,
    "is_greeting": False,
    "is_continuation": False,
    "is_self_referential": False,
    "clarification_needed": False,
    "clarifying_question": "",
    "answer": "",
    "draft_answer": "",
    "expanded_query": "",
    "composed_query": "",
    "retrieved_chunks": [],
    "retrieval_scores": [],
    "grounding_status": "unknown",
    "pending_actions": [],
}
