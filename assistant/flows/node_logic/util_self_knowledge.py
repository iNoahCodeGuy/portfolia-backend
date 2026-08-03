"""Is this query about Portfolia herself?

One vocabulary, three questions. Before this module the answer was
re-derived from four separate keyword lists — stage1's router, stage4's
injection fallback, the prompt builder's history-window widener, and a
model-routing check that turned out to have no callers at all — with
"belt-and-suspenders with stage1" written into one of the comments. They
drifted, which is how a query could be self-referential enough to route one
way and not self-referential enough to get the context that route depends on.

The predicates differ in breadth on purpose:

- is_self_referential: the visitor is addressing Portfolia ("tell me about
  you", "how do you work"). Routing decision — it sends the turn to
  knowledge_query with retrieval enabled.
- mentions_own_architecture: the query names something about how Portfolia
  is built ("pgvector", "similarity threshold", "stage 4"). Broader, and a
  superset: every self-referential query also counts here. Used where the
  cost of a miss is a worse answer rather than a wrong route.
"""

from __future__ import annotations

__all__ = [
    "is_self_referential",
    "mentions_own_architecture",
    "asks_about_this_conversation",
    "SELF_REFERENTIAL_MARKERS",
    "ARCHITECTURE_MARKERS",
    "CONVERSATION_MARKERS",
]

# The visitor is talking TO or ABOUT Portfolia.
SELF_REFERENTIAL_MARKERS: tuple[str, ...] = (
    "about you", "about yourself", "tell me about you", "explain yourself",
    "your architecture", "your pipeline", "your design", "your system",
    "your tech stack", "your retrieval", "your generation", "your nodes",
    "how were you", "how are you built", "how do you work", "how do you",
    "how you work", "how you were built", "how this works", "how does this work",
    "what are you", "who are you", "who built you", "what powers you",
    "describe yourself", "introduce yourself",
    # Personality / behavior / decision-making questions
    "your personality", "your voice", "your tone", "designed after",
    "who designed", "your behavior", "why don't you", "why aren't you",
    "your style", "how do you decide", "your purpose", "what are you for",
    # Meta questions about Portfolia's conversational behavior
    "shouldn't you", "shouldnt you", "why don't you ask",
    "why aren't you asking", "ask me", "ask about me",
    "do you care", "do you even care", "you should ask",
    "aren't you going to ask", "aren't you curious",
    "why haven't you", "why havent you",
    # Limitations
    "your limitation", "your limitations", "what can't you do",
    "what cant you do", "what are you bad at", "what don't you know",
    "what dont you know", "what can you not do",
    # Data handling / privacy
    "collect my data", "collect my information", "collect data",
    "what data", "my data", "my information",
    "do you collect", "do you track", "do you store",
    "privacy", "cookies", "tracking",
    "what do you store", "what do you collect", "what do you track",
    "are you going to collect", "store my data",
    "what data do you", "what information do you",
)

# A query consisting of exactly one of these is addressed at Portfolia.
_SELF_REFERENTIAL_EXACT = frozenset({"you", "yourself", "portfolia"})

# Names for Portfolia's own machinery. Deliberately specific: broad words
# like "built", "error", or "github" appear in ordinary project and career
# questions, and matching them injects self-knowledge into answers that
# should have come from the knowledge base.
ARCHITECTURE_MARKERS: tuple[str, ...] = (
    "retrieval pipeline", "pipeline architecture", "rag pipeline",
    "langgraph", "pgvector", "embedding model", "vector search",
    "node pipeline",
    "how does this assistant", "how does this chatbot", "how does portfolia",
    "what model do you use", "which model",
    "supabase", "intent classification",
    "similarity threshold", "hallucination check", "grounding validation",
    "crush flow", "crush state machine",
    "how do you handle error", "graceful degradation",
    "self-knowledge", "self knowledge", "bounded memory",
    "stage 1", "stage 2", "stage 3", "stage 4", "stage 5", "stage 6", "stage 7",
    "tell me about your pipeline", "explain your architecture",
)


def is_self_referential(query: str) -> bool:
    """Whether the visitor is asking about Portfolia herself.

    Used by the stage-1 router to send the turn to knowledge_query with
    retrieval enabled, so stage 4 can supply the self-knowledge context.
    """
    if not query:
        return False
    lowered = query.lower().strip()
    if lowered.rstrip("?!., ") in _SELF_REFERENTIAL_EXACT:
        return True
    return any(marker in lowered for marker in SELF_REFERENTIAL_MARKERS)


def mentions_own_architecture(query: str) -> bool:
    """Whether the query names any part of how Portfolia is built.

    A superset of is_self_referential: used where a miss costs answer
    quality rather than a wrong route (self-knowledge injection, model
    routing, history-window width).
    """
    if not query:
        return False
    lowered = query.lower()
    return is_self_referential(query) or any(
        marker in lowered for marker in ARCHITECTURE_MARKERS
    )


# The visitor is asking about THIS conversation rather than the system in
# general ("what did you just do?", "how did you answer that?"). Distinct
# from the two predicates above: answering needs the transcript, not the
# architecture, which is why the prompt builder widens its history window.
CONVERSATION_MARKERS: tuple[str, ...] = (
    "what just happened", "what did you do", "what did you just",
    "how did you answer", "how did you respond", "how did you generate",
    "how did you", "this conversation", "our conversation", "what you said",
    "what i asked", "walk me through", "explain how you",
)


def asks_about_this_conversation(query: str) -> bool:
    """Whether answering well requires the conversation transcript."""
    if not query:
        return False
    lowered = query.lower()
    return is_self_referential(query) or any(
        marker in lowered for marker in CONVERSATION_MARKERS
    )
