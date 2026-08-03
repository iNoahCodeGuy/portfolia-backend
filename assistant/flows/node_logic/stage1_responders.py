"""Answers for messages that need no retrieval.

Greetings, small talk, off-topic questions, and the crush flow all end the
turn without touching the knowledge base — classify first, retrieve second
is the whole point of the stage-1 router, and this module is the "second"
that never happens.

One responder per intent, dispatched by _NON_KNOWLEDGE_RESPONDERS. This was
a single 190-line if-chain inside the router, in which the small_talk branch
alone held five sub-branches, two of which reclassified message_intent back
to knowledge_query — deciding intent inside the handler that exists because
intent was already decided. Those reroutes are classification, so they run
in one place now, before dispatch.
"""

from __future__ import annotations

import logging
from typing import Any

from assistant.state.conversation_state import ConversationState
from assistant.state.messages import last_assistant_message
from assistant.flows.capture.crush_flow import handle_crush_confession

logger = logging.getLogger(__name__)


_GREETING_ANSWER = (
    "Hey! I'm Portfolia — Noah built me to show what he can do. "
    "Ask me about his projects, his background, or how I work under the hood. "
    "What are you curious about?"
)

_GITHUB_ANSWER = (
    "Here's Noah's GitHub: https://github.com/iNoahCodeGuy — "
    "want me to walk through any specific project?"
)

# "I work at X", "we're looking for…" is a buying signal, not small talk or
# an off-topic message. One list; it was previously two overlapping copies,
# one per branch.
_BUYING_SIGNAL_REROUTE = (
    "work for", "work at", "our company", "my company", "i'm with",
    "we're looking", "we are looking", "impressed", "really good",
    "this is cool", "i'm impressed",
)

# Greeting/menu messages always contain "?" but their question is a menu
# prompt, not a follow-up. Without this exclusion every small-talk message
# after the welcome got rerouted as an answer to a question.
_GREETING_MENU_INDICATORS = ("1️⃣", "2️⃣", "3️⃣", "4️⃣", "what brings you here")

_TRAFFIC_SOURCES = (
    "linkedin", " ig", "instagram", "hinge", "tinder", "bumble",
    "upwork", "twitter", "referral", "reddit", "github", "youtube",
    "friend told", "someone told", "sent me", "showed me",
    "saw your", "saw his", "saw it on", "came from",
    "found on", "found this on", "came here from",
)

_COMPLIMENT_WORDS = (
    "cool", "impressive", "amazing", "awesome", "love this",
    "great", "nice", "wow", "incredible", "sick", "dope",
    "impressed", "really good", "this is cool", "i'm impressed",
)

_CONFUSION_QUERIES = frozenset({
    "what is this", "what is this thing", "huh",
    "what am i looking at", "what does this do", "who is this", "what",
})


def _halt_with(state: ConversationState, answer: str) -> ConversationState:
    """Set the final answer for a turn that needs no retrieval."""
    state["answer"] = answer
    state["pipeline_halt"] = True
    return state


def _reroute_to_knowledge(state: ConversationState) -> ConversationState:
    """Send the turn back to the normal retrieval path."""
    state["message_intent"] = "knowledge_query"
    state["skip_rag"] = False
    return state


def _visitor_text(state: ConversationState) -> str:
    return (state.get("original_query") or state.get("query") or "").lower()


def _should_reroute_to_knowledge(state: ConversationState) -> bool:
    """Whether a non-knowledge intent is really a knowledge turn.

    Two cases: the visitor named their company or hiring intent, or they are
    answering a question Portfolia genuinely asked (not the welcome menu).
    """
    text = _visitor_text(state)
    if any(signal in text for signal in _BUYING_SIGNAL_REROUTE):
        return True

    previous = last_assistant_message(state.get("chat_history"))
    if not previous or "?" not in previous:
        return False
    if any(ind in previous.lower() for ind in _GREETING_MENU_INDICATORS):
        return False
    # A reply with no question of its own is an answer to theirs.
    return "?" not in text


def _respond_greeting(state: ConversationState) -> ConversationState:
    return _halt_with(state, state.get("answer") or _GREETING_ANSWER)


def _respond_github(state: ConversationState) -> ConversationState:
    if state.get("answer"):
        return state
    return _halt_with(state, _GITHUB_ANSWER)


def _respond_already_answered(state: ConversationState) -> ConversationState:
    """self_knowledge and contact submissions set their answer in stage 1."""
    return state


def _respond_crush(state: ConversationState) -> ConversationState:
    # A continuation already answered inside classify_message_intent.
    if state.get("pipeline_halt") and state.get("answer"):
        return state
    return handle_crush_confession(state)


def _respond_small_talk(state: ConversationState) -> ConversationState:
    text = _visitor_text(state)

    if any(source in text for source in _TRAFFIC_SOURCES):
        return _halt_with(state, (
            "What caught your eye? I can go deep on Noah's projects, "
            "his background, or how I work under the hood."
        ))

    if any(word in text for word in _COMPLIMENT_WORDS):
        return _halt_with(state, (
            "Noted. There's more under the hood than what you've seen so far. "
            "the retrieval system and grounding validation are worth a look "
            "if you want to see how the engineering holds up."
        ))

    if text.strip().rstrip("?!. ") in _CONFUSION_QUERIES:
        return _halt_with(state, (
            "I'm Portfolia, an AI assistant Noah built from scratch "
            "to demo his engineering. Ask me about his projects, "
            "his background, or how I work."
        ))

    if state.get("message_count", 0) <= 2:
        return _halt_with(state, (
            "I'm Noah's portfolio assistant. I know his projects, his background, "
            "and how I work under the hood. What are you curious about?"
        ))
    return _halt_with(state, (
        "My range is Noah's work and my own architecture. "
        "Pick a thread and I'll go as deep as you want."
    ))


def _respond_off_topic(state: ConversationState) -> ConversationState:
    return _halt_with(state, (
        "That's outside what I cover, but the retrieval architecture behind this "
        "conversation is worth a look if you're curious about how I work."
    ))


_NON_KNOWLEDGE_RESPONDERS = {
    "greeting": _respond_greeting,
    "github_link": _respond_github,
    "self_knowledge": _respond_already_answered,
    "contact_info_submission": _respond_already_answered,
    "crush_confession": _respond_crush,
    "small_talk": _respond_small_talk,
    "off_topic": _respond_off_topic,
}

# Intents where a buying signal or an answered question means the message
# was misclassified and belongs on the retrieval path after all.
_REROUTABLE_INTENTS = frozenset({"small_talk", "off_topic"})


def handle_non_knowledge_intent(state: ConversationState, rag_engine: Any) -> ConversationState:
    """Answer a message that needs no retrieval.

    Args:
        state: ConversationState with message_intent set by classification
        rag_engine: unused; part of the node signature

    Returns:
        State with an answer and pipeline_halt=True, or unchanged when the
        turn belongs on the knowledge path.
    """
    intent = state.get("message_intent", "knowledge_query")

    if intent in _REROUTABLE_INTENTS and _should_reroute_to_knowledge(state):
        logger.info("Rerouting %s to knowledge_query: buying signal or answered question", intent)
        return _reroute_to_knowledge(state)

    responder = _NON_KNOWLEDGE_RESPONDERS.get(intent)
    return responder(state) if responder else state
