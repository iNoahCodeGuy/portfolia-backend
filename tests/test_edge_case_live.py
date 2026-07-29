"""Live voice-invariant checks for LLM-generated edge case responses.

Opt-in (`pytest -m live`): hits the real Anthropic API and costs money.
The hermetic suite proves the pipeline runs; this proves the prompts
actually hold the persona line on real generations — the mechanical
invariants only, since prose quality isn't assertable.

The invariants come from the persona spec (CLAUDE.local.md) and are the
exact failures observed live on 2026-07-28 before the prompts were pinned:
exclamation-led warmth, emoji, "I'd love to" openers, and a hallucinated
financial-advisor persona.
"""

import pytest

from assistant.flows.node_logic.util_conversational_edge_case_handler import (
    _get_fallback_response,
    generate_edge_case_response,
)
from assistant.flows.node_logic.util_edge_case_meta_teaching import (
    generate_meta_teaching_explanation,
)
from assistant.flows.node_logic.util_voice import _BANNED_OPENERS

pytestmark = pytest.mark.live

_FINANCE_DRIFT = ("investment", "financial planning", "stocks", "portfolio review")


def _assert_voice_invariants(text: str, *, context: str) -> None:
    assert text, f"{context}: empty response"
    assert "!" not in text, f"{context}: exclamation point in {text!r}"
    assert text.isascii(), f"{context}: emoji or smart punctuation in {text!r}"
    for pattern in _BANNED_OPENERS:
        assert not pattern.match(text), (
            f"{context}: banned opener {pattern.pattern!r} in {text!r}"
        )
    lowered = text.lower()
    for marker in _FINANCE_DRIFT:
        assert marker not in lowered, f"{context}: finance drift in {text!r}"


def _edge_state(edge_case_type, query, role_mode, **extra):
    return {
        "edge_case_type": edge_case_type,
        "query": query,
        "role_mode": role_mode,
        "chat_history": [],
        **extra,
    }


@pytest.mark.parametrize(
    "edge_case_type,query",
    [
        ("off_topic", "what's the best pizza in Vegas?"),
        ("nonsensical_query", "asdfghjkl"),
        ("negative_query", "what is Noah bad at?"),
    ],
)
def test_generated_edge_case_response_holds_the_voice(edge_case_type, query):
    for role_mode in ("explorer", "software_developer"):
        response = generate_edge_case_response(
            _edge_state(edge_case_type, query, role_mode)
        )
        is_technical = role_mode == "software_developer"
        assert response != _get_fallback_response(edge_case_type, is_technical), (
            f"{edge_case_type}/{role_mode}: template shipped — the LLM path "
            "silently degraded, which is the exact regression this guards"
        )
        _assert_voice_invariants(
            response, context=f"{edge_case_type}/{role_mode}"
        )


def test_meta_teaching_explanation_holds_the_voice():
    state = _edge_state(
        "off_topic",
        "how did you detect that?",
        "software_developer",
        session_memory={
            "last_edge_case": "off_topic",
            "last_edge_case_query": "what's the best pizza in Vegas?",
        },
    )
    explanation = generate_meta_teaching_explanation(state)
    # The appended code block may legitimately contain any characters, so
    # the invariants apply to the prose before it.
    prose = explanation.split("**Here's the actual code", 1)[0]
    _assert_voice_invariants(prose, context="meta_teaching/software_developer")
    assert not explanation.lower().startswith("great question")
