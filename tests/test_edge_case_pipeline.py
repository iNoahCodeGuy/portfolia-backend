"""Pipeline-level tests for LLM-generated edge case responses.

Seam: run_conversation_flow, with doubles only at the network edge
(ADR-0003): the raw Anthropic client behind stage1's intent classifier,
langchain's ChatAnthropic behind the REAL RagEngineFactory, and a dummy
retrieval engine. Every pipeline node in between runs real.

Regression origin: generate_edge_case_response() called .strip() on the
AIMessage that ChatAnthropic.invoke() returns; the AttributeError landed in
a bare `except Exception`, and every visitor silently got a canned template
instead of the generated response. The path shipped dark for months because
the only signal was a WARNING log line. These tests pin the whole route:
detection in stage2, the edge-case branch of handle_grounding_gap in
stage4, the factory, the unwrap, and the halt.
"""

from typing import Any, Dict

import pytest

import assistant.flows.node_logic.stage1_intent_router as stage1
from assistant.flows.conversation_flow import run_conversation_flow
from assistant.flows.node_logic.util_conversational_edge_case_handler import (
    _get_fallback_response,
)
from tests.conftest import DummyRagEngine, FakeAnthropic

GENERATED = "That one didn't parse, so let me point you somewhere useful."


@pytest.fixture
def hermetic_pipeline(monkeypatch: pytest.MonkeyPatch):
    """Fake the stage1 classifier and silence analytics side effects."""
    monkeypatch.setattr(stage1, "Anthropic", FakeAnthropic)
    monkeypatch.setattr(
        "assistant.flows.conversation_flow.log_and_notify",
        lambda state, **kwargs: state,
    )
    FakeAnthropic.canned_response = "knowledge_query|neutral"
    return monkeypatch


@pytest.fixture
def dummy_engine() -> DummyRagEngine:
    return DummyRagEngine(
        chunks=[
            {
                "content": "Noah works at Tesla and builds ML projects.",
                "section": "career_overview",
                "doc_id": "career",
                "similarity": 0.82,
            },
        ],
        response_text="Noah has a strong track record.",
    )


def _base_state(query: str) -> Dict[str, Any]:
    # role_welcome_shown models a session past the scripted welcome turn —
    # without it, classify_role_mode answers with the welcome template and
    # halts before the edge-case path is reachable.
    return {
        "role": "Learn more about Noah",
        "query": query,
        "chat_history": [
            {"role": "user", "content": "1"},
            {"role": "assistant", "content": "Welcome — what brings you here?"},
        ],
        "session_memory": {
            "persona_hints": {"role_welcome_shown": True, "role_mode": "explorer"}
        },
    }


class TestGeneratedResponseShips:
    def test_gibberish_ships_the_llm_text_not_a_template(
        self, hermetic_pipeline, dummy_engine, chat_anthropic_double
    ):
        prompts = chat_anthropic_double(text=GENERATED)
        result = run_conversation_flow(
            _base_state("asdfghjkl"), dummy_engine, session_id="t-edge-gen"
        )

        assert result["edge_case_type"] == "nonsensical_query"
        # The post-loop discovery hook may append a reach-out offer, so the
        # generated text is the answer's head, not its entirety.
        assert result["answer"].startswith(GENERATED)
        assert not result["answer"].startswith(
            _get_fallback_response("nonsensical_query", False)
        )
        # The generation API was genuinely consulted — the regression's
        # signature was this list staying empty while a template shipped.
        assert len(prompts) == 1

    def test_edge_case_halts_the_pipeline(
        self, hermetic_pipeline, dummy_engine, chat_anthropic_double
    ):
        chat_anthropic_double(text=GENERATED)
        result = run_conversation_flow(
            _base_state("asdfghjkl"), dummy_engine, session_id="t-edge-halt"
        )

        assert result.get("pipeline_halt") is True
        # Retrieval-backed generation never ran for a halted edge case.
        assert dummy_engine.response_generator.calls == []

    def test_prompt_reaching_the_api_pins_the_persona(
        self, hermetic_pipeline, dummy_engine, chat_anthropic_double
    ):
        # The prompt must carry the two guardrails observed failing live:
        # "portfolio" drifting to finance, and invented facts about Noah.
        prompts = chat_anthropic_double(text=GENERATED)
        run_conversation_flow(
            _base_state("asdfghjkl"), dummy_engine, session_id="t-edge-prompt"
        )

        prompt = str(prompts[0]).lower()
        assert "financial planning" in prompt
        assert "do not invent his job title" in prompt


class TestDegradedPathsStayConversational:
    def test_api_failure_ships_the_template(
        self, hermetic_pipeline, dummy_engine, chat_anthropic_double
    ):
        chat_anthropic_double(error=RuntimeError("anthropic unreachable"))
        result = run_conversation_flow(
            _base_state("asdfghjkl"), dummy_engine, session_id="t-edge-down"
        )

        assert result["answer"].startswith(
            _get_fallback_response("nonsensical_query", False)
        )
        assert result.get("pipeline_halt") is True

    def test_empty_llm_response_ships_the_template(
        self, hermetic_pipeline, dummy_engine, chat_anthropic_double
    ):
        chat_anthropic_double(text="   ")
        result = run_conversation_flow(
            _base_state("asdfghjkl"), dummy_engine, session_id="t-edge-empty"
        )

        assert result["answer"].startswith(
            _get_fallback_response("nonsensical_query", False)
        )

    def test_degraded_llm_ships_the_template_not_prompt_text(
        self, hermetic_pipeline, dummy_engine, chat_anthropic_double
    ):
        # When ChatAnthropic construction fails (bad key), create_llm swallows
        # the error and returns a degraded stub that echoes the prompt's tail.
        # That internal text must never reach a visitor — before the degraded
        # flag was checked, "[DEGRADED MODE SYNTHESIS] …prompt…" shipped.
        chat_anthropic_double(init_error=RuntimeError("client rejected config"))
        result = run_conversation_flow(
            _base_state("asdfghjkl"), dummy_engine, session_id="t-edge-degraded"
        )

        assert "[DEGRADED MODE SYNTHESIS]" not in result["answer"]
        assert result["answer"].startswith(
            _get_fallback_response("nonsensical_query", False)
        )


class TestNegativeQueryAnswersHonestly:
    def test_grounded_weakness_question_gets_the_kb_answer(
        self, hermetic_pipeline, dummy_engine, chat_anthropic_double
    ):
        # Persona spec: weakness questions get the honest answer from the KB.
        # Detection still flags negative_query in stage2, but with grounded
        # retrieval the flag is cleared and normal generation answers.
        chat_anthropic_double(text="should not be consulted")
        result = run_conversation_flow(
            _base_state("What is Noah's biggest weakness?"),
            dummy_engine,
            session_id="t-neg-grounded",
        )

        assert result.get("edge_case_detected") is False
        assert not result.get("pipeline_halt")
        assert "Noah has a strong track record" in result["answer"]

    def test_grounded_temporal_question_gets_the_kb_answer(
        self, hermetic_pipeline, dummy_engine, chat_anthropic_double
    ):
        # Same grounded-answer-wins rule: "now"/"currently" flags the query's
        # shape, but a grounded KB answer beats the staleness deflection.
        chat_anthropic_double(text="should not be consulted")
        result = run_conversation_flow(
            _base_state("What is Noah working on now?"),
            dummy_engine,
            session_id="t-temporal-grounded",
        )

        assert result.get("edge_case_detected") is False
        assert not result.get("pipeline_halt")
        assert "Noah has a strong track record" in result["answer"]

    def test_ungrounded_weakness_question_uses_the_edge_response(
        self, hermetic_pipeline, chat_anthropic_double
    ):
        honest = "I can't answer that honestly without my knowledge base behind it."
        prompts = chat_anthropic_double(text=honest)
        empty_engine = DummyRagEngine(chunks=[], response_text="unused")
        result = run_conversation_flow(
            _base_state("What is Noah's biggest weakness?"),
            empty_engine,
            session_id="t-neg-ungrounded",
        )

        assert result["answer"].startswith(honest)
        # The prompt must instruct honesty, not the old strengths-dodge.
        prompt = str(prompts[0]).lower()
        assert "do not substitute praise" in prompt
        assert "focuses on strengths" not in prompt

    def test_previous_self_knowledge_turn_does_not_hijack_a_weakness_question(
        self, hermetic_pipeline, dummy_engine, chat_anthropic_double
    ):
        # Regression: the self-knowledge keyword fallback matched the PREVIOUS
        # turn's user message (chat_history's last user entry at stage4 time),
        # so any architecture question one turn earlier hijacked the current
        # grounded weakness question into self-knowledge injection.
        chat_anthropic_double(text="should not be consulted")
        state = _base_state("What is Noah's biggest weakness?")
        state["chat_history"] = [
            {"role": "user", "content": "How does your retrieval pipeline work?"},
            {
                "role": "assistant",
                "content": "Retrieval runs through pgvector against Noah's knowledge base.",
            },
        ]
        result = run_conversation_flow(
            state, dummy_engine, session_id="t-neg-no-hijack"
        )

        chunks = result.get("retrieved_chunks") or []
        assert not any(
            (c.get("source") == "self_knowledge") for c in chunks if isinstance(c, dict)
        )
        assert "Noah has a strong track record" in result["answer"]


class TestMetaTeachingShipsFromThePipeline:
    def test_how_did_you_detect_gets_the_generated_explanation(
        self, hermetic_pipeline, dummy_engine, chat_anthropic_double
    ):
        # Regression: stage5's meta-teaching branch referenced its `update`
        # dict before assignment; the UnboundLocalError was swallowed by a
        # broad except and every meta-teaching request silently fell through
        # to normal generation — the branch was dead code.
        explanation = "I matched your message against the off-topic keyword set."
        prompts = chat_anthropic_double(text=explanation)
        # "explain the detection", not "how did you detect": the latter is
        # claimed first by stage5's conversation-logic self-explanation branch
        # (pre-existing precedence, kept as-is).
        state = _base_state("explain the detection")
        state["chat_history"] = [
            {"role": "user", "content": "what's the best pizza in Vegas?"},
            {
                "role": "assistant",
                "content": (
                    "Pizza is outside my scope. I can cover Noah's projects, "
                    "his background, or my own pipeline instead."
                ),
            },
        ]
        state["session_memory"].update(
            {
                "last_edge_case": "off_topic",
                "last_edge_case_query": "what's the best pizza in Vegas?",
            }
        )
        result = run_conversation_flow(
            state, dummy_engine, session_id="t-meta-teaching"
        )

        assert result["answer"].startswith(explanation)
        assert len(prompts) == 1
