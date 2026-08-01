"""One vocabulary decides whether a query is about Portfolia herself.

Regression origin: four keyword lists answered this question independently —
the stage-1 router, stage-4's self-knowledge injection, the prompt builder's
history-window widener, and a model-routing check with no callers. One of
them documented itself as "belt-and-suspenders with stage1". Drift between
them meant a query could be self-referential enough to be routed to
retrieval but not self-referential enough to receive the self-knowledge
context that route exists to deliver.

These tests pin the relationship between the predicates, which is the part
that broke when the lists were separate.
"""

import pytest

from assistant.flows.node_logic.util_self_knowledge import (
    ARCHITECTURE_MARKERS,
    SELF_REFERENTIAL_MARKERS,
    asks_about_this_conversation,
    is_self_referential,
    mentions_own_architecture,
)


class TestBreadthRelationship:
    """The predicates are nested, not merely similar."""

    @pytest.mark.parametrize("marker", SELF_REFERENTIAL_MARKERS)
    def test_architecture_predicate_is_a_superset(self, marker):
        assert mentions_own_architecture(marker), (
            f"{marker!r} routes as self-referential but would miss the "
            "self-knowledge injection it depends on"
        )

    @pytest.mark.parametrize("marker", SELF_REFERENTIAL_MARKERS)
    def test_conversation_predicate_is_a_superset(self, marker):
        assert asks_about_this_conversation(marker)

    @pytest.mark.parametrize("marker", ARCHITECTURE_MARKERS)
    def test_every_architecture_marker_matches(self, marker):
        assert mentions_own_architecture(marker)


class TestRouting:
    def test_direct_questions_about_portfolia(self):
        for query in [
            "tell me about you",
            "How do you work?",
            "what are you",
            "Portfolia",
            "yourself?",
        ]:
            assert is_self_referential(query), query

    def test_questions_about_noah_are_not_self_referential(self):
        """The most important negative case: a query about Noah's work must
        reach the knowledge base, not the self-knowledge chunk."""
        for query in [
            "What is Noah's professional background?",
            "What projects has he built?",
            "Tell me about the attrition model",
            "Does he know SQL?",
        ]:
            assert not is_self_referential(query), query
            assert not mentions_own_architecture(query), query


class TestArchitectureWithoutAddressingHer:
    def test_naming_the_machinery_counts(self):
        for query in [
            "what similarity threshold do you use",  # also self-referential
            "explain pgvector",
            "what happens in stage 4",
            "how does intent classification work",
        ]:
            assert mentions_own_architecture(query), query

    def test_broad_words_alone_do_not_count(self):
        """"built", "vector", "node" appear in ordinary project questions;
        matching them injected self-knowledge into answers that should have
        come from retrieval."""
        for query in [
            "what has Noah built",
            "which projects use vectors",
            "tell me about the node in his diagram",
        ]:
            assert not mentions_own_architecture(query), query


class TestConversationQuestions:
    def test_asking_about_the_exchange_needs_the_transcript(self):
        for query in [
            "what did you just do?",
            "how did you answer that",
            "walk me through this conversation",
        ]:
            assert asks_about_this_conversation(query), query

    def test_ordinary_question_does_not_widen_the_window(self):
        assert not asks_about_this_conversation("What are Noah's projects?")


def test_empty_input_is_safe():
    for predicate in (is_self_referential, mentions_own_architecture, asks_about_this_conversation):
        assert predicate("") is False
        assert predicate(None) is False
