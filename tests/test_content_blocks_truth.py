"""Visitor-facing blocks state only what the system can prove (ticket 02).

Seam: the block functions as pure functions over a SelfReport snapshot — no
doubles needed, because a snapshot is just data. Two obligations per grounded
block: render measured values when the snapshot has them, and render honest
absence when it doesn't (ADR-0002).
"""

import re

import pytest

from assistant.flows import content_blocks
from assistant.observability.self_report import Fact, SelfReport

_SRC = "test"


def _report(*, node_count=22, node_names=("initialize_conversation_state",),
            chunk_count=271, volume=1000, avg=1450.0, p95=2900.0):
    """Build a fully-sufficient snapshot with known values."""
    def fact(name, value, window=None):
        return Fact(name, value, _SRC, window)

    return SelfReport(
        node_count=fact("node_count", node_count),
        node_names=fact("node_names", node_names),
        chunk_count=fact("chunk_count", chunk_count),
        message_volume=fact("message_volume", volume, "last 7 days"),
        avg_latency_ms=fact("avg_latency_ms", avg, "last 7 days"),
        p95_latency_ms=fact("p95_latency_ms", p95, "last 7 days"),
    )


def _starved_report():
    """Snapshot where every database-derived fact is insufficient."""
    def missing(name):
        return Fact.insufficient(name, _SRC, "last 7 days", "no data yet")

    return SelfReport(
        node_count=Fact("node_count", 22, _SRC),
        node_names=Fact("node_names", ("initialize_conversation_state",), _SRC),
        chunk_count=missing("chunk_count"),
        message_volume=missing("message_volume"),
        avg_latency_ms=missing("avg_latency_ms"),
        p95_latency_ms=missing("p95_latency_ms"),
    )


GROUNDED_BLOCKS = [
    "performance_metrics_table",
    "rag_pipeline_explanation",
    "architecture_stack_explanation",
    "conversation_flow_diagram",
]


class TestGroundedBlocksRenderMeasuredValues:
    @pytest.mark.parametrize("name", GROUNDED_BLOCKS)
    def test_block_accepts_a_snapshot(self, name):
        text = getattr(content_blocks, name)(_report())
        assert isinstance(text, str) and text.strip()

    def test_performance_table_reports_measured_latency(self):
        text = content_blocks.performance_metrics_table(
            _report(avg=1450.0, p95=2900.0, volume=1000))
        assert "1450" in text and "2900" in text
        assert "1000" in text

    def test_architecture_blocks_report_the_real_chunk_and_node_counts(self):
        report = _report(chunk_count=271, node_count=22)
        for name in ("architecture_stack_explanation", "rag_pipeline_explanation"):
            text = getattr(content_blocks, name)(report)
            assert "271" in text, f"{name} omits the measured chunk count"
            assert "22" in text, f"{name} omits the measured node count"

    def test_flow_diagram_lists_the_real_pipeline_nodes(self):
        names = ("initialize_conversation_state", "classify_message_intent",
                 "retrieve_chunks", "generate_draft", "update_memory")
        text = content_blocks.conversation_flow_diagram(
            _report(node_names=names, node_count=len(names)))
        for node in names:
            assert node in text

    def test_cost_latency_block_reports_measured_values(self):
        bullets, source = content_blocks.cost_latency_grounded_block(
            _report(avg=1450.0, volume=1000))
        joined = " ".join(bullets)
        assert "1450" in joined and "1000" in joined
        assert "supabase" in source.lower() or "measured" in source.lower()


class TestGroundedBlocksAdmitAbsence:
    # conversation_flow_diagram is excluded: it renders only pipeline facts,
    # which need no I/O and therefore survive a database outage. It has its
    # own absence test below for the case where the pipeline can't be read.
    DB_BACKED = [b for b in GROUNDED_BLOCKS if b != "conversation_flow_diagram"]

    @pytest.mark.parametrize("name", DB_BACKED)
    def test_block_admits_missing_data_instead_of_inventing(self, name):
        text = getattr(content_blocks, name)(_starved_report())
        assert re.search(
            r"not enough data|don't have|no measurements|not measured|"
            r"can't report|isn't measured|do not know",
            text, re.IGNORECASE), (
            f"{name} must say it lacks data, not fill the gap")

    def test_flow_diagram_admits_it_cannot_read_the_pipeline(self):
        report = _starved_report()
        blind = SelfReport(
            node_count=Fact.insufficient("node_count", _SRC, None, "unreadable"),
            node_names=Fact.insufficient("node_names", _SRC, None, "unreadable"),
            chunk_count=report.chunk_count,
            message_volume=report.message_volume,
            avg_latency_ms=report.avg_latency_ms,
            p95_latency_ms=report.p95_latency_ms,
        )
        text = content_blocks.conversation_flow_diagram(blind)
        assert re.search(r"not enough data|can't read", text, re.IGNORECASE)

    def test_cost_latency_block_admits_absence(self):
        bullets, source = content_blocks.cost_latency_grounded_block(
            _starved_report())
        joined = " ".join(bullets) + " " + source
        assert re.search(r"not enough data|don't have|no measurements", joined,
                         re.IGNORECASE)
        # The retired fabrication must not reappear in any form.
        assert "October QA runs" not in joined
        assert "1.3" not in joined

    def test_source_line_never_claims_measurement_it_does_not_have(self):
        _, starved = content_blocks.cost_latency_grounded_block(_starved_report())
        assert "Measured from" not in starved, (
            "claiming measurement with no data is the same lie as a fake number")
        _, real = content_blocks.cost_latency_grounded_block(_report())
        assert "Measured from" in real

    @pytest.mark.parametrize("name", ["architecture_stack_explanation",
                                      "rag_pipeline_explanation"])
    def test_absence_reads_as_a_sentence_not_a_substituted_token(self, name):
        text = getattr(content_blocks, name)(_starved_report())
        # Regression: _measured() inlined mid-sentence produced
        # "holding not enough data yet knowledge chunks".
        assert "not enough data yet knowledge chunks" not in text
        assert "not enough data yet average" not in text
        assert "over not enough data yet turns" not in text

    def test_measurement_window_comes_from_the_fact_not_a_literal(self):
        """Changing WINDOW_DAYS must not leave the prose asserting 7 days."""
        report = _report()
        odd = Fact("avg_latency_ms", 1450.0, _SRC, "last 30 days")
        shifted = SelfReport(
            node_count=report.node_count, node_names=report.node_names,
            chunk_count=report.chunk_count, message_volume=report.message_volume,
            avg_latency_ms=odd,
            p95_latency_ms=Fact("p95_latency_ms", 2900.0, _SRC, "last 30 days"),
        )
        text = content_blocks.architecture_stack_explanation(shifted)
        assert "last 30 days" in text and "last 7 days" not in text
        _, source = content_blocks.cost_latency_grounded_block(shifted)
        assert "last 30 days" in source


class TestFabricationsAreGone:
    """The specific invented values this ticket exists to remove."""

    FABRICATED = [
        "847",      # chunk count (real: 271)
        "1,247",    # invented query volume
        "98%",      # invented coverage
        "95%+",     # invented coverage
        "2.3s",     # invented end-to-end latency
        "3.8s",     # invented p95
        "93.8%",    # invented success rate
        "0.81",     # invented similarity
        "$0.0003",  # untracked cost per query
        "$25/mo", "$270/mo", "$850/mo",  # invented cost projections
        "October QA runs",
        "1.3 s",
        # 2026-07-30 KB truth audit: the attrition accuracy pair had no
        # provenance anywhere. The LR repo's own confusion matrix computes to
        # 75.51% and the Naive Bayes README publishes the same; the real
        # majority-class baseline is 65.6%, not 83%.
        "94.75",
        "plateau at 83",
        "plateau around 83",
    ]

    # Visitor-facing prose is not only in content_blocks: the self-knowledge
    # chunk and the role-welcome copy reach visitors too, and both carried
    # fabricated counts that a content_blocks-only scan could not see.
    VISITOR_FACING_SOURCES = [
        "assistant/flows/content_blocks.py",
        "assistant/flows/node_logic/stage4_retrieval_nodes.py",
        "assistant/core/rag_engine.py",
        "assistant/flows/node_logic/stage2_role_routing.py",
        "assistant/flows/node_logic/chain_of_thought.py",
    ]

    def _sources(self):
        import pathlib
        root = pathlib.Path(content_blocks.__file__).parents[2]
        return {p: (root / p).read_text(encoding="utf-8")
                for p in self.VISITOR_FACING_SOURCES}

    @pytest.mark.parametrize("literal", FABRICATED)
    def test_literal_is_absent_from_the_module(self, literal):
        source = open(content_blocks.__file__, encoding="utf-8").read()
        assert literal not in source, f"fabricated value still present: {literal}"

    @pytest.mark.parametrize("literal", ["847", "1,247", "$0.0003",
                                         "~200 chunks", "0.1 cents", "21-NODE",
                                         "94.75", "plateau at 83",
                                         "plateau around 83"])
    def test_fabricated_counts_absent_from_all_visitor_facing_sources(self, literal):
        offenders = [p for p, text in self._sources().items() if literal in text]
        assert not offenders, f"'{literal}' still shipped by: {offenders}"

    # Vercel is NOT banned: it genuinely hosts the frontend. What's false is
    # describing the *backend* as Vercel serverless (it is FastAPI in Docker
    # on Railway). Streamlit was deleted; the index is HNSW, not IVFFLAT;
    # langgraph is no longer a dependency, so only "-style"/"-inspired"
    # comparisons are honest.
    # IVFFLAT is likewise not banned outright: naming it in the past tense is
    # true and explains why the index is HNSW. What's banned is presenting it
    # as the current index.
    RETIRED_STACK = [
        "Streamlit",
        "with IVFFLAT indexing",
        "IVFFLAT index scan",
        "Vercel serverless",
        "serverless functions on Vercel",
        "LangGraph provides",
        "LangGraph routes",
    ]

    @pytest.mark.parametrize("term", RETIRED_STACK)
    def test_retired_stack_is_not_described_as_current(self, term):
        source = open(content_blocks.__file__, encoding="utf-8").read()
        assert term not in source, f"retired stack still described: {term}"

    def test_backend_host_is_described_truthfully(self):
        text = content_blocks.architecture_stack_explanation(_report())
        assert "Railway" in text, "the backend runs on Railway, not Vercel"

    def test_current_index_is_described_as_hnsw(self):
        source = open(content_blocks.__file__, encoding="utf-8").read()
        assert "HNSW" in source, "the live index is HNSW and should be named"


class TestSelfKnowledgeChunkIsDerived:
    """The most-served self-description must not hardcode its node count.

    Regression: both self-knowledge contexts said "21-NODE PIPELINE" long
    after the pipeline grew to 22, so the single answer a visitor gets for
    "how are you built?" was wrong.
    """

    def test_synthetic_chunk_reports_the_real_node_count(self):
        from assistant.flows.conversation_flow import PIPELINE_NODE_NAMES
        from assistant.flows.node_logic.stage4_retrieval_nodes import (
            _build_self_knowledge_chunk,
        )
        content = _build_self_knowledge_chunk()["content"]
        assert f"MY {len(PIPELINE_NODE_NAMES)}-NODE PIPELINE" in content
        assert "21-NODE" not in content

    def test_no_hardcoded_node_count_in_self_knowledge_sources(self):
        import assistant.core.rag_engine as rag_engine
        import assistant.flows.node_logic.stage4_retrieval_nodes as stage4
        for module in (rag_engine, stage4):
            src = open(module.__file__, encoding="utf-8").read()
            assert "21-NODE" not in src, f"{module.__name__} hardcodes a node count"

    def test_generation_prompt_states_the_real_node_count(self):
        """The persona prompt is the most-served node-count claim of all.

        It said "22 nodes" as a literal, which was right only by luck: the
        same literal read "21" through two pipeline changes before anyone
        noticed. Derive it, so it cannot be wrong again.
        """
        import re

        from assistant.flows.conversation_flow import PIPELINE_NODE_NAMES
        from assistant.core.response_generator import ResponseGenerator

        prompt = ResponseGenerator(llm=None)._build_role_prompt(
            query="what are you?", context_str="", role=None
        )
        counts = {int(n) for n in re.findall(r"(\d+)[ -]node", prompt)}
        counts |= {int(n) for n in re.findall(r"(\d+) nodes", prompt)}
        assert counts, "prompt should state a node count"
        assert counts == {len(PIPELINE_NODE_NAMES)}, (
            f"prompt states node counts {counts}, pipeline has "
            f"{len(PIPELINE_NODE_NAMES)}"
        )

    def test_hallucination_grounded_facts_track_the_real_values(self):
        """Grounded facts must match the constants, or true claims get flagged."""
        from assistant.flows.conversation_flow import PIPELINE_NODE_NAMES
        from assistant.flows.node_logic.stage5_output_validation import (
            _prompt_grounded_facts,
        )
        from assistant.retrieval.retrieval_constants import (
            GROUNDING_GATE_THRESHOLD,
            RETRIEVAL_SIMILARITY_THRESHOLD,
        )

        facts = _prompt_grounded_facts()
        assert f"{len(PIPELINE_NODE_NAMES)} nodes" in facts
        assert f"{RETRIEVAL_SIMILARITY_THRESHOLD:.2f}" in facts
        assert f"{GROUNDING_GATE_THRESHOLD:.2f}" in facts


class TestUngroundableBlocksDeleted:
    @pytest.mark.parametrize("name", ["cost_analysis_table",
                                      "enterprise_scaling_strategy"])
    def test_block_no_longer_exists(self, name):
        assert not hasattr(content_blocks, name), (
            f"{name} invents figures no data can support; it must be deleted")
