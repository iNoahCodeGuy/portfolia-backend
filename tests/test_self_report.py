"""Behavioral tests for the self-report snapshot (ticket 01, ADR-0001/0002).

Seam: the SelfReporter public interface, with the Supabase client doubled at
the network boundary. Everything inside the boundary runs real. Expected
values are known-good literals or worked examples — never recomputed the way
the module computes them.
"""

import pytest

from assistant.observability.self_report import SelfReporter


class TestPipelineFacts:
    """Node count and names come from the pipeline definition, not literals."""

    def test_node_count_is_the_real_pipeline_length(self, supabase_double):
        report = SelfReporter(client=supabase_double()).snapshot()
        # Known-good literal: the advertised pipeline is 22 nodes.
        assert report.node_count.value == 22
        assert report.node_count.sufficient

    def test_node_names_span_the_pipeline_in_order(self, supabase_double):
        report = SelfReporter(client=supabase_double()).snapshot()
        names = report.node_names.value
        assert names[0] == "initialize_conversation_state"
        assert names[-1] == "update_memory"
        # The post-loop logging node is not part of the advertised pipeline.
        assert "log_and_notify" not in names

    def test_node_names_are_unambiguous(self, supabase_double):
        # Regression: the stage-1 router's __name__ used to be
        # "classify_intent", colliding with the stage-2 node and making the
        # self-description list one node twice.
        names = SelfReporter(client=supabase_double()).snapshot().node_names.value
        assert "classify_message_intent" in names
        assert len(names) == len(set(names))

    def test_pipeline_facts_carry_provenance(self, supabase_double):
        report = SelfReporter(client=supabase_double()).snapshot()
        assert "PIPELINE" in report.node_count.source


def _messages(latencies, created_at):
    return [{"latency_ms": v, "created_at": created_at} for v in latencies]


def _recent_iso():
    from datetime import datetime, timedelta, timezone
    return (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()


def _stale_iso():
    from datetime import datetime, timedelta, timezone
    return (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()


class TestDatabaseFacts:
    """Measured values from seeded rows — worked examples, not recomputation."""

    def test_latency_aggregates_match_a_worked_example(self, supabase_double):
        # 100 samples of 1..100 ms: average is 50.5, nearest-rank p95 is 95.
        double = supabase_double(
            {"messages": _messages(range(1, 101), _recent_iso())})
        report = SelfReporter(client=double).snapshot()
        assert report.avg_latency_ms.value == 50.5
        assert report.p95_latency_ms.value == 95
        assert report.message_volume.value == 100
        assert report.avg_latency_ms.window == "last 7 days"

    def test_chunk_count_reflects_the_seeded_table(self, supabase_double):
        double = supabase_double({"kb_chunks": [{"id": 1}, {"id": 2}, {"id": 3}]})
        report = SelfReporter(client=double).snapshot()
        assert report.chunk_count.value == 3
        assert report.chunk_count.sufficient

    def test_rows_outside_the_window_are_ignored(self, supabase_double):
        # 30 stale rows must not rescue an under-sampled window.
        double = supabase_double({"messages":
                                  _messages(range(1, 11), _recent_iso())
                                  + _messages(range(1, 31), _stale_iso())})
        report = SelfReporter(client=double).snapshot()
        assert report.message_volume.value == 10
        assert not report.avg_latency_ms.sufficient


class TestInsufficiency:
    """Absence of data is a first-class, honest answer."""

    def test_empty_database_yields_zero_volume_but_insufficient_latency(
            self, supabase_double):
        report = SelfReporter(client=supabase_double()).snapshot()
        assert report.message_volume.value == 0
        assert report.message_volume.sufficient  # zero is a provable fact
        assert not report.avg_latency_ms.sufficient
        assert not report.p95_latency_ms.sufficient

    def test_nineteen_samples_insufficient_twenty_sufficient(
            self, supabase_double):
        nineteen = SelfReporter(client=supabase_double(
            {"messages": _messages([10] * 19, _recent_iso())})).snapshot()
        twenty = SelfReporter(client=supabase_double(
            {"messages": _messages([10] * 20, _recent_iso())})).snapshot()
        assert not nineteen.avg_latency_ms.sufficient
        assert twenty.avg_latency_ms.sufficient
        assert twenty.avg_latency_ms.value == 10

    def test_unreachable_database_degrades_to_insufficiency_not_a_crash(
            self, supabase_double):
        report = SelfReporter(client=supabase_double(fail=True)).snapshot()
        assert not report.chunk_count.sufficient
        assert not report.avg_latency_ms.sufficient
        assert "unavailable" in report.chunk_count.insufficient_reason
        # Pipeline facts need no database and stay provable.
        assert report.node_count.sufficient

    def test_the_single_insufficiency_path_renders_honest_absence(self):
        from assistant.observability.self_report import Fact
        fact = Fact.insufficient("avg_latency_ms", "supabase.messages",
                                 "last 7 days", "3 samples in window; need 20")
        assert not fact.sufficient
        assert fact.value is None
        rendered = fact.render()
        assert "not enough data" in rendered
        assert "3 samples in window; need 20" in rendered


class TestSnapshotRendering:
    def test_as_text_renders_every_fact_on_its_own_line(self, supabase_double):
        text = SelfReporter(client=supabase_double()).snapshot().as_text()
        for name in ("node_count", "node_names", "chunk_count",
                     "message_volume", "avg_latency_ms", "p95_latency_ms"):
            assert name in text
