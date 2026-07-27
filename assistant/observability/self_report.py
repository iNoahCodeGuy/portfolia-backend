"""Self-report: what the system can currently prove about itself.

This module is the single source of runtime truth for visitor-facing
self-description (ADR-0001, ADR-0002). Every fact it exposes either carries
provenance — where it was measured and over what window — or is explicitly
insufficient. There is exactly one insufficiency path (`Fact.insufficient`),
so "I don't have enough data" is a tested behavior, not a fallback string
someone fills with a comfortable-sounding number.

Observability is the system reporting on itself; evaluation is judging the
system from outside. This module is the former and must never grow the
latter (see CONTEXT.md).

Demo: python3 -m assistant.observability.self_report
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import ceil
from typing import Any, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

#: Measurement window for database-derived facts.
WINDOW_DAYS = 7
_WINDOW_LABEL = f"last {WINDOW_DAYS} days"

#: Minimum in-window samples before latency aggregates are reportable.
#: Below this, a p95 is noise dressed as measurement.
MIN_LATENCY_SAMPLES = 20


@dataclass(frozen=True)
class Fact:
    """One provable statement about the system.

    Either `value` is set and `sufficient` is True, or the fact is
    insufficient and `insufficient_reason` says why. Consumers must render
    honest absence for insufficient facts — never substitute a literal.
    """

    name: str
    value: Any
    source: str
    window: Optional[str] = None
    insufficient_reason: Optional[str] = None

    @property
    def sufficient(self) -> bool:
        return self.insufficient_reason is None

    @classmethod
    def insufficient(cls, name: str, source: str, window: Optional[str],
                     reason: str) -> "Fact":
        """The single shared insufficiency path (ADR-0002)."""
        return cls(name=name, value=None, source=source, window=window,
                   insufficient_reason=reason)

    def render(self) -> str:
        """One human-readable line, honest about absence."""
        where = f" [{self.source}" + (f", {self.window}]" if self.window else "]")
        if not self.sufficient:
            return f"{self.name}: not enough data ({self.insufficient_reason}){where}"
        return f"{self.name}: {self.value}{where}"


@dataclass(frozen=True)
class SelfReport:
    """A snapshot of every fact the system can currently prove about itself."""

    node_count: Fact
    node_names: Fact
    chunk_count: Fact
    message_volume: Fact
    avg_latency_ms: Fact
    p95_latency_ms: Fact

    def facts(self) -> Tuple[Fact, ...]:
        return (self.node_count, self.node_names, self.chunk_count,
                self.message_volume, self.avg_latency_ms, self.p95_latency_ms)

    def as_text(self) -> str:
        return "\n".join(f.render() for f in self.facts())


def _nearest_rank_p95(values: Sequence[float]) -> float:
    """Nearest-rank p95: the value at ceil(0.95 * n) in the sorted sample."""
    ordered = sorted(values)
    index = ceil(0.95 * len(ordered)) - 1
    return ordered[index]


class SelfReporter:
    """Builds SelfReport snapshots.

    The Supabase client is an optional constructor parameter — tests inject
    the shared network-boundary double; production defaults to the real
    client, created lazily so importing this module never touches the
    network.
    """

    _PIPELINE_SOURCE = "assistant.flows.conversation_flow.PIPELINE"
    _MESSAGES_SOURCE = "supabase.messages.latency_ms"
    _CHUNKS_SOURCE = "supabase.kb_chunks"

    def __init__(self, client: Any = None):
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            from assistant.config.supabase_config import get_supabase_client
            self._client = get_supabase_client()
        return self._client

    def snapshot(self) -> SelfReport:
        node_count, node_names = self._pipeline_facts()
        chunk_count = self._chunk_count_fact()
        volume, avg, p95 = self._latency_facts()
        return SelfReport(node_count=node_count, node_names=node_names,
                          chunk_count=chunk_count, message_volume=volume,
                          avg_latency_ms=avg, p95_latency_ms=p95)

    # ── pipeline facts (no I/O) ──────────────────────────────────────────

    def _pipeline_facts(self) -> Tuple[Fact, Fact]:
        # Imported lazily so this module never participates in the flows
        # package's import order.
        from assistant.flows.conversation_flow import PIPELINE_NODE_NAMES

        names = tuple(PIPELINE_NODE_NAMES)
        return (
            Fact("node_count", len(names), self._PIPELINE_SOURCE),
            Fact("node_names", names, self._PIPELINE_SOURCE),
        )

    # ── database facts ───────────────────────────────────────────────────

    def _chunk_count_fact(self) -> Fact:
        try:
            result = (self._get_client().table("kb_chunks")
                      .select("id", count="exact").execute())
        except Exception as exc:  # DB down → honest absence, never a crash
            logger.warning("self-report: kb_chunks unavailable: %s", exc)
            return Fact.insufficient("chunk_count", self._CHUNKS_SOURCE, None,
                                     f"database unavailable: {exc}")
        count = result.count if result.count is not None else len(result.data or [])
        return Fact("chunk_count", count, self._CHUNKS_SOURCE)

    def _latency_facts(self) -> Tuple[Fact, Fact, Fact]:
        cutoff = (datetime.now(timezone.utc)
                  - timedelta(days=WINDOW_DAYS)).isoformat()
        try:
            result = (self._get_client().table("messages")
                      .select("latency_ms,created_at")
                      .gte("created_at", cutoff).execute())
            rows = result.data or []
        except Exception as exc:
            logger.warning("self-report: messages unavailable: %s", exc)
            reason = f"database unavailable: {exc}"
            return tuple(  # type: ignore[return-value]
                Fact.insufficient(name, self._MESSAGES_SOURCE, _WINDOW_LABEL,
                                  reason)
                for name in ("message_volume", "avg_latency_ms",
                             "p95_latency_ms")
            )

        volume = Fact("message_volume", len(rows), self._MESSAGES_SOURCE,
                      _WINDOW_LABEL)

        latencies = [r["latency_ms"] for r in rows
                     if isinstance(r.get("latency_ms"), (int, float))]
        if len(latencies) < MIN_LATENCY_SAMPLES:
            reason = (f"{len(latencies)} samples in window; "
                      f"need {MIN_LATENCY_SAMPLES}")
            avg = Fact.insufficient("avg_latency_ms", self._MESSAGES_SOURCE,
                                    _WINDOW_LABEL, reason)
            p95 = Fact.insufficient("p95_latency_ms", self._MESSAGES_SOURCE,
                                    _WINDOW_LABEL, reason)
            return volume, avg, p95

        avg = Fact("avg_latency_ms", round(sum(latencies) / len(latencies), 1),
                   self._MESSAGES_SOURCE, _WINDOW_LABEL)
        p95 = Fact("p95_latency_ms", _nearest_rank_p95(latencies),
                   self._MESSAGES_SOURCE, _WINDOW_LABEL)
        return volume, avg, p95


def main() -> None:
    """Print the current snapshot (the ticket's one-command demo)."""
    print(SelfReporter().snapshot().as_text())


if __name__ == "__main__":
    main()
