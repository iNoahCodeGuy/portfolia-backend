# The degradation gate runs the whole pipeline against doubles at the network boundary

Every significant failure this system has had was degradation rather than error: the
database outage that returned 200s while retrieval found nothing, a vector index trained
on an empty table, a stale embedding model, a factory constructed without settings that
silently swapped canned text in for generated answers, and an eval helper that scored the
welcome template while reporting green. All of them returned success.

The degradation gate therefore **executes all pipeline nodes for real and substitutes test
doubles only at the network edge** — model APIs and the database. Component-isolated tests
were rejected because the two worst bugs above were wiring and state-modeling faults in
which every component was individually correct. Faking only the network edge makes all
five historical failures assertable, and lets the gate run free and deterministically on
every push, which is what the previous suite could not do.

## Consequences

Because model responses come from doubles, this gate proves the pipeline *ran correctly*
and says nothing about whether answers are *good*. Answer quality belongs to the quality
benchmark, which runs against live APIs on demand. Anyone tempted to assert response
quality here should add it there instead.

Shared doubles live in the root test configuration rather than in individual test files,
so that the no-data and fallback paths they model exist in exactly one place.
