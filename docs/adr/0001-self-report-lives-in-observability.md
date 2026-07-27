# Self-measurement lives in observability, not evaluation

The system needs a single place that owns what it can prove about itself right now —
latency, volume, chunk counts, node counts — so visitor-facing content renders measured
values instead of literals. The obvious home was the (empty) evaluation package, but
"evaluation" was already carrying two meanings in this repo: runtime quality gates inside
the pipeline, and offline judging of output in the tests. Adding self-reporting would
have made it three.

We put self-reporting in the observability package instead, and hold the line that
**observability is the system reporting on itself, while evaluation is us judging the
system from outside.** The evaluation package is reserved for the offline harness, which
consumes these measurements rather than duplicating them.

## Consequences

A reader looking for "where do the numbers come from" will not find them under
`evaluation/`. That misdirection is the cost of keeping the word unambiguous, and it is
the reason this decision is written down.
