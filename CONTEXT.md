# Portfolia

A conversational portfolio. Visitors chat with an assistant that answers from a curated
knowledge base about Noah's work, and the assistant is itself the portfolio piece — so
what it says about its own construction has to be true.

## Language

### Core

**Visitor**:
Anyone talking to the assistant. Not segmented by role or intent for routing purposes.
_Avoid_: user, lead, prospect

**Knowledge chunk**:
A single authored unit of knowledge, embedded and retrievable by semantic similarity.
_Avoid_: document, record, row

**Capture flow**:
A multi-step exchange that collects something from a visitor and triggers a real-world
side effect. Recovered from the conversation transcript rather than held in a session.
_Avoid_: form flow, funnel, wizard

### Truthfulness

**Fabrication**:
A claim in shipped output presented as measured fact with nothing behind it. The
distinguishing feature is provenance, not accuracy — a fabricated number that happens to
be correct is still a fabrication.
_Avoid_: fake, placeholder, example data, sample metrics

**Test double**:
A stand-in for an external service so a test can run without network access. Legitimate
and load-bearing; unrelated to fabrication despite both being casually called "fakes."
_Avoid_: fake, mock, stub

**Visitor-facing content**:
Prose the assistant speaks during a conversation. Held to the same truth standard as
published documentation, because it reaches more people than the documentation does.
_Avoid_: copy, content, canned text

**Self-report**:
The set of facts the system can currently prove about itself from its own data. Its
honest answer when data is absent is that data is absent.
_Avoid_: metrics, stats, telemetry

### Answer quality

**Grounded answer**:
An answer whose factual claims trace to retrieved knowledge chunks.
_Avoid_: sourced answer, cited answer

**Degradation**:
A well-formed response that did not come from the real pipeline — fallback text, a
static template, or a generic answer produced after retrieval returned nothing. Distinct
from failure: degradation returns success and looks fine.
_Avoid_: failure, error, outage, fallback

### Measurement

**Observability**:
The system reporting on itself, from its own data, at runtime.
_Avoid_: monitoring, analytics, instrumentation

**Evaluation**:
Judging the system's output from outside it. Never used for runtime self-reporting.
_Avoid_: testing, QA, validation

**Degradation gate**:
An automated check that the pipeline genuinely executed rather than degraded. Runs
offline and answers a binary question.
_Avoid_: smoke test, health check

**Quality benchmark**:
A scored measurement of how good grounded answers are, against a curated set with known
expectations. Distinct from the degradation gate, which says nothing about goodness.
_Avoid_: eval suite, test suite
