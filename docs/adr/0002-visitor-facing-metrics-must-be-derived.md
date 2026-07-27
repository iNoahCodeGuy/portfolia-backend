# Visitor-facing metrics must be derived, never written as literals

The assistant was shipping fabricated measurements to visitors — a hardcoded table
introduced as "my performance breakdown from the last 7 days (1,247 queries)", a chunk
count that was wrong by a factor of three, and a test-coverage figure nothing measured.
These survived an audit that explicitly set out to delete fabricated metrics, because
each one was a plausible-sounding string in a file nobody thought of as documentation.

Visitor-facing content may therefore **contain no numeric literal in a metric position**.
Every latency, count, percentage, and cost is rendered from the self-report module or is
not shown at all, and a test fails the build on violations. Claims that cannot be
grounded in real data — competitor pricing, projected costs at user volumes never
reached, ROI multiples — are deleted rather than relabelled as estimates.

## Considered options

Widening the existing stale-reference guard to cover source was necessary but not
sufficient: pattern lists catch retired product names, not invented numbers. Manual
review was rejected because it is precisely what already failed, twice.

## Consequences

Some blocks get less impressive — a cost table without invented competitor pricing is a
smaller table. That is the intended trade for a portfolio whose entire value is
credibility. The rule also means the honest output when data is missing is a statement
that data is missing, which is a product decision, not just an engineering one.
