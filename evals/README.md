# evals/

Measurement of what the knowledge base can answer. Not part of the runtime.

## Files

- **`probe_bank.json`** — curated questions organised by visitor persona
  (recruiter, hiring manager, client, student, tech-curious) plus
  `logged_visitor`, which holds real queries mined from production
  `retrieval_logs`. Each probe carries a `kind`:
  - `coverage` — the knowledge base should answer this, phrased the way a
    visitor actually types rather than copied from the KB's own question column
  - `paraphrase` — same fact as a coverage probe in deliberately different
    vocabulary, to test whether retrieval survives a vocabulary shift
  - `gap` — believed to have **no** answer in the knowledge base
  - `logged-miss` — a real visitor query that retrieval failed to serve

- **`coverage_map.md` / `.json`** — the recorded outcome of the last run.
  Goes stale the moment `data/*.csv` changes; re-run after any KB edit.

## Running it

```bash
python3 scripts/run_probes.py
python3 scripts/run_probes.py --persona recruiter --out /tmp/recruiter
```

Retrieval only — the runner embeds each probe and runs the same similarity
search production runs, using thresholds imported from
`assistant/retrieval/retrieval_constants.py` so it cannot drift from the
pipeline. It never calls a generation model, so a full run costs embeddings
and finishes in seconds.

It reports; it does not gate. A coverage map's value is the score
distribution, and a pass/fail verdict would throw that away.

## Reading the outcomes

| Outcome | Meaning |
| --- | --- |
| `answers-well` | top similarity ≥ 0.50 |
| `answers-thinly` | clears the grounding gate but with little margin |
| `cannot-answer` | nothing retrieved, or the grounding gate would stop generation |
| `false-confidence` | a `gap` probe that scored ≥ 0.50 |
| `weak-false-confidence` | a `gap` probe that cleared the gate with a small margin |
| `correctly-absent` | a `gap` probe that correctly retrieved nothing usable |

**The false-confidence rows matter most.** A high score on a question the
knowledge base cannot answer is not coverage — it means retrieval hands the
generator topically-adjacent chunks for a question they do not address, which
is the setup for a confident wrong answer. Similarity alone cannot detect this,
which is why `gap` probes are labelled by hand rather than inferred from scores.

## What this is not

Coverage, not quality. Whether a grounded answer reads well, teaches in the
right shape, or sounds like Portfolia is the quality benchmark's job — a
different instrument that has to run generation. See `CONTEXT.md` for the
distinction between **probe bank**, **coverage map**, **gap**, and **quality
benchmark**.
