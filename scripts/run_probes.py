"""Run the probe bank against live retrieval and write the coverage map.

What this measures: what the knowledge base can currently ANSWER — coverage,
not goodness. Judging how good a grounded answer reads is the quality
benchmark's job, a different instrument. This script never calls a generation
model; it embeds each probe, runs the same similarity search the pipeline runs,
and records what came back.

It reports rather than gates, for the same reason scripts/verify_kb_parity.py
reports: a coverage map's value is the score distribution, and a pass/fail
verdict would throw that away. Thresholds come from the pipeline's own
constants so this can never drift from what production does.

Usage:
    python3 scripts/run_probes.py                    # full bank
    python3 scripts/run_probes.py --persona recruiter
    python3 scripts/run_probes.py --out evals/coverage_map

Writes <out>.md (human-readable) and <out>.json (machine-readable).
Requires OPENAI_API_KEY and Supabase credentials in the environment.
"""

import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from openai import OpenAI

from assistant.config.supabase_config import get_supabase_client, supabase_settings
from assistant.retrieval.retrieval_constants import (
    GROUNDING_GATE_THRESHOLD,
    RETRIEVAL_SIMILARITY_THRESHOLD,
)

BANK = os.path.join(os.path.dirname(__file__), "..", "evals", "probe_bank.json")
EMBEDDING_MODEL = supabase_settings.embedding_model or "text-embedding-3-small"
MATCH_COUNT = 5
BATCH = 100

# A probe's outcome is decided by the top similarity score against the same
# thresholds the pipeline uses, so "answers well" here means the same thing it
# means in production.
ANSWERS_WELL = 0.50


def classify(top_score, kind=None):
    """Outcome for one probe.

    The important case is `kind == "gap"`: a probe whose answer is known NOT to
    be in the knowledge base (salary, visa status, rates, NDA terms). When one
    of those scores HIGH, that is not coverage — it is retrieval handing the
    generator topically-adjacent chunks for a question they do not answer,
    which is exactly the setup for a confident wrong answer. Those are reported
    as false-confidence, separately from real coverage.
    """
    if top_score is None or top_score < GROUNDING_GATE_THRESHOLD:
        # Either nothing cleared the retrieval floor, or what did would be
        # stopped by the grounding gate before generation.
        return "correctly-absent" if kind == "gap" else "cannot-answer"
    if kind == "gap":
        return "false-confidence" if top_score >= ANSWERS_WELL else "weak-false-confidence"
    if top_score < ANSWERS_WELL:
        return "answers-thinly"
    return "answers-well"


def embed_all(client, questions):
    vectors = []
    for i in range(0, len(questions), BATCH):
        chunk = questions[i : i + BATCH]
        resp = client.embeddings.create(
            model=EMBEDDING_MODEL, input=chunk, encoding_format="float"
        )
        vectors.extend(item.embedding for item in resp.data)
    return vectors


def run(bank, personas=None):
    openai_client = OpenAI(api_key=supabase_settings.openai_api_key)
    supabase = get_supabase_client()

    probes = []
    for persona, items in bank["personas"].items():
        if personas and persona not in personas:
            continue
        for p in items:
            probes.append({**p, "persona": persona})

    if not probes:
        print("No probes selected.", file=sys.stderr)
        sys.exit(1)

    print(f"Embedding {len(probes)} probes...", file=sys.stderr)
    vectors = embed_all(openai_client, [p["question"] for p in probes])

    results = []
    for probe, vector in zip(probes, vectors):
        try:
            resp = supabase.rpc(
                "match_kb_chunks",
                {
                    "query_embedding": vector,
                    "match_threshold": RETRIEVAL_SIMILARITY_THRESHOLD,
                    "match_count": MATCH_COUNT,
                },
            ).execute()
            hits = resp.data or []
        except Exception as exc:  # a failed search is data, not a crash
            results.append({**probe, "error": str(exc), "outcome": "error"})
            continue

        top = hits[0] if hits else None
        top_score = float(top["similarity"]) if top else None
        results.append(
            {
                **probe,
                "top_score": top_score,
                "outcome": classify(top_score, probe.get("kind")),
                "top_chunk": (top["content"][:160] if top else None),
                "hit_count": len(hits),
            }
        )
    return results


def render_markdown(results, bank_size):
    counts = Counter(r["outcome"] for r in results)
    scored = [r["top_score"] for r in results if r.get("top_score") is not None]
    lines = [
        "# Coverage map",
        "",
        "What the knowledge base can answer today, measured by running the probe",
        "bank against live retrieval. Coverage only — this says nothing about how",
        "good the generated answers read.",
        "",
        f"Probes run: **{len(results)}** of {bank_size} in the bank.",
        "",
        f"Retrieval floor: {RETRIEVAL_SIMILARITY_THRESHOLD:.2f} · "
        f"grounding gate: {GROUNDING_GATE_THRESHOLD:.2f} · "
        f"answers-well at: {ANSWERS_WELL:.2f}",
        "",
        "| Outcome | Probes |",
        "| --- | --- |",
    ]
    for outcome in (
        "answers-well",
        "answers-thinly",
        "cannot-answer",
        "false-confidence",
        "weak-false-confidence",
        "correctly-absent",
        "error",
    ):
        if counts.get(outcome):
            lines.append(f"| {outcome} | {counts[outcome]} |")
    if scored:
        lines += [
            "",
            f"Median top score: {sorted(scored)[len(scored) // 2]:.3f} · "
            f"min {min(scored):.3f} · max {max(scored):.3f}",
        ]

    lines += [
        "",
        "## False confidence — the knowledge base has no answer, but retrieval looks confident",
        "",
        "These probes ask things the knowledge base provably does not contain.",
        "A high score here is not coverage: it means retrieval hands the generator",
        "topically-adjacent chunks for a question they do not answer. This is where",
        "a confident wrong answer comes from, and similarity alone cannot detect it.",
        "",
    ]
    fc = [r for r in results if r["outcome"] in ("false-confidence", "weak-false-confidence")]
    if not fc:
        lines.append("None.")
    for r in sorted(fc, key=lambda r: -(r["top_score"] or 0)):
        lines.append(
            f"- **[{r['persona']}]** {r['question']} — {r['top_score']:.3f}"
        )

    lines += ["", "## Gaps — probes retrieval cannot serve", ""]
    gaps = [r for r in results if r["outcome"] in ("cannot-answer", "error")]
    if not gaps:
        lines.append("None.")
    for r in sorted(gaps, key=lambda r: (r["persona"], r["question"])):
        score = f"{r['top_score']:.3f}" if r.get("top_score") is not None else "no hits"
        lines.append(f"- **[{r['persona']}]** {r['question']}")
        lines.append(f"  - top score {score} · expected: {r['expected_source']}")
        lines.append(f"  - _{r['rationale']}_")

    lines += ["", "## Thin coverage — retrieved, but the margin is small", ""]
    thin = [r for r in results if r["outcome"] == "answers-thinly"]
    if not thin:
        lines.append("None.")
    for r in sorted(thin, key=lambda r: r["top_score"]):
        lines.append(
            f"- **[{r['persona']}]** {r['question']} — {r['top_score']:.3f}"
        )

    lines += ["", "## Full results by persona", ""]
    for persona in sorted({r["persona"] for r in results}):
        rows = [r for r in results if r["persona"] == persona]
        lines += [f"### {persona}", "", "| Probe | Kind | Top score | Outcome |", "| --- | --- | --- | --- |"]
        for r in sorted(rows, key=lambda r: -(r.get("top_score") or 0)):
            score = f"{r['top_score']:.3f}" if r.get("top_score") is not None else "—"
            q = r["question"].replace("|", "\\|")
            lines.append(f"| {q} | {r['kind']} | {score} | {r['outcome']} |")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persona", action="append", help="limit to persona(s)")
    parser.add_argument("--out", default="evals/coverage_map", help="output path without extension")
    args = parser.parse_args()

    with open(BANK, encoding="utf-8") as f:
        bank = json.load(f)
    bank_size = sum(len(v) for v in bank["personas"].values())

    results = run(bank, personas=args.persona)

    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump({"results": results}, f, indent=2)
        f.write("\n")
    markdown = render_markdown(results, bank_size)
    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write(markdown.rstrip("\n") + "\n")

    counts = Counter(r["outcome"] for r in results)
    print(
        f"{len(results)} probes: "
        + ", ".join(f"{v} {k}" for k, v in counts.most_common()),
        file=sys.stderr,
    )
    print(f"Wrote {args.out}.md and {args.out}.json", file=sys.stderr)


if __name__ == "__main__":
    main()
