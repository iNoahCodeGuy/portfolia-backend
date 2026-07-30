"""Fabrication tripwires over the authored knowledge base.

Every pattern here is a claim that was audited against the code or the project
repos, found false or unprovenanced, and purged (2026-07-29 edge-case session,
2026-07-30 KB truth audit — tickets #2/#3). A hit means a purged fabrication
re-entered a knowledge chunk: fix the chunk, not the test. If a claim gains
real provenance later (e.g. an owner-confirmed fact or a repo-published
metric), remove its pattern here in the same commit that restores the claim.

Scans every cell of every data/*.csv so structured files (imports_kb, mma_kb)
are covered alongside Q&A files.
"""

import csv
import glob
import os
import re

import pytest

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

FORBIDDEN = [
    # The dual-threshold retrieval story (never existed; real mechanism is one
    # 0.30 pass + a 0.35 grounding gate — assistant/retrieval/retrieval_constants.py)
    r"dual similarity threshold",
    r"two similarity thresholds",
    r"0\.50?\s*strict",
    r"0\.30?\s*fallback",
    r"lists\s*=\s*100",
    # Stage count (code self-description: 22 nodes across 8 stages, 0-7 plus 1.5)
    r"across 7 stages",
    r"with 7 stages",
    r"\bThe 7 stages\b",
    r"22 nodes across 7\b",
    # Stale knowledge-base size claims (274 chunks / 14 CSVs as of 2026-07-30)
    r"roughly 200 chunks",
    r"over 200 curated",
    # The 94.75% accuracy figure: repo-published figure is 75.51% (confusion
    # matrix in the LR repo; comparison table in the Naive Bayes repo README)
    r"94\.75",
    r"plateau (?:around|at) 83",
    # LangSmith does not trace the Haiku classification call (bare SDK client)
    r"LangSmith[^.]{0,120}?(?:every|all) LLM calls?",
    r"(?:every|all) LLM calls?[^.]{0,80}?LangSmith",
    # Unmeasured metrics in metric position (docs/adr/0002)
    r"tenth of a cent",
    r"150\s*ms",
    r"150 milliseconds",
    # Misc corrected claims
    r"single POST /chat endpoint",
    r"resend\.emails\.send",  # lowercase = the Node.js SDK spelling; Python is Emails.send
]

# Patterns where case is the whole point (the fix differs only by case).
CASE_SENSITIVE = {r"resend\.emails\.send"}


def _iter_cells():
    for path in sorted(glob.glob(os.path.join(DATA_DIR, "*.csv"))):
        name = os.path.basename(path)
        with open(path, encoding="utf-8") as f:
            for row_num, row in enumerate(csv.reader(f), start=1):
                for cell in row:
                    if cell:
                        yield name, row_num, cell


def test_no_purged_fabrication_reenters_the_kb():
    compiled = [
        (p, re.compile(p, 0 if p in CASE_SENSITIVE else re.IGNORECASE))
        for p in FORBIDDEN
    ]
    violations = []
    for name, row_num, cell in _iter_cells():
        for pattern, rx in compiled:
            m = rx.search(cell)
            if m:
                start = max(0, m.start() - 60)
                snippet = cell[start : m.end() + 60].replace("\n", " ")
                violations.append(f"{name}:{row_num} [{pattern}] ...{snippet}...")
    assert not violations, (
        "Purged fabrications found in the knowledge base:\n" + "\n".join(violations)
    )


def test_kb_is_nonempty_and_parseable():
    total = sum(1 for _ in _iter_cells())
    assert total > 500, "data/*.csv parsed to suspiciously few cells"
