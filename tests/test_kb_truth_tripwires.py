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


# --- Voice lints (ticket #6) -------------------------------------------------
# The mechanical half of the persona standard in CLAUDE.local.md. Judgment rules
# (problem-first teaching shape, deadpan register) stay with human/model review;
# only rules a regex can decide honestly live here.

BANNED_PHRASES = [
    "Great question",
    "I'd be happy to",
    "I would be happy to",
    "Let me break that down",
    "That's a really interesting",
    # hype adjectives that do the work evidence should do
    "cutting-edge",
    "state-of-the-art",
    "seamlessly",
    "Perfect for",
]


def _visible_cells():
    """Chunk cells only — skips the CSV header row, which is structural."""
    for name, row_num, cell in _iter_cells():
        if row_num == 1:
            continue
        yield name, row_num, cell


def test_no_emoji_in_the_kb():
    offenders = []
    for name, row_num, cell in _visible_cells():
        for ch in cell:
            # Emoji and pictographs live above the BMP or in the misc-symbols
            # blocks. Em dashes, arrows and typographic quotes are legitimate.
            if ord(ch) > 0x1F000 or 0x2600 <= ord(ch) <= 0x27BF:
                offenders.append(f"{name}:{row_num} {ch!r}")
    assert not offenders, f"emoji in knowledge chunks: {offenders[:10]}"


def test_no_exclamation_points_in_the_kb():
    offenders = []
    for name, row_num, cell in _visible_cells():
        # Markdown image syntax and inequality operators are not enthusiasm.
        prose = re.sub(r"!\[[^\]]*\]", "", cell).replace("!=", "")
        if "!" in prose:
            i = prose.index("!")
            offenders.append(f"{name}:{row_num} ...{prose[max(0, i - 40):i + 10]}")
    assert not offenders, f"exclamation points in knowledge chunks: {offenders[:10]}"


@pytest.mark.parametrize("phrase", BANNED_PHRASES)
def test_banned_register_phrase_is_absent(phrase):
    offenders = [
        f"{name}:{row_num}"
        for name, row_num, cell in _visible_cells()
        if phrase.lower() in cell.lower()
    ]
    assert not offenders, f"'{phrase}' is off-voice; found in: {offenders[:10]}"


# --- Voice lints over Python-authored visitor strings ------------------------
# The KB is not the only place visitor-facing prose lives: several modules
# build answer sections in Python and append them AFTER _enforce_voice_rules
# has run on the body, so the enforcer never sees them. That gap shipped
# "I'd be happy to help connect you with Noah." — a phrase the enforcer
# rewrites when it appears anywhere it can reach.

VISITOR_STRING_MODULES = [
    "assistant/flows/content_blocks.py",
    "assistant/flows/node_logic/stage6_formatting_nodes.py",
    "assistant/flows/node_logic/util_discovery_hooks.py",
    "assistant/flows/capture/constants.py",
]

# Phrases that are off-voice as *authored output*. The generation prompts name
# these same phrases in order to ban them, so prompt modules are not scanned.
BANNED_IN_AUTHORED_STRINGS = [
    "I'd be happy to",
    "I would be happy to",
    "Great question",
    "Let me break that down",
    "That's a really interesting",
]


def _authored_strings(rel_path):
    """Yield every string literal in a module, with its line number."""
    import ast

    path = os.path.join(os.path.dirname(__file__), "..", rel_path)
    tree = ast.parse(open(path, encoding="utf-8").read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.lineno, node.value


@pytest.mark.parametrize("rel_path", VISITOR_STRING_MODULES)
def test_authored_visitor_strings_are_on_voice(rel_path):
    offenders = []
    for lineno, text in _authored_strings(rel_path):
        for phrase in BANNED_IN_AUTHORED_STRINGS:
            if phrase.lower() in text.lower():
                offenders.append(f"{rel_path}:{lineno} [{phrase}]")
    assert not offenders, (
        "off-voice phrasing in authored visitor text:\n" + "\n".join(offenders)
    )


def test_generation_prompt_states_no_purged_accuracy_figure():
    """The 94.75% attrition accuracy was a fabrication (real: 75.51%).

    It was purged from the KB in the 2026-07-30 truth audit, but survived in
    the persona prompt as a voice example — "Ninety-four percent accuracy
    sounds good until…" — which coached the model to say the purged number
    on every turn, out of reach of the CSV lints.
    """
    from assistant.core.response_generator import ResponseGenerator

    prompt = ResponseGenerator(llm=None)._build_role_prompt(
        query="what accuracy did the attrition model get?", context_str="", role=None
    )
    lowered = prompt.lower()
    for purged in ("94.75", "ninety-four percent", "94 percent"):
        assert purged not in lowered, (
            f"purged accuracy figure {purged!r} is back in the generation prompt"
        )
    assert "75.51" in prompt, "the real figure should be stated"
