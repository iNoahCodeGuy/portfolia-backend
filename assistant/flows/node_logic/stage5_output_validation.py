"""Output validation — does the generated answer hold up?

Two deterministic checks run over every generated answer, both pure regex
and string work over in-memory text (no LLM judge, no network):

1. verbatim-copy detection — an answer that repeats a retrieved chunk word
   for word sounds like a search engine, not a conversation
2. hallucination_check — checkable claims (percentages, dollar amounts,
   URLs) must be supported by a retrieved chunk or by the facts the
   generation prompt itself states

Split from stage5_generation_nodes because checking an answer is a
different job from producing one, and the two together pushed a single
module past 1,200 lines.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict, List

from assistant.state.conversation_state import ConversationState
from assistant.retrieval.retrieval_constants import (
    GROUNDING_GATE_THRESHOLD,
    RETRIEVAL_SIMILARITY_THRESHOLD,
)

logger = logging.getLogger(__name__)


def _detect_verbatim_copying(answer: str, context_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Detect verbatim copying from context chunks and citation phrases.

    This helper function identifies when the LLM has copied text directly from
    retrieved context chunks instead of synthesizing, which violates the
    anti-plagiarism rule. It also detects repeated "this ai assistant" patterns
    that indicate third-person source material wasn't transformed to first person.

    Args:
        answer: Generated answer text to check
        context_chunks: Retrieved knowledge base chunks used as context

    Returns:
        Dict with:
        - has_verbatim_copying: bool indicating if verbatim copying detected
        - has_citation_phrases: bool indicating if citation phrases found
        - has_third_person_patterns: bool indicating if "this ai assistant" patterns found
        - detected_phrases: List of detected problematic phrases
        - severity: str ("low", "medium", "high") indicating severity
    """
    answer_lower = answer.lower()
    detected_phrases = []

    # Check for citation phrases that indicate verbatim copying
    citation_patterns = [
        "according to the context",
        "based on the provided context",
        "the context states",
        "as mentioned in the context",
        "the context indicates",
        "from the context",
        "the retrieved context",
        "the knowledge base states",
        "as stated in the knowledge base"
    ]

    has_citation_phrases = False
    for pattern in citation_patterns:
        if pattern in answer_lower:
            detected_phrases.append(pattern)
            has_citation_phrases = True

    # Check for repeated "this ai assistant" patterns (third-person source material)
    third_person_patterns = [
        "this ai assistant",
        "the ai assistant",
        "this system is",
        "the system is",
        "portfolia is",
        "portfolia uses",
        "portfolia's system"
    ]

    has_third_person_patterns = False
    third_person_count = 0
    for pattern in third_person_patterns:
        count = answer_lower.count(pattern)
        if count > 0:
            third_person_count += count
            detected_phrases.append(f"{pattern} (x{count})")
            has_third_person_patterns = True

    # Check for verbatim copying by comparing answer text with context chunks
    has_verbatim_copying = False
    if context_chunks:
        for chunk in context_chunks:
            content = chunk.get("content", "")
            if len(content) > 20:  # Only check substantial chunks
                # Check for exact phrase matches (3+ words)
                content_words = content.split()
                for i in range(len(content_words) - 2):
                    phrase = " ".join(content_words[i:i+3]).lower()
                    if len(phrase) > 15 and phrase in answer_lower:
                        # Check if it's a common phrase or likely verbatim
                        if phrase not in detected_phrases:
                            detected_phrases.append(f"verbatim: '{phrase[:50]}...'")
                            has_verbatim_copying = True

    # Determine severity
    severity = "low"
    if has_verbatim_copying or third_person_count > 2:
        severity = "high"
    elif has_citation_phrases or third_person_count > 0:
        severity = "medium"

    return {
        "has_verbatim_copying": has_verbatim_copying,
        "has_citation_phrases": has_citation_phrases,
        "has_third_person_patterns": has_third_person_patterns,
        "detected_phrases": detected_phrases,
        "severity": severity
    }


def _remove_repeated_chunk_phrases(text: str) -> str:
    """Remove repeated phrases that indicate verbatim chunk copying.

    Detects phrases like "I'm built on a modern, scalable tech stack: **backend/core**: python 3.11+..."
    that appear multiple times and removes duplicates.
    """
    # Common repeated patterns from chunks
    patterns_to_check = [
        r"I'm built on a modern, scalable tech stack:.*?python 3\.11\+",
        r"the backend stack is:.*?python 3\.11\+",
    ]

    result = text
    for pattern in patterns_to_check:
        matches = list(re.finditer(pattern, result, flags=re.IGNORECASE | re.DOTALL))
        if len(matches) > 1:
            # Keep first occurrence, remove rest
            for match in reversed(matches[1:]):  # Process from end to preserve indices
                result = result[:match.start()] + result[match.end():]
            logger.debug(f"Removed {len(matches)-1} duplicate occurrences of chunk phrase")

    return result


# Facts stated verbatim in the generation system prompt
# (assistant/core/response_generator.py) are legitimate grounding alongside
# retrieved chunks — the model is *supposed* to know them without retrieval.
# The node count and thresholds are derived, not typed, so this list cannot
# drift away from the values the prompt actually states.
_PROMPT_GROUNDED_STATIC_FACTS = """
75.51% 65.6% 72.07% 58% 48% 47.81% 58.13% 81% 10% 47% 26% 50%
1536 dimensions 2021
https://github.com/iNoahCodeGuy
https://www.linkedin.com/in/noah-de-la-calzada-250412358/
https://github.com/iNoahCodeGuy/portfolia-backend
https://github.com/iNoahCodeGuy/Predicting-Employee-Attrition-Using-Logistic-Regression
https://github.com/iNoahCodeGuy/Predicting-Employee-Attrition-Using-Naive-Bayes
https://github.com/iNoahCodeGuy/Customer_Segmentation_decision_trees
""".lower()


def _prompt_grounded_facts() -> str:
    """Facts the prompt states, with the derived values filled in.

    Deferred to call time because the node count comes from the pipeline
    module, which imports this one. Derived rather than typed so the node
    count and thresholds here can never contradict what the prompt says.
    """
    from assistant.flows.conversation_flow import PIPELINE_NODE_NAMES

    return (
        f"{_PROMPT_GROUNDED_STATIC_FACTS} {len(PIPELINE_NODE_NAMES)} nodes "
        f"{RETRIEVAL_SIMILARITY_THRESHOLD:.2f} {GROUNDING_GATE_THRESHOLD:.2f}"
    )

_PERCENT_RE = re.compile(r"\d+(?:\.\d+)?%")
_DOLLAR_RE = re.compile(r"\$[\d,]+(?:\.\d+)?")
_URL_RE = re.compile(r"https?://[^\s)\]}\"']+")


def _find_unsupported_claims(answer: str, chunks: List[Dict[str, Any]]) -> List[str]:
    """Return checkable claims in the answer that no source supports.

    Checks the high-signal, low-false-positive claim types: percentages,
    dollar amounts, and URLs. Support = retrieved chunk text or the facts
    the generation prompt itself states.
    """
    corpus = (
        " ".join(chunk.get("content", "") for chunk in chunks).lower()
        + " "
        + _prompt_grounded_facts()
    )
    findings: List[str] = []

    for pct in _PERCENT_RE.findall(answer):
        # "75.51%" is supported by either "75.51%" or a bare "75.51"
        if pct.lower() not in corpus and pct[:-1] not in corpus:
            findings.append(pct)

    for amount in _DOLLAR_RE.findall(answer):
        if amount.lower() not in corpus:
            findings.append(amount)

    for url in _URL_RE.findall(answer):
        cleaned = url.rstrip(".,;:!?").lower()
        if cleaned not in corpus:
            findings.append(cleaned)

    return findings


def hallucination_check(state: ConversationState) -> ConversationState:
    """Verify the draft's checkable claims against its sources.

    Deterministic (no LLM call): percentages, dollar amounts, and URLs in
    the draft must appear in the retrieved chunks or in the facts the
    generation prompt states. Anything unsupported is a finding.

    Rollout is controlled by HALLUCINATION_GATE:
    - "log" (default): findings are logged and recorded in
      analytics_metadata; the answer ships unchanged. Used to measure the
      false-positive rate before enforcement.
    - "enforce": findings replace the draft with a graceful fallback and
      set hallucination_safe=False.
    - "off": skip the check entirely.

    Performance: <5ms (regex over in-memory strings).
    """
    mode = os.getenv("HALLUCINATION_GATE", "log").lower()
    draft = state.get("draft_answer") or ""

    if mode == "off" or not draft:
        state["hallucination_safe"] = True
        return state

    # Non-RAG paths (greetings, forms, self-knowledge) carry no retrieved
    # factual sources to verify against.
    checkable_chunks = [
        c for c in state.get("retrieved_chunks", [])
        if c.get("source") != "self_knowledge"
    ]
    if not checkable_chunks:
        state["hallucination_safe"] = True
        return state

    findings = _find_unsupported_claims(draft, checkable_chunks)
    if not findings:
        state["hallucination_safe"] = True
        return state

    state.setdefault("analytics_metadata", {})["hallucination_findings"] = findings

    if mode == "enforce":
        logger.warning(f"🚫 Hallucination gate (enforce): unsupported claims {findings}")
        state["hallucination_safe"] = False
        state["draft_answer"] = (
            "I want to be careful not to overstate anything here — part of what "
            "I'd normally cite didn't come back from my knowledge base. Ask that "
            "again, or narrow it down, and I'll give you the grounded version."
        )
    else:
        logger.warning(
            f"⚠️ Hallucination gate (log): unsupported claims {findings} — shipping unchanged"
        )
        state["hallucination_safe"] = True

    return state
