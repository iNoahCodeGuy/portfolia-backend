"""Content block generators for enterprise-focused conversation responses.

Visitor-facing prose lives here, so this module is documentation as much as
code — held to the same truth standard as anything published (ADR-0002).
Every latency, count, percentage, and cost a visitor sees is rendered from a
SelfReport snapshot; none is written as a literal. When the snapshot lacks a
fact, blocks say so rather than filling the gap with a plausible number.

Blocks that need measurements take `report: SelfReport` and stay pure
functions of it, which is what makes them testable without any doubles.
"""

from __future__ import annotations

from typing import Iterable, List, Tuple

from assistant.config.supabase_config import supabase_settings
from assistant.observability.self_report import Fact, SelfReport
from assistant.retrieval.retrieval_constants import (
    GROUNDING_GATE_THRESHOLD,
    RETRIEVAL_SIMILARITY_THRESHOLD,
)

#: What a block says when the snapshot cannot back a number.
_NO_DATA = "not enough data yet"


def _measured(fact: Fact, unit: str = "") -> str:
    """Render a fact's value, or an honest absence — never a substitute.

    Only safe where the result stands alone (a table cell, a list item).
    Inlined mid-sentence it produces "holding not enough data yet knowledge
    chunks", so sentences use the phrase helpers below instead.
    """
    if not fact.sufficient:
        return _NO_DATA
    return f"{fact.value}{unit}"


def _phrase(fact: Fact, present: str, absent: str) -> str:
    """Pick a grammatical clause for a fact's presence or absence.

    `present` is formatted with the fact's value as {value}.
    """
    return present.format(value=fact.value) if fact.sufficient else absent


def _latency_sentence(report: SelfReport) -> str:
    """One sentence about measured latency, or one admitting there is none."""
    if not report.avg_latency_ms.sufficient:
        return (f"I can't report latency yet — {report.avg_latency_ms.insufficient_reason}. "
                "I'd rather say that than quote a number I didn't measure.")
    window = report.avg_latency_ms.window or "the measured window"
    return (f"Measured end-to-end latency over {window}: "
            f"{report.avg_latency_ms.value} ms average, "
            f"{report.p95_latency_ms.value} ms at p95, across "
            f"{_measured(report.message_volume)} turns.")


def cost_latency_grounded_block(report: SelfReport) -> Tuple[List[str], str]:
    """Summarize measured latency and volume, or admit the absence of both.

    Cost per turn is deliberately absent: nothing in the system measures it,
    so there is no honest number to show (ADR-0002).
    """

    bullets = [
        f"Average latency: {_measured(report.avg_latency_ms, ' ms')}.",
        f"p95 latency: {_measured(report.p95_latency_ms, ' ms')}.",
        f"Turns measured: {_measured(report.message_volume)}.",
    ]
    # The source line must not claim measurement when nothing was measured —
    # that is the same lie as an invented number, just one level up.
    if report.avg_latency_ms.sufficient:
        window = report.avg_latency_ms.window or "the measured window"
        source = f"Measured from {report.avg_latency_ms.source} ({window})"
    else:
        source = f"No measurement available — {report.avg_latency_ms.insufficient_reason}"
    return bullets, source


def fun_facts_block() -> str:
    """Generate fun facts about Noah.

    Returns:
        Markdown list of interesting personal facts.
    """
    return (
        "- Noah competed in 10 MMA fights (8 amateur including two title bouts, 2 professional).\n"
        "- He coaches kids BJJ (ages 6-12) and amateur MMA fighters at Xtreme Couture in Vegas.\n"
        "- He started coding in August 2024 after watching AlphaZero beat Stockfish at chess."
    )


def mma_fight_link() -> str:
    """Get Noah's featured MMA fight link.

    Returns:
        Formatted message with YouTube fight link.
    """
    link = supabase_settings.youtube_fight_link
    if not link:
        return "Noah has MMA fight footage; the link isn't configured on this deployment."
    return f"Watch Noah's featured fight: {link}"


def format_code_snippet(
    code: str,
    file_path: str,
    language: str = "python",
    description: str = "",
    branch: str = "main"
) -> str:
    """Format a code snippet with file path, description, and enterprise prompt.

    Args:
        code: The actual code content
        file_path: Relative path to the file (e.g., "assistant/core/rag_engine.py")
        language: Programming language for syntax highlighting
        description: Optional description of what the code does
        branch: Git branch name

    Returns:
        Formatted markdown code block with metadata
    """
    header_lines = [f"File: `{file_path}` @ `{branch}`"]
    if description:
        header_lines.append(f"Purpose: {description}")

    code_block = f"```{language}\n{code}\n```"

    # No closing question. Endings are owned by the discovery hook — a menu
    # emitted here would be stripped downstream anyway, and content blocks
    # that manufacture the pattern the voice gate exists to remove are how
    # producer and eraser ended up fighting across three pipeline stages.
    return "\n".join(header_lines + ["", code_block])


def format_import_explanation(
    import_name: str,
    tier: str,
    explanation: str,
    enterprise_concern: str = "",
    enterprise_alternative: str = "",
    when_to_switch: str = ""
) -> str:
    """Format an import explanation with enterprise context.

    Args:
        import_name: Name of the import/library (e.g., "openai", "supabase")
        tier: Explanation tier (1, 2, or 3)
        explanation: Main explanation text
        enterprise_concern: Optional enterprise-level concerns
        enterprise_alternative: Optional enterprise replacement options
        when_to_switch: Optional guidance on when to switch

    Returns:
        Formatted markdown explanation
    """
    sections = [f"### 📦 {import_name.upper()}\n"]
    sections.append(explanation)

    if tier in ["2", "3"] and enterprise_concern:
        sections.append(f"\n**Enterprise Concerns**: {enterprise_concern}")

    if tier == "3" and enterprise_alternative:
        sections.append(f"\n**Enterprise Alternative**: {enterprise_alternative}")

    if tier == "3" and when_to_switch:
        sections.append(f"\n**When to Switch**: {when_to_switch}")

    return "\n".join(sections)


# ============================================================================
# INTELLIGENT RESUME DISTRIBUTION - SUBTLE AVAILABILITY MENTIONS (Mode 2)
# ============================================================================
# These functions generate natural, non-pushy availability mentions when
# hiring signals are detected. See docs/features/INTELLIGENT_RESUME_DISTRIBUTION.md
# and docs/context/CONVERSATION_PERSONALITY.md Section 6.1 for full specification.


# ============================================================================
# RUNTIME AWARENESS - SELF-REFERENTIAL TEACHING BLOCKS
# ============================================================================
# These functions enable Portfolia to explain her own architecture as teaching
# examples. See docs/context/PORTFOLIA_LANGGRAPH_CONTEXT.md for full specification.


def rag_pipeline_explanation(report: SelfReport) -> str:
    """Explain the retrieval pipeline, with counts and latency measured."""
    return f"""Perfect — let me show you what happens under the hood when you ask me a question. This is the full retrieval-augmented generation pipeline in action.

🔹 Query Embedding (text-embedding-3-small)
First, I convert your question into a 1536-dimensional vector using OpenAI's embedding model. This captures the semantic meaning of your query — so "What's your backend?" and "How's your system designed?" map to similar vectors even though the words are different.

🔹 Vector Search (pgvector in Supabase)
Next, I compare your query embedding against {_phrase(report.chunk_count, "{value} knowledge chunks", "the knowledge chunks")} stored in Supabase using cosine similarity, through the `match_kb_chunks` RPC. Lower distance means higher relevance. I run one recall-oriented pass with a {RETRIEVAL_SIMILARITY_THRESHOLD:.2f} similarity floor — deliberately permissive, because the quality control lives one stage later: a {GROUNDING_GATE_THRESHOLD:.2f} grounding gate decides whether generation proceeds at all. The index is HNSW.

🔹 Context Assembly
I take the matched chunks, concatenate them with proper citations, add conversation history for continuity, and build the LLM prompt. This is where grounding happens — every fact I state comes from a specific chunk ID I can trace back to.

🔹 LLM Generation (Claude Sonnet 4.5)
I pass the assembled context to Anthropic Claude Sonnet 4.5. The answer is built from the retrieved information rather than improvised.

🔹 Analytics Logging
Finally, I store the query, answer, latency, and token counts to Supabase. That's what lets me answer questions about my own performance with measurements instead of guesses.

The whole thing runs as {_phrase(report.node_count, "{value} nodes", "a sequence of nodes")}. {_latency_sentence(report)}

I don't track cost per query, so I can't give you that one — it isn't measured, and I'd rather say so than invent it."""


def pgvector_query_example() -> str:
    """Generate example pgvector SQL query with explanation.

    Returns:
        Formatted SQL query with inline comments.
    """
    return """
**Here's the vector search I run.** It goes through a Supabase RPC rather than
raw SQL from the application, so the query plan lives with the schema:

```sql
-- match_kb_chunks: cosine similarity over the embedded knowledge base
SELECT
  id,
  doc_id,
  section,
  content,
  1 - (embedding <=> query_embedding) AS similarity
FROM kb_chunks
WHERE 1 - (embedding <=> query_embedding) > match_threshold
ORDER BY embedding <=> query_embedding   -- lower distance first
LIMIT match_count;
```

**Explanation**:
- `<=>` is pgvector's cosine distance operator; `1 - distance` gives similarity
""" + (
        f"- Production passes a {RETRIEVAL_SIMILARITY_THRESHOLD:.2f} match_threshold — one "
        f"recall-oriented pass; a separate {GROUNDING_GATE_THRESHOLD:.2f} grounding gate then\n"
        "  decides whether generation proceeds at all\n"
    ) + """- The index is HNSW — chosen after an IVFFLAT index built on an empty table
  produced degenerate centroids and near-random retrieval, which is its own
  story

I won't quote you a query latency here: only end-to-end turn latency is
measured, so a per-query number would be invented.
"""


def conversation_flow_diagram(report: SelfReport) -> str:
    """Render the pipeline from its real node list, in execution order."""
    if not report.node_names.sufficient:
        return f"\nI can't read my own pipeline definition right now — {_NO_DATA}.\n"

    names = report.node_names.value
    steps = "\n".join(f"   ↓\n{name}" for name in names)

    return f"""
**My Conversation Pipeline** ({_measured(report.node_count)} nodes, LangGraph-style, generated from the pipeline definition itself):

```
User Query
{steps}
   ↓
log_and_notify   (post-loop: always runs, even on short-circuit)
```

**Key Design Decisions**:
- **Classify before retrieve**: greetings and special flows skip the vector search entirely
- **Partial updates**: each node returns a dict the loop merges into the state
- **Deterministic side effects**: the pipeline fires SMS/email/database writes, not the model
- **Observable**: LLM calls traced to LangSmith; each turn's latency recorded

This list is read from the running pipeline, so it can't drift from what actually executes.
"""


def performance_metrics_table(report: SelfReport) -> str:
    """Report measured end-to-end latency, or say plainly that it isn't known.

    Per-node breakdown is not shown because nothing measures it yet — the
    orchestrator times the whole turn, not each node.
    """
    if not report.avg_latency_ms.sufficient:
        return f"""Here's what I can actually measure about my own performance.

Turns recorded in the last 7 days: {_measured(report.message_volume)}.

Average and p95 latency: {_NO_DATA} — {report.avg_latency_ms.insufficient_reason}. I'd rather tell you that than quote a number I didn't measure.

Per-node timings aren't instrumented yet either; the orchestrator times the whole turn. Want to hear how the measurement layer works instead?"""

    return f"""Here's my measured performance over the last 7 days.

| Metric | Measured |
|--------|----------|
| Average end-to-end latency | {_measured(report.avg_latency_ms, ' ms')} |
| p95 end-to-end latency | {_measured(report.p95_latency_ms, ' ms')} |
| Turns measured | {_measured(report.message_volume)} |

Source: {report.avg_latency_ms.source} over {report.avg_latency_ms.window}.

Two honest caveats. These are end-to-end numbers — per-node timings aren't instrumented yet, so I can't tell you which stage dominates. And latency is reported only once there are enough samples to be meaningful, which is why you'll sometimes see me decline to answer this at all.

Want to hear how the measurement layer works, or how retrieval is graded?"""


def architecture_stack_explanation(report: SelfReport) -> str:
    """Walk the real stack, with counts and latency measured."""
    return f"""Let me walk you through my full technical stack — from frontend to observability.

🎨 Frontend
Next.js on Vercel, serving the chat UI at noahdelacalzada.com. Session management is UUID-based, with conversation history passed back on each turn.

⚙️ Backend
FastAPI on Railway, running in Docker — `POST /chat` plus a `GET /health` probe. Orchestration is a LangGraph-style functional pipeline{_phrase(report.node_count, " of {value} nodes", "")}: each node takes the state and returns a partial update the loop merges. No graph engine in the hot path.

📊 Data Layer
Supabase Postgres with the pgvector extension, {_phrase(report.chunk_count, "holding {value} knowledge chunks", "holding the knowledge base")} behind an HNSW index. Row-level security is enabled on the tables carrying visitor data.

🏗️ RAG Architecture
Embeddings use OpenAI text-embedding-3-small (1536 dimensions). Generation runs on Anthropic Claude Sonnet 4.5, with Claude Haiku for intent classification. Retrieval goes through the `match_kb_chunks` RPC, and answers are checked against the chunks they came from.

🧪 QA & Testing
pytest, hermetic by default — the suite runs with no network and no API keys, and live evaluations are opt-in. CI runs it on every push. I don't report a coverage percentage here because nothing publishes one I could read.

🚀 Observability
LangSmith traces LLM calls. Supabase tables record each turn's latency and outcome, which is where the numbers I quote about myself come from. {_latency_sentence(report)}

I don't have cost-per-query or scaling projections for you — nothing measures them, and made-up figures are worse than none."""


# architecture_snapshot() was also deleted. The ticket dispositioned it
# "Ground", and it was — but it had zero callers anywhere in the repo, so no
# visitor could ever reach it, and it duplicated architecture_stack_explanation
# almost entirely. Grounding unreachable prose is upkeep with no payoff; the
# reachable block carries the same content.
#
# cost_analysis_table() and enterprise_scaling_strategy() were deleted here.
# Both invented every figure they showed — competitor pricing, per-query cost,
# ROI multiples, and cost/latency projections at user volumes this system has
# never reached. Nothing measures any of it, so there was no honest version to
# write (ADR-0002). Cost and scaling questions now fall through to knowledge-
# base retrieval, which answers them from curated chunks.


def code_example_retrieval_method() -> str:
    """Generate code example showing actual retrieval implementation.

    Returns:
        Formatted code block with retrieval method.
    """
    return """
**Here's my actual retrieval method** (`assistant/retrieval/pgvector_retriever.py`):

```python
def retrieve(
    self,
    query: str,
    top_k: int = 3,
    threshold: Optional[float] = None,
    doc_id: Optional[str] = None
) -> List[Dict[str, Any]]:
    \"\"\"Retrieve similar chunks from Supabase using pgvector.

    Returns a list of chunk dicts with id, doc_id, section, content,
    similarity, and metadata.
    \"\"\"
    embedding = self.embed(query)
    if not embedding:
        return []          # empty embedding short-circuits, never a silent guess

    result = self.client.rpc(
        'match_kb_chunks',                       # Supabase stored procedure
        {
            'query_embedding': embedding,
            'match_count': top_k,
            'match_threshold': threshold or self.similarity_threshold,
        }
    ).execute()

    return result.data or []
```

**Key Design Patterns**:
1. **Stored procedure**: `match_kb_chunks` keeps the query plan with the schema
2. **Permissive floor, strict gate**: one retrieval pass at """ + f"{RETRIEVAL_SIMILARITY_THRESHOLD:.2f}" + """; a """ + f"{GROUNDING_GATE_THRESHOLD:.2f}" + """ grounding gate then decides whether generation proceeds
3. **Return metadata**: doc_id and section travel with each chunk, so answers are traceable
4. **Fail closed**: an empty embedding returns no chunks rather than matching arbitrarily

This is condensed from the real method — the signature and RPC call are exact; error
handling and logging are trimmed. Want the Supabase stored procedure next?
"""
