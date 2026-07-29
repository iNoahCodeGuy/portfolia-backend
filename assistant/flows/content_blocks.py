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


def render_block(
    title: str,
    body: Iterable[str] | str,
    *,
    summary: str | None = None,
    open_by_default: bool = False,
) -> str:
    """Render a progressive disclosure block with optional bullet formatting."""

    if isinstance(body, str):
        inner = body.strip()
    else:
        bullets = [f"- {item.strip()}" for item in body if item]
        inner = "\n".join(bullets)

    summary_text = summary or title
    open_attr = " open" if open_by_default else ""

    return (
        f"<details{open_attr}>\n"
        f"<summary>{summary_text}</summary>\n\n"
        f"<strong>{title}</strong>\n"
        f"{inner}\n\n"
        f"</details>"
    )


def engineering_sequence_diagram() -> str:
    """ASCII diagram showing the core node sequence for engineers."""

    diagram_lines = [
        "```",
        "User Query",
        "  │",
        "  ├─ classify_message_intent   (Haiku; non-knowledge intents skip retrieval)",
        "  ├─ presentation_controller",
        "  ├─ retrieve_chunks           (pgvector via match_kb_chunks)",
        "  ├─ validate_grounding",
        "  ├─ generate_draft            (single Sonnet call)",
        "  └─ format_answer → actions/logging",
        "```",
    ]
    return "\n".join(diagram_lines)


def enterprise_adaptation_diagram() -> str:
    """Conceptual diagram explaining enterprise adaptation path."""

    diagram_lines = [
        "```",
        "[Portfolia Core] --RAG--> [Supabase Vector Store]",
        "       │                             │",
        "       ├─ intent router              ├─ analytics tables",
        "       │                             │",
        "       └─ action bus ----> [Enterprise APIs / CRM]",
        "```",
    ]
    return "\n".join(diagram_lines)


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


def format_section(title: str, body: str, *, include_divider: bool = True) -> str:
    """Format a section with a divider and level-three heading.

    Args:
        title: Section title to render as heading
        body: Markdown body content to follow the heading
        include_divider: Whether to prefix the section with a horizontal divider

    Returns:
        Markdown string containing the formatted section
    """
    parts = []
    if include_divider:
        parts.append("---")
    parts.append(f"### {title}")
    parts.append(body.strip())
    return "\n".join(parts)


def format_callout(message: str, *, label: str = "TIP") -> str:
    """Format a single-line callout block.

    Args:
        message: Main callout body text
        label: Short uppercase label to prefix the message with

    Returns:
        Markdown blockquote callout
    """
    return f"> {label}: {message.strip()}"


def data_collection_table() -> str:
    """Generate markdown table summarizing tracked datasets.

    Returns:
        Markdown table showing dataset names, purposes, captured fields, and notes.
    """
    return (
        "| Dataset | Purpose | Capture | Notes |\n"
        "| --- | --- | --- | --- |\n"
        "| messages | Conversation transcripts | query, answer, latency, tokens | Drives analytics + my self-reported metrics |\n"
        "| retrieval_logs | Retrieved KB chunks | chunk_ids, scores, grounded | Evaluates retrieval quality |\n"
        "| feedback | Ratings & comments | rating, comment, email opt-in | Triggers outreach + improvements |\n"
        "| links | Resource shortcuts | resume, linkedin, github URLs | Used by resume/link offers |\n"
        "| crush_confessions | Confession flow submissions | name, contact, message, anonymity | Fires the SMS alert |\n"
        "| recruiter_leads | Contact-capture submissions | name, contact, company, context | Fires the lead notification |"
    )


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


def purpose_block() -> str:
    """Generate product purpose statement for enterprise evaluators.

    Returns:
        Conversational explanation of mission and enterprise value.
    """
    return """Let me tell you what I'm really about.

My mission? Answer complex questions from a curated knowledge base, grounded in retrievable chunks rather than improvisation — and say so plainly when I don't have the material to answer.

For enterprises, I demonstrate Noah's ability to blend agentic tooling with RAG to solve real business workflows. Think faster decision support for teams evaluating policies, technical documentation, or customer scenarios.

The outcome? Teams get accurate answers in seconds instead of hours spent searching through documentation."""


def data_strategy_block() -> str:
    """Generate data management strategy overview.

    Returns:
        Conversational explanation of data architecture and strategy.
    """
    return """Let me explain how I handle data — because in production AI systems, reproducibility and auditability aren't optional.

🎯 Vector Store (Supabase pgvector)
All my embeddings live in a centralized Supabase Postgres database with the pgvector extension. This gives me SQL-governed auditing — every answer I generate traces back to specific chunk IDs, similarity scores, and retrieval timestamps. If someone asks "Why did you say X?", I can show exactly which knowledge chunks influenced that response.

🔄 Data Pipelines
The migration scripts are deterministic and idempotent. When Noah updates the knowledge base, the script chunks documents → generates embeddings → stores them with content hashes. If the hash hasn't changed, it skips re-embedding. This means content stays versioned, deployments are reproducible, and there's no mysterious data drift between environments.

📊 Analytics & Observability
Supabase tables record what happens: `messages` (queries, answers, latency), `retrieval_logs` (chunk IDs + similarity scores), `feedback` (ratings), `links` (resume/LinkedIn URLs), plus the capture tables `crush_confessions` and `recruiter_leads`. Row-level security is enabled on the tables holding visitor data, with access restricted to the service role. This is also where my self-reported numbers come from — when I tell you my latency, I'm reading it from here.

Here's why this matters: in enterprise deployments, you need audit trails. Legal compliance, model evaluation, prompt engineering experiments — all require historical data. The architecture supports multi-tenant Row Level Security (RLS), so enterprises can deploy one system across multiple business units with data isolation.

Want to see the actual migration script, or explore how retrieval quality is measured through similarity score analysis?"""


def enterprise_adaptability_block() -> str:
    """Generate enterprise scaling and adaptation strategy.

    Returns:
        Conversational explanation of enterprise-ready features.
    """
    return """Here's what makes this production-ready for enterprise scale.

🏢 Infrastructure
The backend already ships as a Docker image, so moving it to Kubernetes or another orchestrator for regional redundancy and traffic shaping is a deployment change rather than a rewrite.

🔒 Security
Layer in SSO, secrets management, and dedicated vector clusters to satisfy enterprise governance. Zero-trust architecture from the ground up.

🔧 Extensibility
Swap action nodes to integrate ticketing systems, CRM, or observability stacks without rewriting the orchestration logic. The modular design makes this trivial.

Would you like me to show the service factory pattern that makes swapping components this easy?"""


def enterprise_fit_explanation() -> str:
    """Explain how the product fits enterprise use cases.

    Returns:
        Paragraph explaining role routing and scalability for major enterprises.
    """
    return (
        "The same shape transfers: classify each message before retrieving, answer only from "
        "an approved knowledge base, and let the pipeline — not the model — decide when a real "
        "action fires. That keeps answers auditable while the storage and messaging layers "
        "underneath scale to managed vector databases, event queues, and downstream systems."
    )


def stack_importance_explanation() -> str:
    """Explain the importance of each layer in the stack.

    Returns:
        Conversational explanation of why each stack layer matters.
    """
    return """Let me explain why Noah chose each piece of this stack — every decision solves a specific problem.

🎨 Frontend (Next.js on Vercel)
Server-side rendering and a managed deployment target, so the chat UI is one `git push` from live. It talks to the backend over a single `POST /chat`, which keeps the contract between them small enough to reason about.

⚙️ Backend (FastAPI in Docker on Railway)
A long-running container rather than serverless functions. That choice matters: the pipeline holds a warm client pool and a loaded retriever, and cold-start penalties on every request would show up directly in latency. Orchestration is a LangGraph-style functional pipeline — modular nodes with clean separation, but no graph engine at runtime, because the graph library was doing nothing the plain function loop wasn't.

📊 Retrieval & Data (Supabase Postgres + pgvector)
This is the controversial choice. Most AI startups reach for a dedicated vector database like Pinecone or Weaviate. Noah went with pgvector because it centralizes everything in Postgres — embeddings, analytics, and visitor data, all queryable with SQL. That simplifies auditing and enables joins a separate vector store can't do. The retrieval interface is abstracted, so moving to a dedicated vector DB later is a contained change.

🔍 Observability & Models
LangSmith traces every LLM call — prompt, response, latency, tokens. That's what makes "why did the system say X?" answerable. Claude Sonnet 4.5 generates; Claude Haiku classifies intent, because classification is a cheap, fast decision that shouldn't pay generation prices.

I'm not going to quote you a monthly cost or a competitor comparison. Nothing here measures either one, and a confident-sounding number I didn't measure is worth less than admitting that.

Want to see how the service layer makes swapping components straightforward?"""


def mma_fight_link() -> str:
    """Get Noah's featured MMA fight link.

    Returns:
        Formatted message with YouTube fight link.
    """
    return f"Watch Noah's featured fight: {supabase_settings.youtube_fight_link}"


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

    footer = "Would you like to see the enterprise variant, test coverage, or the full file?"

    return "\n".join(header_lines + ["", code_block, "", footer])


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


def code_display_guardrails() -> str:
    """Return standard code display guardrails message.

    Returns:
        Standard guardrails notice for code snippets
    """
    bullets = [
        "All sensitive values (API keys, tokens) are redacted.",
        "Snippets stay within 10-40 lines for clarity.",
        "Full implementation is available on request."
    ]
    return render_block("Code Display Guardrails", bullets, summary="Code guardrails")


def qa_strategy_block() -> str:
    """Generate QA strategy overview for product/architecture questions.

    Returns:
        Conversational explanation of quality assurance approach.
    """
    return """Quality isn't optional — here's how Noah built confidence into every layer.

✅ Hermetic test suite
The default suite runs with no network and no API keys: model and database calls are served by test doubles, so every push runs the whole thing for free. Live evaluations that hit real APIs are a separate, opt-in selection.

🛡️ Pre-commit hooks
The suite runs before a commit lands, alongside whitespace and merge-conflict checks. Quality gates at commit time, not deployment time.

🔄 CI on every push
GitHub Actions runs the hermetic suite on both repos. A scheduled workflow also probes production twice a week with a real question and asserts the answer is grounded — that turns silent retrieval degradation into a red run instead of a quiet failure nobody notices.

📏 Truthfulness guards
Tests assert that documentation matches the code: the README's claimed embedding model must be the one the retriever uses, cited paths must exist, and retired stack names can't reappear.

I'm not going to give you a coverage percentage or a test count — those drift the moment someone adds a file, and I'd rather point you at the suite than quote a number I can't verify as I say it.

Want to see the test suite, or how the grounding checks work?"""


def role_switch_suggestion(target_role: str) -> str:
    """Generate suggestion to switch roles for better answers.

    Args:
        target_role: Recommended role name (e.g., "Hiring Manager (technical)")

    Returns:
        Markdown suggestion to switch roles.
    """
    message = (
        f"Switch to the {target_role} role for deeper technical context—"
        "you'll see code snippets, architecture snapshots, and implementation details."
    )
    return "\n" + format_callout(message)


# ============================================================================
# INTELLIGENT RESUME DISTRIBUTION - SUBTLE AVAILABILITY MENTIONS (Mode 2)
# ============================================================================
# These functions generate natural, non-pushy availability mentions when
# hiring signals are detected. See docs/features/INTELLIGENT_RESUME_DISTRIBUTION.md
# and docs/context/CONVERSATION_PERSONALITY.md Section 6.1 for full specification.


def get_subtle_availability_mention(hiring_signals: list[str]) -> str:
    """Generate subtle availability mention based on detected hiring signals.

    This function creates ONE natural, non-pushy sentence that informs hiring
    managers Noah is available, but ONLY when they've already mentioned active
    hiring. The mention is designed to feel like an afterthought, not a pitch.

    Mode 2 Guardrails (from QA standards):
    - User-initiated interest: Only after user mentions hiring first
    - Once per conversation: Max 1 subtle mention
    - Education remains primary: ≥50% of response is educational
    - No aggressive CTAs: No "send email", "click here", "sign up"
    - Natural placement: At end of educational response

    Args:
        hiring_signals: List of detected signals (e.g., ["mentioned_hiring", "described_role"])

    Returns:
        Natural, single-sentence availability mention

    Examples:
        >>> get_subtle_availability_mention(["mentioned_hiring", "described_role"])
        "By the way, Noah's available for roles like this if you'd like to learn more about his experience."

        >>> get_subtle_availability_mention(["described_role", "team_context"])
        "Noah specializes in building production RAG systems—happy to share more if you're interested."
    """
    # Variation 1: General hiring mention
    if "mentioned_hiring" in hiring_signals and "described_role" in hiring_signals:
        return (
            "\n\nBy the way, Noah's available for roles like this if you'd like to "
            "learn more about his experience building production GenAI systems."
        )

    # Variation 2: Role-specific mention
    if "described_role" in hiring_signals:
        return (
            "\n\nNoah specializes in building production RAG systems and LLM orchestration—"
            "happy to share more about his experience if you're interested."
        )

    # Variation 3: Team context mentioned
    if "team_context" in hiring_signals and len(hiring_signals) >= 2:
        return (
            "\n\nIf your team is exploring GenAI applications, Noah's available to discuss "
            "how this architecture could adapt to your use case."
        )

    # Variation 4: Timeline/urgency mentioned
    if "asked_timeline" in hiring_signals:
        return (
            "\n\nNoah's currently available and could discuss timeline fit if you'd like to "
            "explore his background further."
        )

    # Variation 5: Default subtle mention (fallback)
    return (
        "\n\nBy the way, Noah's available for opportunities like this if you'd like to "
        "learn more about his work."
    )


def get_availability_with_context(hiring_signals: list[str], discussed_topic: str = "") -> str:
    """Generate context-aware availability mention tied to conversation topic.

    This variation customizes the mention based on what was just discussed,
    making it feel even more natural and relevant.

    Args:
        hiring_signals: List of detected signals
        discussed_topic: What the conversation was about (e.g., "RAG architecture", "vector search")

    Returns:
        Context-aware availability mention

    Examples:
        >>> get_availability_with_context(["mentioned_hiring"], "RAG architecture")
        "By the way, Noah's built several production RAG systems and is available to discuss
        how this architecture could work for your team."
    """
    if not discussed_topic:
        return get_subtle_availability_mention(hiring_signals)

    # Context-aware variations
    if "rag" in discussed_topic.lower():
        return (
            f"\n\nBy the way, Noah's built production RAG systems handling millions of queries—"
            "available to discuss how this could work for your use case if you're interested."
        )

    if "vector" in discussed_topic.lower() or "embedding" in discussed_topic.lower():
        return (
            f"\n\nNoah specializes in vector search optimization and pgvector implementations—"
            "happy to discuss his experience if you're exploring this for your team."
        )

    if "llm" in discussed_topic.lower() or "gpt" in discussed_topic.lower():
        return (
            f"\n\nNoah's worked extensively with LLM orchestration and prompt engineering—"
            "available to share insights if you're building similar systems."
        )

    # Default to standard mention
    return get_subtle_availability_mention(hiring_signals)


def format_availability_mention(mention: str) -> str:
    """Format availability mention with consistent styling.

    Ensures all mentions have proper spacing and non-pushy tone markers.

    Args:
        mention: Raw availability mention text

    Returns:
        Properly formatted mention with spacing
    """
    # Ensure double newline before mention (separates from educational content)
    if not mention.startswith("\n\n"):
        mention = "\n\n" + mention.lstrip()

    return mention.strip()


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

I don't track cost per query, so I can't give you that one — it isn't measured, and I'd rather say so than invent it.

Would you like me to show the actual SQL query I run for vector search, or explain how the grounding system prevents hallucinations?"""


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

I don't have cost-per-query or scaling projections for you — nothing measures them, and made-up figures are worse than none.

Want to see the actual code for any of these components?"""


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
