# Docs

Reference documentation for the Portfolia backend. Start with the
[main README](../README.md) for architecture, quickstart, and project layout.

| Doc | What it covers |
| --- | --- |
| [ARCHITECTURE.md](ARCHITECTURE.md) | The deep dive: 22-node pipeline walkthrough, design decisions and their why, KB engineering, failure behavior |
| [INCIDENT_2026-07-05.md](INCIDENT_2026-07-05.md) | Case study: the database outage, the same-day rebuild, and the three latent bugs it surfaced |
| [GLOSSARY.md](GLOSSARY.md) | Technical terms — RAG, embeddings, pgvector, cosine similarity. What the technology is |
| [EXTERNAL_SERVICES.md](EXTERNAL_SERVICES.md) | Setting up the third-party services: Supabase, Twilio, Resend, API keys |
| [LANGSMITH.md](LANGSMITH.md) | LangSmith account setup and trace configuration |
| [OBSERVABILITY.md](OBSERVABILITY.md) | What gets traced and measured: retrieval metrics, generation metrics, evaluation sampling |

Two more references live outside this directory:

- [CONTEXT.md](../CONTEXT.md) — the project's domain language. What each term *means here*,
  and which near-synonyms to avoid. Distinct from `GLOSSARY.md` above, which explains the
  technology rather than this project's vocabulary.
- [adr/](adr/) — architectural decision records: decisions that were hard to reverse,
  came from a real trade-off, and would otherwise look arbitrary to a future reader.

Database schema lives in [supabase/migrations/](../supabase/migrations/).
Knowledge-base content lives in [data/](../data/) — remember that CSV edits require
re-embedding (`python3 scripts/migrate_data_to_supabase.py`).

Historical planning and session documents were removed in July 2026 — they described
earlier, since-replaced iterations of the system and are preserved in git history if
ever needed.
