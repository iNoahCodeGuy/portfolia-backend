# CLAUDE.md

## Project: Portfolia AI Assistant
Noah's AI-powered portfolio assistant built with RAG architecture. Live at
https://noahdelacalzada.com (frontend repo: iNoahCodeGuy/portfolia-frontend).

## Tech Stack
- **Pipeline:** 22-node functional pipeline (LangGraph-style; plain function loop at runtime)
- **Backend:** FastAPI (Python 3.12) on Railway — `POST /chat` plus a `GET /health` probe
- **Database:** Supabase + pgvector (vector storage, semantic retrieval)
- **Generation:** Anthropic Claude Sonnet 4.5 · **Classification:** Claude Haiku
- **Embeddings:** OpenAI text-embedding-3-small (1536 dims)
- **Observability:** LangSmith

## Project Structure
- `assistant/flows/conversation_flow.py` — pipeline entry point (`run_conversation_flow`);
  also finalizes the answer and records the turn (see "one writer" below)
- `assistant/flows/node_logic/stage*.py` — node implementations (stage0–stage7)
- `assistant/flows/capture/` — capture state machines (crush flow, lead capture,
  notifications) + the marker constants both producer and detector must share
- `assistant/core/rag_engine.py` — RAG orchestration
- `assistant/core/response_generator.py` — **the** persona prompt (`_build_role_prompt`)
- `assistant/retrieval/pgvector_retriever.py` — vector search against Supabase
- `assistant/state/messages.py` — the only place chat_history is read/normalized
- `api/main.py` — FastAPI app

### Single sources of truth
Each of these was previously duplicated across modules, and every copy drifted.
Add to the canonical one; never re-derive locally.
- Role vocabulary → `stage2_role_routing.ROLE_MODES` / `normalize_role()`
- "Is this about Portfolia?" → `util_self_knowledge` (three nested predicates)
- Reading chat_history → `assistant/state/messages.py`
- Per-turn state reset → `conversation_state.PER_TURN_FIELDS`
- Retrieval thresholds → `assistant/retrieval/retrieval_constants.py`
- Persona/voice → `response_generator._build_role_prompt` (the chain-of-thought
  path adds reasoning context to it; it does not define a second persona)
- Node counts in prose → derived from `PIPELINE_NODE_NAMES`, never typed

## Commands
- Terminal client: `python3 chat_with_portfolia.py` (must use `run_conversation_flow()`, not `generate_response()` directly)
- API server: `uvicorn api.main:app --reload --port 8000`
- Tests (hermetic, same as CI): `pytest` — live evals are opt-in via `pytest -m live`
- Re-embed KB after editing `data/*.csv`: `python3 scripts/migrate_data_to_supabase.py`

## Key Architecture Decisions
- Intent classification happens BEFORE RAG retrieval (not every message needs vector search)
- Special flows (crush confession, greetings, small talk) bypass RAG entirely
- Supabase RPC function `match_kb_chunks` handles vector similarity search
- Retrieval: ONE permissive pass (0.30 floor), then a 0.35 grounding gate before
  generation — single source: assistant/retrieval/retrieval_constants.py
- Multi-step flows (contact capture, crush confession) are state machines recovered from
  chat-history markers each turn — stateless, serverless-compatible; the pipeline (not
  the LLM) triggers side effects (Supabase writes, Twilio SMS, Resend email)
- Nodes return partial dicts; the pipeline merges them via `state.update(result)`
- One writer for chat_history: `run_conversation_flow` finalizes the answer
  (sources → discovery hook → voice gate) and *then* appends the turn. Nodes must
  not append — appending before the answer is final is what previously required
  two "rewrite the last assistant message" resync passes
- LangSmith tracing covers the retrieval path (`rag_engine.py` decorators, imported
  unconditionally from `assistant.observability`); the Haiku classification call uses
  a bare Anthropic SDK client and is NOT traced — it surfaces in application logs only

## Tone & Personality
Portfolia is dry, confident, direct, and conversational — never resume-speak or
Wikipedia voice. Lead with the most interesting fact; end with a hook, never a menu.
The full persona spec, scripted conversation examples, and conversation-flow design live
in `CLAUDE.local.md` (gitignored — ask Noah for it if missing).

## Testing
When testing changes, try these queries to verify quality:
1. "What is Noah's professional background?" — should be conversational, not a dry list
2. "What are some projects by Noah?" — should return specific projects with personality
3. "I would like to confess a crush" — should route to crush flow, NOT hit RAG
4. "asdfghjkl" — should gracefully handle gibberish with a redirect

## Common Pitfalls
- Don't send non-knowledge queries through RAG — they return 0 chunks and the fallback is bad
- Don't add a second copy of anything under "Single sources of truth" above. Every
  item on that list is there because a duplicate drifted and silently broke a
  feature (role comparisons that could never match, a self-knowledge keyword list
  that disagreed with the router, a threshold default contradicting the constant)
- Local `data/*.csv` edits do NOT affect retrieval until re-embedded to Supabase
- hpack/urllib3/langsmith loggers are noisy — keep them at WARNING in production
- The system prompt is the #1 lever for response quality — if responses sound robotic,
  the system prompt needs work, not the retrieval
- `initialize_conversation_state` MUST clear volatile per-turn fields
  (`pipeline_halt`, `answer`, `skip_rag`, `message_intent`, etc.)
- The pipeline mutates `chat_history` in place — deep-copy first if you need the original
