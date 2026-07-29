"""Single source of truth for the production retrieval mechanism.

Visitor-facing self-descriptions (content_blocks, the stage4 self-knowledge
chunk) interpolate these instead of hardcoding numbers, so the description
cannot drift from the code (ADR-0002: derived, not literal). The real
mechanism is ONE permissive retrieval pass, then a stricter grounding gate
before generation — there is no "0.50 strict / 0.30 fallback" two-pass
retry, despite what older copy claimed.

Deliberately import-free so stage nodes and content blocks can use these as
default arguments without dragging the Supabase/OpenAI client imports that
pgvector_retriever needs.
"""

RETRIEVAL_SIMILARITY_THRESHOLD = 0.30  # rag_engine's single recall-oriented pass
GROUNDING_GATE_THRESHOLD = 0.35  # validate_grounding's floor before generation
