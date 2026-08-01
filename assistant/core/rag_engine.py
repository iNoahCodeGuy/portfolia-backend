"""Retrieval Augmented Generation engine backed by Supabase pgvector.

RagEngine wires together the three things the pipeline nodes need:
- pgvector retrieval (one permissive recall pass; the stricter quality
  check is validate_grounding's gate, not a second retrieval)
- the shared LLM (used directly by chain_of_thought and via
  response_generator by the generation nodes)
- the code index service for role-aware code snippet retrieval

Observability: retrieval calls are traced with LangSmith via
assistant.observability decorators, which degrade to no-ops internally
when LangSmith is not configured.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List

from assistant.config.supabase_config import supabase_settings
from assistant.observability import trace_retrieval

logger = logging.getLogger(__name__)


class RagEngine:
    """RAG orchestration: pgvector retrieval plus the shared LLM stack."""

    def __init__(self, settings=None):
        self.settings = settings if settings is not None else supabase_settings

        # pgvector is required — there is no local fallback store.
        try:
            supabase_settings.validate_supabase()
            from assistant.retrieval.pgvector_retriever import get_retriever
            from assistant.retrieval.retrieval_constants import (
                RETRIEVAL_SIMILARITY_THRESHOLD,
            )
            self.pgvector_retriever = get_retriever(
                similarity_threshold=RETRIEVAL_SIMILARITY_THRESHOLD
            )
            logger.info("pgvector retriever initialized successfully")
        except Exception as e:
            logger.error(f"pgvector initialization failed: {e}")
            raise RuntimeError(
                f"Failed to initialize pgvector retriever: {e}. "
                "Ensure Supabase is configured with SUPABASE_URL and SUPABASE_KEY."
            ) from e

        try:
            self.settings.validate_configuration()
        except Exception as e:
            logger.warning(f"Configuration validation warning: {e}")

        from .rag_factory import RagEngineFactory
        factory = RagEngineFactory(self.settings)

        self.embeddings, emb_degraded = factory.create_embeddings()
        self.llm, llm_degraded = factory.create_llm()
        self.degraded_mode = emb_degraded or llm_degraded

        self.code_index = factory.create_code_index()
        from assistant.retrieval.code_service import CodeIndexService
        self.code_service = CodeIndexService(settings=self.settings, code_index=self.code_index)

        from .response_generator import ResponseGenerator
        self.response_generator = ResponseGenerator(
            llm=self.llm,
            degraded_mode=self.degraded_mode,
        )

    # ========== CORE RETRIEVAL ==========
    @trace_retrieval
    def retrieve(self, query: str, top_k: int = 4):
        """Retrieve semantically relevant chunks from Supabase pgvector.

        Returns dict with keys: 'matches', 'skills', 'raw', 'scores', 'chunks'
        (full chunk dicts preserved for source citations downstream).
        """
        start_time = time.time()

        try:
            chunks = self.pgvector_retriever.retrieve(query, top_k)
        except Exception as e:
            logger.error(f"pgvector retrieval failed: {e}")
            raise RuntimeError(f"Retrieval failed: {e}. Ensure Supabase is configured.")

        matches = [c['content'] for c in chunks]
        scores = [c.get('similarity', 0.0) for c in chunks]
        logger.debug(
            f"pgvector retrieved {len(matches)} chunks in "
            f"{int((time.time() - start_time) * 1000)}ms"
        )

        skills_fragments: List[str] = [m for m in matches if "skill" in m.lower()]
        return {
            "matches": matches,
            "skills": skills_fragments if skills_fragments else ["No explicit skills extracted"],
            "raw": matches,
            "scores": scores,
            "chunks": chunks,
        }

    # ========== ADVANCED RETRIEVAL ==========
    @trace_retrieval
    def retrieve_with_code(self, query: str, role: str):
        """Enhanced retrieval that can include code snippets when the role allows."""
        # Ensure latest code before searching
        self.ensure_code_index_current()

        # Role-aware retrieval when a role is present
        if self.pgvector_retriever and role:
            try:
                chunks = self.pgvector_retriever.retrieve_for_role(
                    query=query,
                    role=role,
                    top_k=5
                )
                matches = [c['content'] for c in chunks]
                skills_fragments = [m for m in matches if "skill" in m.lower()]
                career_results = {
                    "matches": matches,
                    "skills": skills_fragments if skills_fragments else ["No explicit skills extracted"],
                    "raw": matches
                }
                logger.debug(f"pgvector role-aware retrieval: role={role}, chunks={len(chunks)}")
            except Exception as e:
                logger.error(f"pgvector role retrieval failed, using standard: {e}")
                career_results = self.retrieve(query, top_k=5)
        else:
            career_results = self.retrieve(query, top_k=5)

        # Decide if code should be included
        try:
            from assistant.agents.roles import role_include_code  # lightweight, no circular dependency
            include_code = role_include_code(role)
        except Exception:
            include_code = False

        code_snippets: List[Dict[str, Any]] = []
        if include_code and self.code_index:
            try:
                query_keywords = [w.strip().lower() for w in query.split()
                                   if len(w) > 3 and w.lower() not in {'what','how','the','this','that'}]
                code_results = self.code_index.search_code(query, max_results=3)
                if not code_results and query_keywords:
                    code_results = self.code_index.search_by_keywords(query_keywords, max_results=3)
                for r in code_results:
                    code_snippets.append({
                        "file": r["file"],
                        "citation": r["citation"],
                        "content": r["content"],
                        "type": r["type"],
                        "name": r["name"],
                        "github_url": r["github_url"],
                        "line_start": r["line_start"],
                        "line_end": r["line_end"],
                    })
            except Exception as e:
                logger.warning(f"Code retrieval failed: {e}")

        return {**career_results, "code_snippets": code_snippets, "has_code": bool(code_snippets), "code_index_version": self.code_index_version()}

    # ========== CODE INDEX ==========
    def ensure_code_index_current(self):
        if getattr(self, 'code_service', None):
            self.code_service.ensure_current()

    def code_index_version(self) -> str:
        """Return code index version hash for tracking changes."""
        if getattr(self, 'code_service', None):
            return getattr(self.code_service, '_snapshot', 'none')
        return "none"
