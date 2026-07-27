# -*- coding: utf-8 -*-
"""Observability module for Noah's AI Assistant.

Provides LangSmith integration for tracing and monitoring.
"""

from .langsmith_tracer import (
    trace_rag_call,
    trace_retrieval,
    trace_generation,
    get_langsmith_client,
    initialize_langsmith,
    create_custom_span
)

# self_report is imported directly (assistant.observability.self_report), not
# re-exported here: the module doubles as the `python3 -m` demo entry point,
# and importing it from the package __init__ would shadow that run.

__all__ = [
    'trace_rag_call',
    'trace_retrieval',
    'trace_generation',
    'get_langsmith_client',
    'initialize_langsmith',
    'create_custom_span',
]
