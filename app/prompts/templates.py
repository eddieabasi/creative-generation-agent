"""Compatibility exports for context budgeting.

The prompt layer is DSPy modules in `app.prompts.modules`. This module keeps
the retrieval budget helper that those modules still use.
"""

from app.prompts.context import brand_evidence, summarize_chunks

__all__ = ["brand_evidence", "summarize_chunks"]
