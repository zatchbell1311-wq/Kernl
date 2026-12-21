"""
dspm - Dynamic Semantic Patch Memory
====================================
Token-budgeted conversation memory for LLM applications.

Each turn is turned into typed "patches" (constraints, decisions, slots,
entities, ...) by an LLM; revisions supersede older values instead of piling
up; and :meth:`DSPMMemory.get_context` renders the current state within a
hard token budget, never cutting a constraint or decision into fragments.

Quick start (Groq or OpenRouter key in the environment)::

    from dspm import DSPMMemory, make_client

    mem = DSPMMemory(budget=400, llm_client=make_client("groq"))   # or "openrouter"
    mem.add_turn("user", "Never store raw card numbers. Refund window is 14 days.")
    mem.add_turn("user", "Change the refund window to 30 days.")
    print(mem.get_context("what is the refund policy?", with_legend=True))

No third-party packages are required.  ``tiktoken`` (exact cl100k counts) and
``openai`` (SDK clients) are optional.

Paper: https://doi.org/10.5281/zenodo.19438636
"""

from ._version import __version__

__author__ = "Dhruv Dubey"

from .errors import (BackendError, BatchExtractionError, BudgetTooSmallError, CorruptMemoryError,
                     CorruptNotebookError, DSPMError, ExtractionError, FatalBackendError,
                     JSONGenerationError, RateLimitError, RequestTooLargeError,
                     ResponseFormatUnsupported, TransientBackendError)
from .tokens import count_tokens, estimate_tokens, get_default_counter, set_default_counter
from .patch import CRITICAL_TYPES, PATCH_TYPES, SemanticPatch
from .merge import merge_into_memory
from .engine import ContextItem, ContextResult, DSPMEngine
from .client import (ChatResult, FunctionChatAdapter, LLMClient, OpenAICompatClient, RetryPolicy,
                     SDKChatClient, ensure_chat_client, make_client)
from .extractor import (ExtractionResult, aextract_patches, aextract_turn, extract_patches, extract_turn,
                        parse_items)
from .memory import TAG_LEGEND, DSPMMemory
from .async_memory import AsyncDSPMMemory
from .transcript import parse_transcript
from .hybrid import HybridMemory
from .compress import ConsolidateResult, compress_transcript, consolidate
from .textutil import redact_secrets

__all__ = [
    # main API
    "DSPMMemory", "AsyncDSPMMemory", "HybridMemory", "make_client", "parse_transcript",
    "compress_transcript", "consolidate", "ConsolidateResult",
    # building blocks
    "SemanticPatch", "PATCH_TYPES", "CRITICAL_TYPES", "DSPMEngine", "ContextResult", "ContextItem",
    "extract_patches", "aextract_patches", "extract_turn", "aextract_turn", "ExtractionResult",
    "parse_items", "merge_into_memory", "TAG_LEGEND", "redact_secrets",
    # clients
    "LLMClient", "OpenAICompatClient", "SDKChatClient", "FunctionChatAdapter", "ChatResult",
    "RetryPolicy", "ensure_chat_client",
    # tokens
    "count_tokens", "estimate_tokens", "get_default_counter", "set_default_counter",
    # errors
    "DSPMError", "BudgetTooSmallError", "ExtractionError", "BackendError", "FatalBackendError",
    "RateLimitError", "TransientBackendError", "ResponseFormatUnsupported", "RequestTooLargeError",
    "JSONGenerationError", "CorruptMemoryError", "CorruptNotebookError", "BatchExtractionError",
    "__version__",
]
