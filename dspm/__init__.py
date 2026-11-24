"""
dspm — Dynamic Semantic Patch Memory
=====================================
Token-budget compression for long-context LLM conversations.
Achieves ~80%+ Token Reduction Rate with 100% Critical Patch Inclusion (CPI).

Research paper: https://doi.org/10.5281/zenodo.19438636
Author: Dhruv Dubey

Quick start
-----------
    import os
    os.environ["OPENROUTER_API_KEY"] = "YOUR_KEY_HERE"   # or GROQ_API_KEY

    from dspm import DSPMEngine, make_client, extract_patches, merge_into_memory

    client  = make_client()                  # auto-picks provider + model
    engine  = DSPMEngine(budget=400)         # token budget for compressed context
    memory  = []

    for turn_idx, (role, text) in enumerate(conversation):
        patches = extract_patches(text, turn_idx, client)
        merge_into_memory(memory, patches)

    compressed_context = engine.compress(memory, query="final architecture?", turn_index=len(conversation)-1)
    context_str        = engine.build_context(compressed_context[0])

    # v0.6.4: batch whole-passage compression (apples-to-apples for benchmarks)
    ctx = engine.compress_passage(full_dialogue_text, target_tokens=400)

    # v0.6.4: async batch extraction with auto sync/async client detection
    from dspm import AsyncDSPMMemory
    from openai import AsyncOpenAI
    import asyncio
    aclient = AsyncOpenAI(api_key="...", base_url="https://api.groq.com/openai/v1")
    amem = AsyncDSPMMemory(budget=600, llm_client=aclient, model="qwen/qwen3.8-27b",
                           max_concurrency=8)
    asyncio.run(amem.async_add_turns_batch(dialogue))
    ctx = amem.get_context()
"""

__version__ = "0.6.4"
__author__  = "Dhruv Dubey"

from .patch         import SemanticPatch, count_tokens
from .engine        import DSPMEngine, PATCH_TYPES, CRITICAL_TYPES, BudgetTooSmallError
from .extractor     import extract_patches, merge_into_memory, ExtractionError
from .client        import LLMClient, FatalBackendError, make_client
from .memory        import DSPMMemory, CorruptNotebookError
from .async_memory  import AsyncDSPMMemory

__all__ = [
    "SemanticPatch", "count_tokens",
    "DSPMEngine", "PATCH_TYPES", "CRITICAL_TYPES", "BudgetTooSmallError",
    "extract_patches", "merge_into_memory",
    "LLMClient", "make_client", "FatalBackendError",
    "DSPMMemory", "CorruptNotebookError",
    "AsyncDSPMMemory",
    "ExtractionError",
]