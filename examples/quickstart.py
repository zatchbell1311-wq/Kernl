#!/usr/bin/env python3
"""Minimal dspm-memory example: a short chat whose memory is fed back into each reply.

    PowerShell:  $env:GROQ_API_KEY = "gsk_..."      (or $env:OPENROUTER_API_KEY = "sk-or-v1-...")
                 python examples/quickstart.py

Each user turn costs two LLM calls: one to extract memory, one to answer.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dspm import DSPMMemory, FatalBackendError, make_client  # noqa: E402

USER_TURNS = [
    "I'm planning a team offsite. Budget is 5000 EUR, and nobody can travel on Fridays.",
    "We'll go to Lisbon. Book a hotel near the river.",
    "Change of plan: the budget is now 6500 EUR.",
    "Remind me: what is the budget, and which day must we avoid?",
]


def main() -> int:
    try:
        client = make_client()           # first provider with a key: OpenRouter, then Groq, then OpenAI
    except FatalBackendError as exc:
        print(exc)
        return 2
    print(f"provider={client.provider} model={client.model}\n")

    mem = DSPMMemory(budget=300, llm_client=client, on_budget_too_small="prioritize")
    for text in USER_TURNS:
        print(f"USER: {text}")
        mem.add_turn("user", text)       # extract and merge this turn's facts
        system = ("You are a concise planning assistant. Use the memory below; "
                  "lines marked (was X) replace X.\n\n" + mem.get_context(text, with_legend=True))
        reply = client.complete([{"role": "system", "content": system},
                                 {"role": "user", "content": text}], max_tokens=200).content.strip()
        print(f"ASSISTANT: {reply}\n")
        mem.add_turn("assistant", reply)

    print("MEMORY NOW:\n" + mem.get_context())
    st = mem.stats
    print(f"\n{st['active_patches']} active facts, {st['superseded_patches']} superseded, "
          f"{st['llm_calls']} extraction calls, context {st['context_tokens']} tokens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
