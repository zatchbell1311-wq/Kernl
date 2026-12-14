from openai import OpenAI
from dspm import DSPMMemory

llm = OpenAI()
mem = DSPMMemory(
    budget=400,
    llm_client=llm,
    model="gpt-4o-mini",
    on_budget_too_small="expand",
)

mem.add_turn("user", "Max fee 0.5%. JWT expires 15 min.")
mem.add_turn("user", "Update: JWT expiry changed to 30 min.")

ctx = mem.get_context(query="current configuration")
print(ctx)
