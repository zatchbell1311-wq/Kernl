"""Turn times: an item keeps when its turn was said, and show_time prints it inside the budget."""
import unittest

from helpers import FakeClient, items_json, word_counter
from dspm import DSPMMemory
from dspm.engine import DSPMEngine
from helpers import P


def by_turn(messages, kwargs):
    """One entity item per new turn in a batch (or for a single turn)."""
    import re
    content = messages[-1]["content"]
    one = re.search(r"CURRENT TURN \(turn (\d+)", content)
    span = re.search(r"NEW TURNS \(turns? (\d+)(?: to (\d+))?", content)
    if one:
        turns = [int(one.group(1))]
    else:
        turns = list(range(int(span.group(1)), int(span.group(2) or span.group(1)) + 1))
    words = ["Gdansk harbour", "Warsaw museum", "Krakow castle", "Poznan market", "Lublin square"]
    return items_json(*[{"turn": t, "type": "entity", "entity": words[t % 5].split()[0],
                         "payload": f"The trip visits the {words[t % 5]} on day {t}."} for t in turns])


class TurnTimeTests(unittest.TestCase):
    def test_batched_turns_stamp_each_item_with_its_own_time(self):
        mem = DSPMMemory(budget=400, llm_client=FakeClient(default=by_turn), show_time=True)
        mem.add_turns([{"role": "user", "text": "We went to Gdansk.", "time": "8 May 2023"},
                       ("assistant", "Nice!", "8 May 2023"),
                       ("user", "   "),                                   # empty: skipped, takes no time
                       {"role": "user", "text": "Then Warsaw.", "date": "9 June 2023"}], batch_turns=8)
        times = sorted((p.turn_index, p.meta.get("time")) for p in mem.patches())
        self.assertEqual(times, [(0, "8 May 2023"), (1, "8 May 2023"), (2, "9 June 2023")])
        ctx = mem.get_context("trip")
        self.assertIn("[ENT] (9 June 2023) The trip visits the Krakow castle", ctx)

    def test_one_turn_at_a_time_and_add_turn_time(self):
        mem = DSPMMemory(budget=400, llm_client=FakeClient(default=by_turn), show_time=True)
        mem.add_turns([("user", "a", "Monday"), ("user", "b")])
        mem.add_turn("user", "c", time="Friday")
        times = sorted((p.turn_index, p.meta.get("time")) for p in mem.patches())
        self.assertEqual(times, [(0, "Monday"), (1, None), (2, "Friday")])

    def test_off_by_default_and_saved_with_the_memory(self):
        import os
        import tempfile
        mem = DSPMMemory(budget=400, llm_client=FakeClient(default=by_turn))
        mem.add_turns([("user", "a", "Monday")], batch_turns=8)
        self.assertNotIn("Monday", mem.get_context(""))
        path = os.path.join(tempfile.mkdtemp(), "m.json")
        mem.save(path)
        again = DSPMMemory(budget=400, show_time=True)
        again.load(path)
        self.assertIn("(Monday)", again.get_context(""))

    def test_the_time_counts_against_the_budget(self):
        items = [P(f"p{i}", i, "entity", f"Item {i} is about the trip plan.", meta={"time": "8 May 2023, 1:56 pm"})
                 for i in range(30)]
        for budget in (30, 60, 120):
            e = DSPMEngine(budget, token_counter=word_counter, show_time=True, on_budget_too_small="prioritize")
            r = e.select(items, "trip", 30)
            self.assertLessEqual(word_counter(r.text), budget)
            self.assertIn("(8 May 2023, 1:56 pm)", r.text)

    def test_grouped_layout_shows_the_time_too(self):
        items = [P("p1", 1, "entity", "Caroline went to a support group.", entity="Caroline",
                   meta={"time": "7 May 2023"})]
        e = DSPMEngine(200, layout="grouped", show_time=True)
        self.assertIn("(7 May 2023)", e.select(items, "", 2).text)


if __name__ == "__main__":
    unittest.main()
