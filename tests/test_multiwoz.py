"""DSPMMemory on real MultiWOZ 2.2 dialogues (tests/data/multiwoz_sample.json, 12 test-split dialogues).

Offline tests replay each dialogue with an *oracle* extractor that returns the gold
slot changes of every user turn, so they check the memory itself on real dialogue
data: revisions, rendering, budget and persistence.

The live test plays dialogues through a real model.  It runs only when
MULTIWOZ_LIVE=1 and GROQ_API_KEY (or another provider key) are set:

    $env:GROQ_API_KEY = "gsk_..."; $env:MULTIWOZ_LIVE = "1"
    python -m unittest tests.test_multiwoz -v
"""
import os
import sys
import tempfile
import unittest

import helpers  # noqa: F401  (puts the package on sys.path, quiets logs)
from dspm import DSPMEngine, DSPMMemory

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import multiwoz_eval as mw  # noqa: E402

DIALOGUES = mw.load_dialogues(mw.SAMPLE)
BY_ID = {d["dialogue_id"]: d for d in DIALOGUES}


def replay(dialogue, budget=400, **kw):
    mem = DSPMMemory(budget=budget, llm_client=mw.OracleClient(dialogue), on_budget_too_small="expand", **kw)
    for t in dialogue["turns"]:
        mem.add_turn("user" if t["speaker"] == "USER" else "assistant", t["utterance"])
    return mem


class SampleDataTests(unittest.TestCase):
    def test_sample_is_real_multiwoz(self):
        self.assertEqual(len(DIALOGUES), 12)
        for d in DIALOGUES:
            self.assertTrue(d["turns"][0]["speaker"] == "USER")
            final, _ = mw.gold(d)
            self.assertTrue(final, d["dialogue_id"])
            for slot in final:
                self.assertRegex(slot, r"^(hotel|restaurant|train|taxi|attraction|hospital|police|bus)-\w+$")

    def test_gold_tracks_revisions(self):
        final, stale = mw.gold(BY_ID["MUL2155.json"])
        self.assertEqual(final["hotel-type"], ["guesthouse"])
        self.assertEqual(stale, {"hotel-type": ["hotel"]})

    def test_oracle_only_emits_changes(self):
        script = mw.oracle_items(BY_ID["MUL0484.json"])
        self.assertEqual([i["payload"] for i in script[0]],
                         ["train.departure = norwich", "train.destination = cambridge"])
        self.assertTrue(all(turn % 2 == 0 for turn in script))          # user turns only


class OracleReplayTests(unittest.TestCase):
    def test_every_final_slot_is_recalled(self):
        for d in DIALOGUES:
            with self.subTest(dialogue=d["dialogue_id"]):
                r = mw.evaluate_dialogue(d, mw.OracleClient(d))
                self.assertEqual(r["misses"], [], r["context"])
                self.assertTrue(r["within_budget"])
                self.assertEqual(r["failed_turns"], 0)

    def test_changed_values_replace_old_ones(self):
        """User changes their mind (e.g. hotel type hotel -> guesthouse): only the new value is current."""
        for d in DIALOGUES:
            final, stale = mw.gold(d)
            changed = {s: v for s, v in stale.items() if s in final}
            if not changed:
                continue
            with self.subTest(dialogue=d["dialogue_id"]):
                mem = replay(d)
                r = mw.score(mem.get_context(), final, changed)
                self.assertEqual(r["stale_shown"], [], mem.get_context())
                self.assertGreater(mem.stats["revisions"], 0)
                self.assertTrue(any(e["type"] == "superseded" for e in mem.revision_log))

    def test_revision_is_recorded_with_previous_value(self):
        # "(was X)" is only rendered for critical items (CON/DEC); slots keep it in meta + revision_log
        mem = replay(BY_ID["MUL2155.json"])
        self.assertIn("[SLOT] hotel.type = guesthouse", mem.get_context())
        current = [p for p in mem.all_patches if p.slot_key == "slot::hotel.type"]
        self.assertEqual(len(current), 1)
        self.assertEqual(current[0].meta.get("was"), "hotel")
        self.assertTrue(any(e["old"] == "hotel.type = hotel" and e["new"] == "hotel.type = guesthouse"
                            for e in mem.revision_log if e["type"] == "superseded"))

    def test_budget_never_exceeded(self):
        for d in DIALOGUES:
            patches = replay(d).patches(include_history=True)
            for budget in (400, 120, 60, 25, 10):
                with self.subTest(dialogue=d["dialogue_id"], budget=budget):
                    eng = DSPMEngine(budget, on_budget_too_small="prioritize")
                    res = eng.select(patches, " ".join(d["services"]))
                    self.assertLessEqual(eng.count_tokens(res.text), budget)

    def test_query_ranks_relevant_domain_first_under_tight_budget(self):
        d = BY_ID["PMUL0320.json"]                                   # restaurant + taxi + hotel
        mem = replay(d, budget=40)
        ctx = mem.get_context("taxi departure destination leave time")
        self.assertIn("taxi.", ctx)
        self.assertLessEqual(mem.last_result.tokens, 40)

    def test_save_load_round_trip(self):
        tmp = tempfile.mkdtemp(prefix="dspm-mwoz-")
        try:
            for d in DIALOGUES:
                with self.subTest(dialogue=d["dialogue_id"]):
                    mem = replay(d)
                    path = os.path.join(tmp, "m.json")
                    mem.save(path)
                    clone = DSPMMemory(budget=400)
                    clone.load(path)
                    self.assertEqual(clone.get_context("x"), mem.get_context("x"))
                    os.remove(path)
        finally:
            os.rmdir(tmp)

    def test_withdrawn_slot_is_not_current(self):
        """PMUL0089 drops hotel-type ('guesthouse') from the state.

        The extractor sends a cancel item whose payload equals the active item's payload
        ("hotel.type = guesthouse").  Until 0.7.1 the merge skipped it as an exact
        duplicate, so the withdrawn value stayed current (35 of 277 stale values across
        the 512 MultiWOZ 2.2 test dialogues of dialogues_001.json).
        """
        d = BY_ID["PMUL0089.json"]
        final, stale = mw.gold(d)
        r = mw.score(replay(d).get_context(), final, {"hotel-type": stale["hotel-type"]})
        self.assertEqual(r["stale_shown"], [])


@unittest.skipUnless(os.environ.get("MULTIWOZ_LIVE") == "1", "set MULTIWOZ_LIVE=1 and a provider key")
class LiveModelTests(unittest.TestCase):
    """Real extraction model on 3 sample dialogues (about 45 LLM calls)."""

    def test_live_slot_recall(self):
        from dspm import make_client
        client = make_client(os.environ.get("DSPM_PROVIDER", "groq"), os.environ.get("DSPM_MODEL"))
        results = []
        for did in ("MUL2155.json", "SNG0528.json", "PMUL0815.json"):
            r = mw.evaluate_dialogue(BY_ID[did], client)
            print(f"\n{did}: {len(r['hits'])}/{r['slots']} slots, stale {r['stale_shown']}, "
                  f"missing {r['misses']}\n{r['context']}")
            results.append(r)
        s = mw.summarize(results)
        print(f"\nlive slot recall {s['slot_recall']:.1%}  joint goal {s['joint_goal']:.1%}")
        self.assertTrue(s["within_budget"])
        self.assertEqual(s["failed_turns"], 0)
        self.assertGreaterEqual(s["slot_recall"], 0.7)


if __name__ == "__main__":
    unittest.main()
