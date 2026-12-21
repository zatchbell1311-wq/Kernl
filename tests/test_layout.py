"""Grouped layout (denser rendering), coverage-aware selection without a query, near-duplicate skipping."""
import random
import unittest

from helpers import FakeClient, P, word_counter
from test_engine import WORDS, random_patch
from dspm import BudgetTooSmallError, DSPMEngine, DSPMMemory
from dspm.engine import SECTION_TITLES, entity_key
from dspm.memory import GROUPED_LEGEND, TAG_LEGEND
from dspm.tokens import estimate_tokens


def with_entities(rng, patches):
    for p in patches:
        if rng.random() < 0.7:
            p.entity = rng.choice(["Mr. Nowak", "Mr. Nowak (Edward)", "Julia", "Kuba", "the clinic"])
    return patches


class GroupedBudgetTests(unittest.TestCase):
    def test_fuzz_never_exceeds_budget_and_never_cuts_an_item(self):
        rng = random.Random(777)
        for counter in (None, estimate_tokens, word_counter):
            for trial in range(120):
                patches = with_entities(rng, [random_patch(rng, i) for i in range(rng.randint(0, 40))])
                for p in patches:
                    p.speaker = rng.choice(["", "user", "assistant", "Agent"])
                budget = rng.choice([1, 5, 10, 25, 50, 100, 200, 400, 1000])
                policy = rng.choice(["raise", "expand", "prioritize"])
                eng = DSPMEngine(budget, token_counter=counter, on_budget_too_small=policy, layout="grouped",
                                 assistant_rank="legacy")
                query = rng.choice(["", " ".join(rng.choice(WORDS) for _ in range(3))])
                try:
                    res = eng.select(patches, query)
                except BudgetTooSmallError as e:
                    self.assertEqual(policy, "raise")
                    self.assertGreater(e.required, budget)
                    continue
                count = counter or estimate_tokens
                self.assertLessEqual(count(res.text), res.budget, (counter, trial, policy, budget))
                self.assertEqual(res.tokens, eng.count_tokens(res.text))
                if policy != "expand":
                    self.assertEqual(res.budget, budget)
                for it in res.items:
                    self.assertIn(it.text, res.text)
                    self.assertIn(it.text, {st[2] for st in eng._states(it.patch)} | {it.patch.member_text()}
                                  | {it.patch.member_text("full", True)})
                if policy == "raise":
                    self.assertEqual(res.critical_rendered, res.active_criticals)

    def test_required_budget_is_exact(self):
        rng = random.Random(4242)
        for trial in range(150):
            patches = with_entities(rng, [random_patch(rng, i, critical_share=0.8)
                                          for i in range(rng.randint(1, 25))])
            eng = DSPMEngine(10, token_counter=estimate_tokens, layout="grouped")
            need = eng.required_budget(patches)
            eng.budget = need
            res = eng.select(patches)
            self.assertEqual(res.critical_rendered, res.active_criticals, trial)
            if need > 1 and res.active_criticals:
                eng.budget = need - 1
                with self.assertRaises(BudgetTooSmallError):
                    eng.select(patches)

    def test_grouped_is_smaller_than_lines_for_the_same_items(self):
        patches = [P(f"c{i}", i, "constraint", f"Mr. Nowak must take pill {i} every morning.", entity="Mr. Nowak",
                     speaker="Agent") for i in range(6)]
        lines = DSPMEngine(10000).select(patches)
        grouped = DSPMEngine(10000, layout="grouped").select(patches)
        self.assertEqual(len(lines.items), len(grouped.items))
        self.assertLess(grouped.tokens, lines.tokens)
        # the estimate may be a token high (tiktoken merges ":\n"), never low
        self.assertIn(DSPMEngine(10, layout="grouped").required_budget(patches) - grouped.tokens, (0, 1))


class GroupedRenderingTests(unittest.TestCase):
    def test_sections_headers_and_speaker_changes(self):
        patches = [
            P("a", 0, "constraint", "Mr. Nowak (Edward) must not eat pickles.", entity="Mr. Nowak (Edward)",
              speaker="Caregiver"),
            P("b", 1, "constraint", "Mr. Nowak must weigh himself every morning.", entity="Mr. Nowak",
              speaker="Caregiver"),
            P("c", 2, "constraint", "Mr. Nowak's daughter Julia drives him on Fridays.", entity="Mr. Nowak",
              speaker="Agent"),
            P("d", 3, "constraint", "Mr. Nowak needs a cardiology note before surgery.", entity="mr. nowak",
              speaker="user"),
            P("e", 4, "slot", "patient.weight = 85.1 kg", entity="Mr. Nowak", attribute="weight", value="85.1 kg"),
            P("f", 5, "decision", "The echocardiogram is next Wednesday.", speaker="Agent"),
            P("g", 6, "code", "pip install dspm-memory; dspm doctor", entity="setup"),
        ]
        text = DSPMEngine(1000, layout="grouped").select(patches).text
        lines = text.split("\n")
        self.assertEqual(lines[0], SECTION_TITLES["constraint"])
        self.assertIn("- Mr. Nowak (Edward): (Caregiver) must not eat pickles; must weigh himself every morning; "
                      "(Agent) daughter Julia drives him on Fridays; (user) needs a cardiology note before surgery",
                      lines)
        self.assertIn(SECTION_TITLES["decision"], lines)
        self.assertIn("- (Agent) The echocardiogram is next Wednesday", lines)
        self.assertIn("- Mr. Nowak: weight: 85.1 kg", lines)
        self.assertIn("- setup: pip install dspm-memory; dspm doctor", lines)   # code keeps its own line

    def test_long_groups_are_split_into_lines(self):
        patches = [P(f"c{i}", i, "entity", f"Kuba visit number {i} went well.", entity="Kuba") for i in range(20)]
        text = DSPMEngine(5000, layout="grouped", dedupe=False).select(patches).text
        self.assertEqual(sum(1 for line in text.split("\n") if line.startswith("- Kuba:")), 3)

    def test_entity_key(self):
        self.assertEqual(entity_key("Mr. Nowak (Edward)"), entity_key("the mr.  Nowak's"))
        self.assertEqual(entity_key(""), "")

    def test_negation_and_lineage_survive(self):
        p = P("a", 0, "constraint", "Never store raw card numbers in any database.", entity="card data",
              attribute="storage", value="raw card numbers", polarity="must_not")
        p.meta["was"] = "allowed"
        full = DSPMEngine(1000, layout="grouped").select([p]).text
        self.assertIn("Never store raw card numbers in any database (was allowed)", full)
        eng = DSPMEngine(1000, layout="grouped")
        tight = eng._states(p)[-1][3] + eng.count_tokens(SECTION_TITLES["constraint"] + "\n- card data: ") + 1
        small = DSPMEngine(tight, layout="grouped").select([p]).text
        self.assertIn("storage: NOT raw card numbers", small)


class CoverageTests(unittest.TestCase):
    def patches(self):
        recent = [P(f"a{i}", 20 + i, "entity", f"Alpha fact {i}.", entity="Alpha") for i in range(6)]
        old = [P(f"b{i}", i, "entity", f"Beta fact {i}.", entity="Beta") for i in range(3)]
        return recent + old

    def test_without_a_query_selection_spreads_over_subjects(self):
        eng = DSPMEngine(10000)
        budget = sum(eng.count_tokens(p.render()) for p in self.patches()[:4]) + 3
        plain = DSPMEngine(budget, coverage=False).select(self.patches())
        spread = DSPMEngine(budget).select(self.patches())
        self.assertFalse(any(p.entity == "Beta" for p in plain.selected))
        self.assertTrue(any(p.entity == "Beta" for p in spread.selected))

    def test_with_a_query_relevance_decides(self):
        eng = DSPMEngine(10000)
        budget = sum(eng.count_tokens(p.render()) for p in self.patches()[:2]) + 1
        res = DSPMEngine(budget).select(self.patches(), "Alpha fact")
        self.assertTrue(all(p.entity == "Alpha" for p in res.selected))


class DedupeTests(unittest.TestCase):
    def run_pair(self, kept, extra, **kw):
        rule = P("c", 1, "constraint", kept)
        fact = P("e", 2, "entity", extra)
        return DSPMEngine(1000, **kw).select([rule, fact])

    def test_restatement_is_skipped(self):
        res = self.run_pair("Kuba is the physiotherapist and comes on Mondays at 9.",
                            "Kuba is the physiotherapist.")
        self.assertEqual((len(res.items), res.skipped_duplicates), (1, 1))

    def test_new_number_or_negation_is_kept(self):
        self.assertEqual(len(self.run_pair("Edward takes 5 mg of ramipril daily.",
                                           "Edward takes 10 mg of ramipril daily.").items), 2)
        self.assertEqual(len(self.run_pair("Julia does not visit on Mondays.", "Julia visits on Mondays.").items), 2)
        self.assertEqual(len(self.run_pair("Kuba is the physiotherapist and comes on Mondays.",
                                           "Kuba is the physiotherapist.", dedupe=False).items), 2)


class MemoryLayoutTests(unittest.TestCase):
    def test_legend_follows_layout(self):
        self.assertEqual(DSPMMemory(llm_client=FakeClient()).get_tag_legend(), TAG_LEGEND)
        mem = DSPMMemory(llm_client=FakeClient(), layout="grouped")
        self.assertEqual(mem.get_tag_legend(), GROUPED_LEGEND)
        self.assertEqual(mem.layout, "grouped")
        with self.assertRaises(ValueError):
            DSPMMemory(llm_client=FakeClient(), layout="table")


if __name__ == "__main__":
    unittest.main()


class RenderDetailTests(unittest.TestCase):
    def test_snake_case_names_read_as_words_and_group_together(self):
        patches = [P("a", 0, "slot", "surgery.date = 24th", entity="cataract_surgery", attribute="surgery_date",
                     value="24th"),
                   P("b", 1, "entity", "The cataract surgery is on the left eye.", entity="cataract surgery")]
        text = DSPMEngine(1000, layout="grouped").select(patches).text
        self.assertEqual(text.split("\n"), ["Current values:", "- cataract surgery: surgery date: 24th", "Facts:",
                                           "- cataract surgery: is on the left eye"])

    def test_two_separate_rules_with_one_key_are_not_flagged_as_conflicting(self):
        from dspm import SemanticPatch, merge_into_memory
        mk = lambda pid, text, value: SemanticPatch(pid, 3, "constraint", text, entity="Edward",
                                                    attribute="emergency steps", value=value)
        mem = []
        merge_into_memory(mem, [mk("a", "Edward must call the number on the card if his weight rises by 1 kg.", "weight"),
                                mk("b", "Edward must call emergency services if he cannot breathe.", "breathing")])
        self.assertEqual([p.status for p in mem], ["active", "active"])
        self.assertEqual([p.conflict_with for p in mem], [[], []])

    def test_two_values_for_the_same_thing_in_one_turn_still_conflict(self):
        from dspm import SemanticPatch, merge_into_memory
        mk = lambda pid, text, value: SemanticPatch(pid, 3, "constraint", text, entity="budget",
                                                    attribute="monthly limit", value=value)
        mem = []
        merge_into_memory(mem, [mk("a", "The monthly budget is at most $50.", "$50"),
                                mk("b", "The monthly budget is at most $80.", "$80")])
        self.assertTrue(all(p.conflict_with for p in mem))


    def test_ruling_out_one_value_and_naming_another_is_not_a_conflict(self):
        from dspm import SemanticPatch, merge_into_memory
        mk = lambda pid, kind, text, value: SemanticPatch(pid, 3, kind, text, entity="payments launch",
                                                          attribute="city", value=value)
        mem = []
        merge_into_memory(mem, [mk("a", "constraint", "Payments launch city must not be Warsaw", "Warsaw"),
                                mk("b", "decision", "Payments launch city is Gdansk", "Gdansk")])
        self.assertEqual([p.conflict_with for p in mem], [[], []])
        self.assertEqual([p.status for p in mem], ["active", "active"])

    def test_a_value_and_its_negation_in_one_turn_still_conflict(self):
        from dspm import SemanticPatch, merge_into_memory
        mk = lambda pid, text: SemanticPatch(pid, 3, "decision", text, entity="payments launch",
                                             attribute="city", value="")
        mem = []
        merge_into_memory(mem, [mk("a", "Payments launch city is Warsaw"), mk("b", "Payments launch city is not Warsaw")])
        self.assertTrue(all(p.conflict_with for p in mem))
        mem = []                                     # a negated limit is a value, not an exclusion
        merge_into_memory(mem, [SemanticPatch("c", 3, "constraint", "The fee must not exceed 0.5%", entity="fee",
                                              attribute="max", value="0.5%"),
                                SemanticPatch("d", 3, "constraint", "The fee is at most 5%", entity="fee",
                                              attribute="max", value="5%")])
        self.assertTrue(all(p.conflict_with for p in mem))

    def test_a_pasted_list_of_near_identical_facts_cannot_fill_the_memory(self):
        from dspm import SemanticPatch
        junk = [SemanticPatch(f"v{i}", i, "entity", f"Vendor note item {i} discussed shipping and invoices",
                              entity=f"vendor note {i}") for i in range(40)]
        rooms = [SemanticPatch("r1", 50, "entity", "Room 101 is booked for the offsite", entity="room 101"),
                 SemanticPatch("r2", 51, "entity", "Room 102 is booked for the offsite", entity="room 102")]
        rule = SemanticPatch("c", 52, "constraint", "Refunds within 7 days", entity="refunds")
        self.assertEqual(sum("Vendor note" in ln for ln in DSPMEngine(2000).select(junk).text.splitlines()), 40)
        lines = DSPMEngine(2000, template_keep=2).select(junk + rooms + [rule]).text.splitlines()
        self.assertEqual(sum("Vendor note" in ln for ln in lines), 2)
        self.assertEqual(sum("is booked" in ln for ln in lines), 2)          # two similar facts both stay
        self.assertTrue(any("Refunds" in ln for ln in lines))
        lines = DSPMEngine(2000, dedupe=False, template_keep=2).select(junk).text.splitlines()
        self.assertEqual(sum("Vendor note" in ln for ln in lines), 40)       # dedupe=False keeps everything
        from dspm import claude_hook as hook
        self.assertEqual(hook.new_memory(hook.Config(home=""))._engine.template_keep, 2)

class ProfileTests(unittest.TestCase):
    def test_transcript_profile_changes_the_instructions_only(self):
        from dspm.extractor import BATCH_SYSTEM_PROMPT, SYSTEM_PROMPT, TRANSCRIPT_RULES, system_prompt
        self.assertEqual(system_prompt("memory"), SYSTEM_PROMPT)
        self.assertEqual(system_prompt("transcript", batch=True), BATCH_SYSTEM_PROMPT + TRANSCRIPT_RULES)
        with self.assertRaises(ValueError):
            system_prompt("gossip")
        with self.assertRaises(ValueError):
            DSPMMemory(llm_client=FakeClient(), profile="gossip")

    def test_memory_sends_its_profile_to_the_extractor(self):
        from dspm.extractor import TRANSCRIPT_RULES
        client = FakeClient(default='{"items": []}')
        DSPMMemory(llm_client=client, profile="transcript").add_turn("user", "He skipped his pills on Wednesday.")
        self.assertTrue(client.calls[0]["messages"][0]["content"].endswith(TRANSCRIPT_RULES))
        client = FakeClient(default='{"items": []}')
        DSPMMemory(llm_client=client).add_turn("user", "He skipped his pills on Wednesday.")
        self.assertNotIn("recorded conversation", client.calls[0]["messages"][0]["content"])
