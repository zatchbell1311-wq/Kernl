import random
import unittest

from helpers import P, word_counter
from dspm import BudgetTooSmallError, DSPMEngine
from dspm.tokens import estimate_tokens

WORDS = ("alpha beta gamma delta epsilon payments refunds tokens database cache region invoice "
         "timeout limit users admin export import schedule report latency queue worker").split()


def random_patch(rng, i, critical_share=0.4):
    critical = rng.random() < critical_share
    ptype = rng.choice(["constraint", "decision"]) if critical else rng.choice(
        ["slot", "entity", "structure", "code", "equation"])
    n = rng.randint(3, 40)
    words = [rng.choice(WORDS) for _ in range(n)]
    if rng.random() < 0.3:
        words.insert(rng.randint(0, len(words)), str(rng.randint(1, 999)) + rng.choice(["ms", " MB", "%", " days", ""]))
    if rng.random() < 0.2:
        words.insert(0, "never")
    payload = " ".join(words)
    kw = {}
    if rng.random() < 0.5:
        kw = dict(entity=rng.choice(WORDS), attribute=rng.choice(WORDS), value=f"{rng.randint(1, 99)} units")
    if ptype == "slot":
        payload = f"{rng.choice(WORDS)}.{rng.choice(WORDS)} = {rng.choice(WORDS)}"
    p = P(f"p{i}", rng.randint(0, 30), ptype, payload, **kw)
    if rng.random() < 0.2:
        p.meta["was"] = "old value " + rng.choice(WORDS)
    return p


def allowed_lines(engine, p):
    return {st[2] for st in engine._states(p)} | {p.render("full")}


class BudgetGuaranteeTests(unittest.TestCase):
    def test_fuzz_never_exceeds_budget(self):
        rng = random.Random(1234)
        for counter in (None, estimate_tokens, word_counter):
            for trial in range(150):
                patches = [random_patch(rng, i) for i in range(rng.randint(0, 40))]
                budget = rng.choice([1, 5, 10, 25, 50, 100, 200, 400, 1000])
                policy = rng.choice(["raise", "expand", "prioritize"])
                eng = DSPMEngine(budget, token_counter=counter, on_budget_too_small=policy)
                query = " ".join(rng.choice(WORDS) for _ in range(rng.randint(0, 5)))
                try:
                    res = eng.select(patches, query)
                except BudgetTooSmallError as e:
                    self.assertEqual(policy, "raise")
                    self.assertGreater(e.required, budget)
                    continue
                count = counter or estimate_tokens
                self.assertLessEqual(count(res.text), res.budget, (trial, policy, budget))
                self.assertEqual(res.tokens, eng.count_tokens(res.text))
                if policy != "expand":
                    self.assertEqual(res.budget, budget)
                lines = res.text.split("\n") if res.text else []
                for it in res.items:
                    self.assertIn(it.text, lines)
                    self.assertIn(it.text, allowed_lines(eng, it.patch))   # never a fragment
                if policy == "raise":
                    self.assertEqual(res.critical_rendered, res.active_criticals)

    def test_required_budget_is_exact(self):
        rng = random.Random(99)
        for trial in range(200):
            patches = [random_patch(rng, i, critical_share=0.8) for i in range(rng.randint(1, 25))]
            eng = DSPMEngine(10, token_counter=estimate_tokens)
            need = eng.required_budget(patches)
            eng.budget = need
            res = eng.select(patches)
            self.assertEqual(res.critical_rendered, res.active_criticals, trial)
            if need > 1 and res.active_criticals:
                eng.budget = need - 1
                with self.assertRaises(BudgetTooSmallError):
                    eng.select(patches)

    def test_tiny_budget_prioritize_never_crashes(self):
        patches = [P(f"c{i}", i, "constraint", f"Rule number {i} must always hold for every user.") for i in range(10)]
        for budget in (1, 2, 3, 8, 15):
            eng = DSPMEngine(budget, on_budget_too_small="prioritize")
            res = eng.select(patches)
            self.assertLessEqual(eng.count_tokens(res.text), budget)
            self.assertEqual(res.mode, "prioritized")
            self.assertEqual(len(res.omitted_criticals) + res.critical_rendered, 10)


class SpeakerRankTests(unittest.TestCase):
    """The assistant's items must not crowd the user's facts out of a tight budget."""

    def pair(self):
        user = P("u1", 1, "slot", "deployment.platform = AWS ECS Fargate", speaker="user")
        asst = P("a1", 2, "constraint", "Secrets must be kept in the provider's secret store, never in the image.",
                 speaker="assistant")
        return user, asst

    def test_assistant_constraint_no_longer_crowds_out_user_fact(self):
        user, asst = self.pair()
        eng = DSPMEngine(10, on_budget_too_small="prioritize")
        budget = max(eng.count_tokens(user.render()), eng.count_tokens(asst.render()))
        self.assertLess(budget, eng.count_tokens(user.render() + "\n" + asst.render()))   # only one line fits
        for rank, winner in (("legacy", "a1"), ("unguaranteed", "u1"), ("weighted", "u1"), ("after_user", "u1")):
            res = DSPMEngine(budget, on_budget_too_small="prioritize", assistant_rank=rank).select([user, asst])
            self.assertEqual([p.patch_id for p in res.selected], [winner], rank)

    def test_coverage_counts_only_guaranteed_items(self):
        user_rule = P("u1", 1, "constraint", "Never store full card numbers.", speaker="user")
        _, asst = self.pair()
        res = DSPMEngine(400, assistant_rank="weighted").select([user_rule, asst])
        self.assertEqual((res.active_criticals, res.critical_rendered, res.critical_coverage), (1, 1, 100.0))
        self.assertEqual(len(res.selected), 2)                 # the assistant's rule still shows when there is room
        legacy = DSPMEngine(400, assistant_rank="legacy").select([user_rule, asst])
        self.assertEqual((legacy.active_criticals, legacy.critical_rendered), (2, 2))
        self.assertEqual(DSPMEngine(400).required_budget([user_rule, asst]),
                         DSPMEngine(400).required_budget([user_rule]))

    def test_after_user_puts_every_user_item_first_weighted_lets_relevance_win(self):
        # old, unrelated user settings vs a recent assistant fact that answers the query
        users = [P(f"u{i}", i, "slot", f"profile.setting{i} = value {i}", speaker="user") for i in range(4)]
        asst = P("a1", 20, "structure", "The parser tests are in tests/test_parser.py", speaker="assistant")
        eng = DSPMEngine(400)
        budget = sum(eng.count_tokens(p.render()) + 1 for p in users[:3]) + 2
        query = "where are the parser tests"
        strict = DSPMEngine(budget, assistant_rank="after_user").select(users + [asst], query)
        self.assertNotIn("a1", [p.patch_id for p in strict.selected])
        soft = DSPMEngine(budget, assistant_rank="weighted").select(users + [asst], query)
        self.assertIn("a1", [p.patch_id for p in soft.selected])

    def test_invalid_rank(self):
        with self.assertRaises(ValueError):
            DSPMEngine(100, assistant_rank="loudest")

    def test_fuzz_budget_holds_in_every_mode(self):
        rng = random.Random(4321)
        for trial in range(300):
            patches = [random_patch(rng, i) for i in range(rng.randint(0, 40))]
            for p in patches:
                p.speaker = rng.choice(["", "user", "assistant", "assistant"])
            budget = rng.choice([1, 5, 10, 25, 50, 100, 200, 400])
            rank = rng.choice(["after_user", "weighted", "unguaranteed", "legacy"])
            eng = DSPMEngine(budget, on_budget_too_small="prioritize", assistant_rank=rank)
            res = eng.select(patches, " ".join(rng.choice(WORDS) for _ in range(3)))
            self.assertLessEqual(eng.count_tokens(res.text), budget, (trial, rank))
            self.assertLessEqual(res.critical_rendered, res.active_criticals, (trial, rank))
            if rank != "legacy":
                self.assertFalse(any(p.speaker == "assistant" for p in res.omitted_criticals), (trial, rank))


class CriticalHandlingTests(unittest.TestCase):
    def setUp(self):
        self.patches = [
            P("c1", 0, "constraint", "Never store raw card numbers in any database, cache or log file.",
              entity="raw card numbers", attribute="storage", value="database, cache or log file", polarity="must_not"),
            P("c2", 1, "constraint", "The paracetamol dose must never exceed 500 mg for adult patients at all.",
              entity="paracetamol dose", attribute="limit", value="500 mg"),
            P("c3", 2, "constraint", "The admin session timeout is 30 minutes for every region we operate.",
              entity="admin session", attribute="timeout", value="30 minutes"),
            P("d1", 3, "decision", "We decided to deploy the service on Kubernetes in eu-west-1 from now on.",
              entity="deployment", attribute="platform", value="Kubernetes eu-west-1"),
        ]

    def test_all_criticals_kept_in_full_when_room(self):
        eng = DSPMEngine(400)
        res = eng.select(self.patches)
        self.assertEqual(res.mode, "full")
        for p in self.patches:
            self.assertIn(p.payload, res.text)

    def test_compact_mode_keeps_negations_and_units(self):
        eng = DSPMEngine(400)
        need_full = sum(eng.count_tokens(p.render()) for p in self.patches) + 3
        eng.budget = need_full - 5
        res = eng.select(self.patches)
        self.assertEqual(res.mode, "compact")
        self.assertEqual(res.critical_rendered, 4)
        self.assertIn("never exceed 500 mg", res.text)      # c2 cannot be compacted (negation)
        self.assertIn("NOT", res.text)                       # c1 compact keeps its negation
        self.assertIn("30 minutes", res.text)

    def test_raise_reports_required_budget(self):
        eng = DSPMEngine(5)
        with self.assertRaises(BudgetTooSmallError) as ctx:
            eng.select(self.patches)
        self.assertEqual(ctx.exception.required, eng.required_budget(self.patches))
        self.assertEqual(ctx.exception.n_criticals, 4)

    def test_expand_is_per_call(self):
        eng = DSPMEngine(5, on_budget_too_small="expand")
        res = eng.select(self.patches)
        self.assertEqual(res.expanded_from, 5)
        self.assertEqual(res.critical_rendered, 4)
        self.assertEqual(eng.budget, 5)

    def test_prioritize_adds_omission_note_and_keeps_relevant(self):
        eng = DSPMEngine(40, on_budget_too_small="prioritize")
        res = eng.select(self.patches, query="paracetamol dose limit")
        self.assertTrue(res.omitted_criticals)
        self.assertIn("paracetamol", res.text)
        self.assertIn("[!]", res.text)
        self.assertLessEqual(eng.count_tokens(res.text), 40)

    def test_lineage_shown_then_dropped_under_pressure(self):
        p = P("d", 5, "decision", "Access token expiry is now 30 minutes for all clients.",
              entity="access token", attribute="expiry", value="30 minutes")
        p.meta["was"] = "15 minutes"
        eng = DSPMEngine(400)
        self.assertIn("(was 15 minutes)", eng.select([p]).text)
        eng.budget = eng.count_tokens(p.render("full"))
        res = eng.select([p])
        self.assertNotIn("(was", res.text)
        self.assertIn(p.payload, res.text)

    def test_superseded_never_rendered(self):
        old = P("o", 0, "slot", "hotel.area = east", status="superseded", superseded_by="n")
        new = P("n", 1, "slot", "hotel.area = west")
        res = DSPMEngine(400).select([old, new])
        self.assertNotIn("east", res.text)
        self.assertIn("west", res.text)


class SelectionTests(unittest.TestCase):
    def test_forty_relevant_slots_all_selected(self):
        slots = [P(f"s{i}", i, "slot", f"booking{i}.field = value{i}") for i in range(40)]
        eng = DSPMEngine(2000)
        res = eng.select(slots, "booking field value")
        self.assertEqual(len(res.items), 40)

    def test_query_sensitivity(self):
        items = [P("a", 0, "entity", "The billing service is written in Go and owned by team Atlas."),
                 P("b", 0, "entity", "The search service is written in Rust and owned by team Nova."),
                 P("c", 0, "entity", "The email service is written in Python and owned by team Orion.")]
        eng = DSPMEngine(400)
        one = eng.count_tokens(items[1].render())
        eng.budget = one + 1
        self.assertEqual(eng.select(items, "who owns search? rust").selected[0].patch_id, "b")
        self.assertEqual(eng.select(items, "billing in Go").selected[0].patch_id, "a")

    def test_dependencies_of_criticals_preferred(self):
        c = P("c", 5, "constraint", "Use the config below for production.", dependencies=["k"])
        k = P("k", 1, "code", "export TIMEOUT=30")
        other = P("o", 6, "code", "export UNRELATED=1")
        eng = DSPMEngine(400)
        eng.budget = eng.count_tokens(c.render()) + 1 + eng.count_tokens(k.render())
        res = eng.select([c, k, other])
        self.assertEqual({p.patch_id for p in res.selected}, {"c", "k"})

    def test_embedder_blending(self):
        a = P("a", 0, "entity", "alpha thing")
        b = P("b", 0, "entity", "beta thing")
        vec = {"alpha thing": [1.0, 0.0], "beta thing": [0.0, 1.0], "q": [0.0, 1.0]}
        eng = DSPMEngine(400, embedder=lambda texts: [vec.get(t, [0.0, 0.0]) for t in texts])
        eng.budget = eng.count_tokens(a.render()) + 1
        self.assertEqual(eng.select([a, b], "q").selected[0].patch_id, "b")

    def test_empty_and_invalid(self):
        eng = DSPMEngine(100)
        res = eng.select([])
        self.assertEqual((res.text, res.mode), ("", "empty"))
        for bad in (0, -5, "x", True, None):
            with self.assertRaises(ValueError):
                DSPMEngine(bad).select([P("a", 0, "slot", "x.y = 1")])
        with self.assertRaises(ValueError):
            DSPMEngine(10, on_budget_too_small="truncate")

    def test_compat_compress_and_build_context(self):
        eng = DSPMEngine(400)
        patches = [P("a", 0, "constraint", "Always answer in JSON."), P("b", 1, "slot", "x.y = 1")]
        selected, diag = eng.compress(patches, "json", 1)
        self.assertEqual(eng.build_context(selected), diag["context"])
        self.assertEqual(eng.build_context(), diag["context"])
        for key in ("mode", "dense_mode", "context_tokens", "budget", "critical_coverage"):
            self.assertIn(key, diag)
        self.assertEqual(DSPMEngine.min_budget_for_crr(3), 36)
        self.assertIsNone(eng.reset_ema())


class PassageTests(unittest.TestCase):
    TEXT = ("The project kicked off in March. The budget is 40000 EUR and must not be exceeded. "
            "Alice owns the backend. Bob owns the mobile app. The launch date is 12 June. "
            "Weekly syncs happen on Tuesdays. The logo is blue.")

    def test_within_target_and_in_order(self):
        eng = DSPMEngine(100)
        for target in (5, 12, 25, 60):
            out = eng.compress_passage(self.TEXT, target, "budget launch")
            self.assertLessEqual(eng.count_tokens(out), target)
        out = eng.compress_passage(self.TEXT, 25, "budget launch")
        self.assertIn("40000 EUR", out)
        sentences = [s for s in self.TEXT.split(". ") if s.rstrip(".") in out]
        positions = [out.index(s.rstrip(".")) for s in sentences]
        self.assertEqual(positions, sorted(positions))

    def test_short_text_unchanged_and_edge_cases(self):
        eng = DSPMEngine(100)
        self.assertEqual(eng.compress_passage("Short text.", 50), "Short text.")
        self.assertEqual(eng.compress_passage("", 50), "")
        self.assertLessEqual(eng.count_tokens(eng.compress_passage("x" * 1000, 3)), 3)
        with self.assertRaises(ValueError):
            eng.compress_passage("abc", 0)



class NonCriticalLineageTests(unittest.TestCase):
    """A revised slot shows "(was X)" when the budget has room, and the marker never costs an item."""

    def mem(self):
        v15 = {"type": "slot", "payload": "database.version = PostgreSQL 15", "entity": "database",
               "attribute": "version", "value": "PostgreSQL 15"}
        v16 = dict(v15, payload="database.version = PostgreSQL 16", value="PostgreSQL 16")
        other = {"type": "slot", "payload": "deploy.region = fra", "entity": "deploy", "attribute": "region",
                 "value": "fra"}
        from helpers import FakeClient, items_json
        from dspm import DSPMMemory
        m = DSPMMemory(budget=600, llm_client=FakeClient({0: [items_json(v15, other)], 1: [items_json(v16)]}),
                       token_counter=word_counter)
        m.add_turn("user", "Use PostgreSQL 15 in fra.")
        m.add_turn("user", "Upgrade to PostgreSQL 16.")
        return m

    def test_marker_shown_with_room(self):
        ctx = self.mem().get_context("database")
        self.assertIn("database.version = PostgreSQL 16 (was PostgreSQL 15)", ctx)
        self.assertNotIn("[SLOT] database.version = PostgreSQL 15\n", ctx + "\n")

    def test_marker_dropped_before_any_item_when_tight(self):
        m = self.mem()
        plain = "[SLOT] database.version = PostgreSQL 16\n[SLOT] deploy.region = fra"
        m.budget = word_counter(plain)
        ctx = m.get_context("database")
        self.assertIn("PostgreSQL 16", ctx)
        self.assertIn("deploy.region = fra", ctx)
        self.assertNotIn("(was", ctx)
        self.assertLessEqual(word_counter(ctx), m.budget)


if __name__ == "__main__":
    unittest.main()
