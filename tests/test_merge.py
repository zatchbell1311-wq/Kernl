import unittest

from helpers import P
from dspm.merge import MemoryIndex, active_patches, merge_into_memory


def merged(*patches, **kw):
    mem, log, rev = [], [], []
    for p in patches:
        merge_into_memory(mem, [p], log, revision_log=rev, **kw)
    return mem, log, rev


def active_payloads(mem):
    return [p.payload for p in active_patches(mem)]


class RevisionTests(unittest.TestCase):
    def test_revision_with_different_wording_and_number(self):
        # 0.6.x keyed on type + first word + first number, so this revision was missed
        old = P("a", 0, "constraint", "Max upload size is 10 MB.", entity="upload", attribute="max size", value="10 MB")
        new = P("b", 3, "constraint", "Users may now upload files up to 25 MB.", entity="Upload", attribute="Max size", value="25 MB")
        mem, _, rev = merged(old, new)
        self.assertEqual(active_payloads(mem), ["Users may now upload files up to 25 MB."])
        self.assertEqual(old.status, "superseded")
        self.assertEqual(old.superseded_by, "b")
        self.assertEqual(new.supersedes, ["a"])
        self.assertEqual(new.meta["was"], "10 MB")
        self.assertEqual(rev[-1]["type"], "superseded")

    def test_distinct_facts_sharing_first_word_and_number_are_kept(self):
        # 0.6.x: same slot_key "constraint::api_30" -> one of them silently deleted
        a = P("a", 0, "constraint", "API timeout is 30 seconds.", entity="API", attribute="timeout", value="30 seconds")
        b = P("b", 1, "constraint", "API retries are capped at 30 attempts.", entity="API", attribute="retry cap", value="30 attempts")
        mem, _, _ = merged(a, b)
        self.assertEqual(len(active_patches(mem)), 2)

    def test_regional_rules_never_collapse(self):
        a = P("a", 0, "constraint", "EU refunds must be processed within 14 days.")
        b = P("b", 1, "constraint", "US refunds must be processed within 30 days.")
        mem, _, _ = merged(a, b)
        self.assertEqual(len(active_patches(mem)), 2)

    def test_type_change_decision_replaces_constraint(self):
        a = P("a", 0, "constraint", "Access tokens expire after 15 minutes.", entity="access token", attribute="expiry", value="15 minutes")
        b = P("b", 5, "decision", "Access token expiry raised to 30 minutes after review.", entity="access token", attribute="expiry", value="30 minutes")
        mem, _, _ = merged(a, b)
        self.assertEqual([p.patch_id for p in active_patches(mem)], ["b"])

    def test_slot_update(self):
        mem, _, _ = merged(P("a", 0, "slot", "hotel.area = east"), P("b", 2, "slot", "hotel.area = west"),
                           P("c", 3, "slot", "hotel.stars = 4"))
        self.assertEqual(active_payloads(mem), ["hotel.area = west", "hotel.stars = 4"])

    def test_heuristic_for_criticals_without_fields(self):
        a = P("a", 0, "constraint", "Access tokens expire after 15 minutes.")
        b = P("b", 4, "constraint", "Access tokens now expire after 30 minutes.")
        mem, _, _ = merged(a, b)
        self.assertEqual(active_payloads(mem), ["Access tokens now expire after 30 minutes."])
        mem2, _, _ = merged(P("a", 0, "constraint", "Access tokens expire after 15 minutes."),
                            P("b", 4, "constraint", "Access tokens now expire after 30 minutes."), heuristic=False)
        self.assertEqual(len(active_patches(mem2)), 2)

    def test_heuristic_handles_negation_flip(self):
        a = P("a", 0, "constraint", "Do not cache user sessions.")
        b = P("b", 2, "constraint", "Cache user sessions for 5 minutes.")
        mem, _, _ = merged(a, b)
        self.assertEqual([p.patch_id for p in active_patches(mem)], ["b"])

    def test_heuristic_is_conservative(self):
        mem, _, _ = merged(P("a", 0, "constraint", "Never log card numbers."),
                           P("b", 1, "constraint", "Never log passwords."),
                           P("c", 2, "constraint", "Phase 1 deadline is March 3."),
                           P("d", 3, "constraint", "Phase 2 deadline is April 9."))
        self.assertEqual(len(active_patches(mem)), 4)

    def test_multilingual_rules_never_collapse(self):
        mem, _, _ = merged(P("h1", 0, "constraint", "मरीज़ को पेनिसिलिन नहीं देना है।"),
                           P("h2", 1, "constraint", "मरीज़ को रोज़ 2 लीटर पानी देना है।"),
                           P("g1", 2, "constraint", "Kunden dürfen nur per Rechnung zahlen."),
                           P("g2", 3, "constraint", "Kunden dürfen keine Kreditkarten speichern."),
                           P("z1", 4, "constraint", "患者对青霉素过敏。"),
                           P("z2", 5, "constraint", "患者每天需要喝两升水。"))
        self.assertEqual(len(active_patches(mem)), 6)

    def test_heuristic_only_for_criticals(self):
        mem, _, _ = merged(P("a", 0, "entity", "Alice leads the payments team."),
                           P("b", 1, "entity", "Alice leads the payments team now."))
        self.assertEqual(len(active_patches(mem)), 2)


class ExplicitReferenceTests(unittest.TestCase):
    def test_supersedes_by_id(self):
        a = P("a", 0, "constraint", "Budget is $500.")
        b = P("b", 2, "decision", "Increase the spend limit to $800.")
        b.meta["refs_supersede"] = ["a"]
        mem, _, _ = merged(a, b)
        self.assertEqual([p.patch_id for p in active_patches(mem)], ["b"])
        self.assertNotIn("refs_supersede", b.meta)

    def test_cancel_by_id_and_by_key(self):
        a = P("a", 0, "decision", "Book a table at Nopi for 7pm.", entity="restaurant booking", attribute="reservation", value="Nopi 7pm")
        c = P("c", 1, "decision", "Cancel the restaurant booking.", entity="restaurant booking", attribute="reservation", value="none", polarity="cancel")
        mem, _, rev = merged(a, c)
        self.assertEqual(a.status, "cancelled")
        self.assertEqual(rev[-1]["type"], "cancelled")
        x = P("x", 0, "constraint", "Weekly report every Monday.")
        y = P("y", 1, "decision", "Stop the weekly report.")
        y.meta["refs_cancel"] = ["x"]
        mem2, _, _ = merged(x, y)
        self.assertEqual(x.status, "cancelled")
        self.assertEqual(y.polarity, "cancel")

    def test_cancel_restating_the_item_is_not_a_duplicate(self):
        # the extractor withdraws a slot by repeating it with polarity "cancel"
        a = P("a", 0, "slot", "hotel.type = guesthouse")
        c = P("c", 4, "slot", "hotel.type = guesthouse", polarity="cancel")
        mem, _, rev = merged(a, c)
        self.assertEqual(a.status, "cancelled")
        self.assertEqual(a.superseded_by, "c")
        self.assertEqual(active_patches(mem), [])          # nothing renders the withdrawn value
        self.assertEqual(c.status, "cancelled")
        self.assertTrue(c.meta.get("withdrawal"))
        self.assertIn("withdrawal_recorded", [e["type"] for e in rev])
        self.assertNotIn("duplicate_skipped", [e["type"] for e in rev])

    def test_cancel_with_own_wording_stays_visible(self):
        # "Cancel the restaurant booking." is a current fact worth showing
        a = P("a", 0, "decision", "Book a table at Nopi for 7pm.", entity="restaurant booking", attribute="reservation", value="Nopi 7pm")
        c = P("c", 1, "decision", "Cancel the restaurant booking.", entity="restaurant booking", attribute="reservation", value="none", polarity="cancel")
        mem, _, _ = merged(a, c)
        self.assertEqual([p.patch_id for p in active_patches(mem)], ["c"])

    def test_cancel_without_target_is_kept(self):
        c = P("c", 1, "slot", "hotel.parking = yes", polarity="cancel")
        mem, _, _ = merged(c)
        self.assertEqual(c.status, "active")

    def test_repeated_cancel_is_a_duplicate(self):
        a = P("a", 0, "decision", "Cancel the weekly report.", polarity="cancel")
        b = P("b", 2, "decision", "Cancel the weekly report.", polarity="cancel")
        mem, _, rev = merged(a, b)
        self.assertEqual([p.patch_id for p in active_patches(mem)], ["a"])
        self.assertIn("duplicate_skipped", [e["type"] for e in rev])

    def test_same_turn_explicit_correction_wins(self):
        a = P("a", 3, "constraint", "Limit is 30 requests per minute.")
        b = P("b", 3, "constraint", "Correction: limit is 20 requests per minute.")
        b.meta["refs_supersede"] = ["a"]
        mem, log, _ = merged(a, b)
        self.assertEqual([p.patch_id for p in active_patches(mem)], ["b"])
        self.assertFalse(any(e["type"] == "conflict" for e in log))

    def test_reference_to_newer_patch_ignored(self):
        newer = P("n", 9, "constraint", "Timeout is 5 seconds.")
        late = P("l", 2, "constraint", "Timeout is 9 seconds.")
        late.meta["refs_supersede"] = ["n"]
        mem, log, _ = merged(newer, late)
        self.assertEqual(newer.status, "active")
        self.assertTrue(any(e["type"] == "reference_to_newer_ignored" for e in log))

    def test_unknown_reference_logged(self):
        p = P("p", 0, "constraint", "Something.")
        p.meta["refs_supersede"] = ["does-not-exist"]
        _, log, _ = merged(p)
        self.assertEqual(log[0]["type"], "unknown_reference")


class OrderConflictDuplicateTests(unittest.TestCase):
    def test_late_older_turn_does_not_override(self):
        newer = P("n", 8, "slot", "train.day = friday")
        older = P("o", 2, "slot", "train.day = monday")
        mem, _, _ = merged(newer, older)
        self.assertEqual(active_payloads(mem), ["train.day = friday"])
        self.assertEqual(older.status, "superseded")
        self.assertIn(older, mem)                       # kept as history

    def test_same_turn_disagreement_is_flagged_not_resolved(self):
        a = P("a", 4, "slot", "hotel.area = east")
        b = P("b", 4, "slot", "hotel.area = north")
        mem, log, _ = merged(a, b)
        self.assertEqual(len(active_patches(mem)), 2)
        self.assertEqual(a.conflict_with, ["b"])
        self.assertIn("[CONFLICTING STATEMENTS]", a.render())
        self.assertEqual(log[-1]["type"], "conflict")
        c = P("c", 6, "slot", "hotel.area = centre")
        merge_into_memory(mem, [c], log)
        self.assertEqual(active_payloads(mem), ["hotel.area = centre"])
        self.assertEqual(c.conflict_with, [])

    def test_same_turn_restatement_is_not_a_conflict(self):
        a = P("a", 4, "slot", "hotel.area = east")
        b = P("b", 4, "slot", "Hotel.area = East")
        mem, log, _ = merged(a, b)
        self.assertFalse(any(e["type"] == "conflict" for e in log))

    def test_exact_duplicates_skipped_and_ids_deduplicated(self):
        mem, log, rev = merged(P("a", 0, "constraint", "Always return JSON."),
                               P("b", 1, "constraint", "always return json."),
                               P("a", 2, "constraint", "Use UTC timestamps."))
        self.assertEqual(len(mem), 2)
        self.assertEqual(rev[0]["type"], "duplicate_skipped")
        self.assertEqual(log[0]["type"], "duplicate_id_renamed")
        self.assertEqual(mem[1].patch_id, "a_1")

    def test_nothing_is_deleted(self):
        ps = [P(f"p{i}", i, "slot", f"hotel.stars = {i}") for i in range(5)]
        mem, _, _ = merged(*ps)
        self.assertEqual(len(mem), 5)
        self.assertEqual(active_payloads(mem), ["hotel.stars = 4"])
        chain = [p.superseded_by for p in mem[:-1]]
        self.assertEqual(chain, ["p1", "p2", "p3", "p4"])

    def test_prefer_existing(self):
        current = P("c", 1, "slot", "hotel.area = east")
        loaded = P("l", 7, "slot", "hotel.area = west")
        mem, _, _ = merged(current)
        merge_into_memory(mem, [loaded], [], prefer_existing=True)
        self.assertEqual(active_payloads(mem), ["hotel.area = east"])
        self.assertEqual(loaded.status, "superseded")
        self.assertNotIn("was", current.meta)

    def test_index_reuse_matches_fresh_index(self):
        mem = []
        idx = MemoryIndex(mem)
        merge_into_memory(mem, [P("a", 0, "slot", "x.y = 1")], [], index=idx)
        merge_into_memory(mem, [P("b", 1, "slot", "x.y = 2")], [], index=idx)
        self.assertEqual(active_payloads(mem), ["x.y = 2"])
        self.assertEqual(len(idx.active_by_key["slot::x.y"]), 1)


if __name__ == "__main__":
    unittest.main()
