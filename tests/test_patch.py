import unittest

from helpers import P
from dspm.patch import (PATCH_TYPES, SemanticPatch, derive_key, normalize_polarity, normalize_type,
                        parse_slot, truncate_at_word)


class TypeTests(unittest.TestCase):
    def test_aliases_plurals_case(self):
        self.assertEqual(normalize_type("Constraints"), "constraint")
        self.assertEqual(normalize_type("ENTITIES"), "entity")
        self.assertEqual(normalize_type("action_item"), "decision")
        self.assertEqual(normalize_type("Slot-Value"), "slot")
        self.assertIsNone(normalize_type("banana"))
        self.assertIsNone(normalize_type(None))

    def test_unknown_type_rejected(self):
        with self.assertRaises(ValueError):
            P("p", 0, "banana", "x")

    def test_all_types_construct(self):
        for t in PATCH_TYPES:
            self.assertEqual(P("p", 0, t, "x = y").patch_type, t)

    def test_polarity(self):
        self.assertEqual(normalize_polarity("must not"), "must_not")
        self.assertEqual(normalize_polarity("MUST-NOT"), "must_not")
        self.assertEqual(normalize_polarity("never"), "must_not")
        self.assertEqual(normalize_polarity("cancelled"), "cancel")
        self.assertEqual(normalize_polarity(None), "neutral")
        self.assertEqual(normalize_polarity("weird"), "neutral")


class ConstructionTests(unittest.TestCase):
    def test_positional_signature_compatible_with_06(self):
        p = SemanticPatch("p1", 3, "constraint", "Max fee 0.5%", ["p0"], 0.75)
        self.assertEqual(p.dependencies, ["p0"])
        self.assertEqual(p.utility, 0.75)
        self.assertEqual(p.entity, "")

    def test_whitespace_normalised_and_not_truncated(self):
        long_text = "word " * 1000
        p = P("p", 0, "entity", long_text)
        self.assertEqual(len(p.payload), len(long_text.strip()))

    def test_empty_payload_synthesised_from_fields(self):
        p = P("p", 0, "constraint", "", entity="fee", attribute="max", value="0.5%")
        self.assertEqual(p.payload, "fee max: 0.5%")
        with self.assertRaises(ValueError):
            P("p", 0, "constraint", "   ")

    def test_invalid_status(self):
        with self.assertRaises(ValueError):
            P("p", 0, "constraint", "x", status="deleted")


class KeyTests(unittest.TestCase):
    def test_slot_key_and_value(self):
        p = P("p", 0, "slot", "Hotel.Area = east")
        self.assertEqual(p.slot_key, "slot::hotel.area")
        self.assertEqual(p.value, "east")
        self.assertEqual(parse_slot("no slot here"), (None, None))

    def test_entity_attribute_key_is_type_and_value_independent(self):
        a = P("a", 0, "constraint", "Max upload 10 MB", entity="Upload", attribute="max size", value="10 MB")
        b = P("b", 1, "decision", "Uploads up to 25 MB", entity="upload", attribute="Max Size", value="25 MB")
        self.assertEqual(a.slot_key, b.slot_key)
        self.assertEqual(a.slot_key, "upload::max size")

    def test_no_key_without_fields(self):
        self.assertEqual(P("a", 0, "constraint", "Max upload 10 MB").slot_key, "")
        self.assertEqual(derive_key("constraint", "x", "", "y"), "")

    def test_fingerprint_case_insensitive(self):
        self.assertEqual(P("a", 0, "constraint", "Use JSON").fingerprint,
                         P("b", 1, "constraint", "use json").fingerprint)
        self.assertNotEqual(P("a", 0, "constraint", "Use JSON").fingerprint,
                            P("b", 1, "decision", "Use JSON").fingerprint)


class RenderTests(unittest.TestCase):
    def test_tags_speaker_conflict_lineage(self):
        p = P("p", 0, "decision", "Use PostgreSQL 16", speaker="assistant")
        self.assertEqual(p.render(), "[DEC] (assistant) Use PostgreSQL 16")
        p.conflict_with.append("q")
        p.meta["was"] = "MySQL"
        self.assertEqual(p.render(lineage=True), "[DEC] (assistant) Use PostgreSQL 16 [CONFLICTING STATEMENTS] (was MySQL)")
        self.assertNotIn("was", P("u", 0, "constraint", "x", speaker="user").render(lineage=True))

    def test_compact_form_shorter_and_lossless(self):
        p = P("p", 0, "constraint", "The maximum upload size for every user account is 25 MB from now on.",
              entity="upload", attribute="max size", value="25 MB")
        self.assertEqual(p.compact_form(), "upload max size: 25 MB")
        self.assertEqual(p.render("compact"), "[CON] upload max size: 25 MB")

    def test_compact_keeps_negation_via_polarity(self):
        p = P("p", 0, "constraint", "Never store raw card numbers in any database or log file.",
              entity="raw card numbers", attribute="storage", value="any database or log", polarity="must_not")
        self.assertIn("NOT", p.compact_form())

    def test_compact_refuses_to_drop_negation(self):
        p = P("p", 0, "constraint", "The paracetamol dose must never exceed 500 mg for adult patients at all.",
              entity="paracetamol dose", attribute="limit", value="500 mg")
        self.assertIsNone(p.compact_form())

    def test_compact_refuses_to_drop_unit(self):
        p = P("p", 0, "constraint", "The admin session timeout is 30 minutes for every region we operate.",
              entity="admin session", attribute="timeout", value="30")
        self.assertIsNone(p.compact_form())

    def test_compact_needs_all_fields(self):
        self.assertIsNone(P("p", 0, "constraint", "long enough payload here", entity="x").compact_form())


class SerialisationTests(unittest.TestCase):
    def test_round_trip(self):
        p = P("p", 2, "slot", "hotel.area = east", dependencies=["a"], speaker="user", polarity="must")
        p.meta["was"] = "west"
        p.meta["_private"] = 1
        q = SemanticPatch.from_dict(p.to_dict())
        self.assertEqual(q.to_dict(), p.to_dict())
        self.assertNotIn("_private", q.meta)

    def test_from_dict_validation(self):
        with self.assertRaises(ValueError):
            SemanticPatch.from_dict({"patch_id": "x", "turn_index": 0, "patch_type": "slot"})
        with self.assertRaises(ValueError):
            SemanticPatch.from_dict({"patch_id": "x", "turn_index": True, "patch_type": "slot", "payload": "a"})
        with self.assertRaises(ValueError):
            SemanticPatch.from_dict({"patch_id": "x", "turn_index": 0, "patch_type": "slot", "payload": "a",
                                     "meta": []})
        with self.assertRaises(ValueError):
            SemanticPatch.from_dict(["not", "a", "dict"])


class TruncateTests(unittest.TestCase):
    def test_word_boundary(self):
        text, cut = truncate_at_word("alpha beta gamma delta", 14)
        self.assertTrue(cut)
        self.assertEqual(text, "alpha beta…")
        self.assertEqual(truncate_at_word("short", 100), ("short", False))


if __name__ == "__main__":
    unittest.main()
