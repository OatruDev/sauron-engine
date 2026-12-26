"""Integrity tests for sauron_translator.json (stdlib only, no heavy deps).

The translator maps English card names -> list of printed names in other
languages. The scanner's fuzzy matching is only as good as this file, so
its schema is guarded here.
"""
import json
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent
TRANSLATOR = _HERE / "sauron_translator.json"
if not TRANSLATOR.exists():
    TRANSLATOR = _HERE.parent / "sauron_translator.json"


class TestTranslator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(TRANSLATOR.read_text(encoding="utf-8"))

    def test_is_nonempty_dict(self):
        self.assertIsInstance(self.data, dict)
        self.assertGreater(len(self.data), 10_000)

    def test_keys_are_nonempty_strings(self):
        for key in self.data:
            self.assertIsInstance(key, str)
            self.assertTrue(key.strip())

    def test_values_are_nonempty_unique_string_lists(self):
        for key, value in self.data.items():
            self.assertIsInstance(value, list, key)
            self.assertGreater(len(value), 0, key)
            self.assertEqual(len(value), len(set(value)), key)
            for name in value:
                self.assertIsInstance(name, str)
                self.assertTrue(name.strip())

    def test_known_card_has_spanish_translation(self):
        self.assertIn("Espíritu del brasero",
                      self.data.get("Spirit of the Hearth", []))

    def test_translation_volume(self):
        total = sum(len(v) for v in self.data.values())
        self.assertGreater(total, 50_000)


if __name__ == "__main__":
    unittest.main()
