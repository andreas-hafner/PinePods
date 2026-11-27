import unittest

from glossary import hints_for_metadata, parse_glossary


class GlossaryTest(unittest.TestCase):
    def test_matches_album_or_exact_title(self):
        glossary = parse_glossary('{" A Show ": ["Burkhard", "Gerrit"]}')
        self.assertEqual(hints_for_metadata({"title": "a show"}, glossary), "Burkhard, Gerrit")
        self.assertEqual(hints_for_metadata({"album": " A SHOW ", "title": "Episode 7"}, glossary),
                         "Burkhard, Gerrit")
        self.assertIsNone(hints_for_metadata({"title": "A Show Episode 7"}, glossary))
        self.assertIsNone(hints_for_metadata({}, glossary))

    def test_rejects_duplicate_keys_and_oversized_or_control_hints(self):
        for raw in ('{"Show": ["x"], "show": ["y"]}', '{"Show": ["x\\nother"]}',
                    '{"Show": ["x,y"]}', '{"Show": ["' + "\u00e4" * 41 + '"]}',
                    '{"Show": []}', '{"Show": "Burkhard"}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_glossary(raw)
        self.assertTrue(parse_glossary('{"Show": ["' + "\u00e4" * 40 + '"]}'))
