from dataclasses import dataclass
import unittest

from glossary import hints_for_metadata, parse_glossary, refine_names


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

    def test_refines_only_an_acoustically_confirmed_overlapping_variant(self):
        @dataclass
        class Word:
            start: float
            end: float
            word: str
            probability: float = 1

        @dataclass
        class Segment:
            words: list
            text: str

        original = Segment([Word(0.1, 0.8, " Burkett.")], " Burkett.")
        for start, expected in [(0.2, " Burkhard."), (1.5, " Burkett.")]:
            class Model:
                def transcribe(self, *args, **kwargs):
                    return [Segment([Word(start, start + 0.3, " Burkhard")], "")], None

            rows = [original]
            refine_names(Model(), [], rows, "de", "Burkhard")
            self.assertEqual(rows[0].text, expected)
            self.assertEqual((rows[0].words[0].start, rows[0].words[0].end), (0.1, 0.8))
