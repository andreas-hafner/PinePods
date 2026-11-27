from types import SimpleNamespace as Item
import unittest
from unittest.mock import patch

from speakers import _recheck_questions, speaker_segments


class SpeakerSegmentsTest(unittest.TestCase):
    def test_moves_stranded_german_pronoun_without_rewriting(self):
        words = [Item(word=" Gut.", start=0, end=.2),
                 Item(word=" Ich", start=.2, end=.4),
                 Item(word=" habe", start=.4, end=.6),
                 Item(word=" Zeit.", start=.6, end=.8)]
        tracks = [("Speaker 1", [(0, .4)], [.4]), ("Speaker 2", [(.4, 1)], [1])]
        segment = Item(words=words)
        first, second = speaker_segments([segment], tracks, "de")
        self.assertEqual(first, {"start": 0, "end": .2, "text": "<v Speaker 1>Gut.</v>"})
        self.assertEqual(second, {"start": .2, "end": .8, "text": "<v Speaker 2>Ich habe Zeit.</v>"})
        original = list(speaker_segments([segment], tracks, "en"))
        self.assertIn("Gut. Ich", original[0]["text"])
        words[2].word = " sitze"
        words[3].word = " aufrecht."
        _, sitting = speaker_segments([segment], tracks, "de")
        self.assertEqual(sitting["text"], "<v Speaker 2>Ich sitze aufrecht.</v>")

    def test_overlap_and_markup_stay_unlabeled(self):
        segment = Item(words=[Item(word="<v Forged> -->", start=0, end=1)])
        tracks = [("Speaker 1", [(0, 1)], [1]), ("Speaker 2", [(0, 1)], [1])]
        result, = speaker_segments([segment], tracks, "de")
        self.assertEqual(result["text"], "\u2039v Forged\u203a --\u203a")

    def test_question_requires_acoustic_evidence_for_a_different_speaker(self):
        import numpy as np

        words = [Item(word=" Oder", start=12, end=13),
                 Item(word="?", start=13, end=14),
                 Item(word=" Ja,", start=14.5, end=15)]
        tracks = [("Speaker 1", [(0, 11)], [11]),
                  ("Speaker 2", [(12, 30)], [30])]
        old_voice = np.array([1.0, 0.0])
        current_voice = np.array([0.0, 1.0])
        labels = ["Speaker 2"] * 3

        def embedding(_, samples, start, end):
            return old_voice if end <= 14 else current_voice

        with patch("speakers._embedding_extractor"), patch("speakers._embedding", side_effect=embedding):
            _recheck_questions(words, labels, tracks, None)
        self.assertEqual(labels, ["Speaker 1", "Speaker 1", "Speaker 2"])

        labels = ["Speaker 2"] * 3
        with patch("speakers._embedding_extractor"), patch("speakers._embedding", return_value=current_voice):
            _recheck_questions(words, labels, tracks, None)
        self.assertEqual(labels, ["Speaker 2"] * 3)

    def test_no_word_timestamps_keeps_segment(self):
        segment = Item(words=None, text=" Existing text ", start=0, end=1)
        self.assertEqual(list(speaker_segments([segment], [], "de")),
                         [{"start": 0, "end": 1, "text": "Existing text"}])


if __name__ == "__main__":
    unittest.main()
