from types import SimpleNamespace as Item
import unittest
from unittest.mock import patch

from speakers import _cannot_merge, _recheck_questions, _replace_intro, speaker_segments


class SpeakerSegmentsTest(unittest.TestCase):
    def test_opening_sentence_moves_only_with_matching_voice_evidence(self):
        import numpy as np

        # The coarse tracks switch mid-sentence, after the actual turn at "Ja".
        words = [Item(word=" Moin.", start=4.11, end=5.4),
                 Item(word=" Schon", start=6.0, end=6.53),
                 Item(word=" gemerkt.", start=6.53, end=6.91),
                 Item(word=" Ja,", start=7.25, end=7.59),
                 Item(word=" f\u00fcr", start=7.75, end=8.01),
                 Item(word=" alle,", start=8.01, end=8.13),
                 Item(word=" tagesaktuell", start=8.71, end=9.43),
                 Item(word=" hier,", start=9.69, end=9.91),
                 Item(word=" wir", start=10.05, end=10.31),
                 Item(word=" sind", start=10.31, end=10.45)]
        tracks = [("Speaker 2", [(4.1, 9.97)], [9.97]),
                  ("Speaker 1", [(9.97, 20)], [20])]
        old_voice = np.array([1.0, 0.0])
        new_voice = np.array([0.0, 1.0])
        mixed = np.array([2 ** -.5, 2 ** -.5])

        for candidate, moves in ((new_voice, True), (old_voice, False), (mixed, False), (None, False)):
            with self.subTest(moves=moves, candidate=candidate):
                with patch("speakers._embedding_extractor"), patch(
                    "speakers._embedding", side_effect=[old_voice, new_voice, candidate]
                ):
                    first, second = speaker_segments([Item(words=words)], tracks, "de", samples=object())
                if moves:
                    self.assertEqual(first["text"], "<v Speaker 2>Moin. Schon gemerkt.</v>")
                    self.assertEqual(second["start"], 7.25)
                    self.assertEqual(second["text"], "<v Speaker 1>Ja, f\u00fcr alle, tagesaktuell hier, wir sind</v>")
                else:
                    self.assertIn("Ja,", first["text"])
                    self.assertEqual(second["start"], 10.05)

    def test_short_answer_starts_at_acknowledgment_after_speaker_change(self):
        # Use the timing pattern from the reported question and answer.
        question = [Item(word=" oder", start=67.96, end=68.08),
                    Item(word=" Gerrit?", start=68.08, end=68.34)]
        reply = [Item(word=" Ja,", start=69.03, end=69.39),
                 Item(word=" du", start=69.47, end=70.23),
                 Item(word=" hast", start=70.23, end=70.45),
                 Item(word=" eine", start=70.45, end=70.57),
                 Item(word=" sch\u00f6ne", start=70.57, end=70.71),
                 Item(word=" Folge", start=70.71, end=70.91),
                 Item(word=" vorbereitet.", start=70.91, end=71.45)]
        tracks = [("Speaker 2", [(67, 70.23)], [70.23]),
                  ("Speaker 1", [(70.23, 72)], [72])]
        segments = [Item(words=question), Item(words=reply)]

        self.assertEqual(list(speaker_segments(segments, tracks, "de")), [
            {"start": 67.96, "end": 68.34, "text": "<v Speaker 2>oder Gerrit?</v>"},
            {"start": 69.03, "end": 71.45, "text": "<v Speaker 1>Ja, du hast eine sch\u00f6ne Folge vorbereitet.</v>"},
        ])
        self.assertEqual(list(speaker_segments(segments, tracks, "en"))[1]["text"],
                         "<v Speaker 2>Ja, du</v>")
        reply[2].word = " meinst"
        self.assertEqual(list(speaker_segments(segments, tracks, "de"))[1]["text"],
                         "<v Speaker 2>Ja, du</v>")
        reply[2].word = " hast"
        self.assertEqual(list(speaker_segments(segments, tracks[:1], "de"))[1]["text"],
                         "<v Speaker 2>Ja, du</v>")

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

    def test_intro_uses_sustained_labels_and_keeps_full_episode_tails(self):
        full = [[(4, 8), (14, 22)], [(8, 14), (22, 30)]]
        intro = [[(0, 4), (8, 12)], [(4, 8)]]
        self.assertEqual(_replace_intro(full, intro, 12),
                         [[(0, 4), (8, 12), (12, 14), (22, 30)], [(4, 8), (14, 22)]])

    def test_keeps_strong_overlap_separate(self):
        self.assertTrue(_cannot_merge([(0, 2), (5, 8)], [(1, 3)]))
        self.assertFalse(_cannot_merge([(0, 2), (5, 8)], [(1.01, 3), (4, 5)]))

    def test_initial_word_and_repeated_greeting_follow_the_next_voice(self):
        words = [Item(word=" Moin,", start=.2, end=1.1),
                 Item(word=" zu", start=1.1, end=1.3),
                 Item(word=" uns.", start=1.3, end=2),
                 Item(word=" Moin,", start=2.1, end=2.6),
                 Item(word=" moin.", start=2.6, end=3)]
        tracks = [("Speaker 1", [(.8, 2)], [2]), ("Speaker 2", [(2.45, 3)], [3])]
        self.assertEqual([r["text"] for r in speaker_segments([Item(words=words)], tracks, "de")],
                         ["<v Speaker 1>Moin, zu uns.</v>", "<v Speaker 2>Moin, moin.</v>"])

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
