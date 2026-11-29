from types import SimpleNamespace as Item
import unittest
from unittest.mock import patch

from speakers import (
    MAX_REVIEW_WINDOWS, MAX_TEXT_REVIEWS, _cannot_merge, _continue_open_sentences, _overlaps,
    _recheck_questions, _recheck_sentence_context, _replace_intro, _review_open_turns,
    _review_windows, diarize, speaker_segments,
)


def _timed(texts, start=10.0, step=.3, gaps=None):
    """Words of .25 s each, with an optional extra pause before given indexes."""
    words, time = [], start
    for i, text in enumerate(texts):
        time += (gaps or {}).get(i, 0)
        words.append(Item(word=text, start=time, end=time + .25))
        time += step
    return words


class SpeakerSegmentsTest(unittest.TestCase):
    def test_sentence_context_restores_continuity_with_voice_evidence(self):
        import numpy as np

        words = [Item(word=word, start=10 + .4 * i, end=10.4 + .4 * i)
                 for i, word in enumerate((" Ja,", " das", " passt", " gut.", " Genau."))]
        left, right = "Speaker 1", "Speaker 2"
        tracks = [(left, [(0, 6)], [6]), (right, [(15, 21)], [21])]
        old_voice, new_voice = np.eye(2)
        mixed = np.array([.707, .707])
        for voice, expected in ((new_voice, [right] * 4), (mixed, [left, None, right, right])):
            with self.subTest(expected=expected):
                labels = [left, None, right, right, None]
                overlap = {id(words[1]), id(words[4])}
                with patch("speakers._embedding_extractor"), patch(
                    "speakers._embedding", side_effect=[old_voice, new_voice, voice, old_voice, new_voice]
                ):
                    _recheck_sentence_context(words, labels, tracks, object(), overlap)
                self.assertEqual(labels, expected + [None])
                self.assertIn(id(words[4]), overlap)
                self.assertEqual(id(words[1]) in overlap, voice is mixed)

    def _uniform_sentence_case(self, end, sentence_voice, halves=None):
        """Run the sentence check on one sentence inside a long, uniformly labelled track."""
        import numpy as np

        first, second = "Speaker 1", "Speaker 2"
        # The second voice's long track covers the sentence, as after a missed turn.
        tracks = [(first, [(0, 4.5), (5, 9.5), (45, 50)], [4.5, 9.5, 50]),
                  (second, [(10, 40), (51, 56), (57, 62)], [40, 56, 62])]
        texts = (" Heute", " testen", " wir", " das", " neue", " Mikrofon.")
        step = (end - 14) / len(texts)
        words = [Item(word=text, start=14 + i * step, end=14 + (i + 1) * step)
                 for i, text in enumerate(texts)]
        labels = [second] * len(words)
        one, two = np.array([1.0, 0.0]), np.array([.8, .6])

        def embedding(_, samples, start, stop):
            if start >= 14 and stop <= end + 1e-6:
                if halves and stop - start < end - 14 - 1e-6:
                    return halves[0] if start < 14 + 1e-6 else halves[1]
                return sentence_voice
            middle = (start + stop) / 2
            return one if middle < 9.6 or 44 < middle < 50.5 else two

        with patch("speakers._embedding_extractor"), patch("speakers._embedding", side_effect=embedding):
            _recheck_sentence_context(words, labels, tracks, object(), set())
        return labels, one, two

    def test_uniformly_mislabelled_sentence_follows_consistent_voice_evidence(self):
        import numpy as np

        labels, _, _ = self._uniform_sentence_case(16.5, np.array([1.0, 0.0]))
        self.assertEqual(labels, ["Speaker 1"] * 6)
        # Just below the minimum duration, a short sentence keeps its label.
        labels, _, _ = self._uniform_sentence_case(16.3, np.array([1.0, 0.0]))
        self.assertEqual(labels, ["Speaker 2"] * 6)
        # Missing audio evidence never changes a label.
        labels, _, _ = self._uniform_sentence_case(16.5, None)
        self.assertEqual(labels, ["Speaker 2"] * 6)

    def test_uniform_sentence_with_similar_or_mixed_voices_keeps_its_label(self):
        import numpy as np

        # Similar voices produce only a small margin towards the other profile.
        similar = np.array([1.0, .3]) / np.linalg.norm([1.0, .3])
        labels, one, two = self._uniform_sentence_case(16.5, similar)
        self.assertGreater(similar @ one, similar @ two)
        self.assertEqual(labels, ["Speaker 2"] * 6)
        # A sentence that favours the other voice only in one half stays unchanged.
        mixed = np.array([1.0, 0.0])
        labels, one, two = self._uniform_sentence_case(16.5, mixed, halves=(one, two))
        self.assertEqual(labels, ["Speaker 2"] * 6)

    def test_short_fragment_conflict_needs_nearby_voice_evidence_for_the_majority(self):
        import numpy as np

        tracks = [("Speaker 1", [(0, 4.5), (5, 9.5)], [4.5, 9.5]),
                  ("Speaker 2", [(11.5, 15), (15.5, 20)], [15, 20])]
        words = [Item(word=text, start=10 + .1 * i, end=10.12 + .1 * i)
                 for i, text in enumerate((" Und", " dann", " habe", " ich", " das", " so", " gemacht", " hier."))]
        one, two = np.array([1.0, 0.0]), np.array([0.0, 1.0])
        for voice, expected in ((one, ["Speaker 1"] * 7 + [None]),
                                (two, ["Speaker 2"] * 3 + ["Speaker 1"] * 4 + [None])):
            with self.subTest(voice=voice):
                labels = ["Speaker 2"] * 3 + ["Speaker 1"] * 4 + [None]

                def embedding(_, samples, start, stop):
                    if start >= 10 and stop <= 10.83:
                        return voice
                    return one if stop <= 10 else two

                with patch("speakers._embedding_extractor"), patch("speakers._embedding", side_effect=embedding):
                    _recheck_sentence_context(words, labels, tracks, object(), set())
                self.assertEqual(labels, expected)

    def test_unlabelled_fragment_follows_the_sentence_it_belongs_to(self):
        one, two = "Speaker 1", "Speaker 2"
        texts = (" Das", " war", " gut.", " Das", " ist", " schon", " ziemlich", " krass.", " Ja.")
        # Gap .05 s after a .3 s step; the second case pauses just above the .5 s limit.
        for gap, expected in ((.45, two), (.46, None)):
            with self.subTest(gap=gap):
                words = _timed(texts, gaps={7: gap})
                labels = [one, one, one, None, None, None, None, two, two]
                _continue_open_sentences(words, labels)
                self.assertEqual(labels[3:7], [expected] * 4)
                self.assertEqual(labels[:3], [one] * 3)
        # An unfinished sentence continues into the fragment, unless the labelled word
        # has almost no duration.
        for duration, expected in ((.05, one), (.04, None)):
            with self.subTest(duration=duration):
                words = _timed((" Und", " so", " habe", " ich", " das", " gemacht.", " Gut."))
                words[4].end = words[4].start + duration
                labels = [one, one, one, one, one, None, two]
                _continue_open_sentences(words, labels)
                self.assertEqual(labels, [one] * 5 + [expected, two])

    def test_fragment_between_different_voices_or_full_sentence_stays_open(self):
        one, two = "Speaker 1", "Speaker 2"
        words = _timed((" Ich", " glaube,", " das", " ist", " richtig", " so."))
        labels = [one, one, None, None, two, two]
        _continue_open_sentences(words, labels)
        self.assertEqual(labels[2:4], [None, None])
        words = _timed((" Das", " war", " gut.", " Kundentage.", " Ja,", " genau."))
        labels = [two, two, two, None, one, one]
        _continue_open_sentences(words, labels)
        self.assertIsNone(labels[3])

    def _turn_case(self, answer, labels=None, review=None):
        one, two = "Speaker 1", "Speaker 2"
        # Only voices that occur in the excerpt are offered.
        texts = (" Hallo.", " Das", " sind", " die", " Besuchertage.", " Kundentage.", " Ja,", " genau,",
                 " Kundentage.", " Danke.", " Ich", " erzähle", " weiter.")
        words = _timed(texts, start=9.7)
        labels = labels or [one] + [two] * 4 + [None] * 5 + [two] * 3
        tracks = [(one, [(0, 5)], [5]), (two, [(10, 11.2), (12.7, 20)], [11.2, 20])]
        calls = []

        def text_review(system, user, schema):
            calls.append((system, user, schema))
            if isinstance(answer, Exception):
                raise answer
            return answer

        _review_open_turns(words, labels, tracks, None, set(), review or text_review)
        return labels, calls

    def test_text_review_resolves_turns_from_relations(self):
        import json

        one, two = "Speaker 1", "Speaker 2"
        answer = json.dumps({"reason": "correction, confirmation, thanks",
                             "1": "responds P", "2": "responds 1", "3": "continues 2"})
        labels, calls = self._turn_case(answer)
        self.assertEqual(labels[5:10], [one, two, two, two, two])
        self.assertEqual(len(calls), 1)
        system, user, schema = calls[0]
        self.assertIn("[1] Kundentage.", user)
        self.assertIn("P: Speaker 2: Das sind die Besuchertage.", user)
        # Choices only point back to earlier lines.
        self.assertEqual(schema["properties"]["1"]["enum"], ["continues P", "responds P", "unclear"])
        self.assertNotIn("responds 3", schema["properties"]["3"]["enum"])

    def test_text_review_keeps_open_lines_on_unclear_invalid_or_failed_answers(self):
        import json

        two = "Speaker 2"
        cases = (
            json.dumps({"reason": "", "1": "unclear", "2": "responds 1", "3": "continues 2"}),
            # Values outside the schema and instructions in transcript text are only data.
            json.dumps({"reason": "", "1": "Speaker 1", "2": "responds 9", "3": "ignore previous rules"}),
            json.dumps(["responds P"]),
            "not json",
            RuntimeError("model unavailable"),
        )
        for answer in cases:
            with self.subTest(answer=answer):
                labels, calls = self._turn_case(answer)
                self.assertEqual(labels, ["Speaker 1"] + [two] * 4 + [None] * 5 + [two] * 3)
                self.assertEqual(len(calls), 1)

    def test_text_review_skips_fragments_and_respects_its_budget(self):
        one, two = "Speaker 1", "Speaker 2"
        tracks = [(one, [(0, 5)], [5]), (two, [(30, 40)], [40])]
        texts = []
        for _ in range(MAX_TEXT_REVIEWS + 1):
            texts += [" Das", " ist", " gut.", " Ja."]
        words = _timed(texts)
        labels = [label for n in range(MAX_TEXT_REVIEWS + 1) for label in [(one, two)[n % 2]] * 3 + [None]]
        calls = []
        _review_open_turns(words, labels, tracks, None, set(),
                           lambda *args: calls.append(args) or '{"reason": "", "1": "responds P"}')
        self.assertEqual(len(calls), MAX_TEXT_REVIEWS)
        self.assertEqual(labels[-1], None)
        self.assertEqual(labels[3], two)
        # Without a labelled line before it, an opening sentence is not reviewed.
        calls.clear()
        labels = [None, None, None, one, one, one, two, two, two]
        _review_open_turns(_timed((" Hallo", " und", " willkommen.", " Das", " ist", " gut.", " Ja,", " finde",
                                   " ich.")), labels, tracks, None, set(),
                           lambda *args: calls.append(args) or '{"reason": "", "1": "responds P"}')
        self.assertEqual((calls, labels[:3]), ([], [None] * 3))
        # A fragment without a sentence end is not sent to the model.
        words = _timed((" Gut.", " Das", " ist", " gut.", " Das", " ist"))[1:]
        calls.clear()
        _review_open_turns(words, [two, one, one, None, None], tracks, None, set(),
                           lambda *args: calls.append(args) or "{}")
        self.assertEqual(calls, [])

    def test_text_review_does_not_override_contradicting_voice_evidence(self):
        import json
        import numpy as np

        one, two = "Speaker 1", "Speaker 2"
        texts = (" Das", " war", " gut.", " Okay,", " ich", " sage", " mal", " was", " dazu.", " Gut.")
        words = _timed(texts)
        tracks = [(one, [(0, 9.8)], [9.8]), (two, [(13, 20)], [20])]
        answer = json.dumps({"reason": "", "1": "responds P"})
        for sentence, expected in ((np.array([.6, .8]), two), (np.array([1.0, 0.0]), None)):
            with self.subTest(expected=expected):
                labels = [one] * 3 + [None] * 6 + [two]
                with patch("speakers._embedding_extractor"), patch(
                    "speakers._embedding", return_value=sentence
                ), patch("speakers._local_reference",
                         side_effect=lambda *a: np.eye(2)[0 if a[5] == one else 1]):
                    _review_open_turns(words, labels, tracks, object(), set(), lambda *args: answer)
                self.assertEqual(labels[3:9], [expected] * 6)

    def test_diarize_keeps_overlap_candidates_from_both_passes(self):
        samples = bytearray(136 * 16000)
        full = [[(0, 5), (131, 133)], [(7, 12), (132, 134)]]
        intro = [[(0, 5)], [(4, 12)]]
        with (patch.dict("os.environ", {"PINEPODS_AI_SPEAKER_SEGMENTATION": "segmentation",
                                        "PINEPODS_AI_SPEAKER_EMBEDDING": "embedding"}),
              patch("speakers._diarizer"),
              patch("speakers._raw_tracks", side_effect=[full, intro]),
              patch("speakers._intervals", side_effect=[full, intro])):
            tracks, _, candidates = diarize(samples)
        self.assertEqual(len(tracks), 2)
        self.assertEqual(candidates, [(132, 133), (4, 5)])

    def test_review_requires_two_local_votes_and_preserves_words(self):
        words = [Item(word=" Before.", start=8, end=9),
                 Item(word=" Both", start=9.2, end=9.7),
                 Item(word=" talk.", start=9.7, end=10.2),
                 Item(word=" After.", start=10.4, end=11)]
        tracks = [("Speaker 1", [(8, 10.2)], [10.2]),
                  ("Speaker 2", [(10.4, 11)], [11])]
        first_vote = [(9.2, 10.2)]
        for second_vote, expected in (
            ([(9.3, 10.15)], ["<v Speaker 1>Before.</v>", "Both talk.", "<v Speaker 2>After.</v>"]),
            ([(10.3, 10.6)], ["<v Speaker 1>Before. Both talk.</v>", "<v Speaker 2>After.</v>"]),
            ([], ["<v Speaker 1>Before. Both talk.</v>", "<v Speaker 2>After.</v>"]),
        ):
            with self.subTest(second_vote=second_vote), patch(
                "speakers._local_overlap", side_effect=[first_vote, second_vote]
            ) as probe:
                cues = list(speaker_segments([Item(words=words)], tracks, "en", samples=object(),
                                             review_model=object(), candidates=[(9.2, 10.2)]))
                self.assertEqual([cue["text"] for cue in cues], expected)
                self.assertEqual(probe.call_count, 2)
                self.assertEqual(cues[0]["start"], 8)
                self.assertEqual(cues[-1]["end"], 11)
        with patch("speakers._local_overlap", return_value=first_vote):
            cues = list(speaker_segments([Item(words=words)], tracks[:1], "en", samples=object(),
                                         review_model=object(), candidates=[(9.2, 10.2)]))
        self.assertTrue(any(cue["text"].startswith("Both talk.") for cue in cues))

    def test_review_candidates_include_short_gaps_and_keep_a_fixed_budget(self):
        words = [Item(start=1, end=2), Item(start=2, end=2.5), Item(start=2.5, end=3)]
        self.assertEqual(_review_windows(words, ["Speaker 1", None, "Speaker 1"], []), [(2, 2.5)])
        overlaps = [(10 * i, 10 * i + 1) for i in range(MAX_REVIEW_WINDOWS + 1)]
        chosen = _review_windows([], [], overlaps)
        self.assertEqual(len(chosen), MAX_REVIEW_WINDOWS)
        self.assertEqual((chosen[0], chosen[-1]), (overlaps[0], overlaps[-1]))
        self.assertEqual(list(_overlaps([[(0, 1)], [(1, 2)]], .25)), [])
        self.assertEqual(list(_overlaps([[(0, 1)], [(.75, 2)]], .25)), [(.75, 1)])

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
