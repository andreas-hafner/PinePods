"""Optional local diarization and word-level transcript alignment."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from itertools import groupby
import logging
import os

INTRO_DURATION = 120
MAX_REVIEW_WINDOWS = 128
MAX_TEXT_REVIEWS = 64


def _diarizer(segmentation, embedding):
    import sherpa_onnx as s

    config = s.OfflineSpeakerDiarizationConfig(
        segmentation=s.OfflineSpeakerSegmentationModelConfig(
            pyannote=s.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=segmentation, window_shift_ratio=0.25),
            num_threads=4,
        ),
        embedding=s.SpeakerEmbeddingExtractorConfig(model=embedding, num_threads=2),
        clustering=s.FastClusteringConfig(num_clusters=-1, threshold=0.5),
        min_duration_on=0.25,
        min_duration_off=0.2,
    )
    if not config.validate():
        raise ValueError("Invalid speaker diarization model configuration")
    return s.OfflineSpeakerDiarization(config)


def _raw_tracks(model, samples, offset=0):
    tracks = defaultdict(list)
    turns = sorted(model.process(samples).sort_by_start_time(), key=lambda turn: turn.start)
    for turn in turns:
        spans = tracks[turn.speaker]
        start, end = turn.start + offset, turn.end + offset
        if spans and start <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], end))
        else:
            spans.append((start, end))
    return list(tracks.values())


def _intervals(samples, tracks, constrained):
    ordered = sorted(_merge_clusters(samples, tracks, constrained=constrained))
    logging.getLogger(__name__).info("Diarization grouped %d raw clusters into %d speakers",
                                     len(tracks), len(ordered))
    return ordered


def _replace_intro(global_tracks, intro_tracks, cut):
    """Match local voices one-to-one to episode voices using shared speech time."""
    associations = []
    for i, local in enumerate(intro_tracks):
        for j, global_spans in enumerate(global_tracks):
            shared = sum(max(0.0, min(b, d, cut) - max(a, c))
                         for a, b in local for c, d in global_spans if c < cut)
            associations.append((shared, i, j))
    used_local, used_global = set(), set()
    updated = [list(spans) for spans in global_tracks]
    for shared, i, j in sorted(associations, reverse=True):
        if shared < 4 or i in used_local or j in used_global:
            continue
        used_local.add(i)
        used_global.add(j)
        updated[j] = ([(a, min(b, cut)) for a, b in intro_tracks[i] if a < cut]
                      + [(max(a, cut), b) for a, b in global_tracks[j] if b > cut])
    return sorted(spans for spans in updated if spans)


def diarize(samples):
    """Return episode-wide tracks, the reusable model, and raw overlap candidates."""
    model = _diarizer(os.environ["PINEPODS_AI_SPEAKER_SEGMENTATION"],
                      os.environ["PINEPODS_AI_SPEAKER_EMBEDDING"])
    raw = _raw_tracks(model, samples)
    ordered = _intervals(samples, raw, constrained=False)
    candidates = list(_overlaps(raw, .35))
    if len(samples) > (INTRO_DURATION + 15) * 16000 and len(ordered) >= 2:
        # Give the opening pass five seconds of context beyond the splice.
        opening = samples[:(INTRO_DURATION + 5) * 16000]
        raw_intro = _raw_tracks(model, opening)
        intro = _intervals(opening, raw_intro, constrained=True)
        candidates.extend(_overlaps(raw_intro, .35))
        if len(intro) >= 2:
            ordered = _replace_intro(ordered, intro, INTRO_DURATION)
    tracks = [(f"Speaker {i}", spans, [end for _, end in spans])
              for i, spans in enumerate(ordered, 1)]
    return tracks, model, candidates


def _embedding(extractor, samples, start, end):
    import numpy as np

    stream = extractor.create_stream()
    stream.accept_waveform(16000, samples[round(start * 16000):round(end * 16000)])
    stream.input_finished()
    if not extractor.is_ready(stream):
        return None
    vector = np.asarray(extractor.compute(stream))
    return vector / max(1e-8, np.linalg.norm(vector))


def _embedding_extractor():
    import sherpa_onnx as s

    return s.SpeakerEmbeddingExtractor(s.SpeakerEmbeddingExtractorConfig(
        model=os.environ["PINEPODS_AI_SPEAKER_EMBEDDING"], num_threads=2))


def _cannot_merge(left, right):
    """Strong overlapping intervals are evidence for two distinct voices."""
    i = j = 0
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        if min(b, d) - max(a, c) >= 1:
            return True
        if b < d:
            i += 1
        else:
            j += 1
    return False


def _merge_clusters(samples, tracks, constrained=True):
    import numpy as np

    extractor = _embedding_extractor()
    clusters = []
    for spans in tracks:
        vectors = []
        for start, end in sorted(spans, key=lambda span: span[1] - span[0], reverse=True)[:5]:
            if end - start < .7:
                continue
            middle = (start + end) / 2
            radius = min((end - start) / 2, 2.4)
            value = _embedding(extractor, samples, middle - radius, middle + radius)
            if value is not None:
                vectors.append(value)
        if vectors:
            center = np.mean(vectors, axis=0)
            clusters.append((spans, center / max(1e-8, np.linalg.norm(center))))
    if not clusters:
        return []
    vectors = np.stack([center for _, center in clusters])
    similarities = vectors @ vectors.T
    incompatible = {(i, j) for i, (left, _) in enumerate(clusters)
                    for j, (right, _) in enumerate(clusters[:i]) if constrained and _cannot_merge(left, right)}
    groups = [[i] for i in range(len(clusters))]
    while len(groups) > 1:
        score, a, b = max(((float(similarities[np.ix_(left, right)].mean()), i, j)
                          for i, left in enumerate(groups) for j, right in enumerate(groups[:i])
                          if not any((max(x, y), min(x, y)) in incompatible for x in left for y in right)),
                         default=(0.0, 0, 0))
        if score < .65:
            break
        groups[b].extend(groups.pop(a))
    sustained, fragments = [], []
    for group in groups:
        spans = sorted(span for index in group for span in clusters[index][0])
        if sum(end - start for start, end in spans) >= 8:
            center = vectors[group].mean(axis=0)
            sustained.append((spans, center / max(1e-8, np.linalg.norm(center))))
        else:
            fragments.extend(spans)
    # Short fragments often contain an opening line or a brief interjection.
    # Compare to nearby, sustained speech before dropping a distinct cluster.
    recovered = 0
    for start, end in fragments:
        if end - start < 1.1 or len(sustained) < 2:
            continue
        sample = _embedding(extractor, samples, start, min(end, start + 4))
        if sample is None:
            continue
        scores = []
        for index, (spans, center) in enumerate(sustained):
            closest = sorted(
                ((min(abs(a - end), abs(b - start)), a, b) for a, b in spans
                 if b - a >= 3 and (b <= start or a >= end)),
            )[:3]
            refs = [value for distance, a, b in closest if distance <= 95
                    for x, y in [(max(a, b - 4), b) if b <= start else (a, min(b, a + 4))]
                    if (value := _embedding(extractor, samples, x, y)) is not None]
            if refs:
                center = np.mean(refs, axis=0)
                center /= max(1e-8, np.linalg.norm(center))
            scores.append((float(sample @ center), index))
        scores.sort(reverse=True)
        if scores[0][0] >= .41 and scores[0][0] - scores[1][0] >= .065:
            sustained[scores[0][1]][0].append((start, end))
            recovered += 1
    logging.getLogger(__name__).info("Recovered %d short speaker intervals", recovered)
    result = []
    for spans, _ in sustained:
        merged = []
        for start, end in sorted(spans):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        result.append(merged)
    return result


def _speaker(start, end, tracks):
    end = max(end, start + .02)
    ranked = []
    for label, spans, ends in tracks:
        overlap = 0
        for i in range(bisect_right(ends, start), len(spans)):
            a, b = spans[i]
            if a >= end:
                break
            overlap += min(b, end) - max(a, start)
        if overlap:
            ranked.append((overlap, label))
    ranked.sort(reverse=True)
    if not ranked or ranked[0][0] < .5 * (end - start):
        return None
    if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < min(.15, .2 * (end - start)):
        return None
    return ranked[0][1]


_PREFIXES = {"de": {"Aber", "Also", "Da", "Dann", "Das", "Du", "Er", "Es", "Ich",
                   "Jetzt", "Man", "So", "Und", "Wenn", "Wir"}}
_VERBS = {"de": {"Ich": {"bin", "gebe", "glaube", "habe", "kann", "muss", "sitze", "stehe", "will", "w\u00fcrde"},
                 "Du": {"bist", "hast", "kannst", "willst"},
                 "Wir": {"haben", "k\u00f6nnen", "m\u00fcssen", "sind", "wollen"}}}


def _join_boundary(previous, following, language, at_start=False):
    left_label, left = previous
    right_label, right = following
    if not right_label or left_label == right_label:
        return False
    word = left[-1]
    prefix = word.word.strip()
    continuation = right[0].word.strip().rstrip(",.;:!?")
    if not 0 <= right[0].start - word.end <= .12 or not continuation[:1].islower():
        return False
    if not left_label and len(left) == 1:
        repeated = prefix.rstrip(",.!?").casefold() == continuation.casefold()
        return repeated or (len(right) >= 2 and
                            (prefix in _PREFIXES.get(language, ()) or (at_start and word.end - word.start <= 1)))
    return (len(left) > 1 and len(right) >= 2 and left[-2].word.rstrip().endswith((".", "!", "?"))
            and word.end - word.start <= .4
            and continuation in _VERBS.get(language, {}).get(prefix, ()))


def _cue_text(text):
    # Keep generated voice tags distinguishable from words in the transcript.
    return " ".join(text.splitlines()).strip().replace("<", "\u2039").replace(">", "\u203a")


def _question_candidates(words):
    """Find a pause between a short question and an explicit answer."""
    for i, (question, answer) in enumerate(zip(words, words[1:])):
        if not question.word.rstrip().endswith("?"):
            continue
        if answer.word.strip().rstrip(",.!?").casefold() not in {"ja", "nein"}:
            continue
        if not .25 <= answer.start - question.end <= 2:
            continue
        first = i
        while first and question.end - words[first - 1].start <= 5:
            previous = words[first - 1]
            if previous.word.rstrip().endswith((".", "!", "?")) or words[first].start - previous.end > .75:
                break
            first -= 1
        if 1.2 <= question.end - words[first].start <= 5:
            yield first, i + 1


def _recheck_questions(words, labels, tracks, samples):
    import numpy as np

    extractor = _embedding_extractor()
    corrected = 0
    for first, reply in _question_candidates(words):
        start, question_end = words[first].start, words[reply - 1].end
        answer_start = words[reply].start
        # Use the sustained voice after the answer, since a short acknowledgment can be unlabeled.
        answer_label = _speaker(answer_start + .5, answer_start + 2, tracks)
        if answer_label is None:
            answer_label = labels[reply]
        if answer_label is None:
            continue
        if all(label != answer_label for label in labels[first:reply] if label is not None):
            continue

        refs = {}
        for label, spans, _ in tracks:
            windows = []
            if label == answer_label:
                for a, b in spans:
                    edge = max(a, answer_start + 3)
                    while edge + 3 <= b and edge < answer_start + 55 and len(windows) < 4:
                        windows.append((edge, min(b, edge + 4)))
                        edge += 4
            else:
                for a, b in reversed(spans):
                    edge = min(b, start - .25)
                    while edge - 3 >= a and edge > start - 55 and len(windows) < 4:
                        windows.append((max(a, edge - 4), edge))
                        edge -= 4
            points = [value for a, b in windows
                      if (value := _embedding(extractor, samples, a, b)) is not None]
            if len(points) >= 2:
                center = np.mean(points, axis=0)
                refs[label] = center / max(1e-8, np.linalg.norm(center))
        if answer_label not in refs or len(refs) < 2:
            continue
        question = _embedding(extractor, samples, start, question_end)
        answer = _embedding(extractor, samples, answer_start, answer_start + 2.3)
        if question is None or answer is None:
            continue
        best = max(refs, key=lambda label: float(question @ refs[label]))
        if (best != answer_label and question @ refs[best] - question @ refs[answer_label] >= .07
                and question @ refs[best] - question @ answer >= .07):
            labels[first:reply] = [best] * (reply - first)
            corrected += 1
    if corrected:
        logging.getLogger(__name__).info("Rechecked %d question/answer speaker boundaries", corrected)


def _align_answer_prefixes(words, labels):
    """Move a German answer prefix to the voice identified at its verb."""
    for i in range(1, len(words) - 2):
        question, ack, subject, verb = words[i - 1:i + 3]
        question_label, ack_label, subject_label, verb_label = labels[i - 1:i + 3]
        # Allow a pause after the question, but require continuous speech
        # within the answer. Whisper can stretch a short word's time range.
        if (not verb_label or verb_label == question_label
                or ack_label != question_label or subject_label != question_label
                or not question.word.rstrip().endswith("?")
                or ack.word.strip().rstrip(",").casefold() not in {"ja", "nein"}
                or not 0 <= ack.start - question.end <= 2
                or not 0 <= subject.start - ack.end <= .12
                or not 0 <= verb.start - subject.end <= .12
                or verb.start - ack.start > 1.5):
            continue
        if verb.word.strip().rstrip(",.!?") in _VERBS["de"].get(subject.word.strip().capitalize(), ()):
            # Preserve word timing and leave the question with its original voice.
            labels[i:i + 2] = [verb_label, verb_label]


def _recheck_intro_boundaries(words, labels, tracks, samples):
    """Move a late speaker change to a sentence start when the audio confirms it."""
    extractor = None
    for boundary in range(1, len(words)):
        edge = words[boundary].start
        if edge >= INTRO_DURATION:
            break
        left, right = labels[boundary - 1:boundary + 1]
        if not left or not right or left == right:
            continue
        for start in range(boundary - 1, 0, -1):
            onset = words[start].start
            if edge - onset > 3.5 or labels[start] != left or labels[start - 1] != left:
                break
            if not words[start - 1].word.rstrip().endswith((".", "!")):
                continue
            # Use disjoint context windows from either side of the proposed change.
            before = words[start - 1].end
            if (edge - onset < 1.2 or before < 2.4 or before > onset
                    or _speaker(before - 2.4, before, tracks) != left
                    or _speaker(edge + .2, edge + 3.2, tracks) != right):
                break
            if extractor is None:
                extractor = _embedding_extractor()
            old_voice = _embedding(extractor, samples, before - 2.4, before)
            new_voice = _embedding(extractor, samples, edge + .2, edge + 3.2)
            candidate = _embedding(extractor, samples, onset, edge)
            # Similar voices or a mixed candidate are insufficient evidence to move words.
            if (old_voice is not None and new_voice is not None and candidate is not None
                    and old_voice @ new_voice <= .75
                    and candidate @ new_voice - candidate @ old_voice >= .07):
                labels[start:boundary] = [right] * (boundary - start)
            break


def _overlaps(tracks, minimum):
    """Find simultaneous speech before raw speaker clusters are merged."""
    events = defaultdict(int)
    for spans in tracks:
        for start, end in spans:
            events[start] += 1
            events[end] -= 1
    active = 0
    for time, delta in sorted(events.items()):
        previous = active
        active += delta
        if previous < 2 <= active:
            start = time
        elif active < 2 <= previous and time - start >= minimum:
            yield start, time


def _review_windows(words, labels, overlaps):
    windows = list(overlaps)
    for label, members in groupby(range(len(words)), key=labels.__getitem__):
        first, *remaining = members
        last = remaining[-1] if remaining else first
        start, end = words[first].start, words[last].end
        if first == 0 or last == len(words) - 1 or not .2 <= end - start <= 2.5:
            continue
        left, right = labels[first - 1], labels[last + 1]
        if (left and right and (label is None or left == right != label)
                and start - words[first - 1].end <= .65
                and words[last + 1].start - end <= .65):
            windows.append((start, end))
    merged = []
    for start, end in sorted(windows):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    bounded = []
    for start, end in merged:
        # Probe nearby candidates together, while keeping each model input bounded.
        while end - start > 6:
            bounded.append((start, start + 6))
            start += 6
        bounded.append((start, end))
    if len(bounded) > MAX_REVIEW_WINDOWS:
        # Spread the fixed review budget across the episode.
        last = len(bounded) - 1
        return [bounded[i * last // (MAX_REVIEW_WINDOWS - 1)] for i in range(MAX_REVIEW_WINDOWS)]
    return bounded


def _local_overlap(model, samples, start, end, before, after):
    offset = max(0, round((start - before) * 16000))
    limit = min(len(samples), round((end + after) * 16000))
    tracks = _raw_tracks(model, samples[offset:limit], offset / 16000)
    return [(a, b) for a, b in _overlaps(tracks, .25) if a < end + .5 and b > start - .5]


def _review_overlapping_words(words, labels, model, samples, candidates):
    """Require both local passes to report overlap before withholding word labels."""
    windows = _review_windows(words, labels, candidates)
    affected = set()
    starts = [word.start for word in words]
    confirmed = 0
    for start, end in windows:
        first = _local_overlap(model, samples, start, end, 13, 16)
        if not first:
            continue
        second = _local_overlap(model, samples, start, end, 15, 8)
        for a, b in first:
            for c, d in second:
                overlap_start, overlap_end = max(a, c, start - .5), min(b, d, end + .5)
                if overlap_end - overlap_start < .2:
                    continue
                confirmed += 1
                # Whisper can stretch a word over silence. Also consider words
                # beginning shortly before the overlap instead of using starts alone.
                first_word = max(0, bisect_left(starts, overlap_start) - 1)
                for i in range(first_word, bisect_left(starts, overlap_end)):
                    word = words[i]
                    shared = min(word.end, overlap_end) - max(word.start, overlap_start)
                    if shared >= min(.15, max(.02, (word.end - word.start) * .5)):
                        affected.add(id(word))
                        labels[i] = None
    logging.getLogger(__name__).info("Speaker review checked %d windows, found %d overlap matches, and withheld %d word labels",
                                     len(windows), confirmed, len(affected))
    return affected


def _local_reference(extractor, samples, tracks, start, end, label, cache):
    """Average nearby sustained speech of one voice, recorded under similar conditions."""
    import numpy as np

    spans = next(spans for name, spans, _ in tracks if name == label)
    nearby = sorted((min(abs(a - end), abs(b - start)), a, b) for a, b in spans
                    if b - a >= 3 and (b <= start - .3 or a >= end + .3))
    points = []
    for distance, a, b in nearby[:4]:
        if distance > 120:
            break
        window = (b - 3, b) if b <= start else (a, a + 3)
        if window not in cache:
            cache[window] = (_embedding(extractor, samples, *window)
                             if _speaker(*window, tracks) == label else None)
        if cache[window] is not None:
            points.append(cache[window])
    if len(points) < 2:
        return None
    center = np.mean(points, axis=0)
    return center / max(1e-8, np.linalg.norm(center))


def _recheck_sentence_context(words, labels, tracks, samples, overlapping):
    """Resolve fragmented or uniformly mislabelled sentences using the sentence audio."""
    import numpy as np

    if sum(any(end - start >= 4 for start, end in spans) for _, spans, _ in tracks) < 2:
        return
    extractor = _embedding_extractor()
    cache = {}

    def local_margin(start, end, sentence, label, other):
        # Episode-wide profiles can drift with level and room tone. Nearby speech of
        # both voices is an independent second reference for the same decision.
        mine = _local_reference(extractor, samples, tracks, start, end, label, cache)
        theirs = _local_reference(extractor, samples, tracks, start, end, other, cache)
        if mine is None or theirs is None:
            return None
        return float(sentence @ mine - sentence @ theirs)

    profiles = {}
    for label, spans, _ in tracks:
        references = []
        for start, end in sorted(spans, key=lambda span: span[1] - span[0], reverse=True):
            if end - start < 4 or len(references) == 5:
                break
            middle = (start + end) / 2
            if _speaker(middle - 2, middle + 2, tracks) == label:
                value = _embedding(extractor, samples, middle - 2, middle + 2)
                if value is not None:
                    references.append(value)
        if references:
            center = np.mean(references, axis=0)
            profiles[label] = center / max(1e-8, np.linalg.norm(center))
    if len(profiles) < 2:
        return

    first = 0
    checked = short = relabelled = 0
    for i, word in enumerate(words):
        if not word.word.rstrip().endswith((".", "?", "!")):
            continue
        start, first = first, i + 1
        current = labels[start:first]
        begin, duration = words[start].start, word.end - words[start].start
        if len(current) < 4 or duration > 12:
            continue
        if len(set(current)) == 1:
            if current[0] is None or duration < 2.4:
                continue
            # A missed turn leaves a whole sentence with the previous voice. Screen
            # each long enough sentence once against the episode profiles.
            sentence = _embedding(extractor, samples, begin, word.end)
            if sentence is None:
                continue
            label = current[0]
            other = max((name for name in profiles if name != label),
                        key=lambda name: float(sentence @ profiles[name]))
            if label not in profiles or sentence @ profiles[other] - sentence @ profiles[label] < .08:
                continue
            # Similar voices yield small or inconsistent margins. Require the nearby
            # references to agree for the whole sentence and for each half.
            middle = (begin + word.end) / 2
            margins = [local_margin(begin, word.end, sentence, other, label)]
            for a, b in ((begin, middle), (middle, word.end)):
                half = _embedding(extractor, samples, a, b)
                margins.append(None if half is None else local_margin(begin, word.end, half, other, label))
            if (any(value is None for value in margins) or margins[0] < .1
                    or min(margins[1:]) < .05):
                continue
            labels[start:first] = [other] * len(current)
            relabelled += 1
            continue
        counts = sorted(((current.count(name), name) for name in set(current) if name), reverse=True)
        conflict = len(counts) >= 2 and counts[0][0] > counts[1][0]
        if duration >= 1.2:
            if checked == MAX_REVIEW_WINDOWS:
                continue
            checked += 1
        elif duration < .8 or not conflict or short == MAX_REVIEW_WINDOWS:
            continue
        else:
            short += 1
        sentence = _embedding(extractor, samples, begin, word.end)
        if sentence is None:
            continue
        ranked = sorted(((float(sentence @ profile), label) for label, profile in profiles.items()),
                        reverse=True)
        score, label = ranked[0]
        # Agreement among the already labelled words is additional evidence.
        margin = .05 if all(value in (None, label) for value in current) else .075
        if duration >= 1.2 and score >= .5 and score - ranked[1][0] >= margin and current.count(label) >= 2:
            # A continuous sentence can have a dominant voice even during brief crosstalk.
            # Keeping its word timestamps allows the UI to retain the precise cue positions.
            labels[start:first] = [label] * len(current)
            overlapping.difference_update(id(item) for item in words[start:first])
            continue
        # Global evidence is weak for short sentences. Settle a conflict between
        # labelled fragments only if nearby voices confirm the majority label.
        # Withheld overlap words stay unlabelled.
        if not conflict:
            continue
        label = counts[0][1]
        local = [local_margin(begin, word.end, sentence, label, other) for _, other in counts[1:]]
        if all(value is not None and value >= .06 for value in local):
            labels[start:first] = [label if value else None for value in current]
            relabelled += 1
    if relabelled:
        logging.getLogger(__name__).info("Sentence context relabelled %d sentences with nearby voice evidence",
                                         relabelled)


TEXT_REVIEW_PROMPT = """You read short excerpts of podcast transcripts with two anonymous speakers. \
Some lines are numbered and have no label, because the speakers talked over each other or the \
audio was unclear. Line P is the labelled line directly before line 1. For each numbered line, \
decide from the conversation and the sentence structure whether it continues an earlier line \
of the same person ("continues") or responds to an earlier line of the other person \
("responds"), and name that line: P or an earlier number. Usually a line relates to the \
line directly before it; name an earlier line only when the text clearly goes back to it. \
Replies, confirmations, corrections, agreement and thanks respond. A sentence that carries \
on the same thought continues. Answer "unclear" when the text does not decide it.

Example:
A: Wir sind am Montag in Berlin.
P: B: Ich bin auch dabei.
[1] Dienstag.
[2] Ja, stimmt, Dienstag.
[3] Danke dir.
A: Und dann geht es weiter.
Answer: {"reason": "1 corrects the day B named, 2 confirms the correction, 3 thanks for it", \
"1": "responds P", "2": "responds 1", "3": "continues 2"}

Example:
P: B: Ich habe das gestern noch fertig gebaut.
[1] Das hat ziemlich lange gedauert.
A: Glaube ich dir.
Answer: {"reason": "1 carries on the report of B", "1": "continues P"}

Example:
P: A: Das war es für heute.
[1] Ja.
B: Bis zum nächsten Mal.
Answer: {"reason": "a short ja fits either speaker", "1": "unclear"}"""


def _sentence_end(word):
    return word.word.rstrip().endswith((".", "?", "!"))


def _open_pieces(words, labels):
    """Split runs of unlabelled words at sentence ends."""
    for label, members in groupby(range(len(words)), key=labels.__getitem__):
        if label is not None:
            continue
        run = list(members)
        pieces, begin = [], run[0]
        for i in run:
            if i == run[-1] or _sentence_end(words[i]):
                pieces.append((begin, i + 1))
                begin = i + 1
        yield pieces


def _continue_open_sentences(words, labels):
    """Give an unlabelled fragment the voice of the labelled sentence it belongs to."""
    assigned = 0
    for pieces in list(_open_pieces(words, labels)):
        for a, b in (pieces[0], pieces[-1]) if len(pieces) > 1 else pieces:
            # Without sentence-final punctuation, words run on into the next speech of the
            # same sentence, and an unfinished sentence continues into the fragment. A word
            # Whisper squeezed to almost no time carries no voice evidence of its own.
            left = (labels[a - 1] if a and not _sentence_end(words[a - 1])
                    and words[a - 1].end - words[a - 1].start >= .05
                    and words[a].start - words[a - 1].end <= .5 else None)
            right = (labels[b] if b < len(words) and not _sentence_end(words[b - 1])
                     and words[b].end - words[b].start >= .05
                     and words[b].start - words[b - 1].end <= .5 else None)
            label = left or right
            if label and (left is None or right is None or left == right):
                labels[a:b] = [label] * (b - a)
                assigned += 1
    if assigned:
        logging.getLogger(__name__).info("Sentence continuity labelled %d unlabelled fragments", assigned)


def _turn_lines(words, labels, start, end):
    lines = []
    for label, members in groupby(range(start, end), key=labels.__getitem__):
        text = "".join(words[i].word for i in members).strip()
        lines.append(f"{label or '?'}: {text}")
    return lines


def _review_open_turns(words, labels, tracks, samples, overlapping, review_text):
    """Assign unlabelled sentences from the conversation, unless the audio contradicts it."""
    import json

    names = [label for label, spans, _ in tracks if any(end - start >= 4 for start, end in spans)]
    if len(names) < 2:
        return
    extractor = cache = None
    reviewed = assigned = 0
    for pieces in list(_open_pieces(words, labels)):
        if reviewed == MAX_TEXT_REVIEWS:
            break
        first, last = pieces[0][0], pieces[-1][1] - 1
        # Fragments follow sentence continuity instead. Relations need a labelled
        # line directly before the passage.
        if not first or not any(_sentence_end(words[b - 1]) for a, b in pieces):
            continue
        after = min(len(words), last + 41)
        # Offer the voices of the excerpt. Look further back when only one is present.
        for span in (80, 200):
            before = max(0, first - span)
            while before < first and before and not _sentence_end(words[before - 1]):
                before += 1
            present = [name for name in names
                       if any(labels[i] == name for i in [*range(before, first), *range(last + 1, after)])]
            if len(present) >= 2:
                break
        if len(present) != 2:
            continue
        lines = _turn_lines(words, labels, before, first)
        lines[-1] = "P: " + lines[-1]
        lines += [f"[{n}] {''.join(words[i].word for i in range(a, b)).strip()}"
                  for n, (a, b) in enumerate(pieces, 1)]
        lines += _turn_lines(words, labels, last + 1, after)
        keys = [str(n) for n in range(1, len(pieces) + 1)]
        options = {key: [f"{relation} {target}" for target in reversed(["P", *keys[:n]])
                         for relation in ("continues", "responds")] + ["unclear"]
                   for n, key in enumerate(keys)}
        schema = {"type": "object", "additionalProperties": False, "required": ["reason", *keys],
                  "properties": {"reason": {"type": "string", "maxLength": 300},
                                 **{key: {"enum": options[key]} for key in keys}}}
        question = ("\n".join(lines) + "\n\nFor each numbered line: which earlier line does it continue "
                    "or respond to? Answer with JSON containing a short reason and "
                    + ", ".join(f'"{key}"' for key in keys) + ".")
        reviewed += 1
        try:
            answer = json.loads(review_text(TEXT_REVIEW_PROMPT, question, schema))
        except Exception:
            logging.getLogger(__name__).warning("Text review of a speaker turn failed", exc_info=True)
            continue
        # The model judges how lines relate, which text shows more reliably than
        # anonymous labels. Resolve the voices from the last labelled line.
        voices = {"P": labels[first - 1] if first else None}
        for key, (a, b) in zip(keys, pieces):
            relation, _, target = str(answer.get(key) if isinstance(answer, dict) else "").partition(" ")
            label = voices.get(target)
            if label in present and relation in ("continues", "responds"):
                voices[key] = label if relation == "continues" else present[present[0] == label]
            label = voices.get(key)
            if label is None:
                continue
            if not _sentence_end(words[b - 1]):
                continue
            # Text alone must not override clear voice evidence. Crosstalk mixes both
            # voices, and short pieces give no stable embedding.
            if (samples is not None and words[b - 1].end - words[a].start >= 1
                    and not any(id(words[i]) in overlapping for i in range(a, b))):
                if extractor is None:
                    extractor, cache = _embedding_extractor(), {}
                piece = _embedding(extractor, samples, words[a].start, words[b - 1].end)
                margins = []
                for other in present:
                    if other == label or piece is None:
                        continue
                    mine = _local_reference(extractor, samples, tracks, words[a].start, words[b - 1].end, label, cache)
                    theirs = _local_reference(extractor, samples, tracks, words[a].start, words[b - 1].end, other, cache)
                    if mine is not None and theirs is not None:
                        margins.append(float(piece @ mine - piece @ theirs))
                if margins and min(margins) < -.08:
                    voices.pop(key)
                    continue
            labels[a:b] = [label] * (b - a)
            assigned += 1
    logging.getLogger(__name__).info("Text review checked %d unlabelled passages and assigned %d sentences",
                                     reviewed, assigned)


def speaker_segments(segments, tracks, language, samples=None, *, review_model=None, candidates=(),
                     review_text=None):
    """Build timed display cues from word timestamps and diarized voice tracks."""
    words = [word for segment in segments for word in (segment.words or ())]
    labels = [_speaker(word.start, word.end, tracks) for word in words]
    if samples is not None:
        _recheck_intro_boundaries(words, labels, tracks, samples)
    if language == "de":
        # Recheck questionable track assignments before fixing boundary spillover.
        if samples is not None:
            _recheck_questions(words, labels, tracks, samples)
        _align_answer_prefixes(words, labels)
    overlapping = set()
    # A short second voice can appear in raw overlap and be dropped by clustering.
    if samples is not None and review_model is not None and (len(tracks) >= 2 or candidates):
        overlapping = _review_overlapping_words(words, labels, review_model, samples, candidates)
        _recheck_sentence_context(words, labels, tracks, samples, overlapping)
    if len(tracks) >= 2:
        _continue_open_sentences(words, labels)
    if review_text is not None:
        _review_open_turns(words, labels, tracks, samples, overlapping, review_text)
    labels = iter(labels)
    # Keep the original text and timing for segments where Whisper supplied no words.
    groups = []
    for segment in segments:
        if not segment.words:
            groups.append(segment)
            continue
        current = []
        active = None
        for word in segment.words:
            label = next(labels)
            if current and (label != active or word.start - current[-1].end > .75
                            or word.start - current[0].start >= 7):
                groups.append((active, current))
                current = []
            current.append(word)
            active = label
        groups.append((active, current))

    corrected = 0
    for i, (previous, following) in enumerate(zip(groups, groups[1:])):
        if not isinstance(previous, tuple) or not isinstance(following, tuple) or not previous[1]:
            continue
        # Sentence rules must not override the acoustic overlap decision.
        if id(previous[1][-1]) in overlapping or id(following[1][0]) in overlapping:
            continue
        if _join_boundary(previous, following, language, at_start=i == 0):
            following[1].insert(0, previous[1].pop())
            corrected += 1
        elif language == "de" and previous[0] is None and following[0] and len(previous[1]) == 2:
            ack, subject = previous[1]
            verb = following[1][0]
            if (ack.word.strip().rstrip(",").casefold() in {"ja", "nein"}
                    and 0 <= verb.start - subject.end <= .12
                    and verb.word.strip().rstrip(",.!?") in _VERBS["de"].get(subject.word.strip().capitalize(), ())):
                following[1][:0] = previous[1]
                previous[1].clear()
                corrected += 2
    logging.getLogger(__name__).info("Speaker boundary check moved %d words", corrected)

    for group in groups:
        if not isinstance(group, tuple):
            yield {"start": group.start, "end": group.end, "text": _cue_text(group.text)}
            continue
        label, words = group
        if not words:
            continue
        text = _cue_text("".join(word.word for word in words))
        if label:
            text = f"<v {label}>{text}</v>"
        yield {"start": round(words[0].start, 3),
               "end": round(max(words[0].start + .02, *(word.end for word in words)), 3),
               "text": text}
