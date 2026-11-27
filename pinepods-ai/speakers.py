"""Optional local diarization and word-level transcript alignment."""

from bisect import bisect_right
from collections import defaultdict
import logging
import os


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


def diarize(samples):
    model = _diarizer(os.environ["PINEPODS_AI_SPEAKER_SEGMENTATION"],
                      os.environ["PINEPODS_AI_SPEAKER_EMBEDDING"])
    tracks = defaultdict(list)
    turns = sorted(model.process(samples).sort_by_start_time(), key=lambda turn: turn.start)
    for turn in turns:
        spans = tracks[turn.speaker]
        if spans and turn.start <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], turn.end))
        else:
            spans.append((turn.start, turn.end))
    ordered = sorted(_merge_clusters(samples, tracks.values()))
    logging.getLogger(__name__).info("Diarization grouped %d raw clusters into %d speakers",
                                     len(tracks), len(ordered))
    return [(f"Speaker {i}", spans, [end for _, end in spans])
            for i, spans in enumerate(ordered, 1)]


def _merge_clusters(samples, tracks):
    import numpy as np
    import sherpa_onnx as s

    extractor = s.SpeakerEmbeddingExtractor(s.SpeakerEmbeddingExtractorConfig(
        model=os.environ["PINEPODS_AI_SPEAKER_EMBEDDING"], num_threads=2))
    clusters = []
    for spans in tracks:
        vectors = []
        for start, end in sorted(spans, key=lambda span: span[1] - span[0], reverse=True)[:5]:
            if end - start < .7:
                continue
            middle = (start + end) / 2
            radius = min((end - start) / 2, 2.4)
            stream = extractor.create_stream()
            stream.accept_waveform(16000, samples[round((middle - radius) * 16000):
                                                  round((middle + radius) * 16000)])
            stream.input_finished()
            if extractor.is_ready(stream):
                value = np.asarray(extractor.compute(stream))
                vectors.append(value / max(1e-8, np.linalg.norm(value)))
        if vectors:
            center = np.mean(vectors, axis=0)
            clusters.append((spans, center / max(1e-8, np.linalg.norm(center))))
    if not clusters:
        return []
    vectors = np.stack([center for _, center in clusters])
    similarities = vectors @ vectors.T
    groups = [[i] for i in range(len(clusters))]
    while len(groups) > 1:
        score, a, b = max((float(similarities[np.ix_(left, right)].mean()), i, j)
                          for i, left in enumerate(groups) for j, right in enumerate(groups[:i]))
        if score < .65:
            break
        groups[b].extend(groups.pop(a))
    result = []
    for group in groups:
        merged = []
        for start, end in sorted(span for index in group for span in clusters[index][0]):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))
        if sum(end - start for start, end in merged) >= 8:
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


def _join_boundary(previous, following, language):
    left_label, left = previous
    right_label, right = following
    if not right_label or left_label == right_label or len(right) < 2:
        return False
    word = left[-1]
    prefix = word.word.strip()
    continuation = right[0].word.strip().rstrip(",.;:!?")
    if not 0 <= right[0].start - word.end <= .12 or not continuation[:1].islower():
        return False
    if not left_label and len(left) == 1:
        return prefix in _PREFIXES.get(language, ())
    return (len(left) > 1 and left[-2].word.rstrip().endswith((".", "!", "?"))
            and word.end - word.start <= .4
            and continuation in _VERBS.get(language, {}).get(prefix, ()))


def _cue_text(text):
    # Keep generated voice tags distinguishable from words in the transcript.
    return " ".join(text.splitlines()).strip().replace("<", "\u2039").replace(">", "\u203a")


def speaker_segments(segments, tracks, language):
    # Keep the original text and timing for segments where Whisper supplied no words.
    groups = []
    for segment in segments:
        if not segment.words:
            groups.append(segment)
            continue
        current = []
        active = None
        for word in segment.words:
            label = _speaker(word.start, word.end, tracks)
            if current and (label != active or word.start - current[-1].end > .75
                            or word.start - current[0].start >= 7):
                groups.append((active, current))
                current = []
            current.append(word)
            active = label
        groups.append((active, current))

    corrected = 0
    for previous, following in zip(groups, groups[1:]):
        if (isinstance(previous, tuple) and isinstance(following, tuple)
                and previous[1] and _join_boundary(previous, following, language)):
            following[1].insert(0, previous[1].pop())
            corrected += 1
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
