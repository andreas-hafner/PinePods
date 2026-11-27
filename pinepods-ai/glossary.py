"""Operator-provided Whisper hints keyed by embedded podcast title or album."""

import json
import unicodedata


def _key(value):
    return unicodedata.normalize("NFC", value.strip()).casefold()


def parse_glossary(value):
    entries = json.loads(value)
    if not isinstance(entries, dict) or len(entries) > 128:
        raise ValueError("Expected a glossary object with at most 128 audio keys")
    result = {}
    for show, words in entries.items():
        key = _key(show)
        if not key or len(key) > 200 or key in result:
            raise ValueError("Expected a unique, nonempty glossary key")
        if not isinstance(words, list) or not 1 <= len(words) <= 24:
            raise ValueError("Expected 1 to 24 hints per audio key")
        if any(not isinstance(word, str) or not 1 <= len(word.strip().encode()) <= 80
               or any(unicodedata.category(char).startswith("C") or char == "," for char in word)
               for word in words):
            raise ValueError("Invalid glossary hint")
        result[key] = ", ".join(word.strip() for word in words)
    return result


def hints_for_metadata(metadata, glossary):
    # Prefer the series name in the album tag over the episode title.
    for field in ("album", "title"):
        if metadata.get(field):
            hints = glossary.get(_key(metadata[field]))
            if hints:
                return hints
    return None


def audio_hints(path, glossary):
    if not glossary:
        return None

    import av

    with av.open(path) as container:
        return hints_for_metadata({key.casefold(): value for key, value in container.metadata.items()}, glossary)


def refine_names(model, audio, segments, language, hints):
    """Re-decode likely name variants locally before accepting a spelling."""
    from dataclasses import replace
    import re

    names = {hint.casefold(): hint for hint in hints.split(", ")
             if len(hint) >= 5 and hint.isalpha() and hint[0].isupper()}
    checked = 0
    for index, segment in enumerate(segments):
        revised = list(segment.words or ())
        changed = False
        for i, word in enumerate(revised):
            match = re.fullmatch(r"(\s*)([^\W\d_]+)([^\w]*)", word.word)
            if not match:
                continue
            space, token, punctuation = match.groups()
            key = token.casefold()
            candidates = [name for name in names if name[:4] == key[:4] and name != key
                          and abs(len(name) - len(key)) <= 3]
            # Limit re-decoding work per episode and leave ambiguous matches alone.
            if len(candidates) != 1 or checked >= 24:
                continue
            expected = candidates[0]
            offset = max(0.0, word.start - 2.8)
            clip = audio[round(offset * 16000):round((word.end + 2.8) * 16000)]
            retry, _ = model.transcribe(clip, language=language, hotwords=hints,
                                        condition_on_previous_text=False, word_timestamps=True, beam_size=5)
            checked += 1
            for decoded in retry:
                for alternative in decoded.words or ():
                    # A matching name elsewhere in the window is not evidence for this word.
                    if (alternative.word.strip().rstrip(".,!?;:").casefold() == expected
                            and alternative.start + offset < word.end + .55
                            and alternative.end + offset > word.start - .55
                            and alternative.probability >= .45):
                        revised[i] = replace(word, word=space + names[expected] + punctuation)
                        changed = True
                        break
                if revised[i] != word:
                    break
        if changed:
            segments[index] = replace(segment, words=revised, text="".join(w.word for w in revised))
