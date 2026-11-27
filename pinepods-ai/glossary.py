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
