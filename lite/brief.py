"""Filter transient OCR readings without retiming the surviving subtitles."""
from __future__ import annotations

from statistics import median, quantiles
import unicodedata
import re


def _protected(rows, i, wide):
    """A numerical update or a single changing line can be a real short cue."""
    text = rows[i]["text"]
    if any(0 <= j < len(rows) and rows[j]["text"] == text for j in (i-1,i+1)):
        return True
    duration = rows[i]["end"] - rows[i]["start"]
    if wide and duration >= .45 and re.search("[a-zA-Z]",text) and any(
            c.isalpha() and unicodedata.east_asian_width(c) in "WF" for c in text):
        return True
    digits = any(ch.isdecimal() for ch in text)
    lines = text.splitlines()
    if not digits and len(lines)<2:
        return False
    for j in (i-1, i+1):
        if j<0 or j>=len(rows):
            continue
        other = rows[j]["text"]
        if digits and re.sub(r"\d+", "#", text) == re.sub(r"\d+", "#", other):
            return True
        if (wide and duration<.3 and text.isascii() and len(text)>18):
            continue
        if len(lines)>1 and len(lines)==len(other.splitlines()) and any(
                x.strip() and x==y for x,y in zip(lines,other.splitlines())):
            return True
    return False


def _language_has_wide_glyphs(lang: str) -> bool:
    return lang.lower().split("-", 1)[0].split("_", 1)[0] in {"zh", "ja", "ko", "yue"}


def _features(text: str) -> tuple[int, int, bool]:
    folded = unicodedata.normalize("NFKC", text)
    # Compounds and contractions are a single token, not several fragments.
    words = folded.split()
    chars = [ch for ch in folded if ch.isalnum()]
    return len(chars), sum(any(ch.isalnum() for ch in w) for w in words), bool(
        chars and all(ch.isdecimal() for ch in chars)
    )


def refine(rows, lang):
    """Return a new cue list. Do not rewrite text or extend a neighbor's time.

    A very short response needs little reading time, so a duration-only rule
    would remove real dialogue. Dense, brief readings are more likely to be
    transition images. Estimate the normal pace from sustained cues, leaving
    substantial headroom for a fast line or a brief untranslated interjection.
    """
    wide = _language_has_wide_glyphs(lang)
    features = [_features(row["text"]) for row in rows]
    durations = [row["end"] - row["start"] for row in rows]
    floor = 12.0 if wide else 41.0
    stable = [
        (duration, count / duration)
        for duration, (count, _, _) in zip(durations, features)
        if duration >= 1.25 and count >= (4 if wide else 10)
    ]
    ceiling = floor
    window = 1.20
    if len(stable) >= 12:
        usual = median(duration for duration, _ in stable)
        upper = quantiles([rate for _, rate in stable], n=10, method="inclusive")[-1]
        ceiling = max(floor, upper * (1.60 if wide else 2.05))
        window = min(1.35, max(.90, .60 * usual))

    output = []
    for i,(row, duration, (count, words, number)) in enumerate(zip(rows, durations, features)):
        # Keep brief count-ins, acknowledgments and short single-breath turns.
        compact = count <= (3 if wide else 5) or (
            not wide and words <= 2 and count <= 8
        ) or number
        if (compact or duration > window or duration <= 0
                or count <= ceiling * duration or _protected(rows,i,wide)):
            output.append(row)
    return output
