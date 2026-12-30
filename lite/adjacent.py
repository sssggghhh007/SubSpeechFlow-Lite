"""Consolidate locally corroborated OCR flicker in an ordered cue list."""

from __future__ import annotations

import re
import unicodedata


_NUMBER = re.compile(r"[+\-−]?\d+(?:[.,:/]\d+)*%?")
_EPS = 1e-5


def _read(text):
    original = unicodedata.normalize("NFKC", text).casefold()
    lines = tuple(
        "".join(c for c in line if unicodedata.category(c)[0] in "LNM")
        for line in original.splitlines() if line.strip()
    )
    return lines, tuple(tuple(_NUMBER.findall(line)) for line in original.splitlines() if line.strip())


def _wide(c):
    return unicodedata.east_asian_width(c) in "WF"


def _long(s):
    return len(s) >= (5 if sum(map(_wide, s)) >= .75 * len(s) else 12)


def _one_edit(a, b):
    if abs(len(a) - len(b)) > 1:
        return False
    for i, (c, d) in enumerate(zip(a, b)):
        if c != d:
            if len(a) == len(b):
                return a[i + 1:] == b[i + 1:]
            return a[i + 1:] == b[i:] if len(a) > len(b) else a[i:] == b[i + 1:]
    return True


def _two_edits(a, b):
    """Two local glyph deviations without a quadratic distance matrix."""
    if abs(len(a) - len(b)) > 2:
        return False
    for i, (c, d) in enumerate(zip(a, b)):
        if c != d:
            return (_one_edit(a[i + 1:], b[i + 1:])
                    or _one_edit(a[i + 1:], b[i:])
                    or _one_edit(a[i:], b[i + 1:]))
    return True


def _one_line(anchor, candidate):
    a, an = anchor
    b, bn = candidate
    if len(a) != 1 or len(b) != 1 or an != bn:
        return None
    change = [(x, y) for x, y in zip(a, b) if x != y]
    return change[0] if len(change) == 1 else None


def _foreign_edge(a, b):
    if not _long(a) or len(a) >= len(b) or len(b) - len(a) > min(14, len(a) * .8):
        return False
    i = b.find(a)
    if i < 0:
        return False
    fringe = b[:i] + b[i + len(a):]
    return ((all(map(_wide, a)) and fringe.isascii() and fringe.isalpha())
            or (a.isascii() and a.isalpha() and all(map(_wide, fringe))))


def _corroborates(anchor, candidate):
    if anchor == candidate:
        return True
    change = _one_line(anchor, candidate)
    if change:
        a, b = change
        if (_foreign_edge(a, b) or (_long(a) and _long(b) and _one_edit(a, b))
                or (min(len(a), len(b)) >= 13 and _two_edits(a, b))):
            return True
        return (_long(a) and len(b) >= .65 * len(a) and (a in b or b in a)
                and abs(len(a) - len(b)) <= min(10, max(2, len(a) * .40)))
    return False


def _length(row):
    return row["end"] - row["start"]


def _close(left, right, gap):
    return right["start"] - left["end"] <= gap + _EPS


def _span(rows, start, stop, preferred):
    return dict(rows[preferred], start=rows[start]["start"], end=rows[stop]["end"])


def _sandwiches(rows):
    # Match to the original local reading, never a chain of fuzzy matches.
    # Inspect at most three intervening fragments at any boundary.
    keys = [_read(row["text"]) for row in rows]
    out = []
    n = len(rows)
    i = 0
    while i < n:
        end = i
        if _length(rows[i]) >= .10 and any(map(_long, keys[i][0])):
            for j in range(i + 1, min(n, i + 5)):
                if not _close(rows[j - 1], rows[j], .15):
                    break
                elapsed = rows[j]["start"] - rows[i]["end"]
                if elapsed > .72 + _EPS:
                    break
                if keys[i] == keys[j]:
                    support = _length(rows[i]) + _length(rows[j])
                    if (j > i + 1 and _length(rows[j]) >= .10
                            and support >= max(.67, 1.45 * elapsed)):
                        end = j
                    break
                if not _corroborates(keys[i], keys[j]):
                    break
        if end != i:
            best = i if _length(rows[i]) >= _length(rows[end]) else end
            out.append(_span(rows, i, end, best))
        else:
            out.append(rows[i])
        i = end + 1
    return out


def _boundary_match(anchor, candidate, support, duration):
    if support < max(.55, 2.45 * duration):
        return False
    if anchor == candidate:
        return False
    change = _one_line(anchor, candidate)
    if not change:
        return False
    a, b = change
    if _foreign_edge(a, b):
        return True
    if duration > .27 + _EPS or support < .90 or not _long(a):
        return False
    if a in b and len(b) - len(a) <= min(4, max(1, len(a) // 5)):
        return True
    # A partial cut of a long line or a one-glyph typo: only a single brief
    # acquisition, and no decision between two plausible neighboring lines.
    return (duration <= .15 + _EPS and min(len(a), len(b)) >= 12
            and _one_edit(a, b))


def _boundary_fragments(rows):
    keys = [_read(row["text"]) for row in rows]
    # Decide against unchanged endpoints; a corrected fragment cannot lend
    # support to another one. Both candidate anchors, if any, must agree.
    candidates = {}
    for j, anchor in enumerate(rows):
        support = _length(anchor)
        if support < .55:
            continue
        for step in (-1, 1):
            for offset in (1, 2, 3):
                i = j + step * offset
                if not 0 <= i < len(rows):
                    break
                a, b = sorted((i, i - step))
                elapsed = (anchor["start"] - rows[i]["start"] if step < 0
                           else rows[i]["end"] - anchor["end"])
                if (not _close(rows[a], rows[b], .025) or elapsed > .55 + _EPS
                        or not _boundary_match(keys[j], keys[i], support, _length(rows[i]))):
                    break
                candidates.setdefault(i, []).append(j)
    absorbed = {}
    for j in range(len(rows)):
        for step in (-1, 1):
            for offset in (1, 2, 3):
                i = j + step * offset
                if candidates.get(i) != [j]:
                    break
                absorbed[i] = j
    out = []
    for i, row in enumerate(rows):
        if i in absorbed:
            continue
        start = stop = i
        while absorbed.get(start - 1) == i:
            start -= 1
        while absorbed.get(stop + 1) == i:
            stop += 1
        out.append(_span(rows, start, stop, i))
    return out


def refine(rows, lang):
    """Return newly allocated cues, preserving observed text and original ordering."""
    return _boundary_fragments(_sandwiches(rows))
