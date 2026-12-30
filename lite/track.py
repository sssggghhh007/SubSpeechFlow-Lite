"""Turn timed OCR observations into subtitle cues using local evidence.

There is no dictionary or language-specific replacement. Matching keys are
used only to compare observations; all exported text is an observed reading.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import math
import re
from statistics import median
import unicodedata


@lru_cache(maxsize=8192)
def _key(text: str) -> tuple[str, ...]:
    lines = []
    for line in text.splitlines():
        folded = unicodedata.normalize("NFKC", line).casefold()
        # A decimal separator can change the meaning even when every digit
        # matches; normalize ordinary prose punctuation, not numeric tokens.
        key = "".join(
            c for i, c in enumerate(folded)
            if unicodedata.category(c)[0] in "LNM"
            or (c in ".,/" and 0 < i < len(folded) - 1
                and folded[i - 1].isdecimal() and folded[i + 1].isdecimal())
        )
        if key or folded.strip():
            lines.append(key or folded.strip())
    return tuple(lines)


def _near(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    """At most one changed glyph in a sufficiently long, same-layout cue."""
    if not a or len(a) != len(b):
        return False
    changed = [(p, q) for p, q in zip(a, b) if p != q]
    if len(changed) != 1:
        return False
    p, q = changed[0]
    wide = any(unicodedata.east_asian_width(c) in "WF" for c in p + q)
    if min(len(p), len(q)) < (4 if wide else 7):
        return False
    if abs(len(p) - len(q)) > 1:
        return False
    i = 0
    while i < min(len(p), len(q)) and p[i] == q[i]:
        i += 1
    if len(p) == len(q):
        return p[i + 1 :] == q[i + 1 :]
    if len(p) < len(q):
        return p[i:] == q[i + 1 :]
    return p[i + 1 :] == q[i:]


@lru_cache(maxsize=8192)
def _numbers(key):
    # Numeric corrections are too consequential for a fuzzy merge. This is
    # separate from _key's OCR-tolerant time/ordinary punctuation matching.
    return tuple(re.findall(r"\d+(?:[.,/]\d+)*", " ".join(key)))


def _runs(obs, keys, gap_limit):
    start = 0
    for stop in range(1, len(keys)):
        if keys[stop] != keys[start] or obs[stop][0] - obs[stop-1][0] > gap_limit:
            yield start, stop, keys[start]
            start = stop
    if keys:
        yield start, len(keys), keys[start]


def _edge_noise(base, candidate):
    """A strictly larger reading with only a few boundary glyphs added.

    Never treat replacement of a complete line as edge noise.
    """
    if len(base) != len(candidate) or _numbers(base) != _numbers(candidate):
        return False
    diffs = [(a, b) for a, b in zip(base, candidate) if a != b]
    if len(diffs) != 1:
        return False
    a, b = diffs[0]
    wide = sum(unicodedata.east_asian_width(c) in "WF" for c in a)
    if len(a) < (4 if wide >= len(a) * .8 else 7):
        return False
    added = len(b) - len(a)
    return 0 < added <= min(3, max(1, len(a)//3)) and a in b


def _mixed_edge_noise(base, candidate):
    """Strong evidence of a foreign-script fringe on an otherwise clean line."""
    if not _edge_noise(base, candidate):
        return False
    for a, b in zip(base, candidate):
        if a == b:
            continue
        start = b.index(a)
        extra = b[:start] + b[start+len(a):]
        return (all(unicodedata.east_asian_width(c) in "WF" for c in a)
                and extra.isascii() and extra.isalpha())
    return False


def _remove_persistent_lines(obs, cadence):
    """Remove a recurring edge line only with independent subtitle evidence.

    Text alone cannot distinguish a speaker label from a subtitle. Require a
    long-lived *whole* line overlapping several clearly different readings,
    and the original neighboring readings on both sides without that line.
    The retained surface forms are still complete OCR-observed lines.
    """
    keys = [_key(t) for _, t, _ in obs]
    occurrences = defaultdict(list)
    for i, key in enumerate(keys):
        # Only use edge lines, not fragments glued to surrounding words.
        if key:
            for line in set((key[0], key[-1])):
                if len(line) >= 4 and not line.isdecimal():
                    occurrences[line].append(i)
    excluded = defaultdict(set)
    bridge = 4.2*cadence
    minimum = max(4.5, 22*cadence)
    for line, indices in occurrences.items():
        if len(indices) < 8 or obs[indices[-1]][0]-obs[indices[0]][0] < minimum:
            continue
        blocks = []
        begin = 0
        for j in range(1, len(indices)):
            if obs[indices[j]][0]-obs[indices[j-1]][0] > bridge:
                blocks.append(indices[begin:j])
                begin = j
        blocks.append(indices[begin:])
        for block in blocks:
            a, b = block[0], block[-1]
            span = obs[b][0]-obs[a][0]
            if span < minimum:
                continue
            # Require the line to be visible on most acquisitions, rather
            # than a recurring dialogue expression separated by other text.
            if len(block) < .65*(b-a+1):
                continue
            companions = defaultdict(list)
            solo = 0
            for i in block:
                k = keys[i]
                if len(k) == 1:
                    solo += 1
                elif k.count(line) == 1:
                    companions[tuple(p for p in k if p != line)].append(i)
            stable = []
            for other, ids in companions.items():
                if len(ids) < max(2, math.ceil(.32/cadence)):
                    continue
                if all(not (_near(other, p) or _near(p, other)
                           or _edge_noise(other, p) or _edge_noise(p, other))
                       for p in stable):
                    stable.append(other)
            if len(stable) < 3 or solo > min(1.0/cadence, .2*len(block)):
                continue
            # Witnesses on *both* sides: an identical companion was
            # independently OCRed as a complete reading, without the line.
            left = next((keys[i] for i in block if len(keys[i])>1), ())
            right = next((keys[i] for i in reversed(block) if len(keys[i])>1), ())
            left = tuple(p for p in left if p != line)
            right = tuple(p for p in right if p != line)
            window = max(.75, 5*cadence)
            def witness(start, step, target, anchor):
                count = 0
                j = start
                while 0 <= j < len(keys) and abs(obs[j][0]-obs[anchor][0]) <= window:
                    if keys[j] == target:
                        count += 1
                    j += step
                return count >= 2
            if not (left and right and left != right
                    and witness(a-1, -1, left, a)
                    and witness(b+1, 1, right, b)):
                continue
            for i in block:
                if keys[i].count(line) == 1:
                    excluded[i].add(line)
    if not excluded:
        return obs
    adjusted = obs.copy()
    for i, removed in excluded.items():
        # Keep one-to-one surface text and key mapping for ordinary nonempty
        # OCR lines. If parsing is ambiguous, do not edit the observation.
        t, text, conf = obs[i]
        lines = [(p, _key(p)) for p in text.splitlines() if p.strip()]
        if any(len(k) != 1 for _, k in lines):
            continue
        if len(removed) == len(lines) and len(lines) > 1:
            continue
        text = "\n".join(p for p, k in lines if k[0] not in removed)
        adjusted[i] = (t, text, conf if text else 0.)
    return adjusted


def _smooth(obs, keys, cadence):
    """Repair isolated deviations, without erasing sustained changes."""
    adjusted = keys.copy()
    for i in range(1, len(obs) - 1):
        before, key, after = keys[i - 1 : i + 2]
        if not before or before != after or key == before:
            continue
        if obs[i + 1][0] - obs[i - 1][0] > 2.6 * cadence:
            continue
        if not key:  # One empty acquisition, not a sustained blank interval.
            adjusted[i] = before
            continue
        confidence = obs[i][2]
        other_conf = min(obs[i - 1][2], obs[i + 1][2])
        dropped_line = len(before) > len(key) and all(line in before for line in key)
        if len(key)>len(before) and all(line in key for line in before) and all(
            len(line)<=2 for line in key if line not in before
        ):
            adjusted[i]=before
        elif (_numbers(before)==_numbers(key) and
              ((_near(before,key) and confidence < .92 and confidence <= other_conf + .02)
               or (sum(map(len,before))>=8 and (_near(before,key) or _edge_noise(before,key))
                   and (i>=2 and keys[i-2]==before or i+2<len(keys) and keys[i+2]==before)))):
            adjusted[i] = before
        elif dropped_line and confidence < .95:
            adjusted[i] = before
    # A doubtful near-match adjoining a reliable multi-frame reading and a
    # blank can be a bad transition image. Never move an established handoff
    # or use this rule for short words, dropped lines, or strong readings.
    for i, (_, _, confidence) in enumerate(obs):
        if not keys[i] or confidence >= .76:
            continue
        for step in (-1, 1):
            j, k = i + step, i + 2 * step
            if not (0 <= j < len(obs) and 0 <= k < len(obs)):
                continue
            outside = i - step
            if 0 <= outside < len(obs) and keys[outside]:
                continue
            strong = keys[j]
            if (strong and strong == keys[k] and strong != keys[i]
                    and min(obs[j][2], obs[k][2]) >= confidence + .12
                    and abs(obs[k][0] - obs[i][0]) <= 2.6 * cadence
                    and _numbers(strong)==_numbers(keys[i])
                    and _near(strong, keys[i])):
                adjusted[i] = strong
                break
    # Multi-acquisition glitches may be one identical OCR read reused by
    # sampling. Repair only bounded deviations, never a sustained handoff.
    runs = list(_runs(obs, adjusted, 2.25*cadence))
    for index in range(1, len(runs)-1):
        a, b, key = runs[index]
        aa, ab, before = runs[index-1]
        ba, bb, after = runs[index+1]
        if (not key or not before or before != after or before == key
                or ab-aa < 2 or bb-ba < 2
                or obs[b-1][0]-obs[a][0]+cadence > .45
                or obs[a][0]-obs[ab-1][0] > 2.25*cadence
                or obs[ba][0]-obs[b-1][0] > 2.25*cadence
                or _numbers(before)!=_numbers(key)):
            continue
        confidence = max(obs[i][2] for i in range(a,b))
        outside_conf = min(max(obs[i][2] for i in range(aa,ab)),
                           max(obs[i][2] for i in range(ba,bb)))
        if (_mixed_edge_noise(before, key)
                or ((confidence < .94 and confidence+ .025 <= outside_conf)
                    and (_near(before,key) or _edge_noise(before,key)))):
            adjusted[a:b] = [before]*(b-a)
    # Absorb brief variants at the edge of a sustained line. Only a single
    # glyph may differ; digit changes, row changes and long gaps are protected.
    runs=list(_runs(obs,adjusted,2.25*cadence))
    for n,(a,b,k) in enumerate(runs):
        if not k or b-a>2 or sum(map(len,k))<6:
            continue
        matches=set()
        for j in (n-1,n+1):
            if not 0<=j<len(runs):
                continue
            lo,hi,stable=runs[j]
            if hi-lo<5 or _numbers(k)!=_numbers(stable):
                continue
            gap=obs[a][0]-obs[hi-1][0] if j<n else obs[lo][0]-obs[b-1][0]
            if gap>2.25*cadence:
                continue
            if _edge_noise(stable,k) or (_near(stable,k) and
                    (b-a==1 or max(x[2] for x in obs[a:b])<.93)):
                matches.add(stable)
        if len(matches)==1:
            adjusted[a:b]=[matches.pop()]*(b-a)
    return adjusted


def _reading(obs, raw_keys, target, start, stop):
    votes = defaultdict(float)
    confidence = defaultdict(float)
    for i in range(start, stop):
        if raw_keys[i] != target:
            continue
        _, text, score = obs[i]
        # Count repetition while favoring consistently confident readings.
        votes[text] += .25 + score**2
        confidence[text] = max(confidence[text], score)
    if not votes:
        return ""
    # Keep a timestamp separator supported by multiple high quality reads.
    stamped=[s for s in votes if re.search(r"\d[:：]\d",s) and
             confidence[s]>.90 and votes[s]>=max(1.3,.22*max(votes.values()))]
    return max(stamped or votes, key=lambda s: (votes[s], confidence[s], len(s)))


def cues(samples, duration: float, lang: str) -> list[dict]:
    """Render ascending `(seconds, text, confidence)` samples as SRT-like cues.

    Confidence is expected in [0, 1]. An empty OCR result is a blank
    observation; a blank caused by one missed reading may be interpolated.
    Cue boundaries use adjacent-observation midpoints or half the nominal
    sample period at gaps and file edges. `lang` is accepted for callers,
    but comparisons use Unicode and do not alter language-specific text.
    """
    duration = float(duration)
    if not math.isfinite(duration) or duration <= 0:
        return []
    obs = []
    for time, text, score in samples:
        time, score = float(time), float(score)
        if not math.isfinite(time) or not 0 <= time <= duration:
            continue
        text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        score = max(0, min(1, score)) if math.isfinite(score) else 0
        if obs and time < obs[-1][0]:
            raise ValueError("OCR sample times must be nondecreasing")
        if obs and time == obs[-1][0]:
            if text and (not obs[-1][1] or score > obs[-1][2]):
                obs[-1] = (time, text, score)
        else:
            obs.append((time, text, score))
    if not obs:
        return []
    cadence = median(b[0] - a[0] for a, b in zip(obs, obs[1:])) if len(obs) > 1 else .12
    # A large acquisition gap contains no evidence that the cue persisted.
    gap_limit = 2.25 * cadence
    obs = _remove_persistent_lines(obs, cadence)
    raw_keys = [_key(text) for _, text, _ in obs]
    keys = _smooth(obs, raw_keys, cadence)
    output = []
    i = 0
    while i < len(obs):
        key = keys[i]
        j = i + 1
        if not key:
            i = j
            continue
        while j < len(obs) and keys[j] == key and obs[j][0] - obs[j - 1][0] <= gap_limit:
            j += 1
        # Weak one-off boxes often come from scene text; preserve confident
        # short cues, including a one-character acknowledgment.
        if j - i == 1 and obs[i][2] < .65:
            i = j
            continue
        text = _reading(obs, raw_keys, key, i, j)
        first, last = obs[i][0], obs[j - 1][0]
        begin = first - cadence / 2
        end = last + cadence / 2
        if i > 0 and first - obs[i - 1][0] <= gap_limit:
            begin = (first + obs[i - 1][0]) / 2
        if j < len(obs) and obs[j][0] - last <= gap_limit:
            end = (last + obs[j][0]) / 2
        begin, end = round(max(0., begin), 6), round(min(duration, end), 6)
        if text and begin < end:
            output.append(dict(start=begin, end=end, text=text))
        i = j
    return output
