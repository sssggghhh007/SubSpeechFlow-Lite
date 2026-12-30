"""Conservative background-text cleanup for timed subtitle readings.

Script is evidence about a fragment, not a veto on a subtitle. In particular,
standalone numbers, names, persistent bilingual subtitles, and unsupported
changes to a sentence are not removed. No language models or assets required.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import median
import unicodedata


@lru_cache(maxsize=8192)
def _projection(text):
    """Return comparison key and map its characters back to source indices."""
    pieces, offsets = [], []
    for i, c in enumerate(text):
        chars = [x for x in unicodedata.normalize("NFKC", c).casefold() if x.isalnum()]
        pieces.extend(chars)
        offsets.extend([i] * len(chars))
    return "".join(pieces), tuple(offsets)


@lru_cache(maxsize=2048)
def _script(c):
    name = unicodedata.name(c, "")
    return next((x for x in ("CJK", "HANGUL", "LATIN", "HIRAGANA", "KATAKANA",
                             "CYRILLIC", "ARABIC", "HEBREW") if name.startswith(x)), "")


def _scripts(s):
    return {_script(c) for c in s if c.isalpha()}


def _target(lang):
    return {"zh": {"CJK"}, "ko": {"HANGUL"},
            "ja": {"CJK", "HIRAGANA", "KATAKANA"},
            "en": {"LATIN"}, "de": {"LATIN"}}.get(lang.split("-")[0].lower(), set())


def _touch(a, b):
    return b["start"] - a["end"] <= .075


def _span(rows, a, b):
    return rows[b]["end"] - rows[a]["start"]


def _fringe(key, base, target):
    if len(base) < (8 if target == {"LATIN"} else 4):
        return None
    pos = key.find(base)
    if pos < 0 or len(key) == len(base) or key.find(base, pos + 1) >= 0:
        return None
    end = pos + len(base)
    return pos, end, key[:pos] + key[end:]


def _witnessed(rows, keys, target):
    texts = [r["text"] for r in rows]
    if not rows:
        return texts
    for i, row in enumerate(rows):
        length = _span(rows, i, i)
        key = keys[i]
        # Either the same dialogue is independently read on both sides, or a
        # fleeting foreign edge appears beside a much stronger clean reading.
        if length > .95 or len(key) < 5:
            continue
        witnesses = defaultdict(set)
        strength = Counter()
        for step in (-1, 1):
            prev = i
            for j in range(i + step, i + 7 * step, step):
                if not (0 <= j < len(rows)) or abs(rows[j]["start"] - row["start"]) > 1.8:
                    break
                if not _touch(rows[min(prev, j)], rows[max(prev, j)]):
                    break
                prev = j
                base = keys[j]
                match = _fringe(key, base, target)
                if not match:
                    continue
                witnesses[base].add(step)
                strength[base] += _span(rows, j, j)
        candidates = []
        for base, sides in witnesses.items():
            pos, end, extra = _fringe(key, base, target)
            # Numeric changes may be product codes, measurements or scores.
            if any(c.isdecimal() for c in extra):
                continue
            foreign = bool(target and _scripts(extra) and not (_scripts(extra) & target)
                           and _scripts(base) & target)
            two_sides = (len(sides) == 2 and length <= .44
                         and strength[base] >= max(.48, 1.4 * length)
                         and len(base) >= len(extra))
            one_side = (foreign and length <= .31 and strength[base] >= .46
                        and len(base) >= max(5, len(extra) * .75))
            if (two_sides or one_side) and len(texts[i].splitlines()) == 1:
                candidates.append((len(sides), strength[base], len(base), pos, end, base))
        if candidates:
            *_, base = max(candidates)
            # Reuse a nearby surface reading to keep punctuation and lines.
            # Only exact keys with direct witness evidence enter candidates.
            j = min((j for j in range(max(0, i - 6), min(len(rows), i + 7))
                     if keys[j] == base),
                    key=lambda j: (abs(j-i), -_span(rows, j, j)))
            texts[i] = rows[j]["text"]
    return texts


def _boundary(text, keylen):
    """The first source character after a prefix of the comparison key."""
    _, offsets = _projection(text)
    return offsets[keylen]


def _label_boundaries(text, minimum):
    """Candidate cuts at whitespace, punctuation and glued capitalized words."""
    key, offsets = _projection(text)
    for n in range(minimum, len(key)):
        a, b = offsets[n - 1], offsets[n]
        if a == b:
            continue
        # Punctuation followed by a lowercase letter can be part of a label;
        # the witness deciding the prefix also has to recur independently.
        if b > a + 1 or (text[a].islower() and text[b].isupper()):
            yield n


def _word_starts(text):
    words = []
    first = 0
    for i, c in enumerate(text + " "):
        if c.isalpha() or c in "'’":
            continue
        if first < i:
            words.append(text[first:i].casefold())
        first = i + 1
    return words


def _recurring_prefixes(rows, texts, target):
    # Homogeneous Latin scripts have explicit case and token boundaries; for
    # other scripts the witnessed fringe path above is safer than token cuts.
    if target != {"LATIN"}:
        return texts
    keys = [_projection(s)[0] for s in texts]
    evidence = defaultdict(set)
    # Find labels via one contaminated reading directly beside its clean copy.
    # Require a substantial label and dialogue, not an ordinary opening word.
    for i, s in enumerate(texts):
        k = keys[i]
        if len(k) < 20:
            continue
        for j in range(max(0, i - 4), min(len(rows), i + 5)):
            if i == j or abs(rows[j]["start"] - rows[i]["start"]) > 3.5:
                continue
            base = keys[j]
            n = len(k) - len(base)
            if n >= 10 and len(base) >= 12 and k.endswith(base):
                # Exclude intra-word witness matches and require the original
                # to be meaningfully longer than its matching dialogue.
                a, b = _projection(s)[1][n - 1:n + 1]
                if a == b:
                    continue
                evidence[k[:n]].add(base)
    if not evidence:
        return texts
    # Learn frequent word starts from the video's own intact dialogue; they
    # help find the end of a label glued to a lowercase subtitle segment.
    words = Counter(w for s in texts for w in _word_starts(s) if len(w) >= 3)
    labels = {}
    for prefix, witnessed in evidence.items():
        # A stable stem at a cut observed on several different captions is
        # much stronger evidence than a word that happens to repeat.
        for n in range(10, min(26, len(prefix)) + 1):
            p = prefix[:n]
            labels.setdefault(p, set()).update(witnessed)
    strong = []
    for p, witnessed in labels.items():
        if len(witnessed) < 2:
            continue
        members = [i for i, k in enumerate(keys) if k.startswith(p) and len(k) > len(p) + 11]
        if len(members) < 4:
            continue
        tails = {keys[i][len(p):] for i in members}
        if len(tails) < 4:
            continue
        if not any(rows[j]["start"] - rows[i]["start"] < 6
                   and keys[i] != keys[j] for i, j in zip(members, members[1:])):
            continue
        strong.append((p, witnessed))
    if not strong:
        return texts
    for i, k in enumerate(keys):
        options = []
        s = texts[i]
        for stem, witnessed in strong:
            if (not k.startswith(stem) or len(k) < len(stem) + 12
                    or len(s.splitlines()) != 1):
                continue
            known = [len(k)-len(base) for base in witnessed if k.endswith(base)]
            if known:
                options.extend((4, n) for n in known)
                continue
            # Only trim at a witnessed label edge, never at a later common
            # word. Doing so can silently discard the first words of a cue.
            if stem not in evidence or not any(n==len(stem) for n in _label_boundaries(s,len(stem))):
                continue
            first = next(iter(_word_starts(s[_boundary(s, len(stem)):])), "")
            if first and words[first] >= 2:
                options.append((3, len(stem)))
        if options:
            _, n = max(options, key=lambda x: (x[0], -x[1]))
            texts[i] = s[_boundary(s, n):].strip()
    return texts


def _isolated(rows, texts, target):
    if not target or len(rows) < 4:
        return set()
    keys = [_projection(s)[0] for s in texts]
    scripts = [_scripts(k) for k in keys]
    duration = [_span(rows, i, i) for i in range(len(rows))]
    foreign = [bool(s and not (s & target) and not any(c.isdecimal() for c in k))
               for s, k in zip(scripts, keys)]
    # Learn a local acquisition scale from short observations, constrained by
    # a conservative absolute bound. Long legitimate translated lines cannot
    # be considered transient just because the normal dialogue is slow.
    shorts = [d for d in duration if 0 < d < .2]
    flicker = min(.31, 2.2 * median(shorts)) if shorts else .25
    trash = set()
    i = 0
    while i < len(rows):
        if not foreign[i] or duration[i] > flicker:
            i += 1
            continue
        j = i + 1
        while (j < len(rows) and foreign[j] and duration[j] <= flicker
               and _touch(rows[j-1], rows[j])):
            j += 1
        local_target = sum(duration[n] for n in range(max(0, i - 4), min(len(rows), j + 4))
                           if scripts[n] & target)
        variants = set(keys[i:j])
        if (j - i >= 3 and len(variants) >= 3 and local_target >= .8
                and not any("\n" in s for s in texts[i:j])):
            trash.update(range(i, j))
        i = j
    return trash


def _recurring_badges(rows, texts):
    """Require exceptional recurrence AND evidence of a noisy badge variant.

    A repeated phrase alone (e.g. a chorus, a score or an acknowledgment)
    isn't enough. Never strip arbitrary substrings from real sentences.
    """
    if len(rows) < 60:
        return set()
    keys = [_projection(t)[0] if len(t.splitlines()) == 1 else "" for t in texts]
    counts = Counter(keys)
    drop = set()
    for k, count in counts.most_common(8):
        if not 5 <= len(k) <= 18 or count < max(18, len(rows)*.08) or not k.isalpha():
            continue
        ids = [i for i, key in enumerate(keys) if key == k]
        if (rows[ids[-1]]["start"] - rows[ids[0]]["start"] < 90
                or len({keys[i-1] for i in ids if i}) < 12):
            continue
        duplicates = {v for v, n in counts.items() if n >= 3 and len(v)==len(k)+1
                      and (v.endswith(k) or v.startswith(k)) and v.isalpha()
                      and _scripts(v) - _scripts(k)}
        if duplicates and max(_span(rows,i,i) for i in ids) >= 3:
            drop.update(i for i, key in enumerate(keys) if key == k or key in duplicates)
    return drop


def refine(rows, lang):
    """Copy ascending timed cue dictionaries while removing witnessed overlays."""
    target = _target(lang)
    keys = [_projection(r["text"])[0] for r in rows]
    texts = _witnessed(rows, keys, target)
    texts = _recurring_prefixes(rows, texts, target)
    removed = _isolated(rows, texts, target) | _recurring_badges(rows, texts)
    return [dict(r, text=t) for i, (r, t) in enumerate(zip(rows, texts)) if i not in removed]
