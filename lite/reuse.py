"""Short-lived OCR line reuse, with an exact-pixel path and a strict stroke path.

The latter only accepts matching strong AND weak ink masks, without resizing,
eroding, or ignoring small components. It is intended for stable high-contrast
monochrome subtitle crops amid a changing low-contrast background.
"""
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import blake2b

import cv2
import numpy as np


def _exact_key(crop):
    if not (isinstance(crop, np.ndarray) and crop.dtype == np.uint8
            and crop.ndim == 3 and crop.shape[2] == 3 and crop.size):
        return None
    return crop.shape, blake2b(np.ascontiguousarray(crop), digest_size=20).digest()


@dataclass(frozen=True)
class _Stroke:
    key: tuple
    size: tuple
    origin: tuple


def _stroke(crop):
    h, w = crop.shape[:2]
    if not (16 <= h <= 128 and 48 <= w <= 1600 and w >= 2*h):
        return None
    gray = crop[:, :, 0]
    # The caller normally supplies gray converted to BGR; never approximate a
    # color crop from luminance alone, since text can differ only in color.
    if not (np.array_equal(gray, crop[:, :, 1]) and np.array_equal(gray, crop[:, :, 2])):
        return None
    median = np.median(gray[1::4, 1::4])
    if median <= 95:
        polarity, strong, weak = 1, cv2.inRange(gray, 200, 255), cv2.inRange(gray, 155, 255)
    elif median >= 160:
        polarity, strong, weak = -1, cv2.inRange(gray, 0, 55), cv2.inRange(gray, 0, 100)
    else:
        return None
    ns, nw = cv2.countNonZero(strong), cv2.countNonZero(weak)
    if ns < max(100, .025*h*w) or nw > .53*h*w or nw > 2.5*ns:
        return None
    x, y, bw, bh = cv2.boundingRect(weak)
    # Reject possibly clipped / ambiguous crops. No border pixels are dropped.
    if (x < 1 or y < 1 or x+bw >= w or y+bh >= h
            or bw < .45*w or bh < .30*h):
        return None
    # Exact equality at two contrast levels after a translation only. Unlike a
    # coarse perceptual hash, this retains dots, accents and isolated strokes.
    digest = blake2b(digest_size=20)
    digest.update(np.ascontiguousarray(strong[y:y+bh, x:x+bw]))
    digest.update(np.ascontiguousarray(weak[y:y+bh, x:x+bw]))
    return _Stroke((polarity, bw, bh, digest.digest()), (h, w), (x, y))


def _compatible(a, b):
    limit = max(2, min(6, round(min(a.size[0], b.size[0])*.07)))
    return a.key == b.key and all(abs(x-y) <= limit for x, y in zip(
        a.size+a.origin, b.size+b.origin))


def _eligible(result):
    text, confidence = result
    # An OCR result with numbers, short phrases, uncertain text or multiple
    # lines does not qualify as an approximate cache anchor. Exact pixels are
    # still safe. isnumeric also covers non-ASCII digits and numeric glyphs.
    if not (confidence >= .94 and "\n" not in text and not any(c.isnumeric() for c in text)):
        return False
    letters = [c for c in text if c.isalpha()]
    cjk = sum(0x3400 <= ord(c) <= 0x9fff or 0xac00 <= ord(c) <= 0xd7af
              or 0x3040 <= ord(c) <= 0x30ff for c in letters)
    return len(letters) >= (6 if cjk >= 5 else 10)


@dataclass(frozen=True)
class _Entry:
    result: tuple
    batch: int
    stroke: object


class LineCache:
    """Wrap ``ocr.recognize(crops, lang)`` without changing output order.

    Cache scope is one video/extraction. Only actually OCR-verified crops are
    stored; reusing one does not extend its lifetime or create a new anchor.
    `hits`, `misses` (number of actual OCR inputs), `exact_hits` and
    `approx_hits` are cumulative counts. Set approximate=False for byte-only
    reuse. Entries live for at most `max_age` subsequent recognize() calls.
    """

    def __init__(self, max_entries=128, max_age=2, *, approximate=True):
        if max_entries < 1 or max_age < 0:
            raise ValueError("Invalid cache size or age")
        self.max_entries, self.max_age = int(max_entries), int(max_age)
        self.approximate = approximate
        self._entries = OrderedDict()
        self._ocr, self._lang, self._batch = None, None, 0
        self.hits = self.misses = self.exact_hits = self.approx_hits = 0

    def _remember(self, key, result, stroke):
        if key is None:
            return
        self._entries[key] = _Entry(result, self._batch, stroke if _eligible(result) else None)
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    def recognize(self, ocr, crops, lang):
        crops = list(crops)
        self._batch += 1
        if self._ocr is not ocr or self._lang != lang:
            self._entries.clear()
            self._ocr, self._lang = ocr, lang
        for key, entry in list(self._entries.items()):
            if self._batch-entry.batch > self.max_age:
                del self._entries[key]
        candidates = {}
        for entry in self._entries.values():
            if entry.stroke is not None:
                candidates.setdefault(entry.stroke.key, []).append(entry)
        out = [None]*len(crops)
        pending = {}  # Exact duplicate groups within this call.
        groups = []
        for i, crop in enumerate(crops):
            key = _exact_key(crop)
            if key is not None and key in pending:
                pending[key][1].append(i)
                self.exact_hits += 1
                continue
            entry = self._entries.get(key)
            if entry is not None:
                out[i] = entry.result
                self.exact_hits += 1
                continue
            stroke = _stroke(crop) if key is not None and self.approximate else None
            matching = [e for e in candidates.get(stroke.key, ()) if _compatible(e.stroke, stroke)] if stroke is not None else []
            if matching and all(e.result[0] == matching[0].result[0] for e in matching):
                out[i] = matching[-1].result
                self.approx_hits += 1
                continue
            group = (key, [i], stroke)
            if key is not None:
                pending[key] = group
            groups.append(group)

        # Group only near-identical masks inside a batch. First infer one anchor
        # each; if it proves unsafe (short, numeric, uncertain), infer the rest
        # independently. All actual inference crops retain their original order.
        deferred = []
        first = []
        local = {}
        for group in groups:
            key, indices, stroke = group
            anchors = local.get(stroke.key, ()) if stroke is not None else ()
            anchor = next((g for g in anchors if _compatible(g[2], stroke)), None)
            if anchor is None:
                first.append(group)
                if stroke is not None:
                    local.setdefault(stroke.key, []).append(group)
            else:
                deferred.append((group, anchor))

        def infer(selected):
            if not selected:
                return
            self.misses += len(selected)
            results = list(ocr.recognize([crops[g[1][0]] for g in selected], lang))
            if len(results) != len(selected):
                raise RuntimeError("OCR returned a different number of lines")
            for (key, indices, stroke), result in zip(selected, results):
                for i in indices:
                    out[i] = result
                self._remember(key, result, stroke)

        infer(first)
        second = []
        for group, anchor in deferred:
            result = out[anchor[1][0]]
            if _eligible(result):
                for i in group[1]:
                    out[i] = result
                # Exact repeats of this group were counted above.
                self.approx_hits += 1
            else:
                second.append(group)
        infer(second)
        self.hits = self.exact_hits + self.approx_hits
        return out
