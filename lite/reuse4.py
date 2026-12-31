"""Low-overhead, lossless-key OCR reuse for short-lived subtitle lines.

Exact keys retain the original bytes and are compared by Python's dictionary
even in the (unlikely) event of a hash collision. Approximate keys retain
every bit of both contrast masks, translated but never resampled/eroded.
"""
from collections import OrderedDict

import cv2
import numpy as np

from .reuse import _Stroke, _compatible, _eligible, _Entry


def _exact_key(crop):
    if not (isinstance(crop, np.ndarray) and crop.dtype == np.uint8
            and crop.ndim == 3 and crop.shape[2] == 3 and crop.size):
        return None
    # Keep bounded memory even if recognize() is called with page-sized
    # inputs instead of subtitle crops. Such inputs simply go to the OCR.
    if crop.nbytes > 2 * 1024 * 1024:
        return None
    return crop.shape, crop.tobytes(order="C")


def _stroke(crop):
    h, w = crop.shape[:2]
    if not (16 <= h <= 128 and 48 <= w <= 1600 and w >= 2*h):
        return None
    gray, green, red = cv2.split(crop)
    # Require exact channel equality; luminance alone can discard colored ink.
    if cv2.norm(gray, green, cv2.NORM_INF) or cv2.norm(gray, red, cv2.NORM_INF):
        return None
    sample = gray[1::4, 1::4]
    # Strict majority implies the same median-polarity decision as reuse.py,
    # excluding ambiguous ties without sorting/partitioning the pixels.
    if 2 * np.count_nonzero(sample <= 95) > sample.size:
        polarity = 1
        strong, weak = cv2.inRange(gray, 200, 255), cv2.inRange(gray, 155, 255)
    elif 2 * np.count_nonzero(sample >= 160) > sample.size:
        polarity = -1
        strong, weak = cv2.inRange(gray, 0, 55), cv2.inRange(gray, 0, 100)
    else:
        return None
    ns, nw = cv2.countNonZero(strong), cv2.countNonZero(weak)
    if ns < max(100, .025*h*w) or nw > .53*h*w or nw > 2.5*ns:
        return None
    x, y, bw, bh = cv2.boundingRect(weak)
    if (x < 1 or y < 1 or x+bw >= w or y+bh >= h
            or bw < .45*w or bh < .30*h):
        return None
    box = np.s_[y:y+bh, x:x+bw]
    # packbits is lossless here: each input pixel is 0 or 255. The dimensions
    # are part of the key, so even the last partial byte of each row is safe.
    # It also avoids the slow per-pixel copy of a strided rectangular crop.
    a = np.packbits(strong[box], axis=1).tobytes()
    b = np.packbits(weak[box], axis=1).tobytes()
    return _Stroke((polarity, bw, bh, a, b), (h, w), (x, y))


class LineCache:
    """Drop-in cache. Only verified OCR results may become reuse anchors.

    enabled=False bypasses the cache; approximate=False enables exact reuse
    only. Counters count actual input lines, not calls to the OCR backend.
    """

    def __init__(self, max_entries=128, max_age=2, *, approximate=True, enabled=True):
        if max_entries < 1 or max_age < 0:
            raise ValueError("Invalid cache size or age")
        self.max_entries, self.max_age = int(max_entries), int(max_age)
        self.approximate, self.enabled = approximate, enabled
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
        if not self.enabled:
            self._entries.clear()
            self.misses += len(crops)
            if not crops:
                return []
            results = list(ocr.recognize(crops, lang))
            if len(results) != len(crops):
                raise RuntimeError("OCR returned a different number of lines")
            return results
        if self._ocr is not ocr or self._lang != lang:
            self._entries.clear()
            self._ocr, self._lang = ocr, lang
        for key, entry in list(self._entries.items()):
            if self._batch-entry.batch > self.max_age:
                del self._entries[key]
        candidates = {}
        if self.approximate:
            for entry in self._entries.values():
                if entry.stroke is not None:
                    candidates.setdefault(entry.stroke.key, []).append(entry)
        out = [None]*len(crops)
        pending = {}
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
            # If actual OCR anchors disagree, the candidate must be read,
            # including within-batch matches. Do not create a new trusted
            # anchor by reusing an OCR result.
            group = (key, [i], stroke, bool(matching))
            if key is not None:
                pending[key] = group
            groups.append(group)

        first, deferred, local = [], [], {}
        for group in groups:
            _, _, stroke, conflict = group
            anchors = local.get(stroke.key, ()) if stroke is not None and not conflict else ()
            anchor = next((g for g in anchors if _compatible(g[2], stroke)), None)
            if anchor is None:
                first.append(group)
                if stroke is not None and not conflict:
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
            for (key, indices, stroke, _), result in zip(selected, results):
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
                self.approx_hits += 1
            else:
                second.append(group)
        infer(second)
        self.hits = self.exact_hits + self.approx_hits
        return out
