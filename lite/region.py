"""Geometry-only location and line assembly for fixed-position subtitles.

Coordinates are half-open pixel rectangles in the supplied image's space.
Only the inexpensive sampling pass looks across frames; line assembly is
stateless, including at scene changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor, isfinite
from statistics import median
from typing import Iterable, Sequence

Box = tuple[int, int, int, int]
Detection = tuple[float, float, float, float, float]


@dataclass(frozen=True, slots=True)
class _Rect:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) * 0.5


def _rects(boxes: Iterable[Detection], w: int, h: int) -> list[_Rect]:
    result = []
    for x1, y1, x2, y2, score in boxes:
        if not all(map(isfinite, (x1, y1, x2, y2, score))) or score < 0.18:
            continue
        r = _Rect(max(0.0, x1), max(0.0, y1), min(w, x2), min(h, y2), min(1.0, score))
        if r.w >= 3 and r.h >= 3:
            result.append(r)
    return result


def _envelope(boxes: Sequence[_Rect]) -> _Rect:
    return _Rect(
        min(b.x1 for b in boxes),
        min(b.y1 for b in boxes),
        max(b.x2 for b in boxes),
        max(b.y2 for b in boxes),
        sum(b.score * b.w for b in boxes) / sum(b.w for b in boxes),
    )


def _same_row(a: _Rect, b: _Rect) -> bool:
    h = min(a.h, b.h)
    overlap = min(a.y2, b.y2) - max(a.y1, b.y1)
    return overlap >= 0.56 * h and abs(a.cy - b.cy) <= 0.46 * h


def _weight(r: _Rect, width: int) -> float:
    # Saturate the length bonus: a full-width banner should not swamp e.g.
    # a one-word caption that appears on many frames.
    return (0.44 + 0.56 * min(1.0, r.w / (0.29 * width))) * (0.55 + 0.45 * r.score)


def _row_runs(boxes: list[_Rect], width: int) -> list[list[_Rect]]:
    rows: list[list[_Rect]] = []
    # Group around a fixed anchor (first, usually tallest, box). Using the
    # growing envelope here would allow descenders to bridge two rows.
    for r in sorted(boxes, key=lambda b: (-b.h, b.cy)):
        matches = [row for row in rows if _same_row(row[0], r)]
        if matches:
            min(matches, key=lambda row: abs(row[0].cy - r.cy)).append(r)
        else:
            rows.append([r])
    result = []
    for row in rows:
        gap_tolerance = max(0.006 * width, 0.94 * median(r.h for r in row))
        runs: list[list[_Rect]] = []
        end = float("-inf")
        for r in sorted(row, key=lambda b: b.x1):
            if r.x1 > end + gap_tolerance:
                runs.append([r])
                end = r.x2
            else:
                runs[-1].append(r)
                end = max(end, r.x2)
        result.append([_envelope(run) for run in runs])
    return result


def _static(a: _Rect, b: _Rect) -> bool:
    # Require the *whole* geometry to agree, not only the baseline. Words
    # changing width on a constant subtitle baseline are dynamic evidence.
    xt = max(3.0, min(a.w, b.w) * 0.075)
    yt = max(2.0, min(a.h, b.h) * 0.18)
    return (
        abs(a.x1 - b.x1) <= xt
        and abs(a.x2 - b.x2) <= xt
        and abs(a.y1 - b.y1) <= yt
        and abs(a.y2 - b.y2) <= yt
    )


def _q(values: Iterable[float], p: float) -> float:
    v = sorted(values)
    return v[round(p * (len(v) - 1))]


def locate(samples: Iterable[Iterable[Detection]], width: int, height: int) -> Box:
    """Recommend a broad horizontal, tightly vertical subtitle search area.

    Uses recurring, text-sized horizontal bands, capped to one contribution
    per frame; near-constant box geometry contributes little. Lower-screen
    preference is soft, and no horizontal centering is required.
    """
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    frames = [
        [r for r in _rects(boxes, width, height) if r.h <= 0.17 * height]
        for boxes in samples
    ]
    if not any(frames):
        return (0, int(height * 0.60), width, height)
    observed = [(i, r) for i, frame in enumerate(frames) for r in frame]
    cutoff = max(5, ceil(0.78 * len(frames)))
    tagged = []
    for i, r in observed:
        static = len(frames) >= cutoff and sum(
            any(_static(r, other) for other in frame) for frame in frames
        ) >= cutoff
        tagged.append((i, r, static))
    dynamic = [(i, r) for i, r, is_static in tagged if not is_static]
    # If the sampled clip contains a single unchanging title, static geometry
    # isn't enough to disqualify it; the vertical prior is a weaker fallback.
    evidence = dynamic if len({i for i, _ in dynamic}) >= min(3, len(frames)) else observed
    baselines = sorted({r.cy for _, r in evidence})
    typical_h = median(r.h for _, r in evidence)
    radius = max(0.012 * height, 0.57 * typical_h)
    def band_rank(y: float) -> float:
        per_frame: dict[int, float] = {}
        for i, r in evidence:
            dy = abs(y - r.cy)
            if dy <= radius:
                a = _weight(r, width) * (1.0 - 0.32 * dy / radius)
                per_frame[i] = max(per_frame.get(i, 0.0), a)
        pref = 0.51 + 0.49 * min(1.0, max(0.0, (y / height - 0.24) / 0.49))
        return pref * sum(per_frame.values())

    anchor = max(baselines, key=band_rank)
    primary = [r for _, r in evidence if abs(r.cy - anchor) <= radius]
    h = max(3.0, median(r.h for r in primary))
    peers = [
        r for _, r in evidence
        if abs(r.cy - anchor) <= max(1.9 * h, 0.036 * height)
        and 0.54 * h <= r.h <= 1.9 * h
    ]
    if not peers:
        peers = primary
    # Reserve an unsampled upper row, but do not include unrelated full-frame
    # text. The x padding intentionally admits shorter or left-offset lines.
    y1 = min(_q((r.y1 for r in peers), 0.08) - 0.58 * h, anchor - 1.98 * h)
    y2 = max(_q((r.y2 for r in peers), 0.92) + 0.44 * h, anchor + 1.64 * h)
    x1 = min(_q((r.x1 for r in peers), 0.03) - 0.16 * width, 0.06 * width)
    x2 = max(_q((r.x2 for r in peers), 0.97) + 0.16 * width, 0.94 * width)
    return (max(0, floor(x1)), max(0, floor(y1)), min(width, ceil(x2)), min(height, ceil(y2)))


def _x_gap(a: _Rect, b: _Rect) -> float:
    return max(0.0, a.x1 - b.x2, b.x1 - a.x2)


def _paired(a: _Rect, b: _Rect, width: int, *, known: bool = False) -> bool:
    """Check consecutive rows, not merely boxes somewhere in the same band."""
    h = (a.h + b.h) * 0.5
    size_ratio = min(a.h, b.h) / max(a.h, b.h)
    dy = abs(a.cy - b.cy)
    if size_ratio < (0.68 if known else 0.72) or not .67*h <= dy <= (2.05 if known else 1.8)*h:
        return False
    # Centered captions may vary in length; left- and right-aligned captions
    # may share an edge rather than a midpoint. Neither implies that an
    # unrelated, offset name or lower-third belongs with the subtitle.
    overlap = min(a.x2, b.x2) - max(a.x1, b.x1)
    centers = abs(a.x1+a.x2-b.x1-b.x2)*0.5
    edges = min(abs(a.x1-b.x1), abs(a.x2-b.x2))
    return (
        overlap >= .4 * min(a.w, b.w)
        and (centers <= max(.052*width, 1.25*h) or edges <= max(.018*width, .85*h))
    )


def _split_tall(rects: list[_Rect], typical: float, anchors: list[float]) -> list[_Rect]:
    """A merged detector box occasionally contains two known subtitle rows."""
    if typical <= 0 or len(anchors) < 2:
        return rects
    out = []
    for r in rects:
        inside = [a for a in anchors if r.y1 + .22*typical < a < r.y2 - .22*typical]
        if (r.h >= 1.55*typical and r.w >= 2*typical and len(inside) == 2
                and .8*typical < inside[1]-inside[0] < 1.85*typical):
            cut = (inside[0]+inside[1])*.5
            if .60*typical <= cut-r.y1 <= 1.5*typical and .60*typical <= r.y2-cut <= 1.5*typical:
                out.extend((_Rect(r.x1, r.y1, r.x2, cut, r.score), _Rect(r.x1, cut, r.x2, r.y2, r.score)))
                continue
        out.append(r)
    return out


def lines(boxes: Iterable[Detection], width: int, height: int, *,
          typical: float = 0, anchors: Sequence[float] | None = None) -> list[Box]:
    """Assemble same-row word boxes and select the nearby subtitle rows.

    ``typical`` is a local-pixel subtitle line height; ``anchors`` are reliable
    subtitle center-y coordinates learned across frames, in this same ROI.
    Both are optional. An observed row outside a known band may extend an
    anchored multiline caption, but cannot initiate one by itself.
    """
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    ys = sorted(set(float(a) for a in (anchors if anchors is not None else ())
                    if isfinite(a) and 0 <= a <= height))
    typical = typical if isfinite(typical) and typical > 0 else 0
    rects = _split_tall(_rects(boxes, width, height), typical, ys)
    if typical:
        rects = [r for r in rects if .56*typical <= r.h <= 1.68*typical]
    if not rects:
        return []

    def anchor_distance(b: _Rect) -> float:
        return min((abs(b.cy-a) for a in ys), default=0.0)

    def supported(b: _Rect) -> bool:
        return not ys or anchor_distance(b) <= .51*(typical or b.h)+1

    def run_rank(b: _Rect) -> float:
        center = 1.0 - abs(b.x1 + b.x2 - width) / width
        font = min(typical,b.h)/max(typical,b.h) if typical else 1.0
        proximity = max(.28, 1.0-.58*anchor_distance(b)/(typical or b.h))
        return _weight(b, width) * (.62 + .38*center) * (.40+.60*font) * proximity

    rows = []
    for runs in _row_runs(rects, width):
        main = max(runs, key=run_rank)
        # Extend with short word groups only across plausible word spacing.
        # Wide gaps are evidence for separate text (e.g. a corner badge).
        merged = main
        others = sorted((b for b in runs if b != main),key=lambda b:_x_gap(main,b))
        for b in others:
            if not (.68*main.h <= b.h <= 1.47*main.h and b.score >= .30
                    and _x_gap(merged,b) <= max(.012*width, 1.45*main.h)):
                continue
            aligned = abs(main.cy-b.cy) <= .27*main.h
            joined = _envelope((merged,b))
            centering = abs(joined.x1+joined.x2-width) <= abs(merged.x1+merged.x2-width)
            if aligned and (centering or _x_gap(merged,b) <= .95*main.h):
                merged = joined
        rows.append(merged)

    def row_rank(b: _Rect) -> float:
        # Small center preference only when no learned baseline exists.
        return run_rank(b) * (1.0 if ys else .79 + .21*(1.0-abs(2*b.cy/height-1)))

    candidates = [b for b in rows if supported(b)]
    if not candidates:
        return []
    top = max(candidates, key=row_rank)
    kept = [top]
    # Adjacent consistent-height rows, including very short responses, are
    # legitimate subtitles. Don't penalize a shorter line by relative width.
    for b in sorted((b for b in rows if b != top), key=row_rank, reverse=True):
        if len(kept) >= 3 or b.score < .30:
            continue
        known = bool(ys) and supported(b)
        if any(abs(b.cy-a.cy) < .67*min(a.h,b.h) for a in kept):
            continue
        peer = min(kept,key=lambda a:abs(b.cy-a.cy))
        if _paired(peer,b,width,known=known):
            kept.append(b)
    kept.sort(key=lambda b: b.cy)
    crops = []
    for i, b in enumerate(kept):
        px = max(2.0, 0.14 * b.h)
        py = max(1.0, 0.09 * b.h)
        y1, y2 = b.y1 - py, b.y2 + py
        if i:
            p = kept[i - 1]
            if p.y2 <= b.y1:
                y1 = max(y1, ceil((p.y2 + b.y1) * 0.5))
        if i + 1 < len(kept):
            n = kept[i + 1]
            if b.y2 <= n.y1:
                y2 = min(y2, ceil((n.y1 + b.y2) * 0.5))
        crops.append((max(0, floor(b.x1 - px)), max(0, floor(y1)),
                      min(width, ceil(b.x2 + px)), min(height, ceil(y2))))
    return crops
