"""Batch-local adaptive OCR selection without changing the video clock.

The usual mode is the legacy frame predicate with lazy features. Only the
representative frame of a group is compared with later frames, never a chain
of increasingly different neighbours. All original PTS are retained.
"""

import cv2


def _identical(a, b):
    # Uses the entire original-resolution ROI (also when rows have a stride).
    # No small-glyph, low-contrast or edge-pixel exclusions.
    if a is b:
        return True
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    # Cheap reject, not a sampled-pixel equality decision. The whole image
    # must still pass the exact test before taking the shortcut.
    if a[0, 0] != b[0, 0] or a[-1, -1] != b[-1, -1]:
        return False
    return cv2.norm(a, b, cv2.NORM_INF) == 0


def select(batch, *, conservative=False, max_group=6):
    """Return ``(groups, images)`` in representative/PTS order.

    Defaults to exactly the original similarity OR stroke-mask predicate and
    six-sample refresh interval. Signatures and especially stroke masks are
    computed only when reached by that predicate. Shapes must be consistent
    within a batch of 2-D uint8 grayscale ROIs, as in video.batches().

    With conservative=True, only bit-identical neighbours may share one OCR
    representative: even a single changed pixel (including in a second row
    or digit) forces another representative. This may substantially increase
    OCR load when video backgrounds move. Larger max_group values are an
    explicit opt-in to a less frequent periodic OCR refresh.
    """
    if not isinstance(max_group, int) or max_group < 1:
        raise ValueError("max_group must be a positive integer")

    # Import at call time so pipeline.extract may itself import this helper.
    # Use the production predicates rather than maintaining lookalikes.
    from .pipeline import signature, similar, stroke_mask, same_strokes

    groups, images = [], []
    anchor_sig = anchor_mask = None
    for t, gray in batch:
        sig = mask = None
        if groups and len(groups[-1]) < max_group:
            anchor = images[-1]
            if _identical(anchor, gray):
                groups[-1].append(t)
                continue
            if not conservative:
                if anchor_sig is None:
                    anchor_sig = signature(anchor)
                sig = signature(gray)
                if similar(anchor_sig, sig):
                    groups[-1].append(t)
                    continue
                if anchor_mask is None:
                    anchor_mask = stroke_mask(anchor)
                mask = stroke_mask(gray)
                if same_strokes(anchor_mask, mask):
                    groups[-1].append(t)
                    continue
        groups.append([t])
        images.append(gray)
        # Failed candidate features already available become anchor features.
        # A forced periodic refresh invalidates both for lazy re-computation.
        anchor_sig, anchor_mask = sig, mask
    return groups, images
