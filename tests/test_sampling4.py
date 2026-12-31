import unittest
from unittest.mock import patch

import cv2
import numpy as np

from lite import pipeline
from lite.sampling4 import select


def legacy(batch):
    groups, images = [], []
    last = old_mask = None
    for t, gray in batch:
        sig, mask = pipeline.signature(gray), pipeline.stroke_mask(gray)
        if groups and len(groups[-1]) < 6 and (
            pipeline.similar(last, sig) or pipeline.same_strokes(old_mask, mask)
        ):
            groups[-1].append(t)
            continue
        groups.append([t])
        images.append(gray)
        last, old_mask = sig, mask
    return groups, images


def draw(first, second="Subtitle line unchanged", bg=30):
    im = np.full((156, 1400), bg, np.uint8)
    cv2.putText(im, first, (18, 58), cv2.FONT_HERSHEY_SIMPLEX,
                1.65, 235, 3, cv2.LINE_AA)
    cv2.putText(im, second, (18, 117), cv2.FONT_HERSHEY_SIMPLEX,
                1.65, 235, 3, cv2.LINE_AA)
    return im


class Sampling4Tests(unittest.TestCase):
    def test_legacy_equivalence(self):
        rng = np.random.default_rng(11)
        a = draw("It is now nine past 17")
        b = draw("It is now nine past 18")
        c = draw("It is now nine past 18", "Other line")
        for variation in range(5):
            frames = []
            for i, image in enumerate([a] * 7 + [b] * 5 + [c] * 4 + [a] * 8):
                if variation and i % 3:
                    noise = rng.integers(-variation, variation + 1, image.shape, dtype=np.int16)
                    image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
                frames.append((i / 8 + .003 * (i % 3), image))
            expected, old = legacy(frames)
            actual, new = select(frames)
            self.assertEqual(expected, actual)
            self.assertEqual([id(im) for im in old], [id(im) for im in new])
            self.assertEqual([t for group in actual for t in group], [t for t, _ in frames])

    def test_exact_refresh_no_feature_computations(self):
        # Also exercise the non-contiguous crop yielded by video._hardware.
        a = draw("Exact image")[:, 1:-1]
        batch = [(i / 8, a.copy() if i % 2 else a) for i in range(13)]
        with patch.object(pipeline, "signature", wraps=pipeline.signature) as sig, \
             patch.object(pipeline, "stroke_mask", wraps=pipeline.stroke_mask) as mask:
            groups, images = select(batch)
            self.assertEqual([len(group) for group in groups], [6, 6, 1])
            self.assertEqual([id(im) for im in images], [id(batch[i][1]) for i in (0, 6, 12)])
            self.assertEqual(sig.call_count, 0)
            self.assertEqual(mask.call_count, 0)

    def test_lazy_mask_on_signature_match(self):
        a = draw("Gate 17")
        b = a.copy()
        b[0, 0] += 1
        with patch.object(pipeline, "stroke_mask", wraps=pipeline.stroke_mask) as mask:
            groups, _ = select([(0.0, a), (.125, b)])
            self.assertEqual(groups, [[0.0, .125]])
            self.assertEqual(mask.call_count, 0)

    def test_conservative_numeric_and_multiline(self):
        a = draw("The number is 17")
        b = draw("The number is 18")
        c = draw("The number is 18", "Subtitle line changes")
        d = c.copy()
        d[100, 1300] = 31  # Even a one-pixel change must survive.
        groups, images = select([(i / 8, im) for i, im in enumerate([a, a, b, c, d, a])],
                                conservative=True)
        self.assertEqual(groups, [[0.0, .125], [.25], [.375], [.5], [.625]])
        self.assertEqual([id(im) for im in images], [id(im) for im in (a, b, c, d, a)])

    def test_empty_and_refresh_setting(self):
        self.assertEqual(select([]), ([], []))
        a = draw("Same")
        groups, _ = select([(i / 8, a) for i in range(13)], max_group=12)
        self.assertEqual([len(group) for group in groups], [12, 1])
        with self.assertRaises(ValueError):
            select([], max_group=0)
