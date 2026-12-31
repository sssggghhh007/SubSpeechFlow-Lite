import unittest

import cv2
import numpy as np

from lite.reuse4 import LineCache, _stroke


def line(bg=20, dx=0, dy=0, dark=False, dot=None):
    """Synthetic glyph-like shapes with gaps at both stroke thresholds."""
    gray = np.full((40, 240), bg, dtype=np.uint8)
    ink = 10 if dark else 245
    for j in range(8):
        x, y = 15 + j * 26 + dx, 9 + dy
        gray[y:y+3, x:x+20] = ink
        gray[y+3:y+20, x:x+3] = ink
        gray[y+9:y+12, x:x+20] = ink
        gray[y+12:y+20, x+17:x+20] = ink
    if dot is not None:
        gray[15+dy, 26+dx] = dot
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


class Dummy:
    def __init__(self, pairs):
        self.labels = {image.tobytes(): result for image, result in pairs}
        self.calls = []

    def recognize(self, crops, lang):
        self.calls.append((lang, len(crops)))
        return [self.labels[image.tobytes()] for image in crops]


A = ("今天马上就要出发", .99)
B = ("今天马上不要出发", .99)
C = ("今天马上就能出发", .98)


class Reuse4(unittest.TestCase):
    def test_exact_and_translated_background_but_not_single_stroke(self):
        a = line()
        moved = line(bg=68, dx=2, dy=1)
        strong_dot = line(dot=245)
        weak_dot = line(dot=174)
        ocr = Dummy([(a, A), (moved, A), (strong_dot, B), (weak_dot, C)])
        cache = LineCache()
        self.assertIsNotNone(_stroke(a))
        self.assertEqual(_stroke(a).key, _stroke(moved).key)
        self.assertNotEqual(_stroke(a).key, _stroke(strong_dot).key)
        self.assertNotEqual(_stroke(a).key, _stroke(weak_dot).key)
        self.assertNotEqual(_stroke(strong_dot).key, _stroke(weak_dot).key)
        self.assertEqual(cache.recognize(ocr, [a, a.copy(), moved, strong_dot, weak_dot], "zh-Hans"),
                         [A, A, A, B, C])
        self.assertEqual((cache.hits, cache.misses, cache.exact_hits, cache.approx_hits),
                         (2, 3, 1, 1))
        self.assertEqual(ocr.calls, [("zh-Hans", 3)])

    def test_dark_text_and_colored_pixel(self):
        a = line(bg=245, dark=True)
        moved = line(bg=171, dx=1, dark=True)
        colored = moved.copy()
        colored[3, 3, 1] -= 1
        ocr = Dummy([(a, A), (moved, A), (colored, B)])
        cache = LineCache()
        self.assertIsNone(_stroke(colored))
        self.assertEqual(cache.recognize(ocr, [a], "zh-Hans"), [A])
        self.assertEqual(cache.recognize(ocr, [moved, colored], "zh-Hans"), [A, B])
        self.assertEqual((cache.approx_hits, cache.misses), (1, 2))

    def test_short_numeric_or_uncertain_anchor_does_not_approximate(self):
        a = line()
        moved = line(bg=50, dx=1)
        for result in [("7", .99), ("九", .99), ("上", .99),
                       ("现在是第7号站台", .99), ("现在是第七号站台", .99),
                       ("今天马上就要出发", .85)]:
            with self.subTest(result=result):
                ocr = Dummy([(a, result), (moved, B)])
                cache = LineCache()
                self.assertEqual(cache.recognize(ocr, [a, a.copy(), moved], "zh-Hans"),
                                 [result, result, B])
                self.assertEqual((cache.exact_hits, cache.approx_hits, cache.misses), (1, 0, 2))
                self.assertEqual(cache.recognize(ocr, [a.copy()], "zh-Hans"), [result])
                self.assertEqual(cache.exact_hits, 2)

    def test_single_digit_crops_require_exact_pixels(self):
        def digit(value, bg):
            image = np.full((32, 32, 3), bg, dtype=np.uint8)
            cv2.putText(image, value, (5, 26), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (245, 245, 245), 2, cv2.LINE_AA)
            return image

        a, b, c = digit("7", 20), digit("1", 20), digit("7", 45)
        ocr = Dummy([(a, ("7", .99)), (b, ("1", .99)), (c, ("7", .98))])
        cache = LineCache()
        self.assertEqual(cache.recognize(ocr, [a, a, b, c], "zh-Hans"),
                         [("7", .99), ("7", .99), ("1", .99), ("7", .98)])
        self.assertEqual((cache.exact_hits, cache.approx_hits, cache.misses), (1, 0, 3))

    def test_approximation_only_from_fresh_ocr_anchors(self):
        a, b, c = line(), line(bg=35), line(bg=55)
        ocr = Dummy([(a, A), (b, A), (c, B)])
        cache = LineCache(max_age=1)
        self.assertEqual(cache.recognize(ocr, [a], "zh-Hans"), [A])
        self.assertEqual(cache.recognize(ocr, [b], "zh-Hans"), [A])
        self.assertEqual(cache.recognize(ocr, [c], "zh-Hans"), [B])
        self.assertEqual((cache.approx_hits, cache.misses), (1, 2))
        self.assertEqual(cache.recognize(ocr, [c], "en"), [B])
        self.assertEqual(cache.misses, 3)

    def test_conflicting_compatible_verified_anchors(self):
        a, b = line(dx=-3), line(dx=3)
        c, d = line(bg=35), line(bg=50)
        ocr = Dummy([(a, A), (b, B), (c, C), (d, B)])
        cache = LineCache(max_age=4)
        self.assertEqual(cache.recognize(ocr, [a], "zh-Hans"), [A])
        self.assertEqual(cache.recognize(ocr, [b], "zh-Hans"), [B])
        self.assertEqual(cache.recognize(ocr, [c, d], "zh-Hans"), [C, B])
        self.assertEqual((cache.hits, cache.misses), (0, 4))

    def test_exact_only_and_bypass(self):
        a, moved = line(), line(bg=36)
        ocr = Dummy([(a, A), (moved, B)])
        c = LineCache(approximate=False)
        self.assertEqual(c.recognize(ocr, [a, a, moved], "zh-Hans"), [A, A, B])
        self.assertEqual((c.exact_hits, c.approx_hits, c.misses), (1, 0, 2))
        c.enabled = False
        self.assertEqual(c.recognize(ocr, [a, a], "zh-Hans"), [A, A])
        self.assertEqual((c.hits, c.misses), (1, 4))
        c.enabled = True
        self.assertEqual(c.recognize(ocr, [a], "zh-Hans"), [A])
        self.assertEqual(c.misses, 5)

    def test_noncontiguous_exact_key_and_shape(self):
        a = line()
        storage = np.zeros((40, 480, 3), np.uint8)
        storage[:, ::2] = a
        view = storage[:, ::2]
        ocr = Dummy([(a, A)])
        c = LineCache(approximate=False)
        self.assertFalse(view.flags.c_contiguous)
        self.assertEqual(c.recognize(ocr, [view, a], "zh-Hans"), [A, A])
        self.assertEqual((c.hits, c.misses), (1, 1))
        self.assertEqual(c.recognize(ocr, [a.reshape(80, 120, 3)], "zh-Hans"), [A])
        self.assertEqual((c.hits, c.misses), (1, 2))


if __name__ == "__main__":
    unittest.main()
