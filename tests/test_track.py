import unittest

from lite.track import cues


class TrackTest(unittest.TestCase):
    def parse(self, rows, duration=None, lang="en"):
        samples = [(i * .12, text, conf) for i, (text, conf) in enumerate(rows)]
        return cues(samples, duration or len(rows) * .12, lang)

    def test_clean_handoff_preserves_spacing_punctuation_and_layout(self):
        rows = [
            ("", 0), ("First line.\nA word!", .98), ("First line.\nA word!", .98),
            ("First line.\nA different word?", .98),
            ("First line.\nA different word?", .98), ("", 0),
        ]
        self.assertEqual(self.parse(rows), [
            {"start": .06, "end": .30, "text": "First line.\nA word!"},
            {"start": .30, "end": .54, "text": "First line.\nA different word?"},
        ])

    def test_short_cue_survives_between_two_long_cues(self):
        rows = [("准备好了", .98)] * 3 + [("好！", .96)] + [("准备好了", .98)] * 3
        self.assertEqual([s["text"] for s in self.parse(rows, lang="zh-Hans")],
                         ["准备好了", "好！", "准备好了"])

    def test_one_gap_and_spelling_flicker(self):
        rows = [
            ("We are here.", .98), ("", 0), ("We are here.", .97),
            ("We are heve.", .79), ("We are here!", .94), ("We are here.", .98),
        ]
        self.assertEqual(self.parse(rows),
                         [{"start": 0., "end": .66, "text": "We are here."}])

    def test_sustained_blank_keeps_repeated_cues_separate(self):
        rows = [("Hallo!", .99)] * 2 + [("", 0)] * 2 + [("Hallo!", .99)] * 2
        self.assertEqual(self.parse(rows, lang="de"), [
            {"start": 0., "end": .18, "text": "Hallo!"},
            {"start": .42, "end": .66, "text": "Hallo!"},
        ])

    def test_multiline_temporal_omission(self):
        text = "Erster Satz.\nZweiter Satz."
        rows = [(text, .96)] * 2 + [("Erster Satz.", .84)] + [(text, .96)] * 2
        self.assertEqual(len(self.parse(rows, lang="de")), 1)
        self.assertEqual(self.parse(rows, lang="de")[0]["text"], text)

    def test_real_change_one_glyph_and_confident_singleton(self):
        rows = ([("The price is 2.99.", .98)] * 2 + [("The price is 3.99.", .98)] * 2
                + [("The price is 2.99.", .98)] * 2
                + [("The price is 1.99.", .98)] + [("The price is 2.99.", .98)] * 2)
        self.assertEqual(len(self.parse(rows)), 5)

    def test_acquisition_gap_and_duplicate_time(self):
        rows = [(0., "네.", .99), (.12, "", 0), (.12, "네.", .95),
                (10., "네.", .97), (10.12, "네.", .97)]
        self.assertEqual(cues(rows, 10.16, "ko"), [
            {"start": 0., "end": .18, "text": "네."},
            {"start": 9.94, "end": 10.16, "text": "네."},
        ])

    def test_boundary_flicker_repairs_doubtful_reading_only(self):
        rows = [("", 0), ("We are heve.", .72), ("We are here.", .96),
                ("We are here.", .98), ("", 0)]
        self.assertEqual(self.parse(rows),
                         [{"start": .06, "end": .42, "text": "We are here."}])

    def test_numeric_separator_change_stays_separate(self):
        rows = [("Enter 1.2", .97)] * 2 + [("Enter 12", .97)] * 2
        self.assertEqual([s["text"] for s in self.parse(rows)],
                         ["Enter 1.2", "Enter 12"])

    def test_empty_result(self):
        self.assertEqual(cues([], 2., "zh-Hant"), [])
        self.assertEqual(self.parse([("", 0)] * 3), [])
        self.assertEqual(cues([(0., "text", 1)], float("inf"), "en"), [])


if __name__ == "__main__":
    unittest.main()
