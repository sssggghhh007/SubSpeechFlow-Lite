import unittest

from lite.track import cues


class TemporalNoiseTest(unittest.TestCase):
    def parse(self, rows, lang="en"):
        return cues([(i/8, text, conf) for i, (text, conf) in enumerate(rows)],
                    len(rows)/8, lang)

    def test_two_samples_of_low_confidence_flicker(self):
        rows = [("A stable subtitle", .97)]*4
        rows += [("A stahle subtitle", .80)]*2
        rows += [("A stable subtitle", .97)]*4
        self.assertEqual([r["text"] for r in self.parse(rows)],
                         ["A stable subtitle"])

    def test_high_confidence_fast_real_change(self):
        rows = [("A stable subtitle", .98)]*4
        rows += [("A stale subtitle", .99)]*2
        rows += [("A stable subtitle", .98)]*4
        self.assertEqual([r["text"] for r in self.parse(rows)],
                         ["A stable subtitle", "A stale subtitle", "A stable subtitle"])

    def test_fast_numeric_change_even_at_lower_confidence(self):
        rows = [("The winning ticket is 29", .99)]*4
        rows += [("The winning ticket is 28", .8)]
        rows += [("The winning ticket is 29", .99)]*4
        self.assertEqual(len(self.parse(rows)), 3)

    def test_foreign_script_flicker(self):
        rows = [("歡迎大家回來", .98)]*4
        rows += [("F歡迎大家回來R", .98)]*2
        rows += [("歡迎大家回來", .98)]*4
        self.assertEqual([r["text"] for r in self.parse(rows,"zh-Hant")],
                         ["歡迎大家回來"])

    def test_multiline_fast_change_not_noise(self):
        rows = [("First speaker.\nLet me explain.", .98)]*4
        rows += [("First speaker.\nCan you stop?", .99)]*2
        rows += [("First speaker.\nLet me explain.", .98)]*4
        self.assertEqual(len(self.parse(rows)), 3)

    def test_background_line_with_two_independent_witnesses(self):
        rows = [("The story begins.", .98)]*5
        rows += [("Studio Name\nThe story begins.", .98)]*16
        rows += [("Studio Name\nThen we make a decision.", .97)]*16
        rows += [("Studio Name\nNext we find the exit.", .98)]*16
        rows += [("Next we find the exit.", .98)]*6
        self.assertEqual([r["text"] for r in self.parse(rows)],
                         ["The story begins.", "Then we make a decision.",
                          "Next we find the exit."])

    def test_preserve_legitimate_shared_line_without_witness(self):
        rows = [("First speaker.\nLet me explain.", .98)]*16
        rows += [("First speaker.\nCan you stop?", .98)]*16
        rows += [("First speaker.\nWait a moment.", .98)]*16
        self.assertEqual(len(self.parse(rows)), 3)
        self.assertTrue(all(r["text"].startswith("First speaker.\n")
                            for r in self.parse(rows)))

    def test_do_not_merge_near_text_across_acquisition_gap(self):
        rows = [(0, "Something else.", .99), (.125, "Something else.", .99),
                (8, "Somethinq else.", .75), (16, "Something else.", .99),
                (16.125, "Something else.", .99)]
        self.assertEqual(len(cues(rows, 16.25, "en")), 3)


if __name__ == "__main__":
    unittest.main()
