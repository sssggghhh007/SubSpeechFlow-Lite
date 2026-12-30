import unittest
from lite.track import cues

class Flicker(unittest.TestCase):
    def test_single_glitch(self):
        a="A long subtitle"
        sample=[a]*4+["A long subtitIe"]+[a]*8
        self.assertEqual([r["text"] for r in cues([(i/8,t,.99) for i,t in enumerate(sample)],2,"en")],[a])

    def test_numeric_boundary(self):
        sample=["Gate number 7"]*8+["Gate number 8"]+["Gate number 7"]*8
        self.assertEqual(len(cues([(i/8,t,.99) for i,t in enumerate(sample)],3,"en")),3)
