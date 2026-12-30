import unittest
from lite.track import cues


class Stable(unittest.TestCase):
    def test_noise(self):
        texts=["Train 12:45","Train 1245","7\nTrain 1245","Train 1245","Train 12:45","Train 12:46","Train 12:46"]
        rows=cues([(i/8,s,.98) for i,s in enumerate(texts)],1,"en")
        self.assertEqual([r["text"] for r in rows],["Train 12:45","Train 12:46"])
