import unittest
import numpy as np
from lite.reuse import LineCache
from lite.region import lines
from lite.video import refine


class Round2(unittest.TestCase):
    def test_slide_and_two_caption_rows(self):
        samples=[[(100,650,1750,702,.99),(150,900,1650,951,.96),(240,960,1550,1011,.96) ] for _ in range(20)]
        d={}
        box,h=refine(samples,(0,600,1920,735),52,1920,1080,
                     weights=[[.3,1,1]]*len(samples),diagnostics=d)
        self.assertTrue(box[1]>702 and box[3]>=1011)
        self.assertEqual(len(d["anchors"]),2)

    def test_two_rows_and_edge_label(self):
        result=lines([(2,6,103,29,.94),(164,8,465,30,.95),(205,32,438,54,.97)],
                     640,60,typical=22,anchors=[19,43])
        self.assertEqual(len(result),2)
        self.assertGreater(result[0][0],103)

    def test_cache(self):
        class Dummy:
            def recognize(self,images,lang):
                return [(lang+str(int(im.max())),.99) for im in images]
        d=Dummy()
        cache=LineCache()
        a=np.zeros((32,160,3),np.uint8)
        b=a.copy()
        b[15,80]=255
        rows=cache.recognize(d,[a,a,b],"en")
        self.assertEqual([r[0] for r in rows],["en0","en0","en255"])
        self.assertEqual(cache.hits,1)
        self.assertEqual(cache.recognize(d,[a],"de")[0][0],"de0")
