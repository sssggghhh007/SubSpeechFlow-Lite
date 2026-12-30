import unittest
from lite.region import locate,lines


class TestRegion(unittest.TestCase):
    def test_static_corner(self):
        frames=[[(5,20,180,55,.95),(180+i*13,542,890-i*12,582,.92)] for i in range(20)]
        l,t,r,b=locate(frames,1024,640)
        self.assertTrue(t>55 and t<542 and b>582 and l<180 and r>890)

    def test_two_rows(self):
        result=lines([(12,10,160,32,.94),(170,10,245,32,.94),(18,43,301,68,.9)],360,80)
        self.assertEqual(len(result),2)
        self.assertTrue(result[0][2]>=245 and result[0][3]<=result[1][1])

    def test_empty(self):
        self.assertEqual(lines([],640,80),[])
        self.assertEqual(locate([[]],640,360),(0,216,640,360))

    def test_small_credit(self):
        self.assertEqual(len(lines([(330,31,630,51,.95),(322,60,635,100,.98)],960,130)),1)
