import unittest
import cv2
import numpy as np
from lite.video import refine
from lite.pipeline import stroke_mask,same_strokes


class FrameTests(unittest.TestCase):
    def test_change(self):
        def draw(text):
            image=np.full((64,780),32,np.uint8)
            cv2.putText(image,text,(5,49),cv2.FONT_HERSHEY_SIMPLEX,1.4,255,3)
            return stroke_mask(image)
        a=draw("Gate number 17")
        self.assertTrue(same_strokes(a,a))
        self.assertFalse(same_strokes(a,draw("Gate number 18")))

    def test_persistent_two_lines(self):
        samples=[[(150,390,750,430,.95),(220,435,600,475,.91)] for _ in range(12)]
        samples[1].append((220,305,600,345,.93))
        (_,top,_,bottom),_=refine(samples,(0,300,960,500),40,960,540)
        self.assertTrue(345<top<=390 and bottom>=475)
