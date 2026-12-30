"""Model-free preprocessing and optional model-backed smoke tests."""

import os
import unittest
from pathlib import Path

import numpy as np

from lite.ocr import OCR, _ctc, _db_boxes, _model_files


class TestOCR(unittest.TestCase):
    def test_ctc_collapse_repeats_across_blanks(self):
        labels = ["", "h", "i", " "]
        indices = [[1, 1, 0, 1, 2, 2, 3, 2], [0] * 8]
        probs = np.eye(4, dtype=np.float32)[indices]
        self.assertEqual(_ctc(probs, labels), [("hhi i", 1.0), ("", 0.0)])

    def test_boxes_scaled_and_clipped(self):
        prob = np.zeros((32, 64), dtype=np.float32)
        prob[0:7, 8:38] = 0.9
        prob[21:27, 22:60] = 0.8
        prob[10:16, 8:18] = 0.25
        boxes = _db_boxes(prob, (64, 128))
        self.assertEqual(len(boxes), 2)
        self.assertEqual(boxes[0][1], 0)
        self.assertGreaterEqual(boxes[1][2], 120)
        self.assertTrue(all(b[0] >= 0 and b[2] <= 128 and b[3] <= 64 for b in boxes))

    @unittest.skipUnless(os.getenv("LITE_TEST_MODEL_DIR"), "No optional real models")
    def test_real_model_single_and_batched(self):
        import cv2
        root = Path(os.environ["LITE_TEST_MODEL_DIR"])
        _model_files(root, "PP-OCRv6_medium_rec_onnx")
        model = OCR(root, device="cpu")
        image = np.zeros((64, 400, 3), dtype=np.uint8)
        cv2.putText(image, "Hello World", (6, 46), cv2.FONT_HERSHEY_SIMPLEX,
                    1.4, (255, 255, 255), 3, cv2.LINE_AA)
        boxes = model.detect(image)
        self.assertTrue(boxes)
        one, = model.recognize([image], "en")
        batched = model.recognize([image, None, image], "en")
        self.assertEqual(one[0].casefold().replace(" ", ""), "helloworld")
        self.assertEqual([x[0] for x in batched], [one[0], "", one[0]])
        self.assertGreater(one[1], 0.7)


if __name__ == "__main__":
    unittest.main()
