"""Exact-output checks for the experimental reader path."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from lite.ocr import OCR, _REC, _ctc
from lite.reader4 import _PIXELS, _tensor, compact_cpu, recognize


class FakeModel:
    """Record exact preprocessing and return known CTC outputs."""

    def __init__(self, compact=False):
        self.batches = []
        self.compact = compact

    def run(self, _, inputs):
        x = inputs["input"]
        self.batches.append(x.copy())
        n = len(x)
        probs = np.tile(
            np.array([[0.2, 0.7, 0.1], [0.2, 0.4, 0.4],
                      [0.8, 0.1, 0.1], [0.2, 0.1, 0.7]], np.float32),
            (n, 1, 1),
        )
        if self.compact:
            indices = probs.argmax(axis=2)
            return [indices, np.take_along_axis(probs, indices[..., None], axis=2)[..., 0]]
        return [probs]


def fake_ocr(model):
    return SimpleNamespace(
        fast=False, _pools={},
        _rec={_REC["en"]: (model, "input", 48, ["", "a", "b"])},
        batch_size=3,
        rec_max_width=1024,
    )


class Reader4Tests(unittest.TestCase):
    def test_lookup_is_exact_for_every_input_value(self):
        v = np.arange(256, dtype=np.uint8).reshape(16, 16)
        ref = v * np.float32(2 / 255) - np.float32(1)
        self.assertTrue(np.array_equal(ref, cv2.LUT(v, _PIXELS)))

    def test_direct_destination_with_padding_and_noncontiguous_crops(self):
        rng = np.random.default_rng(7)
        image = rng.integers(0, 256, (37, 109, 3), dtype=np.uint8)
        batch = [(0, image[:, ::2], 319), (1, image, 320), (2, image, 1)]
        expect = np.zeros((len(batch), 3, 48, 320), dtype=np.float32)
        for j, (_, line, width) in enumerate(batch):
            x = cv2.resize(line, (width, 48), interpolation=cv2.INTER_LINEAR)
            expect[j, :, :, :width] = x.transpose(2, 0, 1) * np.float32(2 / 255) - np.float32(1)
        self.assertTrue(np.array_equal(expect, _tensor(batch, 48, 320)))
        self.assertFalse(np.signbit(_tensor(batch, 48, 320)[0, :, :, -1]).any())

    def test_batching_and_output_match_baseline_for_both_output_formats(self):
        rng = np.random.default_rng(8)
        crops = [rng.integers(0, 256, (48, w, 3), dtype=np.uint8)
                 for w in [100, 400, 10, 307, 980, 400, 400, 1400]]
        crops[1:1] = [None, np.zeros((3, 3), dtype=np.uint8)]
        for compact in (False, True):
            old = FakeModel(compact)
            new = FakeModel(compact)
            expected = OCR.recognize(fake_ocr(old), crops, "en")
            actual = recognize(fake_ocr(new), iter(crops), "en")
            self.assertEqual(expected, actual)
            self.assertEqual(len(old.batches), len(new.batches))
            for a, b in zip(old.batches, new.batches):
                self.assertTrue(np.array_equal(a, b))
            self.assertEqual(actual[1:3], [("", 0.0), ("", 0.0)])
        with self.assertRaises(ValueError):
            recognize(fake_ocr(FakeModel()), crops, "unsupported")

    def test_compact_graph_ties_and_winners(self):
        try:
            import onnx
            import onnxruntime as ort
            from onnx import TensorProto, helper
        except ImportError:
            self.skipTest("optional onnx/onnxruntime not installed")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        inputs = np.array([[[1, 1, 0], [0, 1, 1], [0, 0, 3], [2, 0, 2]]], np.float32)
        labels = ["", "a", "b"]
        with tempfile.TemporaryDirectory() as directory:
            for opset in (7, 11, 13):
                path = Path(directory) / f"test{opset}.onnx"
                graph = helper.make_graph(
                    [helper.make_node("Softmax", ["x"], ["out"], axis=2)],
                    "recognizer",
                    [helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, None, 3])],
                    [helper.make_tensor_value_info("out", TensorProto.FLOAT, [None, None, 3])],
                )
                model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
                model.ir_version = 8
                onnx.save(model, path)
                source, nc = compact_cpu(path)
                if opset == 7:
                    self.assertEqual((source, nc), (str(path), None))
                    continue
                self.assertEqual(nc, 3)
                base = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
                small = ort.InferenceSession(source, opts, providers=["CPUExecutionProvider"])
                probs, = base.run(None, {"x": inputs})
                got_ids, got_probs = small.run(None, {"x": inputs})
                expected_ids = probs.argmax(2)
                self.assertTrue(np.array_equal(expected_ids, got_ids))
                self.assertTrue(np.array_equal(np.take_along_axis(probs, expected_ids[..., None], 2)[..., 0], got_probs))
                from lite.ocr import _decode
                self.assertEqual(_ctc(probs, labels), _decode(got_ids, got_probs, labels))

    @unittest.skipUnless(os.getenv("LITE_TEST_MODEL_DIR"), "No optional real models")
    def test_real_cpu_models_exact(self):
        ocr = OCR(Path(os.environ["LITE_TEST_MODEL_DIR"]), device="cpu", threads=2)
        crops = []
        rng = np.random.default_rng(11)
        for width in (160, 250, 500, 640, 1024, 320, 320):
            image = rng.integers(0, 256, (64, width, 3), dtype=np.uint8)
            cv2.putText(image, "Hello World", (5, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                        (255, 255, 255), 3, cv2.LINE_AA)
            crops.append(image)
        for lang in ("en", "ko"):
            self.assertEqual(ocr.recognize(crops, lang), recognize(ocr, crops, lang))


if __name__ == "__main__":
    unittest.main()
