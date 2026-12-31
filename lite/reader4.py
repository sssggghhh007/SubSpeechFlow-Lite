"""Experimental exact-output recognition path.

Keep the original width buckets and batch boundaries: changing either can
change recognition scores. The lookup table exactly represents the original
float32 multiply and subtract for the 256 possible input pixel values.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .ocr import _REC, _ctc, _decode, _multiple, _valid_image


_PIXELS = np.arange(256, dtype=np.float32) * np.float32(2 / 255) - np.float32(1)


def _tensor(batch, height, bucket):
    tensor = np.zeros((len(batch), 3, height, bucket), dtype=np.float32)
    for j, (_, line, width) in enumerate(batch):
        resized = cv2.resize(line, (width, height), interpolation=cv2.INTER_LINEAR)
        # Write normalized planes directly, avoiding interleaved float32
        # temporaries and the subsequent channel transpose.
        for c, channel in enumerate(cv2.split(resized)):
            cv2.LUT(channel, _PIXELS, dst=tensor[j, c, :, :width])
    return tensor


def recognize(ocr, crops, lang):
    """Drop-in OCR.recognize implementation using the same sessions and batches."""
    if lang not in _REC:
        raise ValueError(f"Unsupported language {lang!r}; choose from {', '.join(_REC)}")
    model, input_name, height, labels = ocr._rec[_REC[lang]]
    crops = list(crops)
    out = [("", 0.0)] * len(crops)
    by_width = {}
    for i, image in enumerate(crops):
        if _valid_image(image):
            width = min(ocr.rec_max_width, max(1, math.ceil(height * image.shape[1] / image.shape[0])))
            bucket = min(ocr.rec_max_width, max(320, _multiple(width, 64)))
            by_width.setdefault(bucket, []).append((i, image, width))
    for bucket, group in by_width.items():
        step = min(ocr.batch_size, max(1, 4096 // bucket))
        for begin in range(0, len(group), step):
            batch = group[begin:begin + step]
            outputs = model.run(None, {input_name: _tensor(batch, height, bucket)})
            decoded = _ctc(outputs[0], labels) if len(outputs) == 1 else _decode(*outputs, labels)
            for (i, _, _), result in zip(batch, decoded):
                out[i] = result
    return out


def compact_cpu(path):
    """Opt-in compact recognizer graph; return unchanged path if unsupported.

    ArgMax scans the full softmax once; GatherElements reads only its winning
    entries. ArgMax preserves the first index on ties, as does numpy.argmax.
    Keep Softmax itself untouched, including its rounding. This intentionally
    supports only opsets with GatherElements rather than rewriting old graphs.
    Benchmark before selecting this path: ORT's CPU ArgMax kernel versus NumPy
    is runtime/platform-dependent.
    """
    import onnx
    from onnx import TensorProto, helper

    model = onnx.load(str(path))
    if len(model.graph.output) != 1:
        return str(path), None
    out = model.graph.output[0]
    tensor = out.type.tensor_type
    opset = next((i.version for i in model.opset_import if i.domain in ("", "ai.onnx")), 0)
    if (
        opset < 11 or len(tensor.shape.dim) != 3
        or tensor.elem_type != TensorProto.FLOAT
        or not tensor.shape.dim[-1].dim_value
    ):
        return str(path), None
    classes = tensor.shape.dim[-1].dim_value
    # Use a namespace guaranteed not to collide with original value names.
    names = {s for node in model.graph.node for s in (*node.input, *node.output)}
    names.update(s.name for s in (*model.graph.input, *model.graph.output, *model.graph.initializer))
    prefix = "lite_r4_"
    while any(s.startswith(prefix) for s in names):
        prefix += "_"
    column = prefix + "column"
    score = prefix + "score"
    ids = prefix + "ids"
    probs = prefix + "probs"
    graph = model.graph
    graph.node.extend([
        helper.make_node("ArgMax", [out.name], [column], axis=2, keepdims=1),
        helper.make_node("GatherElements", [out.name, column], [score], axis=2),
    ])
    for source, target in [(column, ids), (score, probs)]:
        if opset < 13:
            graph.node.append(helper.make_node("Squeeze", [source], [target], axes=[2]))
        else:
            axes = target + "_axes"
            graph.initializer.append(helper.make_tensor(axes, TensorProto.INT64, [1], [2]))
            graph.node.append(helper.make_node("Squeeze", [source, axes], [target]))
    del graph.output[:]
    graph.output.extend([
        helper.make_tensor_value_info(ids, TensorProto.INT64, [None, None]),
        helper.make_tensor_value_info(probs, TensorProto.FLOAT, [None, None]),
    ])
    onnx.checker.check_model(model)
    return model.SerializeToString(), classes
