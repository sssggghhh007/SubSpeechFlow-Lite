"""Standalone ONNX detector and multilingual CTC recognition for Lite."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np


_DET = "PP-OCRv6_medium_det_onnx"
_REC = {
    "zh-Hans": "PP-OCRv6_medium_rec_onnx",
    "zh-Hant": "PP-OCRv6_medium_rec_onnx",
    "en": "PP-OCRv6_medium_rec_onnx",
    "de": "PP-OCRv6_medium_rec_onnx",
    "ko": "korean_PP-OCRv5_mobile_rec_onnx",
}
_DET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_DET_SCALE = np.float32(1.0 / 255.0) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
_DET_BIAS = -_DET_MEAN / np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _model_files(model_dir, stem):
    flat = model_dir / stem
    if flat.with_suffix(".onnx").is_file():
        return flat.with_suffix(".onnx"), flat.with_suffix(".yml")
    nested = model_dir / stem.removesuffix("_onnx")
    path = nested / "inference.onnx"
    if path.is_file():
        return path, nested / "inference.yml"
    raise FileNotFoundError(f"No ONNX model for {stem} in {model_dir}")


def _valid_image(image):
    return (
        isinstance(image, np.ndarray) and image.dtype == np.uint8
        and image.ndim == 3 and image.shape[2] == 3
        and image.shape[0] > 0 and image.shape[1] > 0
    )


def _multiple(n, unit):
    return max(unit, (int(n) + unit - 1) // unit * unit)


def _dictionary(config_path, n_classes):
    import yaml

    post = yaml.safe_load(config_path.read_text(encoding="utf-8"))["PostProcess"]
    chars = post["character_dict"]
    if not isinstance(chars, list) or any(not isinstance(c, str) or not c for c in chars):
        raise ValueError(f"Invalid recognition character_dict in {config_path}")
    chars = ["", *chars]
    if n_classes == len(chars) + 1 and " " not in chars:
        chars.append(" ")
    if n_classes != len(chars):
        raise ValueError(f"{config_path.name}: {len(chars)} classes, ONNX outputs {n_classes}")
    return chars


def _ctc(probabilities, labels):
    """Greedy collapse of a [N, time, class] softmax (blank at index 0)."""
    if probabilities.ndim != 3 or probabilities.shape[-1] != len(labels):
        raise ValueError(f"Unexpected CTC output shape: {probabilities.shape}")
    indices = probabilities.argmax(axis=2)
    winners = np.take_along_axis(probabilities, indices[..., None], axis=2)[..., 0]
    return _decode(indices,winners,labels)


def _decode(indices,winners,labels):
    use = indices != 0
    use[:, 1:] &= indices[:, 1:] != indices[:, :-1]
    out = []
    for row, scores, keep in zip(indices, winners, use):
        text = "".join(labels[i] for i in row[keep]).strip()
        score = float(scores[keep].mean()) if text else 0.0
        out.append((text, score))
    return out


def _compact(path):
    """Return only winning character and score, without modifying the weights on disk."""
    import onnx
    from onnx import helper, TensorProto
    m=onnx.load(str(path))
    out,=m.graph.output
    nc=out.type.tensor_type.shape.dim[-1].dim_value
    if not nc or not 7<=m.opset_import[0].version<18:
        return str(path),None
    m.graph.node.extend([
        helper.make_node("ArgMax",[out.name],["lite_ids"],axis=2,keepdims=0),
        helper.make_node("ReduceMax",[out.name],["lite_prob"],axes=[2],keepdims=0)])
    del m.graph.output[:]
    for name,dtype in [("lite_ids",TensorProto.INT64),("lite_prob",TensorProto.FLOAT)]:
        m.graph.output.append(helper.make_tensor_value_info(name,dtype,[None,None]))
    onnx.checker.check_model(m)
    return m.SerializeToString(),nc


def _db_boxes(prob, image_size, threshold=0.20, box_threshold=0.45):
    """Find, score and expand text contours; map to original BGR coordinates."""
    h, w = image_size
    ph, pw = prob.shape
    sx, sy = w / pw, h / ph
    contours, _ = cv2.findContours(
        (prob >= threshold).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    boxes = []
    # Cap work in visually busy regions without preferring one frame edge.
    if len(contours) > 1000:
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:1000]
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw < 3 or bh < 3 or bw * sx < 4 or bh * sy < 4:
            continue
        mask = np.zeros((bh, bw), np.uint8)
        mask_xy = contour - np.array([x, y], dtype=contour.dtype)
        cv2.drawContours(mask, [mask_xy], 0, 1, thickness=-1)
        score = cv2.mean(prob[y:y + bh, x:x + bw], mask=mask)[0]
        if score < box_threshold:
            continue
        # DB-style expansion. Cap vertical padding to limit bleed between rows.
        pad = 1.4 * cv2.contourArea(contour) / max(1.0, cv2.arcLength(contour, True))
        dx = min(pad, bw * 0.25)
        dy = min(pad, bh * 0.5)
        left = max(0, math.floor((x - dx) * sx))
        right = min(w, math.ceil((x + bw + dx) * sx))
        top = max(0, math.floor((y - dy) * sy))
        bottom = min(h, math.ceil((y + bh + dy) * sy))
        if right > left and bottom > top:
            boxes.append((left, top, right, bottom, float(score)))
    return sorted(boxes, key=lambda box: ((box[1] + box[3]) / 2, box[0]))


class OCR:
    """Own long-lived ORT sessions. BGR inputs are uint8; coordinates exclusive."""

    def __init__(
        self, model_dir, device="cpu", *, batch_size=8, threads=4,
        det_max_side=1536, det_threshold=0.20, box_threshold=0.45,
        rec_max_width=2048, cpu_reader=False, fast=False,
    ):
        import onnxruntime as ort

        model_dir = Path(model_dir)
        if device not in {"cpu", "cuda", "auto"}:
            raise ValueError(f"Unsupported device: {device!r}")
        if batch_size < 1 or threads < 1 or det_max_side < 32 or rec_max_width < 320:
            raise ValueError("Invalid OCR batch, thread or size limit")
        if not 0 < det_threshold < 1 or not 0 < box_threshold < 1:
            raise ValueError("Detection thresholds must lie between 0 and 1")
        available = ort.get_available_providers()
        cuda = "CUDAExecutionProvider"
        cpu = "CPUExecutionProvider"
        want_cuda = device in {"cuda", "auto"} and cuda in available
        if device == "cuda" and not want_cuda:
            raise RuntimeError(f"CUDA provider unavailable: {available}")
        if want_cuda and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(threads)
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning","0")
        # Converted Paddle graphs can have many harmless unused-initializer warnings.
        opts.log_severity_level = 3
        self.device = "cpu"
        self.providers = {}
        self.fast = bool(fast)
        self._pools = {}

        def session(stem):
            path, _ = _model_files(model_dir, stem)
            source,nc=str(path),None
            use_gpu=want_cuda and not (cpu_reader and stem!=_DET)
            if fast and stem == _REC["ko"]:
                use_gpu = False
            if use_gpu and stem!=_DET:
                try:
                    source,nc=_compact(path)
                except ImportError:
                    if fast:
                        use_gpu = False
            providers = [(cuda, {"cudnn_conv_algo_search": "HEURISTIC"}), cpu] if use_gpu else [cpu]
            model = ort.InferenceSession(source, sess_options=opts, providers=providers)
            active = model.get_providers()
            if device == "cuda" and use_gpu and cuda not in active:
                raise RuntimeError(f"{path.name} failed to start CUDA; active providers: {active}")
            if device == "cuda":
                model.disable_fallback()
            self.providers[stem] = active
            if fast and use_gpu and cuda in active and stem!=_DET and nc:
                from .shapes import ShapePool
                def make_session():
                    new = ort.InferenceSession(source, sess_options=opts, providers=providers)
                    if cuda not in new.get_providers():
                        raise RuntimeError("CUDA session unavailable")
                    new.disable_fallback()
                    return new
                self._pools[stem] = ShapePool(model, make_session)
            return model,nc

        self._det,_ = session(_DET)
        self._det_input = self._det.get_inputs()[0].name
        self._rec = {}
        for stem in sorted(set(_REC.values())):
            model,nc = session(stem)
            info = model.get_inputs()[0]
            _, config = _model_files(model_dir, stem)
            labels = _dictionary(config, nc or model.get_outputs()[0].shape[-1])
            self._rec[stem] = model, info.name, int(info.shape[2]), labels
        if all(cuda in p for p in self.providers.values()):
            self.device = "cuda"
        elif any(cuda in p for p in self.providers.values()):
            self.device = "mixed"
        self.batch_size = int(batch_size)
        self.det_max_side = int(det_max_side) // 32 * 32
        self.det_threshold = float(det_threshold)
        self.box_threshold = float(box_threshold)
        self.rec_max_width = int(rec_max_width) // 32 * 32

    def detect(self, bgr):
        return self.detect_many([bgr])[0]

    def _prepare(self,bgr):
        if not _valid_image(bgr) and not (isinstance(bgr,np.ndarray) and bgr.ndim==2 and bgr.size and bgr.dtype==np.uint8):
            raise ValueError("detect expects a nonempty uint8 BGR image")
        h, w = bgr.shape[:2]
        scale = min(1.0, self.det_max_side / max(h, w))
        dh, dw = (_multiple(round(v * scale), 32) for v in (h, w))
        if bgr.ndim==2:
            gray=cv2.resize(bgr,(dw,dh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
            image=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
        elif (dh, dw) == (h, w):
            image = bgr
        else:
            interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
            image = cv2.resize(bgr, (dw, dh), interpolation=interpolation)
        image = image.astype(np.float32) * _DET_SCALE + _DET_BIAS
        return image.transpose(2, 0, 1)

    def detect_many(self, frames):
        """Same-size video strips, with bounded CUDA batches and static-model fallback."""
        result=[]
        batch=4 if self.device!="cpu" and not isinstance(self._det.get_inputs()[0].shape[0],int) else 1
        for offset in range(0,len(frames),batch):
            items=frames[offset:offset+batch]
            nchw=np.ascontiguousarray(np.stack([self._prepare(im) for im in items]))
            if self.fast and len(items)<batch:
                nchw=np.concatenate([nchw,np.repeat(nchw[-1:],batch-len(items),axis=0)])
            probs=self._det.run(None,{self._det_input:nchw})[0]
            if len(probs)!=len(nchw):
                raise RuntimeError("Detector batch dimension mismatch")
            probs=probs[:len(items)]
            for p,im in zip(probs,items):
                result.append(_db_boxes(p[0],im.shape[:2],self.det_threshold,self.box_threshold))
        return result

    def recognize(self, crops, lang):
        """Batch similarly-sized line crops without changing caller order."""
        if lang not in _REC:
            raise ValueError(f"Unsupported language {lang!r}; choose from {', '.join(_REC)}")
        model, input_name, height, labels = self._rec[_REC[lang]]
        pool = self._pools.get(_REC[lang])
        crops = list(crops)
        out = [("", 0.0)] * len(crops)
        by_width = {}
        for i, image in enumerate(crops):
            if _valid_image(image):
                width = min(self.rec_max_width, max(1, math.ceil(height * image.shape[1] / image.shape[0])))
                bucket = min(self.rec_max_width, max(320, _multiple(width, 64)))
                by_width.setdefault(bucket, []).append((i, image, width))
        for bucket, group in by_width.items():
            # Cap very wide batches, whose softmax tensor includes the entire dictionary.
            step = min(4 if pool else self.batch_size, max(1, 4096 // bucket))
            for begin in range(0, len(group), step):
                batch = group[begin:begin + step]
                if self.fast:
                    from .reader4 import _tensor
                    tensor = _tensor(batch,height,bucket)
                else:
                    tensor = np.zeros((len(batch), 3, height, bucket), dtype=np.float32)
                    for j, (_, line, width) in enumerate(batch):
                        resized = cv2.resize(line, (width, height), interpolation=cv2.INTER_LINEAR)
                        tensor[j, :, :, :width] = resized.transpose(2, 0, 1) * np.float32(2 / 255) - np.float32(1)
                outputs = pool.run(input_name,tensor,step) if pool else model.run(None, {input_name: tensor})
                decoded=_ctc(outputs[0],labels) if len(outputs)==1 else _decode(*outputs,labels)
                for (i, _, _), result in zip(batch, decoded):
                    out[i] = result
        return out
