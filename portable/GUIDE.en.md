# SubSpeechFlow Lite portable guide

[English home](../README.en.md) · [中文指南](GUIDE.md) · [Release v1.0.0](https://github.com/sssggghhh007/SubSpeechFlow-Lite/releases/tag/v1.0.0)

## CPU: zero configuration

Extract the complete asset and run the platform launcher from the extracted directory:

```bash
./start.sh --check
./start.sh --lang zh-Hans "/data/episode 01.mp4"
```

On Windows, use `start.cmd` (or drag a video onto it):

```powershell
.\start.cmd --check
.\start.cmd --lang zh-Hans "D:\Videos\episode 01.mp4"
```

The archive includes a standalone Python runtime, PyAV, OpenCV, ONNX Runtime and the pinned OCR models. It does not need pip, system Python, external FFmpeg or network access for CPU inference. It writes an SRT next to the input unless `--format jsonl` or `--out-dir` is supplied.

## NVIDIA GPU: isolated x64 overlay

Run `nvidia-smi` first. Windows and Linux x86_64 need a CUDA 12.x-capable NVIDIA driver; R570 or newer is recommended. The first GPU run downloads a pinned, hashed overlay from PyPI:

- Windows x64: about 2.12 GB
- Linux x86_64: about 2.00 GB
- Temporary/cache space: at least 9 GiB
- Components: `onnxruntime-gpu 1.23.2`, `onnx 1.18.0`, CUDA 12.8 runtime wheels and cuDNN 9.10.2.21

The overlay is stored under a private per-user cache (`~/.cache/subspeechflow-lite` on Linux). Set `LITE_CACHE` before launching if another private writable disk is preferred. Downloads are SHA-256 checked and successful files are reused after an interruption. The CPU archive is never modified.

Windows:

```powershell
.\gpu.cmd --check
.\gpu.cmd --lang zh-Hans "D:\Videos\episode 01.mp4"
```

Linux x86_64:

```bash
./gpu.sh --check
./gpu.sh --lang en --format jsonl --out-dir ./out "/data/lesson 1.mp4"
```

## ARM64 and DGX Spark

The ARM64 archive has a complete CPU path. It does not install the x86_64 GPU overlay. To use an existing ARM64 CUDA environment, provide its Python interpreter:

```bash
export LITE_GPU_PYTHON=/opt/venvs/ocr/bin/python
./gpu.sh --check
./gpu.sh --lang zh-Hans "/data/video.mp4"
```

The external environment must already provide CUDA-enabled ONNX Runtime, ONNX, NumPy, OpenCV, PyYAML and PyAV. If it is not ready, use `./start.sh`; this is the supported fallback.

## Verify that OCR really uses CUDA

`--check` performs model verification, a detector pass and a recognizer pass. A successful x64 GPU check prints `CUDAExecutionProvider` for the detector and the common-language recognizer, then ends with `OK`:

```text
SubSpeechFlow Lite | CUDA | Fast
PP-OCRv6_medium_det_onnx: CUDAExecutionProvider
PP-OCRv6_medium_rec_onnx: CUDAExecutionProvider
korean_PP-OCRv5_mobile_rec_onnx: CPUExecutionProvider
OK | Hello World | 1.000 | PyAV ... | ORT 1.23.2
```

Korean recognition is deliberately CPU in fast mode. A provider line is more reliable than GPU utilization alone for this short self-test. GPU initialization errors stop the process; there is no silent CPU fallback. Use the CPU launcher explicitly if desired.

OCR and decoding are independent. The default decoder is PyAV software decoding. To try NVDEC, provide an FFmpeg build with the relevant CUDA decoder:

```bash
./gpu.sh --lang zh-Hans --ffmpeg /usr/local/bin/ffmpeg input.mp4
```

`decoder: av` only describes the video decoder. It does not override the ONNX provider lines.

## Options

- `--lang`: `zh-Hans`, `zh-Hant`, `en`, `de`, `ko`.
- `--format srt|jsonl`: timestamps are seconds; JSONL is one object per line.
- `--roi LEFT TOP RIGHT BOTTOM`: original pixel coordinates for a manual subtitle band.
- `--standard`: reduce the fast shape-session cache on memory-constrained GPUs.
- `--no-cleanup`: retain short fragments for debugging.
- `--out-dir DIR`: write outputs somewhere other than the video directory.

Use `--help` to see all options. Do not run two processes writing the same output name; the launcher avoids overwriting by adding numeric suffixes.

## Common failures

- **Extract error / missing Python:** extract the entire archive; do not run scripts inside the ZIP.
- **Missing `MSVCP140.dll`:** install the official Microsoft VC++ x64 runtime.
- **CUDA provider unavailable:** run `nvidia-smi`, check the driver, rerun `--check`, or use the CPU launcher.
- **Not enough disk space:** set `LITE_CACHE` to a private disk with at least 9 GiB free, then rerun.
- **GPU memory pressure:** add `--standard`, use a smaller `--roi`, or fall back to CPU.
- **No subtitles found:** inspect a sample frame and try `--roi`; logos and nameplates can confuse automatic localization.

Third-party runtime wheels and OCR models retain their upstream licenses. See `MODEL-LICENSE.txt`, `assets.json` and `gpu.json`.
