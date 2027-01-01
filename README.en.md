# SubSpeechFlow Lite

Offline extraction of burned-in subtitles from video. Lite reads visible text and exports timestamped SRT or JSONL; it does not transcribe speech, translate, or require a server. It is intended for videos whose subtitle band is mostly stable, such as films, interviews and lessons.

[中文说明](README.md) · [Portable GPU guide](portable/GUIDE.en.md) · [v1.0.0 release](https://github.com/sssggghhh007/SubSpeechFlow-Lite/releases/tag/v1.0.0)

## One-click installation

Download the matching asset from [v1.0.0](https://github.com/sssggghhh007/SubSpeechFlow-Lite/releases/tag/v1.0.0), not GitHub's **Source code** archive. The source archive does not contain the portable Python runtime, OCR models or video wheels.

| Platform | CPU entry | NVIDIA GPU entry |
|---|---|---|
| Windows 10/11 x64 | Extract the ZIP, then drag a video onto `start.cmd` | Drag onto `gpu.cmd`, or run `gpu.cmd --check` first |
| Linux x86_64 | Extract the tarball and run `./start.sh` | Run `./gpu.sh --check`, then `./gpu.sh --lang zh-Hans input.mp4` |
| Linux aarch64 / DGX Spark | Extract the ARM64 tarball and run `./start.sh` | Use an existing CUDA Python environment with `LITE_GPU_PYTHON`; see below |

Always extract the complete archive. Keep it in a short, writable path on Windows, for example `D:\Lite`. The CPU package is offline after extraction: it includes Python, PyAV, OpenCV, ONNX Runtime and the three OCR model sets. It does not need `pip`, a system Python or external FFmpeg. Output defaults to an SRT next to the input; an existing name is never overwritten (`.1`, `.2`, ... are added).

### Windows

```powershell
cd D:\Lite\SubSpeechFlow-Lite-windows-x64
.\start.cmd --check
.\start.cmd --lang zh-Hans "D:\Videos\episode 01.mp4"
```

You can also drag a video onto `start.cmd` and choose a language interactively. For GPU:

```powershell
nvidia-smi
.\gpu.cmd --check
.\gpu.cmd --lang zh-Hans "D:\Videos\episode 01.mp4"
```

### Linux x86_64

```bash
tar -xzf SubSpeechFlow-Lite-linux-x64.tar.gz
cd SubSpeechFlow-Lite-linux-x64
./start.sh --check
./start.sh --lang zh-Hans "/data/episode 01.mp4"
```

GPU mode:

```bash
nvidia-smi
./gpu.sh --check
./gpu.sh --lang en --format jsonl --out-dir ./out "/data/lesson 1.mp4"
```

The tested portable userspace targets Ubuntu 22.04/24.04 with glibc >= 2.28. Alpine/musl is not supported by these archives.

### Linux ARM64 / DGX Spark

The ARM64 archive always has a working CPU path. Its `gpu.sh` does not install an x86_64 CUDA overlay. If you already have a compatible ARM64 Python environment with CUDA-enabled ONNX Runtime, ONNX, NumPy, OpenCV, PyYAML and PyAV, point the launcher at that interpreter:

```bash
export LITE_GPU_PYTHON=/opt/venvs/ocr/bin/python
./gpu.sh --check
./gpu.sh --lang zh-Hans "/data/episode 01.mp4"
```

If that environment is unavailable, use `./start.sh`; no files in the portable CPU environment are modified.

## NVIDIA GPU details

The x64 GPU entry is isolated from the CPU package. It checks the NVIDIA driver, downloads pinned wheels from `files.pythonhosted.org`, verifies every SHA-256, and places them in a per-user cache. It does not install into system Python and does not overwrite the CPU runtime.

- Required driver capability: CUDA 12.x; R570 or newer is recommended.
- First x64 install: about **2.12 GB on Windows** or **2.00 GB on Linux**, with at least **9 GiB** free for downloads and unpacking.
- Cache: `~/.cache/subspeechflow-lite` on Linux or the corresponding user cache directory on Windows. Set `LITE_CACHE` to another private writable directory if needed.
- Interrupted downloads can be retried; verified wheels are reused. Do not use a shared world-writable cache.
- Current pinned GPU stack: ONNX Runtime GPU 1.23.2, ONNX 1.18.0, CUDA 12.8 runtime components and cuDNN 9.10.2.21.

`--check` runs a real detector and recognizer self-test. A successful GPU check must print:

```text
PP-OCRv6_medium_det_onnx: CUDAExecutionProvider
PP-OCRv6_medium_rec_onnx: CUDAExecutionProvider
korean_PP-OCRv5_mobile_rec_onnx: CPUExecutionProvider
OK | Hello World | ...
```

Korean recognition intentionally remains on CPU in fast mode; detection and the other languages can still use CUDA. If CUDA setup fails, the launcher stops with an error rather than silently falling back. Run `start.cmd` or `start.sh` for an explicit CPU fallback.

OCR GPU inference and video hardware decoding are separate. The portable launcher uses PyAV software decoding by default. Pass a CUDA-enabled FFmpeg with `--ffmpeg` only when you want to try NVDEC for a supported codec:

```bash
./gpu.sh --lang zh-Hans --ffmpeg /usr/local/bin/ffmpeg input.mp4
```

An output diagnostic of `decoder: av` means software video decoding; it does **not** mean OCR ran on CPU. Inspect the provider lines from `--check` to verify OCR placement.

## CLI and output

```bash
./start.sh --lang zh-Hans --format srt input.mp4
./start.sh --lang en --format jsonl --out-dir ./out input.mp4
./start.sh --lang zh-Hans --roi 0 800 1920 1060 input.mp4
./start.sh --lang zh-Hans --no-cleanup input.mp4
```

Languages are `zh-Hans`, `zh-Hant`, `en`, `de` and `ko`; choose one per invocation. `--roi LEFT TOP RIGHT BOTTOM` uses original pixel coordinates and is useful when automatic subtitle-band detection is confused by a logo or a lower-third. `--standard` reduces the fast shape-session cache and can help on low-memory GPUs. `--no-cleanup` keeps short fragments for debugging.

JSONL rows use seconds from the first video frame:

```json
{"start":2.25,"end":4.50,"text":"Are we still on time?\nThe car has not left."}
```

For source development instead of a portable archive, use Python 3.10+ in an isolated environment:

```bash
python -m pip install -r requirements.txt
python -m lite --help
python -m unittest discover -s tests
```

The source CLI requires you to provide the model directory. The portable archive is the recommended one-click path.

## How the pipeline works

1. Locate a stable subtitle band from samples, separating persistent logos from changing dialogue.
2. Sample frames on the original presentation clock and reuse unchanged regions where safe.
3. Detect text, group boxes into lines and recognize with PP-OCRv6; Korean uses the dedicated PP-OCRv5 recognizer.
4. Track readings over time and estimate appearance/disappearance boundaries.
5. Clean short fragments, repeated background text and implausible transitions without another OCR pass.

`--fast` enables frame reuse, batched recognition and shape-session caching. It improves throughput on the tested benchmark but is still an opt-in switch in the source CLI.

## Benchmark snapshot

On the public [SubSpeechBench 2.0](https://github.com/sssggghhh007/SubSpeechBench), Lite's fast configuration processed all 29 videos successfully: exact-cue accuracy **96.07%**, character precision **92.00%**, character recall **97.55%**, timestamp-both-within-100-ms **90.67%**, joint text-and-time accuracy **88.97%**, and **10.03x** real-time speed. The benchmark contains 8,442 cues across five displayed-language groups. These are one measured configuration on that benchmark, not a guarantee for every source.

## Limitations and troubleshooting

- The target is mostly fixed-position burned-in subtitles. Moving, rotating or per-character animated captions are outside this Lite scope.
- Background signs and nameplates near the dialogue band can produce extra cues; use `--roi` or inspect a two-line sample.
- Two identical spoken/displayed sentences with no visible transition can be merged. The visual stream alone cannot guarantee speech onset/offset; use the Audio Hour track or manual listening when exact speech cuts matter.
- English and Korean each have only two benchmark videos; German is concentrated in one series. Do not generalize the per-language table without more data.
- If Windows reports `MSVCP140` or another DLL missing, install the official [Microsoft VC++ x64 runtime](https://aka.ms/vs/17/release/vc_redist.x64.exe). Windows N may need the Media Feature Pack.
- If a GPU download is interrupted, rerun the same command. Do not place untrusted wheels in the cache. Run as a normal user.

## Licenses

This repository's code and original documentation are Apache-2.0. Portable dependencies, OCR models and runtime wheels retain their upstream licenses; see `portable/MODEL-LICENSE.txt`, `portable/assets.json` and `portable/gpu.json`.
