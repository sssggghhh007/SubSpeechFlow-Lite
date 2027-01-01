# SubSpeechFlow Lite · 便携版

[English portable guide](GUIDE.en.md) · [English home](../README.en.md)

## 提取第一条字幕

完整解压。Windows 10/11 x64 用短路径（例如 D:\Lite），将一个视频拖到 **start.cmd**，按提示选语言，直接回车为简中。也可双击后输入视频路径。Linux 请按 uname -m 选择 x86_64 → linux-x64、aarch64 → linux-arm64；推荐 Ubuntu 22.04/24.04，需 glibc ≥ 2.28、libstdc++，不适用于 Alpine。解压后在包目录运行：

~~~sh
./start.sh
./start.sh --lang zh-Hans "/data/第 1 集.mp4"
~~~

CPU 包含独立 Python、PyAV、OpenCV、ONNX Runtime 和三套 OCR 模型，无须 pip、外置 FFmpeg 或联网。硬字幕指视频画面里能看到的文字，不做语音转写。默认按原视频名称生成同目录 SRT，已有文件自动加 .1、.2。多文件一起传入时共用模型。目录无写权限时用 --out-dir。

## NVIDIA GPU：单独入口

**先运行 nvidia-smi**，确认可以看到显卡。Windows/Linux x64 需支持 CUDA 12.8 的 NVIDIA 驱动，建议 R570 或更新，实际兼容性还取决于显卡。无需改系统 Python。首次运行 gpu 入口需要联网，从 PyPI 文件站安装固定版本的 GPU 组件（CUDA 12.8、cuDNN 9.10.2、onnxruntime-gpu 1.23.2、onnx 1.18.0），会校验哈希。Windows 约 2.12 GB，Linux x64 约 2.00 GB；缓存盘至少预留 9 GiB。后续复用个人目录 .cache/subspeechflow-lite；可设置 LITE_CACHE 指向其他个人可写目录。CPU 入口不加载此扩展。

首次安装会并行下载，成功校验的文件留在缓存目录的 downloads 下；网络中断后重新运行即可复用。出现 OK 后，如需节约空间，可以只清理 downloads，保留带 READY 的运行目录。不要把 LITE_CACHE 放在公共可写目录。GPU 入口和 CPU 入口互不覆盖。

**Windows x64**：可直接拖到 gpu.cmd。推荐先在解压目录打开 PowerShell：

~~~powershell
.\gpu.cmd --check
.\gpu.cmd --lang zh-Hans "D:\视频\第 1 集.mp4"
~~~

**Linux x64**：

~~~sh
./gpu.sh --check
./gpu.sh --lang en --format jsonl --out-dir ./out "/data/lesson 1.mp4"
~~~

**Linux ARM64 / DGX Spark**：CPU 包直接运行。此架构不使用 x64 GPU 扩展。若已有适配本机驱动的 Python 环境（含 CUDA 版 onnxruntime、onnx、numpy、cv2、yaml、av），指定其 Python 完整路径，保留该环境的库路径：

~~~sh
export LITE_GPU_PYTHON=/path/to/your/env/bin/python
./gpu.sh --check
./gpu.sh --lang zh-Hans "/data/video.mp4"
~~~

**如何确认加速**：--check 真的运行检测和识别。确认 PP-OCRv6_medium_det 和 PP-OCRv6_medium_rec 后面是 CUDAExecutionProvider，且最后出现 OK。默认 fast 模式韩语识别器用 CPU，检测仍用 GPU。启用 GPU 失败会报错；回到 start.cmd 或 ./start.sh 即可使用 CPU。显存不足可先试 --standard，关闭 fast 会话池。OCR 加速不等于硬解码：默认 PyAV 软解，只有另加 --ffmpeg /path/to/ffmpeg 且该 FFmpeg 和硬件支持对应视频编码时才尝试 NVDEC。输出 av 不代表 OCR 在用 CPU。

## 常用参数与排错

- --lang：zh-Hans 简中、zh-Hant 繁中、en 英语、de 德语、ko 韩语。
- --format srt 或 --format jsonl（时间单位秒）。--roi 0 800 1920 1060 手动指定原画面左上右下像素坐标。--help 显示全部参数。
- Windows 命令行批处理建议带 --lang。若报告 MSVCP140 或 DLL 缺失，安装[微软官方 VC++ x64 运行库](https://aka.ms/vs/17/release/vc_redist.x64.exe)，再运行 .\start.cmd --check。Windows N 版可能需媒体功能包。
- Linux 若丢失执行权限，使用 sh start.sh --check。GPU 下载失败可重新运行，勿将来源不明文件放入缓存。请勿用管理员权限运行。
- [CUDA 运行库兼容说明](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) · [NVIDIA 驱动兼容](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)

## 来源

[SubSpeechFlow Lite](https://github.com/sssggghhh007/SubSpeechFlow-Lite) · [Python 独立运行时](https://github.com/astral-sh/python-build-standalone) · [PyAV](https://pyav.org/) · [OpenCV](https://opencv.org/) · [ONNX Runtime](https://onnxruntime.ai/)。第三方发行文件保留上游许可与元数据。PaddlePaddle 的 PP-OCRv6_medium_det_onnx、PP-OCRv6_medium_rec_onnx、korean_PP-OCRv5_mobile_rec_onnx 使用未修改的 ONNX 和字典，见 MODEL-LICENSE.txt、assets.json 的仓库名、提交和哈希。依赖来源与固定哈希见 wheels.json / gpu.json。
