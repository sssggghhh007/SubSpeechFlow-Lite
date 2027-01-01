# SubSpeechFlow Lite

**[English documentation](README.en.md)** · [Portable GPU guide](portable/GUIDE.en.md)

从视频画面中提取硬字幕，导出带时间戳的 SRT 或 JSONL。适合字幕位置相对固定的影视、访谈和课程视频。Lite 只读取画面，不做语音转写或翻译。已有独立字幕轨时，建议直接导出原轨。

Offline hard subtitle extraction for videos with a stable caption area. CPU and NVIDIA CUDA are supported. Portable builds include OCR models; the source checkout does not.

[快速开始](#快速开始) · [技术路线](#技术路线) · [评测结果](#评测结果) · [局限与排查](#局限与排查)

## 快速开始

### 便携包 · 不需要配置 Python

**下载 v1.0.0**：[Windows x64](https://github.com/sssggghhh007/SubSpeechFlow-Lite/releases/download/v1.0.0/SubSpeechFlow-Lite-windows-x64.zip) · [Linux x64](https://github.com/sssggghhh007/SubSpeechFlow-Lite/releases/download/v1.0.0/SubSpeechFlow-Lite-linux-x64.tar.gz) · [Linux ARM64 / DGX Spark](https://github.com/sssggghhh007/SubSpeechFlow-Lite/releases/download/v1.0.0/SubSpeechFlow-Lite-linux-arm64.tar.gz) · [发行说明与校验和](https://github.com/sssggghhh007/SubSpeechFlow-Lite/releases/tag/v1.0.0)

拿到便携包后请先**完整解压**。离线 CPU 版内置模型和解码库，默认输出同名 SRT，已有文件自动编号。GitHub 的 Source code 压缩包不含依赖，不能当作便携版使用。

| 平台 | CPU | NVIDIA GPU |
| --- | --- | --- |
| Windows x64 | 拖入视频到 `start.cmd` | 拖到 `gpu.cmd`；自检用 `.\gpu.cmd --check` |
| Linux x64 | `./start.sh --lang zh-Hans input.mp4` | `./gpu.sh --check` 后使用 `./gpu.sh --lang zh-Hans input.mp4` |
| Linux ARM64 | `./start.sh --lang zh-Hans input.mp4` | 指定已有 CUDA 环境，见指南 |

GPU 扩展仅 x64 提供自动安装，首次联网下载约 2 GB。默认 fast 模式的检测和通用识别应显示 `CUDAExecutionProvider`，韩语识别使用 CPU。视频解码独立配置。详见[GPU 启动与常见问题](portable/GUIDE.md)。

### 从源码运行

在仓库根目录使用 Python 3.10 或以上版本。建议使用独立虚拟环境，先用 CPU 跑通。

~~~bash
python -m pip install -r requirements.txt
python -m lite --help
~~~

需要 CUDA 时，在单独环境中把 requirements.txt 里的 onnxruntime 换成与平台、CUDA 和 cuDNN 兼容的 onnxruntime-gpu 构建，避免同时安装两个运行时。加速模式的 CUDA 识别需要安装 onnx。显式指定 --device cuda 时，缺少 CUDA 执行提供程序会报错；可改为 --device cpu。

### 准备模型

源码 CLI 不会自动下载模型。可用 Python 3.11+ 和 curl 运行 `python portable/build.py ../lite-cache ../lite-dist` 构建三套便携包，下载文件会按锁定的 SHA-256 校验。也可直接将下方命令的 `--models models` 换成 `--models ../lite-cache/models`。若自行准备 [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) 的 ONNX 导出和字典，即使只处理一种语言也需备齐以下文件。

~~~text
models/
├── PP-OCRv6_medium_det/
│   └── inference.onnx
├── PP-OCRv6_medium_rec/
│   ├── inference.onnx
│   └── inference.yml
└── korean_PP-OCRv5_mobile_rec/
    ├── inference.onnx
    └── inference.yml
~~~

检测模型应输出文本概率图，识别模型应输出逐时间步的 CTC 类别概率。每份识别配置中的 PostProcess.character_dict 必须与对应 ONNX 输出类别及顺序匹配。也支持同目录平铺，文件名为模型目录名加 _onnx.onnx 和 _onnx.yml。

### 提取字幕

~~~bash
python -m lite input.mp4 --models models --lang zh-Hans --device cpu --output out.srt
python -m pip install onnx
python -m lite input.mp4 --models models --lang en --device cuda --fast --ffmpeg ffmpeg --output out.jsonl
~~~

| 选项 | 用法 |
| --- | --- |
| --lang | zh-Hans 简体中文、zh-Hant 繁体中文、en 英语、de 德语、ko 韩语。每次选一种 |
| --fast | 可选，启用加速采样与识别。CUDA 环境建议安装 onnx，未安装时加速模式的识别器使用 CPU |
| --roi | 可选，按原始像素指定左、上、右、下边界，如 1920×1080 视频可试 0 800 1920 1060 |
| --ffmpeg | 可选，指定支持 NVDEC 的 FFmpeg 可执行文件；省略时使用 PyAV 软件解码 |
| --no-cleanup | 关闭最终片段清理，适合检查快闪文字、短对白和重复句 |
| --output | UTF-8 文件。扩展名 .srt 输出字幕，其余按 JSONL 写入。不覆盖已有文件 |

JSONL 每行一条字幕，时间单位为秒。下面是格式示例，不是评测原文。

~~~json
{"start":2.25,"end":4.5,"text":"— 还赶得上吗？\n— 车还没开。"}
~~~

## 技术路线

![视频画面 → 定位字幕区与采样 → 文字检测与识别 → 时序跟踪与清理 → 导出 SRT 或 JSONL](workflow.webp)

1. **先找字幕带。** [video.py](lite/video.py) 和 [region.py](lite/region.py) 在不同时间点检查下半屏，用文字框的高度、位置和多行共现估计区域。位置固定但字形反复变化的对白与长期不变的台标区别处理。手动框选可覆盖自动结果。
2. **按原帧时间采样。** 默认每秒取约 8 帧，保留实际显示时间。硬解读取亮度平面，首帧不可用时回退软解。[pipeline.py](lite/pipeline.py) 比较边缘及局部笔画变化，减少相似画面的重复检测，同时限制连续复用长度。
3. **文字检测与识别。** [ocr.py](lite/ocr.py) 通过 ONNX Runtime 检测文字，按几何关系组织各行，再批量识别并做 CTC 解码。韩语使用独立识别器。上一批识别与下一批检测可以重叠执行，结果按原时间顺序写回。
4. **将逐帧读数变成字幕。** [track.py](lite/track.py) 按时间聚合相邻读数，结合重复次数和置信度选择实际出现过的文字，用相邻采样点估计切换时间。比较时的归一化不直接替换导出的原文。
5. **清理碎片。** [cleanup.py](lite/cleanup.py) 依次检查连续近似读数、短时跳变、反复出现的背景字与异常阅读速度。数字变化、多行局部换句和短回答有单独保护。该步骤不再执行 OCR，可用 --no-cleanup 做对照。

### 加速模式

使用 `--fast` 时，[sampling4.py](lite/sampling4.py) 先检查字幕区域的像素是否完全一致，再按需计算图像特征。每组最多复用 6 个采样点，保留原始时间戳。[reuse4.py](lite/reuse4.py) 复用符合条件的行识别结果，[reader4.py](lite/reader4.py) 直接写入归一化后的输入张量。CUDA 识别按批次和输入形状复用推理会话，最多缓存 28 个形状。显存有限时可省略 `--fast`。

## 评测结果

### SubSpeechBench 2.0 全量对比

使用 [SubSpeechBench 2.0 原生硬字幕集](https://github.com/sssggghhh007/SubSpeechBench/blob/f0da96d4b38e13a8f1244eb875c14a4998752dd7/manifest.jsonl) 的全部 29 部视频，共 6 小时 8 分 59.7 秒、8,442 条参考字幕。Lite 与公开榜单逐片核对了视频 ID。各方案均在 NVIDIA DGX Spark 上分别运行，使用原始分辨率和音轨。

| 方案 | 产出视频 | 整条正确率 | 漏段率 | 字精确率 | 字召回率 | 时间命中率 | 联合准确率 | RTF | 实时倍速 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Lite · 加速模式** | 29/29 | 96.07% | 1.67% | 92.00% | 97.55% | 90.67% | 88.97% | 0.0997 | 10.03× |
| SubSpeechFlow + ASR | 29/29 | 90.77% | 3.00% | 92.74% | 97.10% | 94.04% | 88.34% | 0.3371 | 2.97× |
| SubSpeechFlow | 29/29 | 90.33% | 3.00% | 92.72% | 97.07% | 94.04% | 87.82% | 0.3130 | 3.20× |
| FlowOCR | 29/29 | 81.39% | 15.06% | 93.90% | 87.60% | 59.87% | 58.60% | 0.1009 | 9.91× |
| SubLift | 29/29 | 60.79% | 22.59% | 84.79% | 52.91% | 44.48% | 38.55% | 0.1199 | 8.34× |
| WeSubtitle GPU | 19/29 | 14.91% | 75.88% | 85.80% | 25.35% | 5.88% | 2.67% | — | — |

Lite 使用本仓库的 `--fast` 配置。其余五行取自 SubSpeechBench 的[质量统计](https://github.com/sssggghhh007/SubSpeechBench/blob/f0da96d4b38e13a8f1244eb875c14a4998752dd7/quality.csv)和[速度记录](https://github.com/sssggghhh007/SubSpeechBench/blob/f0da96d4b38e13a8f1244eb875c14a4998752dd7/speed.csv)。SubSpeechFlow 是本团队自研方案，分别列出启用和关闭 ASR 的结果。WeSubtitle GPU 有 10 部未产出，按空预测计分，不报告全量速度。

Lite 的整条正确率和联合准确率在这组对比中最高。FlowOCR 的字精确率更高，SubSpeechFlow 的时间命中率更高。Lite 与 FlowOCR 的净耗时相差约 27 秒，速度排名仅代表这次实测。

### Lite 输出统计

8,442 条参考字幕中，8,110 条整条正确，141 条漏段。另有 1,141 段输出未匹配参考。多行文字及换行均正确的比例保持在 1,005 / 1,063（94.54%）。

### 分语种整条正确率

| 方案 | 简体中文 | 繁体中文 | 英语 | 德语 | 韩语 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Lite · 加速模式** | 98.70% | 99.18% | 91.11% | 89.53% | 88.43% |
| SubSpeechFlow + ASR | 95.82% | 85.95% | 93.50% | 82.06% | 76.99% |
| SubSpeechFlow | 95.74% | 85.95% | 93.50% | 82.06% | 73.01% |
| FlowOCR | 90.48% | 33.73% | 89.91% | 81.59% | 85.30% |
| SubLift | 90.23% | 36.63% | 8.38% | 27.94% | 0.00% |
| WeSubtitle GPU | 0.00% | 90.12% | 0.00% | 24.77% | 0.00% |

### Lite 分语种明细

| 识别配置 | 视频数 | 参考条数 | 整条正确率 | 字精确率 | 字召回率 | 漏段率 | 时间命中率 | 联合准确率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 简体中文 | 8 | 4,854 | 98.70% | 97.56% | 99.65% | 0.84% | 91.11% | 90.90% |
| 繁体中文 | 4 | 1,103 | 99.18% | 98.47% | 99.39% | 0.63% | 99.36% | 99.18% |
| 英语 | 2 | 585 | 91.11% | 99.34% | 94.88% | 7.86% | 83.60% | 82.88% |
| 德语 | 13 | 1,070 | 89.53% | 81.20% | 97.17% | 2.15% | 91.05% | 85.27% |
| 韩语 | 2 | 830 | 88.43% | 91.49% | 97.20% | 2.89% | 80.77% | 75.30% |

[评分代码](https://github.com/sssggghhh007/SubSpeechBench/blob/f0da96d4b38e13a8f1244eb875c14a4998752dd7/score.py) 先按时间交并比 ≥ 0.5 做有序一对一匹配，再按基准规则统一简繁与异体、忽略空格和标点。整条正确率为匹配且规范化文本完全一致的条数除以参考条数，漏段率是未匹配的参考条数占比。字精确率和字召回率均以匹配片段中对齐正确的字符数为分子，分母分别为全部有效输出字符数和参考字符数。额外输出会降低字精确率。时间命中要求起止误差均不超过 100 毫秒，联合准确率还要求文字完全正确，两项仅统计 6,698 条计时标注。

### 速度与复测

RTF 为净处理时间除以视频总时长，实时倍速为其倒数。各方案扣除已记录的模型加载时间，具体计时见[评测报告](https://github.com/sssggghhh007/SubSpeechBench/blob/f0da96d4b38e13a8f1244eb875c14a4998752dd7/REPORT.md#5-环境与计时)。

Lite 上一轮使用 CUDA 检测和 CPU 识别，净耗时 1 小时 58 分 29 秒（3.11×），整条正确率 96.06%。本轮启用 `--fast` 并调整识别设备，净耗时缩短 69.0%。两轮均启用最终清理。

Lite 加速模式首次加载耗时 **1.40 秒**，29 部共用同一组模型，净耗时 **2,207.72 秒**（RTF 0.0997）。净耗时包含字幕定位、解码、推理、首次遇到新形状时的会话初始化和清理。输入校验、空闲等待、首次加载和离线评分单独计时。

实测使用 CUDA 检测和通用文字识别，韩语识别使用 CPU。26 部使用 NVDEC 解码，3 部使用 PyAV 软件解码。下例展示如何在同一进程复用评测配置；将 paths 替换为自己的文件和语种。

~~~python
import cv2
from lite.ocr import OCR
from lite.pipeline import extract

cv2.setNumThreads(1)
ocr = OCR("models", device="cuda", threads=4, fast=True)
paths = [("input.mp4", "zh-Hans"), ("lesson.mp4", "en")]
for video, lang in paths:
    rows, stats = extract(video, lang, ocr, ffmpeg="ffmpeg")
    print(video, len(rows), stats["decoder"], stats["cleanup_s"])
~~~

单元测试：在项目根目录运行 python -B -m unittest discover -s tests。设置环境变量 LITE_TEST_MODEL_DIR 指向模型目录后会额外执行真实模型测试。基准视频、标注、模型及逐条输出不在此仓库内。

## 局限与排查

- 全量结果不能代表每种语言。德语仍有额外文字，英语漏段率较高。英语和韩语各只有两部，不宜据此推算其他场景。
- 字幕随人物移动、逐字动画、旋转视频不在当前目标范围。背景招牌靠近对白时，建议找一帧双行对白手动框选，确保第二行也落在框内。
- 连续两句完全相同且没有可见切换时，可能合并成一条。对时间要求高的任务请抽查切点；精确的语音起止时间不能从画面直接推断。
