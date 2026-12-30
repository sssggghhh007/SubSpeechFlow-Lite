# SubSpeechFlow Lite

从视频画面中提取硬字幕，导出带时间戳的 SRT 或 JSONL。适合字幕位置相对固定的影视、访谈和课程视频。Lite 只读取画面，不做语音转写或翻译。已有独立字幕轨时，建议直接导出原轨。

Offline hard subtitle extraction for videos with a stable caption area. CPU and NVIDIA CUDA are supported. Model files are not bundled.

[快速开始](#快速开始) · [技术路线](#技术路线) · [评测结果](#评测结果) · [局限与排查](#局限与排查)

## 快速开始

在仓库根目录使用 Python 3.10 或以上版本。建议使用独立虚拟环境，先用 CPU 跑通。

~~~bash
python -m pip install -r requirements.txt
python -m lite --help
~~~

需要 CUDA 时，在单独环境中把 requirements.txt 里的 onnxruntime 换成与平台、CUDA 和 cuDNN 兼容的 onnxruntime-gpu 构建，避免同时安装两个运行时。可选安装 onnx 用于 GPU 端输出压缩。显式指定 --device cuda 时，缺少 CUDA 执行提供程序会报错；可改为 --device cpu。

### 准备模型

自行从可信来源准备与 [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) 对应的 ONNX 导出文件和识别字典。本仓库不包含权重，运行时不会自动下载。当前会初始化全部识别器，即使只处理一种语言也需备齐以下文件。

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
python -m lite input.mp4 --models models --lang en --device cuda --output out.jsonl
~~~

| 选项 | 用法 |
| --- | --- |
| --lang | zh-Hans 简体中文、zh-Hant 繁体中文、en 英语、de 德语、ko 韩语。每次选一种 |
| --roi | 可选，按原始像素指定左、上、右、下边界，如 1920×1080 视频可试 0 800 1920 1060 |
| --ffmpeg | 可选，指定支持 NVDEC 的 FFmpeg 可执行文件；省略时使用 PyAV 软件解码 |
| --no-cleanup | 关闭最终片段清理，适合检查快闪文字、短对白和重复句 |
| --output | UTF-8 文件。扩展名 .srt 输出字幕，其余按 JSONL 写入。不覆盖已有文件 |

JSONL 每行一条字幕，时间单位为秒。下面是格式示例，不是评测原文。

~~~json
{"start":2.25,"end":4.5,"text":"— 还赶得上吗？\n— 车还没开。"}
~~~

## 技术路线

~~~mermaid
flowchart LR
    A[视频画面] --> B[定位字幕区域]
    B --> C[按原帧时间采样]
    C --> D[检测文字与分行]
    D --> E[批量识别]
    E --> F[跟踪句子与切点]
    F --> G[抑制重复和背景干扰]
    G --> H[SRT / JSONL]
~~~

1. **先找字幕带。** [video.py](lite/video.py) 和 [region.py](lite/region.py) 在不同时间点检查下半屏，用文字框的高度、位置和多行共现估计区域。位置固定但字形反复变化的对白与长期不变的台标区别处理。手动框选可覆盖自动结果。
2. **按原帧时间采样。** 默认每秒取约 8 帧，保留实际显示时间。硬解读取亮度平面，首帧不可用时回退软解。[pipeline.py](lite/pipeline.py) 比较边缘及局部笔画变化，减少相似画面的重复检测，同时限制连续复用长度。
3. **文字检测与识别。** [ocr.py](lite/ocr.py) 通过 ONNX Runtime 检测文字，按几何关系组织各行，再批量识别并做 CTC 解码。韩语使用独立识别器。上一批识别与下一批检测可以重叠执行，结果按原时间顺序写回。
4. **将逐帧读数变成字幕。** [track.py](lite/track.py) 按时间聚合相邻读数，结合重复次数和置信度选择实际出现过的文字，用相邻采样点估计切换时间。比较时的归一化不直接替换导出的原文。
5. **清理碎片。** [cleanup.py](lite/cleanup.py) 依次检查连续近似读数、短时跳变、反复出现的背景字与异常阅读速度。数字变化、多行局部换句和短回答有单独保护。该步骤不再执行 OCR，可用 --no-cleanup 做对照。

## 评测结果

使用本团队维护的 [SubSpeechBench 2.0](https://github.com/sssggghhh007/SubSpeechBench) 原生硬字幕集。29 部全部完成，共 6 小时 8 分 59.7 秒、8,442 条参考字幕。下表是同一次 OCR 输出在最终清理前后的对照，按全量计数汇总，不是各视频百分比的平均值。

| 范围 | 整条正确率 | 字精确率 | 字召回率 | 漏段率 | 时间命中率 | 联合准确率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 全部 29 部 · 清理前 | 95.79% | 81.47% | 97.05% | 2.07% | 89.61% | 88.24% |
| **全部 29 部 · Lite** | **96.06%** | **91.93%** | **97.55%** | **1.67%** | **90.67%** | **88.95%** |
| 调参 7 部 · Lite | 94.43% | 93.89% | 98.51% | 1.76% | 81.49% | 78.79% |
| 其余 22 部 · 清理前 | 96.26% | 84.29% | 97.07% | 1.92% | 91.91% | 90.65% |
| 其余 22 部 · Lite | 96.38% | 91.63% | 97.40% | 1.65% | 92.72% | 91.22% |

前 7 部参与本轮清理规则的设计与修正，其余 22 部共 7,023 条，未参与本轮调参。清理后多余输出从 2,312 段降到 1,141 段；漏掉的参考字幕从 175 条降到 141 条。多行文字及换行均正确的比例保持在 1,005 / 1,063（94.54%）。

### 分语种表现

| 识别配置 | 视频数 | 参考条数 | 整条正确率 | 字精确率 | 字召回率 | 漏段率 | 时间命中率 | 联合准确率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 简体中文 | 8 | 4,854 | 98.68% | 97.57% | 99.65% | 0.84% | 91.11% | 90.87% |
| 繁体中文 | 4 | 1,103 | 99.18% | 98.47% | 99.39% | 0.63% | 99.36% | 99.18% |
| 英语 | 2 | 585 | 91.11% | 99.34% | 94.88% | 7.86% | 83.60% | 82.88% |
| 德语 | 13 | 1,070 | 89.53% | 81.02% | 97.17% | 2.15% | 91.05% | 85.27% |
| 韩语 | 2 | 830 | 88.43% | 91.49% | 97.20% | 2.89% | 80.77% | 75.30% |

[评分代码](https://github.com/sssggghhh007/SubSpeechBench/blob/main/score.py) 先按时间交并比 ≥ 0.5 做有序一对一匹配，再按基准规则统一简繁与异体、忽略空格和标点。整条正确率为匹配且规范化文本完全一致的条数除以参考条数，漏段率是未匹配的参考条数占比。字精确率和字召回率均以匹配片段中对齐正确的字符数为分子，分母分别为全部有效输出字符数和参考字符数。额外输出会降低字精确率。时间命中要求起止误差均不超过 100 毫秒，联合准确率还要求文字完全正确，两项仅统计 6,698 条计时标注。

### 速度与复测

DGX Spark，Python 3.12.3、OpenCV 4.10.0、ONNX Runtime 1.29.0、PyAV 18.1.0。首次加载 **0.79 秒**，29 部共用同一组模型，连续处理净耗时 **1 小时 58 分 29 秒**（RTF 0.321，约 **3.11 倍实时**）。最终清理耗时合计约 0.20 秒，已计入净耗时。净耗时不含输入校验、空闲等待、首次加载或离线评分。

此处使用 CUDA 检测和 4 线程 CPU 识别，并在可用时启用 NVDEC。单文件 CLI 的默认设备策略与连续评测不同。下例展示如何在同一进程复用评测配置；将 paths 替换为自己的文件和语种。

~~~python
import cv2
from lite.ocr import OCR
from lite.pipeline import extract

cv2.setNumThreads(1)
ocr = OCR("models", device="cuda", threads=4, cpu_reader=True)
paths = [("input.mp4", "zh-Hans"), ("lesson.mp4", "en")]
for video, lang in paths:
    rows, stats = extract(video, lang, ocr, ffmpeg="ffmpeg")
    print(video, len(rows), stats["decoder"], stats["cleanup_s"])
~~~

单元测试：在项目根目录运行 python -B -m unittest discover -s tests。设置环境变量 LITE_TEST_MODEL_DIR 指向模型目录后会额外执行真实模型测试。基准视频、标注、模型及逐条输出不在此仓库内。

## 局限与排查

- 全量结果不能代表每种语言。德语仍有额外文字，英语漏段率较高。清理后繁中整条正确率从 99.37% 略降到 99.18%。英语和韩语各只有两部，不宜据此推算其他场景。
- 字幕随人物移动、逐字动画、旋转视频不在当前目标范围。背景招牌靠近对白时，建议找一帧双行对白手动框选，确保第二行也落在框内。
- 连续两句完全相同且没有可见切换时，可能合并成一条。对时间要求高的任务请抽查切点；精确的语音起止时间不能从画面直接推断。
