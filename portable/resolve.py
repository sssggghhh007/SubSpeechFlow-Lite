"""Maintainer only: refresh the binary wheel lock from PyPI (CPython 3.12)."""
import concurrent.futures as cf
import json
import re
import sys
from pathlib import Path
import subprocess

PINS = """numpy==2.2.6 opencv-python-headless==4.11.0.86 av==16.1.0 PyYAML==6.0.3
onnxruntime==1.23.2 coloredlogs==15.0.1 humanfriendly==10.0 flatbuffers==25.12.19
packaging==25.0 protobuf==6.33.5 sympy==1.14.0 mpmath==1.3.0 pyreadline3==3.5.4"""
TARGETS = {"linux-x64": "x86_64", "linux-arm64": "aarch64", "windows-x64": "win_amd64"}
GPU = "--gpu" in sys.argv
if GPU:
    del TARGETS["linux-arm64"]
    PINS = """onnxruntime-gpu==1.23.2 onnx==1.18.0 typing-extensions==4.15.0
    nvidia-cublas-cu12==12.8.4.1 nvidia-cudnn-cu12==9.10.2.21
    nvidia-cuda-runtime-cu12==12.8.90 nvidia-cuda-nvrtc-cu12==12.8.93
    nvidia-curand-cu12==10.3.9.90 nvidia-cufft-cu12==11.3.3.83 nvidia-nvjitlink-cu12==12.8.93"""


def resolve(pin):
    name, version = pin.split("==")
    files = json.loads(subprocess.check_output([
        "curl", "-fsSL", "--retry", "4", "--retry-all-errors", "--max-time", "35",
        f"https://pypi.org/pypi/{name}/{version}/json"]))["urls"]
    for target, arch in TARGETS.items():
        if name == "pyreadline3" and arch != "win_amd64":
            continue
        candidates = []
        for obj in files:
            fn = obj["filename"]
            if obj["yanked"] or not fn.endswith(".whl"):
                continue
            py, abi, tags = fn[:-4].rsplit("-", 3)[-3:]
            if not (("py3" in py.split(".") and abi == "none") or
                    (py == "cp312" and abi == "cp312") or
                    (abi == "abi3" and py.startswith("cp3") and int(py[2:]) <= 312)):
                continue
            if tags == "any" or (arch == "win_amd64" and tags == arch) or (
                arch != "win_amd64" and re.search(r"manylinux[^.]*_"+arch+r"(\.|$)",tags)):
                candidates.append(obj)
        native = [v for v in candidates if not v["filename"].endswith("-any.whl")]
        candidates = native or candidates
        if len(candidates) != 1:
            raise ValueError((pin, target, [v["filename"] for v in candidates]))
        obj, = candidates
        value = dict(url=obj["url"], sha256=obj["digests"]["sha256"])
        if GPU:
            value["size"] = obj["size"]
        yield target, value


if __name__ == "__main__":
    output = {k: [] for k in TARGETS}
    with cf.ThreadPoolExecutor(3) as pool:
        for data in pool.map(lambda x: list(resolve(x)), PINS.split()):
            for key, value in data:
                output[key].append(value)
    Path(__file__).with_name("gpu.json" if GPU else "wheels.json").write_text(json.dumps(output, indent=2)+"\n", encoding="utf8")
