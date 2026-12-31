"""Optional, isolated CUDA overlay. CPU site-packages are never modified."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen


def driver():
    try:
        lib = ctypes.WinDLL('nvcuda.dll') if os.name == 'nt' else ctypes.CDLL('libcuda.so.1')
        version = ctypes.c_int()
        if lib.cuInit(0) or lib.cuDriverGetVersion(ctypes.byref(version)):
            raise RuntimeError('cuInit failed')
        if version.value < 12000:
            raise RuntimeError('CUDA 12 driver required')
    except (OSError, RuntimeError) as exc:
        raise RuntimeError(f'无法初始化 NVIDIA 驱动。请检查 nvidia-smi 或改用 CPU。({exc})') from exc


def valid(path, spec):
    if not path.is_file() or path.stat().st_size != spec['size']:
        return False
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() == spec['sha256']


def download(folder, spec):
    url = spec['url']
    digest = spec['sha256']
    if not url.startswith('https://files.pythonhosted.org/') or not re.fullmatch('[a-f0-9]{64}', digest):
        raise ValueError('Invalid GPU manifest')
    dest = folder/(digest+'.whl')
    if valid(dest, spec):
        return dest
    label = url.rsplit('/',1)[1]
    print(f'{label}  {spec["size"]/1e6:.1f} MB', flush=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        part = Path(tmp)/'part'
        for attempt in range(4):
            try:
                if shutil.which('curl'):
                    subprocess.run(['curl','-q','-fsSL','--proto','=https','--connect-timeout','15',
                                    '--speed-limit','1024','--speed-time','90','--max-time','1800',
                                    url,'-o',str(part)],check=True)
                else:
                    with urlopen(url,timeout=90) as source, part.open('wb') as out:
                        shutil.copyfileobj(source,out,1024*1024)
                if not valid(part,spec):
                    raise OSError('SHA-256 mismatch')
                part.replace(dest)
                print(f'OK: {label}',flush=True)
                return dest
            except (OSError,subprocess.CalledProcessError) as exc:
                if attempt==3:
                    raise RuntimeError(f'{label}: {exc}，再次启动可复用其余已校验的组件。') from exc
                time.sleep(2**attempt)


def unpack(wheel, folder):
    # These pinned runtime wheels are importable directly. Do not install
    # scripts or ONNX's long, non-runtime backend test fixture tree.
    with zipfile.ZipFile(wheel) as archive:
        for entry in archive.infolist():
            n = entry.filename
            if entry.is_dir() or n.startswith('onnx/backend/test/data/'):
                continue
            if n.startswith('/') or '\\' in n or ':' in n or '..' in n.split('/'):
                raise ValueError(n)
            if '.data/' in n:
                raise ValueError(f'Unsupported wheel layout: {n}')
            out = folder/n
            out.parent.mkdir(exist_ok=True,parents=True)
            with archive.open(entry) as source, out.open('wb') as dest:
                shutil.copyfileobj(source,dest,1024*1024)


def install(root, target):
    lock = (root/'gpu.json').read_bytes()
    specs = json.loads(lock)[target]
    name = target+'-'+hashlib.sha256(lock).hexdigest()[:12]
    cache = Path(os.environ.get('LITE_CACHE') or Path.home()/'.cache'/'subspeechflow-lite').expanduser().resolve()
    dest = cache/name
    if (dest/'READY').is_file():
        return dest
    downloads = cache/'downloads'
    downloads.mkdir(exist_ok=True, parents=True)
    size = sum(x['size'] for x in specs)
    print(f'首次安装 NVIDIA 组件：{size/1e9:.2f} GB，缓存 {cache}', flush=True)
    if shutil.disk_usage(cache).free < 9*1024**3:
        raise RuntimeError('请预留至少 9 GiB 临时空间，或使用 LITE_CACHE 切换目录。')
    with ThreadPoolExecutor(max_workers=4) as pool:
        files = list(pool.map(lambda s: download(downloads,s), specs))
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        pkg = Path(tmp)/'pkgs'
        print('解压并检查 NVIDIA 组件…',flush=True)
        for wheel in files:
            unpack(wheel,pkg)
        if not all((pkg/n).is_dir() for n in ['onnxruntime/capi','onnx','nvidia/cudnn','nvidia/cublas']):
            raise RuntimeError('GPU 组件不完整。')
        (pkg/'READY').write_text(name,encoding='ascii')
        try:
            pkg.rename(dest)
        except OSError:
            if not (dest/'READY').is_file():
                raise
    return dest


def launch(root, argv):
    if platform.machine().lower() not in ('x86_64','amd64'):
        raise RuntimeError('ARM64 请用 LITE_GPU_PYTHON=/path/to/python ./gpu.sh，指定已配置 CUDA 版 ORT 的环境。')
    driver()
    target='windows-x64' if os.name=='nt' else 'linux-x64'
    pkg=install(root,target)
    env=os.environ.copy()
    var='PATH' if os.name=='nt' else 'LD_LIBRARY_PATH'
    dirs=[pkg/'onnxruntime/capi',*sorted((pkg/'nvidia').glob('*/bin' if os.name=='nt' else '*/lib'))]
    env[var]=os.pathsep.join([str(d) for d in dirs]+([env[var]] if env.get(var) else []))
    return subprocess.call([sys.executable,'-I','-B','-u','-X','utf8',str(root/'start.py'),
                            '--overlay',str(pkg),*argv],env=env)
