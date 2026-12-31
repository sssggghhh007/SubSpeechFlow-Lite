"""Fetch pinned components into a maintainer-supplied build cache."""
import argparse
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from urllib.parse import unquote, urlparse

HERE = Path(__file__).resolve().parent
ASSETS = json.loads((HERE/'assets.json').read_bytes())
WHEELS = json.loads((HERE/'wheels.json').read_bytes())


def sha(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def filename(obj):
    return Path(unquote(urlparse(obj['url']).path)).name


def fetch(dest, obj):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and sha(dest) == obj['sha256']:
        return
    tmp = dest.with_suffix(dest.suffix+'.part')
    for url in [obj['url'], *obj.get('mirrors', [])]:
        if not url.startswith('https://'):
            raise ValueError(url)
        result = subprocess.run(['curl','-fsSL','--proto','=https','--retry','4',
                                 '--retry-all-errors','--connect-timeout','12',
                                 '--max-time','300',url,'-o',str(tmp)])
        if result.returncode == 0 and sha(tmp) == obj['sha256']:
            tmp.replace(dest)
            print(dest.name, flush=True)
            return
    raise RuntimeError(f'Failed to download or verify {dest.name}')


def setup(cache, targets, local=None):
    files = {}
    for target in targets:
        for obj in [ASSETS['runtimes'][target], *WHEELS[target]]:
            files[cache/filename(obj)] = obj
    for name, item in ASSETS['models'].items():
        for f in ['inference.yml','inference.onnx']:
            dest=cache/'models'/name/f
            if local and (local/name/f).is_file() and sha(local/name/f)==item[f]:
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.resolve() != (local/name/f).resolve():
                    shutil.copyfile(local/name/f,dest)
            repo=item['repo']
            files[dest]=dict(url=f"https://huggingface.co/{repo}/resolve/{item['revision']}/{f}",
                             mirrors=[f"https://modelscope.cn/models/{repo}/resolve/master/{f}"],sha256=item[f])
    with cf.ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda p: fetch(p,files[p]),files))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cache',type=Path)
    p.add_argument('--models',type=Path)
    args=p.parse_args()
    setup(args.cache, WHEELS, args.models)
