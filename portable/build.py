"""Build the three portable archives from a clean Lite checkout. Python 3.11+."""
import argparse
import concurrent.futures
import io
from pathlib import Path
import tarfile
import zipfile
from fetch import ASSETS, WHEELS, HERE, filename, setup, sha

ROOT=HERE.parent


def entries(cache,target):
    windows=target=='windows-x64'
    with tarfile.open(cache/filename(ASSETS['runtimes'][target])) as tf:
        for m in tf:
            if not m.name.startswith('python/') or '..' in m.name.split('/'):
                raise ValueError(m.name)
            if m.issym() and not windows:
                yield m.name, None, m
            elif m.isfile():
                yield m.name,tf.extractfile(m).read(),m
    site='python/'+('Lib' if windows else 'lib/python3.12')+'/site-packages/'
    for spec in WHEELS[target]:
        with zipfile.ZipFile(cache/filename(spec)) as z:
            for m in z.infolist():
                n=m.filename
                if m.is_dir() or '.data/data/share/man/' in n:
                    continue
                if '.data/' in n or n.startswith('/') or '..' in n.split('/'):
                    raise ValueError(n)
                yield site+n,z.read(m),None
    for name in ASSETS['models']:
        for f in ['inference.yml','inference.onnx']:
            path='models/'+name+'/'+f
            yield path,(cache/path).read_bytes(),None
    for p in sorted((ROOT/'lite').glob('*.py')):
        yield 'lite/'+p.name,p.read_bytes(),None
    extension='.cmd' if windows else '.sh'
    for n in ['start.py','gpu.py','assets.json','gpu.json','GUIDE.md','MODEL-LICENSE.txt',
              'start'+extension,'gpu'+extension,'wheels.json']:
        data=(HERE/n).read_bytes().replace(b'\r\n',b'\n')
        if n.endswith('.cmd'):
            data=data.replace(b'\n',b'\r\n')
        yield n,data,None


def pack(cache,dest,target):
    win=target=='windows-x64'
    name='SubSpeechFlow-Lite-'+target
    output=dest/(name+('.zip' if win else '.tar.gz'))
    tmp=output.with_suffix(output.suffix+'.part')
    seen=set()
    with (zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=4) if win
          else tarfile.open(tmp,'w:gz',compresslevel=4)) as arc:
        for n,data,meta in entries(cache,target):
            full=name+'/'+n
            if full in seen:
                raise ValueError(full)
            seen.add(full)
            if win:
                arc.writestr(full,data)
            else:
                info=tarfile.TarInfo(full)
                if data is None:
                    info.type=tarfile.SYMTYPE
                    info.linkname=meta.linkname
                    arc.addfile(info)
                else:
                    info.size=len(data)
                    info.mode=0o755 if n.endswith('.sh') or (meta and meta.mode & 0o111) else 0o644
                    arc.addfile(info,io.BytesIO(data))
    tmp.replace(output)
    print(output,output.stat().st_size,flush=True)
    return sha(output)+'  '+output.name+'\n'


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cache',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--models',type=Path)
    args=p.parse_args()
    setup(args.cache,WHEELS,args.models)
    args.dest.mkdir(parents=True,exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        checksums=list(pool.map(lambda t:pack(args.cache,args.dest,t),WHEELS))
    (args.dest/'SHA256SUMS.txt').write_text(''.join(checksums),encoding='ascii',newline='\n')
