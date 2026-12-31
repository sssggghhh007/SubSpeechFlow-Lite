"""Portable CLI: use only this distribution, not packages in the video directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
LANGS = ['zh-Hans','zh-Hant','en','de','ko']


def target(video, dest, fmt):
    stem=video.stem
    folder=dest or video.parent
    for n in range(10000):
        path=folder/(stem+('.'+str(n) if n else '')+'.'+fmt)
        try:
            return path, path.open('x', encoding='utf8', newline='\n')
        except FileExistsError:
            continue
    raise FileExistsError(stem)


def verify():
    for name, obj in json.loads((ROOT/'assets.json').read_bytes())['models'].items():
        for f in ('inference.onnx','inference.yml'):
            path=ROOT/'models'/name/f
            with path.open('rb') as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest()!=obj[f]:
                    raise RuntimeError(f'模型校验失败，请重新解压：{path}')


def main():
    p=argparse.ArgumentParser(description='SubSpeechFlow Lite | 画面硬字幕 → SRT / JSONL')
    p.add_argument('video',type=Path,nargs='*')
    p.add_argument('--lang',choices=LANGS,help='默认简体中文 zh-Hans')
    p.add_argument('--format',choices=['srt','jsonl'],default='srt')
    p.add_argument('--out-dir',type=Path)
    p.add_argument('--check',action='store_true',help='校验模型并实际运行 OCR')
    p.add_argument('--standard',action='store_true',help='关闭 fast 模式，减少会话缓存')
    p.add_argument('--ffmpeg',help='可选 NVDEC FFmpeg 路径')
    p.add_argument('--roi',type=int,nargs=4,metavar=('LEFT','TOP','RIGHT','BOTTOM'))
    p.add_argument('--gpu',action='store_true',help='启用独立 CUDA 扩展 (x64)')
    p.add_argument('--external',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--overlay',type=Path,help=argparse.SUPPRESS)
    p.add_argument('--interactive',action='store_true',help=argparse.SUPPRESS)
    args=p.parse_args()
    if args.gpu and not (args.overlay or args.external):
        import gpu
        return gpu.launch(ROOT,sys.argv[1:])
    handles=[]
    if args.overlay:
        sys.path.insert(0,str(args.overlay))
        if os.name=='nt':
            for d in [args.overlay/'onnxruntime/capi',*(args.overlay/'nvidia').glob('*/bin')]:
                handles.append(os.add_dll_directory(str(d)))
    device='cuda' if args.gpu else 'cpu'
    print(f'SubSpeechFlow Lite | {device.upper()} | '+('Standard' if args.standard else 'Fast'))
    if not args.check and not args.video:
        if not sys.stdin.isatty() and not args.interactive:
            p.error('请传入视频文件路径，或使用 --check')
        name=input('拖入一个视频或输入路径 / Video path: ').strip().strip('"').strip("'")
        if not name:
            return 1
        args.video=[Path(name)]
        args.interactive=True
    if args.interactive and not args.lang and not args.check:
        choice=input('1 简中  2 繁中  3 English  4 Deutsch  5 한국어  [1]: ').strip() or '1'
        if choice not in ('1','2','3','4','5'):
            p.error('请输入 1 到 5')
        args.lang=LANGS[int(choice)-1]
    if not args.check:
        for video in args.video:
            if not video.is_file():
                p.error(f'不是有效文件：{video}')
        if args.out_dir:
            args.out_dir.mkdir(exist_ok=True,parents=True)
    verify()
    import cv2
    import av
    import numpy as np
    import onnxruntime as ort
    from lite.ocr import OCR
    from lite.pipeline import extract
    from lite.__main__ import stamp
    if args.gpu:
        import onnx
        if 'CUDAExecutionProvider' not in ort.get_available_providers():
            raise RuntimeError('缺少 CUDAExecutionProvider，未退回 CPU。')
    cv2.setNumThreads(1)
    model=OCR(ROOT/'models',device=device,fast=not args.standard)
    for name, providers in model.providers.items():
        print(f'{name}: {providers[0]}')
    if args.check:
        img=np.zeros((64,400,3),dtype=np.uint8)
        cv2.putText(img,'Hello World',(6,46),cv2.FONT_HERSHEY_SIMPLEX,1.4,(255,255,255),3,cv2.LINE_AA)
        text,score=model.recognize([img],'en')[0]
        model.recognize([img],'ko')
        if not model.detect(img) or text.casefold().replace(' ','')!='helloworld' or score<.7:
            raise RuntimeError(f'OCR self-test failed: {text} ({score:.2f})')
        print(f'OK | {text} | {score:.3f} | PyAV {av.__version__} | ORT {ort.__version__}')
        return 0
    failures=0
    for i,video in enumerate(args.video,1):
        print(f'[{i}/{len(args.video)}] {video} | 定位字幕区域…')
        last=0
        def progress(t,stats):
            nonlocal last
            if time.monotonic()-last>2:
                print(f"  {min(100,t/stats['duration']*100):5.1f}%  {t:.1f}s / {stats['duration']:.1f}s",flush=True)
                last=time.monotonic()
        try:
            rows,stats=extract(video,args.lang or 'zh-Hans',model,roi=args.roi,
                               ffmpeg=args.ffmpeg,progress=progress)
            if not rows:
                print('未找到字幕，未写入空文件。请检查画面字幕或 --roi。', file=sys.stderr)
                failures+=1
                continue
            path, stream=target(video,args.out_dir,args.format)
            with stream:
                for j,r in enumerate(rows,1):
                    if args.format=='srt':
                        stream.write(f"{j}\n{stamp(r['start'])} --> {stamp(r['end'])}\n{r['text']}\n\n")
                    else:
                        stream.write(json.dumps(r,ensure_ascii=False)+'\n')
            print(f"100% | {len(rows)} 条 | {stats['decoder']} | {path.resolve()}")
        except Exception as exc:
            failures+=1
            print(f'失败 / Failed: {video}: {exc}',file=sys.stderr)
    return int(bool(failures))


if __name__=='__main__':
    try:
        sys.exit(main())
    except (Exception, KeyboardInterrupt) as exc:
        print(f'启动失败 / Failed: {exc}',file=sys.stderr)
        if '--gpu' in sys.argv:
            print('请检查 NVIDIA 驱动、GPU 组件和显存，或改用 start 入口运行 CPU。',file=sys.stderr)
        if os.name=='nt':
            print('若缺少 MSVCP140 或 DLL，见 GUIDE.md 的 Windows 运行库说明。',file=sys.stderr)
        sys.exit(1)
