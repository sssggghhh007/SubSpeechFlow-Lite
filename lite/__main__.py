import argparse
import json
from pathlib import Path
import cv2
from .ocr import OCR
from .pipeline import extract


def stamp(t):
    s,ms=divmod(round(t*1000),1000)
    m,s=divmod(s,60)
    h,m=divmod(m,60)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def main():
    p=argparse.ArgumentParser()
    p.add_argument("video",type=Path)
    p.add_argument("--lang",choices=["zh-Hans","zh-Hant","ko","en","de"],required=True)
    p.add_argument("--models",required=True)
    p.add_argument("--fast",action="store_true",help="Opt-in optimized OCR and frame selection")
    p.add_argument("--device",choices=["cpu","cuda","auto"],default="auto")
    p.add_argument("--roi",type=int,nargs=4)
    p.add_argument("--ffmpeg",help="Optional path to NVDEC-enabled FFmpeg")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--no-cleanup", action="store_true",
                   help="Keep pre-cleanup OCR segments, including short fragments")
    args=p.parse_args()
    cv2.setNumThreads(1)
    ocr=OCR(args.models,args.device,fast=args.fast)
    rows,stats=extract(args.video,args.lang,ocr,ffmpeg=args.ffmpeg,roi=args.roi,
                       cleanup=not args.no_cleanup)
    with args.output.open("x",encoding="utf8") as f:
        for i,row in enumerate(rows,1):
            if args.output.suffix.lower()==".srt":
                f.write(f"{i}\n{stamp(row['start'])} --> {stamp(row['end'])}\n{row['text']}\n\n")
            else:
                f.write(json.dumps(row,ensure_ascii=False)+"\n")
    print(json.dumps(dict(stats,device=ocr.device)))


if __name__=="__main__":
    main()
