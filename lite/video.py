"""Presentation-time sampling. Never read audio or embedded subtitle streams."""
import itertools
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np


def probe(path, ocr, *, diagnostics=None):
    import av
    from .region import locate
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        w, h = s.width, s.height
        dur = float(s.duration * s.time_base) if s.duration else (c.duration or 0)/1e6
        if dur <= 0:
            raise ValueError("Missing video duration")
        s.thread_count = 4
        s.thread_type = "AUTO"
        sparse = w>=2560 and dur>100 and s.name=="vp9"
        if sparse:
            s.codec_context.skip_frame="NONKEY"
        n = min(32, max(10, int(dur / 3)))
        samples = []
        thumbnails = []
        seen = set()
        for i in range(n):
            try:
                target=int((i+.45)*dur/n/s.time_base)+(s.start_time or 0)
                c.seek(target, stream=s)
                # A preceding keyframe can belong to an entirely different
                # caption, especially in slides or long GOP video.
                f = next(f for f in c.decode(s) if f.pts is not None and (sparse or f.pts >= target))
            except (StopIteration, av.error.FFmpegError):
                continue
            if f.pts in seen:
                continue
            seen.add(f.pts)
            top = round(h*.40)
            image = f.to_ndarray(format="bgr24")[top:]
            boxes = [q for q in ocr.detect(image) if q[2]>q[0] and q[3]>q[1]]
            thumbnails.append([cv2.resize(cv2.cvtColor(image[y:b,x:r],cv2.COLOR_BGR2GRAY),(64,16))
                               for x,y,r,b,p in boxes])
            samples.append([(x,y+top,r,b+top,p) for x,y,r,b,p in boxes])
        # Repeated geometry alone is ambiguous: two different sentences
        # often have the same width. Verify pixels before dropping a badge.
        badges=[]
        # Correlate normalized low-resolution glyph patches only at matching
        # geometry. Discount consecutive repeats (slides) independently of
        # globally persistent badges. A changing sentence of similar length
        # must retain its evidence even if its bounding box barely moves.
        flat=[(i,q,view) for i,(group,views) in enumerate(zip(samples,thumbnails))
              for q,view in zip(group,views)]
        weights=[[] for _ in samples]
        filtered=[[] for _ in samples]
        if flat:
            ij=np.array([i for i,_,_ in flat])
            xy=np.array([q[:4] for _,q,_ in flat])
            ht=xy[:,3]-xy[:,1]
            desc=np.array([view.ravel() for _,_,view in flat],dtype=np.float32)
            desc-=desc.mean(axis=1,keepdims=True)
            desc/=np.maximum(np.linalg.norm(desc,axis=1,keepdims=True),1.)
            for j,(i,q,_) in enumerate(flat):
                tol=np.maximum(3.,.22*np.minimum(ht[j],ht))
                near=np.flatnonzero(np.max(np.abs(xy-xy[j]),axis=1)<=tol)
                matches=near[(desc[near]*desc[j]).sum(axis=1)>.86]
                repeated=set(ij[matches])
                if len(samples)>=5 and len(repeated)>=.70*len(samples):
                    if not any(max(abs(a-b) for a,b in zip(q[:4],k[:4]))<=max(3,.22*ht[j])
                               for k in badges):
                        badges.append(q)
                    continue
                filtered[i].append(q)
                consecutive=int(i-1 in repeated)+int(i+1 in repeated)
                weights[i].append(.30 if consecutive==2 else .60 if consecutive else 1.)
        if any(filtered):
            samples=filtered
        else:
            badges=[]
            weights=[[1.]*len(group) for group in samples]
        roi = locate(samples,w,h)
        # Typical line height inside the dominant band. Short-lived credits
        # often have a different font size than either caption row.
        hs=[b-y for group in samples for x,y,r,b,p in group
            if roi[1] <= (b+y)/2 <= roi[3] and r-x > .12*w]
        typical = float(np.median(hs)) if len(hs)>=4 else 0.
        name = {"libdav1d":"av1"}.get(s.name,s.name)
        roi,typical = refine(samples,roi,typical,w,h,weights=weights,diagnostics=diagnostics)
        return dur, roi, name, w, h, badges, typical


def refine(samples,roi,typical,w,h,*,weights=None,diagnostics=None):
    """Fit stable subtitle rows using content-change evidence across frames.

    The input region is a fallback, not a hard clip: recurrent slide text
    can otherwise cause the true subtitle rows to be missed completely.
    """
    if diagnostics is not None:
        diagnostics["anchors"]=[]
    rows=[]
    for i,group in enumerate(samples):
        for j,(x,y,r,b,p) in enumerate(group):
            size=b-y
            if not (max(4,.005*h)<=size<=.15*h and r-x>=max(.018*w,.65*size)):
                continue
            novelty=1. if weights is None else weights[i][j]
            # A frame containing a whole slide must count no more than a
            # frame containing a single comparable caption.
            length=.45+.55*min(1.,(r-x)/(.28*w))
            centered=.72+.28*max(0.,1.-abs(x+r-w)/w)
            rows.append((i,(y+b)/2,size,length*centered*(.55+.45*p)*novelty))
    if not rows:
        return roi,typical
    data=np.array(rows)
    frame=data[:,0].astype(int)
    cy,size,quality=data[:,1:].T

    def band(center,hh):
        keep=(np.abs(cy-center)<=max(3.,.32*hh))&(size>=.60*hh)&(size<=1.65*hh)
        ids=np.flatnonzero(keep)
        per_frame=np.zeros(len(samples))
        np.maximum.at(per_frame,frame[ids],quality[ids])
        # Lower-screen preference is continuous, not saturated above a
        # fixed threshold. Left- or right-justified captions remain valid.
        prior=.54+.46*min(1.,max(0.,center/h))
        return prior*per_frame.sum(),ids,set(frame[ids])

    ranked=[(band(c,hh)[0],j) for j,(c,hh) in enumerate(zip(cy,size))]
    score,k=max(ranked)
    _,primary,support=band(cy[k],size[k])
    if len(support)<max(3,.23*len(samples)):
        return roi,typical
    center=float(np.median(cy[primary]))
    height=float(np.median(size[primary]))
    chosen=[(center,primary,support)]

    # Adjacent lines need co-occurrence on at least two probes; allow a
    # significantly rarer second row and variable vertical centering.
    # Width or x-offset alone never vetoes a real shorter second line.
    for _,j in sorted(ranked,reverse=True):
        c,hh=cy[j],size[j]
        if len(chosen)>=2 or not .73*height<=hh<=1.35*height:
            continue
        nearest=min(abs(c-a) for a,_,_ in chosen)
        if nearest<.72*height or nearest>1.58*height:
            continue
        candidate_score,ids,seen=band(c,height)
        simultaneous=max(len(seen & s) for _,_,s in chosen)
        # Allow half-row shifts when switching between single and multiline
        # captions; isolated background rows lack support or co-occurrence.
        if simultaneous<max(2,.15*len(support)):
            continue
        if candidate_score<.21*score:
            continue
        candidate=float(np.median(cy[ids]))
        if (.72*height<=abs(candidate-center)<=1.55*height and
            np.median(abs(cy[ids]-candidate))<=.14*height and
            .76*height<=np.median(size[ids])<=1.30*height):
            chosen.append((candidate,ids,seen))

    all_ids=np.unique(np.concatenate([ids for _,ids,_ in chosen]))
    pad=.13*height if len(chosen)>1 else .26*height
    top=max(0,int(np.floor(np.quantile(cy[all_ids]-size[all_ids]/2,.03)-pad)))
    bottom=min(h,int(np.ceil(np.quantile(cy[all_ids]+size[all_ids]/2,.97)+pad)))
    if len(chosen)==1:
        top=max(top,int(center-.80*height))
        bottom=min(bottom,int(center+.80*height))
    if top>=bottom:
        return roi,typical
    if diagnostics is not None:
        diagnostics["anchors"]=[float(a-top) for a,_,_ in sorted(chosen,key=lambda v:v[0])]
    return (0,top,w,bottom),height


def _software(path, roi, rate):
    import av
    x,y,r,b = roi
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        s.thread_count = min(10, os.cpu_count() or 2)
        start = s.start_time
        index = 0
        for frame in c.decode(s):
            if frame.pts is None:
                continue
            if start is None:
                start = frame.pts
            t = float((frame.pts-start)*s.time_base)
            if t * rate + .0001 < index:
                continue
            index = max(index+1,int(t*rate))
            if frame.format.name in ("yuv420p","yuvj420p","nv12"):
                p = frame.planes[0]
                gray = np.ndarray((frame.height,p.line_size),np.uint8,buffer=p)[y:b,x:r].copy()
            else:
                gray = frame.to_ndarray(format="gray")[y:b,x:r].copy()
            yield t,gray


def _hardware(path, roi, rate, codec, ffmpeg):
    import av
    x,y,r,b = roi
    # NV12 requires even chroma boundaries. Crop outward, then slice Y
    # without invoking a swscale conversion or changing the source levels.
    left,top=x&~1,y&~1
    w,h = (r-left+1)&~1,(b-top+1)&~1
    frame_size=w*h*3//2
    # Keep the first source frame in each sampling interval, not the
    # last one rounded onto an artificial fps grid. NUT carries source PTS.
    pick = (f"select='isnan(prev_selected_t)+gt(floor(t*{rate}+0.0001),"
            f"floor(prev_selected_t*{rate}+0.0001))'")
    args = [ffmpeg,"-nostdin","-loglevel","error","-c:v",codec+"_cuvid",
            "-i",str(path),"-map","0:v:0","-an","-sn","-dn","-vf",
            f"setpts=PTS-STARTPTS,{pick},crop={w}:{h}:{left}:{top},format=nv12",
            "-fps_mode","passthrough","-enc_time_base","filter",
            "-c:v","rawvideo","-threads","1","-pix_fmt","nv12","-f","nut","pipe:1"]
    proc = subprocess.Popen(args,stdout=subprocess.PIPE)
    try:
        with av.open(proc.stdout,format="nut") as video:
            for packet in video.demux(video=0):
                if not packet.size:
                    continue
                if packet.size!=frame_size or packet.pts is None:
                    raise RuntimeError("Invalid hardware frame")
                plane=np.frombuffer(packet,np.uint8,count=w*h).reshape(h,w)
                yield float(packet.pts*packet.time_base),plane[y-top:b-top,x-left:r-left]
        if proc.wait()!=0:
            raise RuntimeError("Hardware decoding failed")
    finally:
        proc.stdout.close()
        if proc.poll() is None:
            proc.terminate()
        proc.wait()


def batches(path,roi,rate,codec,ffmpeg,stats):
    stream = _software(path,roi,rate)
    stats["decoder"]="av"
    if ffmpeg and codec in {"vp9","h264","hevc"}:
        hw = _hardware(path,roi,rate,codec,ffmpeg)
        try:
            first = next(hw)
        except (OSError,RuntimeError,ValueError,EOFError,StopIteration):
            hw.close()
        else:
            stream = itertools.chain([first],hw)
            stats["decoder"]="nvdec"
    def read():
        return list(itertools.islice(stream,24))
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(read)
        while batch := future.result():
            future = pool.submit(read)
            yield batch
