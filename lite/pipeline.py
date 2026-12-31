from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from .region import lines
from .track import cues
from .video import batches, probe
from .context import clean
from .reuse import LineCache
from .cleanup import refine as refine_cues


def signature(gray):
    # Keep high contrast local strokes; ignore slow changes of illumination.
    w = min(896,gray.shape[1])
    g = cv2.resize(gray,(w,max(24,round(gray.shape[0]*w/gray.shape[1]))),
                   interpolation=cv2.INTER_AREA)
    return cv2.Canny(g,65,150)


def similar(a,b):
    if a is None or a.shape != b.shape:
        return False
    changed = cv2.countNonZero(cv2.bitwise_xor(a,b))
    return changed <= max(8, .12*(cv2.countNonZero(a)+cv2.countNonZero(b)))


def stroke_mask(gray):
    # Masks of light and dark lettering with a local contrast requirement.
    small=cv2.resize(gray,(min(gray.shape[1],1280),64),interpolation=cv2.INTER_AREA)
    blur=cv2.GaussianBlur(small,(9,9),2)
    hi=cv2.bitwise_and(cv2.inRange(small,175,255),cv2.inRange(cv2.subtract(small,blur),32,255))
    lo=cv2.bitwise_and(cv2.inRange(small,0,77),cv2.inRange(cv2.subtract(blur,small),32,255))
    return cv2.bitwise_or(hi,lo)


def same_strokes(old,new):
    if old is None:
        return False
    for a,b in ((old,new),(new,old)):
        missing=cv2.subtract(a,cv2.dilate(b,None))
        if cv2.countNonZero(missing)>.20*max(1,cv2.countNonZero(a)):
            return False
        # Protect local substitutions even if most of a long line is unchanged.
        if cv2.countNonZero(missing)>12:
            peak=cv2.boxFilter(missing,cv2.CV_32F,(26,26),normalize=False).max()
            if peak>255*39:
                return False
    return True


def extract(path,lang,ocr,*,rate=8,ffmpeg=None,roi=None,progress=None,
            cleanup=True, raw_cues=None):
    start = perf_counter()
    info={}
    dur,auto,codec,w,h,badges,typical = probe(path,ocr,diagnostics=info)
    anchors=info.get("anchors",[])
    fast=getattr(ocr,"fast",False)
    pools = getattr(ocr,"_pools",{})
    cold = sum(p.cold_seconds for p in pools.values())
    if fast:
        from .reuse4 import LineCache as FastCache
        from .sampling4 import select
    cache=FastCache() if fast else LineCache()
    if roi is not None:
        badges,typical,anchors=[],0,[]
    x,y,r,b = roi or auto
    if not (0<=x<r<=w and 0<=y<b<=h and rate>0):
        raise ValueError("Invalid region or rate")
    stats = dict(duration=dur,roi=[x,y,r,b],codec=codec,probes_s=perf_counter()-start,
                 samples=0,detected_frames=0,read_lines=0,anchors=anchors,typical=typical)
    stats.update(select_s=0.,det_s=0.,rec_s=0.,reader_wait_s=0.,input_wait_s=0.)
    obs = []
    def recognize(crops):
        stamp=perf_counter()
        result=cache.recognize(ocr,crops,lang)
        stats["rec_s"]+=perf_counter()-stamp
        return result
    def consume(pending):
        future,groups,selected=pending
        stamp=perf_counter()
        results=iter(future.result())
        stats["reader_wait_s"]+=perf_counter()-stamp
        for times,boxes in zip(groups,selected):
            readings=[(*next(results),box) for box in boxes]
            obs.extend((t,readings) for t in times)

    pending=None
    with ThreadPoolExecutor(max_workers=1) as reader:
      stamp=perf_counter()
      for batch in batches(path,(x,y,r,b),rate,codec,ffmpeg,stats):
        stats["input_wait_s"]+=perf_counter()-stamp
        stamp=perf_counter()
        groups, crops, images, selected = [], [], [], []
        if fast:
            groups,images=select(batch)
        else:
            for t,gray in batch:
                sig = signature(gray)
                mask=stroke_mask(gray)
                if groups and len(groups[-1])<6 and (similar(last,sig) or same_strokes(old_mask,mask)):
                    groups[-1].append(t)
                    continue
                last = sig
                old_mask=mask
                images.append(gray)
                groups.append([t])
        stats["select_s"]+=perf_counter()-stamp
        stamp=perf_counter()
        detections=ocr.detect_many(images)
        stats["det_s"]+=perf_counter()-stamp
        for gray,raw in zip(images,detections):
            raw=[q for q in raw if not any(
                max(abs(a-v) for a,v in zip((q[0]+x,q[1]+y,q[2]+x,q[3]+y),k[:4]))
                < max(5,.32*(k[3]-k[1])) for k in badges)]
            boxes = lines(raw,r-x,b-y,typical=typical,anchors=anchors)
            if len(boxes)>1:
                boxes=[q for q in boxes if not (
                    (q[1]==0 or q[3]==b-y) and q[2]-q[0] < .09*(r-x)
                    and (q[0]<.08*(r-x) or q[2]>.92*(r-x)))]
            selected.append(boxes)
            for left,top,right,bottom in boxes:
                crops.append(cv2.cvtColor(gray[top:bottom,left:right],cv2.COLOR_GRAY2BGR))
        if pending is not None:
            consume(pending)
        pending=(reader.submit(recognize,crops),groups,selected)
        stats["detected_frames"]+=len(groups)
        stats["read_lines"]+=len(crops)
        stats["samples"]+=len(batch)
        if progress:
            progress(batch[-1][0],stats)
        stamp=perf_counter()
      if pending is not None:
        consume(pending)
    if not obs or obs[-1][0]<dur-max(1.5,dur*.005):
        raise RuntimeError("Premature end of video")
    obs,stats["overlay_count"]=clean(obs,dur)
    stats.update(cache_hits=cache.hits,cache_misses=cache.misses)
    rows = cues(obs,dur,lang)
    if raw_cues is not None:
        raw_cues.extend(dict(row) for row in rows)
    stats["raw_cues"] = len(rows)
    cleanup_start = perf_counter()
    if cleanup:
        rows = refine_cues(rows, lang)
    stats["cleanup_s"] = perf_counter()-cleanup_start
    stats["cold_shape_s"] = sum(p.cold_seconds for p in pools.values())-cold
    stats["shape_sessions"] = sum(len(p.sessions) for p in pools.values())
    stats.update(elapsed=perf_counter()-start,cues=len(rows))
    return rows,stats
