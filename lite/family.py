"""Reassemble an unstable caption from adjacent readings, without inventing text."""
from collections import defaultdict
from difflib import SequenceMatcher
from .track import _key, _numbers


def _related(a, b):
    if not a or not b or a == b or _numbers(a) != _numbers(b):
        return False
    x, y = "".join(a), "".join(b)
    if len(x) > len(y):
        x, y = y, x
    n = len(x)
    if n < 5 or n < .56 * len(y):
        return False
    if len(a) != len(b):
        return False
    if len(a)>1:
        # Never use a shared first line as evidence to replace the second.
        return all(u!=v and _related((u,),(v,)) for u,v in zip(a,b))
    if x in y:
        return True
    if len(y)>200 or len(set(x).intersection(y)) < .65 * len(set(x)):
        return False
    sim = SequenceMatcher(None,x,y,autojunk=False).ratio()
    return sim >= (.89 if n < 10 else .8)


def _resolve(group, keys, out):
    if len(group)==1:
        out.append(group[0])
        return
    weights=defaultdict(float)
    def duration(p):
        return p["end"]-p["start"]
    for k,r in zip(keys,group):
        weights[k]+=duration(r)
    core=max(weights,key=weights.get)
    chosen=max((p for p,k in zip(group,keys) if k==core),key=duration)
    span=group[-1]["end"]-group[0]["start"]
    # Avoid treating a stable change as a series of bad frames.
    repeated=len(weights)<len(group)
    if (span>8 or (not repeated and
            (sum(duration(r)>.84 for r in group)>=2 or
             (len(group)==2 and min(map(duration,group))>.52)))):
        out.extend(group)
        return
    if any(k!=core and not _related(k,core) for k in keys):
        out.extend(group)
        return
    out.append(dict(chosen,start=group[0]["start"],end=group[-1]["end"]))


def refine(rows,lang):
    out=[]
    group=[]
    keys=[]
    for row in rows:
        k=_key(row["text"])
        if group and (row["start"]-group[-1]["end"]>.001 or
                      len(group)>=32 or k==keys[-1] or
                      (k!=keys[0] and not _related(k,keys[0]))):
            _resolve(group,keys,out)
            group=[]
            keys=[]
        group.append(row)
        keys.append(k)
    if group:
        _resolve(group,keys,out)
    return out
