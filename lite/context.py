"""Remove persistent overlays using the other lines observed alongside them."""
from collections import defaultdict,Counter
import unicodedata


def key(text):
    return "".join(c for c in unicodedata.normalize("NFKC",text).casefold() if c.isalnum())


def clean(observations,duration):
    # Observations contain (time, [(text, confidence, box), ...]).
    # Require persistence across many *different* captions, not just repeated words.
    partners=defaultdict(Counter)
    occurrences=Counter()
    bands=defaultdict(Counter)
    windows=defaultdict(set)
    frames=[]
    for t,reads in observations:
        group=[(key(s),s,p,box) for s,p,box in reads if s.strip() and p>=.55]
        frames.append((t,group))
        for k,s,p,(x,y,r,b) in group:
            if len(k)<4:
                continue
            occurrences[k]+=1
            bands[k][round((b+y)/12)]+=1
            windows[k].add(int(t/5))
            for other,_,_,_ in group:
                if other!=k and len(other)>=3:
                    partners[k][other]+=1
    bad=set()
    for k,n in occurrences.items():
        if n<32 or len(windows[k])<4:
            continue
        distinct=sum(count>=2 for count in partners[k].values())
        stable=max(sum(bands[k][i+j] for j in (-1,0,1)) for i in bands[k])
        if distinct>=6 and stable>=.7*n and sum(partners[k].values())>=.22*n:
            bad.add(k)
    # Handle isolated one-glyph border noise around an already verified overlay.
    fragments={k for k in occurrences if len(k)>=5 and any(
        len(b)>=5 and len(k)==len(b)+1 and (k.startswith(b) or k.endswith(b)) for b in bad)}
    out=[]
    for t,group in frames:
        valid=[(s,p) for k,s,p,box in group if k not in bad and k not in fragments]
        out.append((t,"\n".join(s for s,p in valid),sum(p for s,p in valid)/max(1,len(valid))))
    return out,len(bad)
