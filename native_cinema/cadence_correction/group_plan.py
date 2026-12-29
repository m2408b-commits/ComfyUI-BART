"""Choose bounded disjoint output patches and sparse latent supports."""
import itertools
import numpy as np
from .core import patch
from .cadence import event_from_six
from .geometry import pair_context
from .window import pair_plan,Window
from .sparse_basis import make,rms

def eye(e):return str(e.get('priority','')).split(':')[-1] in ('left_eye','right_eye')

def event_list(base,hypotheses,gray,N,H,W,check=lambda:None):
    events=[]
    for h in hypotheses[:32]:
        check();t=int(h['frame']);r=int(h['r']);coords=np.asarray(h['coords'],'f')
        if r!=23 or coords.shape!=(6,2) or not np.isfinite(coords).all() or not 3<=t<N-2:continue
        ctx=pair_context(t,N,base.shape[1]);win=pair_plan(t,N,base.shape[1])
        if ctx is None or win is None:continue
        if '_event' in h and '_patches' in h:
            e=dict(h['_event']);ps=h['_patches']
        else:
            ps=[patch(gray(k),*xy,r) for k,xy in zip(range(t-3,t+3),coords)];e,_=event_from_six(ps)
        if e is None:continue
        x,y=map(float,coords[3])
        e.update(frame=t,r=r,x=x,y=y,H=H,W=W,frames=N,coords=coords,old=ps,native_context=ctx,win=win,priority=h.get('priority'))
        b=make(base,e)
        if b is None or b['tlo']<win.lo or b['thi']>win.hi:continue
        e.update(b);events.append(e)
    return events

def compatible(a,b):
    # Guard boxes may not share pixels when their temporal support intersects.
    if abs(a['frame']-b['frame'])<=18 and max(abs(a['x']-b['x']),abs(a['y']-b['y']))<=2*(a['r']+b['r']):return False
    return not np.intersect1d(a['idx'],b['idx'],assume_unique=True).size

def group(events,base,max_sites=4):
    T=base.shape[1];N=17*((T-2)//5)+5;capacity=int(.02*np.prod(base.shape[1:]));n=len(events)
    if not n:return [],None
    # Precompute compatibility exactly once; maximum 32 hypotheses, 4 sites.
    pair=np.ones((n,n),bool)
    for i,j in itertools.combinations(range(n),2):pair[i,j]=pair[j,i]=compatible(events[i],events[j])
    best=None;best_score=None
    for k in range(1,min(max_sites,n)+1):
        for ids in itertools.combinations(range(n),k):
            group=[events[i] for i in ids];lo=min(e['win'].lo for e in group);hi=max(e['win'].hi for e in group)
            if hi-lo>12 or sum(len(e['idx']) for e in group)>capacity or any(not pair[i,j] for i,j in itertools.combinations(ids,2)):continue
            # At least one eye when possible, then as many priority sites as
            # possible, genuine coverage, score. Shorter window breaks ties.
            score=(sum(eye(e) for e in group),sum(e['priority'] is not None for e in group),k,-(hi-lo),sum(e['score'] for e in group))
            if best_score is None or score>best_score:best_score=score;best=(group,lo,hi)
    if best is None:return [],None
    g,lo,hi=best;offset=lo//5*17;count=17*((hi-lo-2)//5)+5;vl=5 if lo else 0;vh=count if hi==T else count-5
    if not all(vl<=e['frame']-1-offset<e['frame']-offset<vh for e in g):return [],None
    return g,Window(lo,hi,offset,g[0]['frame']-offset,count,vl,vh)
