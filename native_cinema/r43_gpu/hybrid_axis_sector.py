"""Conservative arbitration: retain R40 verified path, R41 as fallback.
No output blending; exactly one displacement field per affected cell."""
import numpy as np
from .multi_final_wide import scan as oldscan,compose
from .innovation_projection import refine_candidate
from .projected_scan import scan as newscan
from .arbitration import choose
from .axis_sector_track import refine as refine_track

def correct(history,c,enabled=True):
    if not enabled:return c,{'status':'OFF','chosen':[]}
    if len(history)<4:return c,{'status':'NO_REFERENCE','chosen':[]}
    old,_=oldscan(history,c);protected=[];undecided=[]
    for a in old:
        b,d=refine_candidate(history,c,a)
        if d['status'] in ('PROJECTED','PERIODIC_UNCHANGED'):protected.append(b)
        else:undecided.append(a)
    new,log=newscan(history,c)
    chosen=[];arbitration=[]
    def close(a,b):return np.sum((np.array(a['peak'])-np.array(b['peak']))**2)<25
    for a in protected:
        m=[b for b in new if close(a,b)]
        if not m:chosen.append(a);continue
        b,info=choose(history,c,a,m[0]);chosen.append(b);arbitration.append({'peak':a['peak'],**info})
    for a in undecided:
        m=[b for b in new if close(a,b)]
        if not m:chosen.append(a)
    for a in new:
        if not any(close(a,b) for b in chosen):chosen.append(a)
    # Periodic and confirmed R40 fields take precedence in overlapping support.
    # Preserve each hypothesis within its local region; no summing.
    for a in chosen:
        if a['source']=='R41':
            a['strength']=min(a['strength'],.99*min([b['strength'] for b in protected] or [a['strength']]))
    tracks=[];updated=[]
    for a in chosen:
        b,d=refine_track(history,c,a);updated.append(b);tracks.append(d)
    chosen=updated
    out,info=compose(c,chosen)
    return out,{'chosen':[{'source':a['source'],'peak':a['peak']} for a in chosen],'scanner':log,'arbitration':arbitration,'tracks':tracks,**info}
