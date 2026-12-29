"""One frame read for both scanners, batch-read exact witness patches in
chronological order. Same R62 gates, prioritisation and budgets."""
from collections import defaultdict,deque
import numpy as np
from scipy.ndimage import gaussian_filter,uniform_filter
from .core import patch
from .cadence import event_from_six
from .geometry import pair_context

def scan(gray,N,H,W,tracks,*,budget=96,max_hypotheses=16,pulse=(0,4,8)):
    n=(N-5)//17;r=23
    if N!=17*n+5 or n<3 or len(tracks)>24 or not 1<=budget<=192:
        return [],[],{'status':'UNSUPPORTED'},{'status':'UNSUPPORTED'}
    xs=np.arange(r+8,W-r-8,32);ys=np.arange(r+8,H-r-8,32);X,Y=np.meshgrid(xs,ys);x=X.ravel();y=Y.ravel();K=len(x)
    generic=0<K<=2600
    names=[];coords=[]
    for name,p in tracks.items():
        p=np.asarray(p,'f')
        if p.shape!=(N,2) or not np.isfinite(p).all():continue
        if not ((p[:,0]>=r+5)&(p[:,0]<W-r-5)&(p[:,1]>=r+5)&(p[:,1]<H-r-5)).all():continue
        names.append(name);coords.append(p)
    P=len(names)
    if P:coords=np.stack(coords,axis=1)
    def buffers(k):return [np.empty((n,12,k),'f') for _ in range(3)]
    ge,gs,gl=buffers(K if generic else 0);pe,ps,pl=buffers(P)
    rr=np.s_[:,5:-5,5:-5]
    def local_rms(v):
        z=uniform_filter(v*v,size=37,mode='nearest');return np.sqrt(np.maximum(z[y,x],0))
    def bands(a,t):
        out=[]
        if generic:
            l=gaussian_filter(a,2.4,mode='nearest');h=a-gaussian_filter(a,1.25,mode='nearest');out.append((l,h,local_rms(h)))
        if P:
            p=np.stack([patch(a,*xy,r) for xy in coords[t]])
            l=gaussian_filter(p,(0,2.4,2.4),mode='nearest');h=p-gaussian_filter(p,(0,1.25,1.25),mode='nearest')
            out.append((l,h,np.sqrt(np.mean(h[rr]**2,axis=(1,2)))))
        return out
    def track_rms(v):return np.sqrt(np.mean(v[rr]**2,axis=(1,2)))
    modes=[]
    if generic:modes.append((ge,gs,gl,local_rms))
    if P:modes.append((pe,ps,pl,track_rms))
    if not modes:return [],[],{'status':'NO_TRACKS','hypotheses':0},{'status':'GRID_BUDGET','hypotheses':0}
    for g in range(n):
        k=g*17+4;p=bands(np.asarray(gray(k),'f'),k)
        for j in range(12):
            k=g*17+5+j;v=bands(np.asarray(gray(k),'f'),k)
            for i,(E,S,L,calc) in enumerate(modes):
                prev_l,prev_h,prev_r=p[i];vl,vh,vr=v[i];s=(vr+prev_r)*.5
                E[g,j]=calc(vh-prev_h)/np.maximum(s,.001);S[g,j]=s;L[g,j]=calc(vl-prev_l)
            p=v
    control=[i for i in range(12) if i not in pulse]
    def admitted(E,S,L):
        ratio=np.median(E[:,pulse,:],axis=1)/np.maximum(np.median(E[:,control,:],axis=1),1e-5)
        for g in range(n):
            other=np.delete(ratio,g,axis=0);ad=(np.median(other,axis=0)>=1.4)&(np.mean(other>1,axis=0)>=.75)
            for j in pulse:
                t=g*17+5+j
                if pair_context(t,N,5*n+2) is None:continue
                q=E[g,j]/np.maximum(np.median(E[g,control],axis=0),1e-5)
                for k in np.flatnonzero(ad&(q>=1.6)&(S[g,j]>=.004)&(L[g,j]<=.035)):
                    yield float(q[k]*S[g,j,k]),t,int(k)
    # Choose the exact same prefilter attempts as R62. Attempt order,
    # selection and verification are decoupled so frame reads can be batched.
    pa=[];ga=[];pc=0;gc=0;sectors=0
    if P:
        cand=[[] for _ in range(P)]
        for score,t,k in admitted(pe,ps,pl):cand[k].append((score,t));pc+=1
        for c in cand:c.sort(reverse=True)
        while len(pa)<budget and any(cand):
            for k,c in enumerate(cand):
                if not c or len(pa)>=budget:continue
                score,t=c.pop(0);pa.append((k,score,t,coords[t-3:t+3,k].copy()))
    if generic:
        buckets=defaultdict(list)
        for score,t,k in admitted(ge,gs,gl):
            macro=(int(6*x[k]//W),int(4*y[k]//H));buckets[macro].append((score,t,k));gc+=1
        buckets={k:deque(sorted(v,reverse=True)) for k,v in buckets.items()};sectors=len(buckets)
        keys=sorted(buckets,key=lambda k:buckets[k][0][0],reverse=True);seen=[];attempts=defaultdict(int)
        while len(ga)<budget and keys:
            remain=[]
            for macro in keys:
                dq=buckets[macro]
                while dq:
                    score,t,k=dq.popleft();cx,cy=int(x[k]),int(y[k])
                    if attempts[(macro,t)]>=2:continue
                    if any(abs(t-tt)<=3 and max(abs(cx-xx),abs(cy-yy))<r for tt,xx,yy in seen):continue
                    break
                else:continue
                if len(ga)>=budget:break
                attempts[(macro,t)]+=1;seen.append((t,cx,cy));ga.append((macro,score,t,np.array([[cx,cy]]*6,'f')))
                if dq:remain.append(macro)
            keys=remain
    all_a=pa+ga;witness=[list(range(6)) for _ in all_a];by_frame=defaultdict(list)
    for i,(_,_,t,c) in enumerate(all_a):
        for j,k in enumerate(range(t-3,t+3)):by_frame[k].append((i,j,c[j]))
    for k,jobs in sorted(by_frame.items()):
        a=np.asarray(gray(k),'f')
        for i,j,xy in jobs:witness[i][j]=patch(a,*xy,r)
    selected_p=defaultdict(list);selected_g=defaultdict(list);admitted_p=0
    for i,(key,score,t,c) in enumerate(all_a):
        e,_=event_from_six(witness[i])
        if e is None:continue
        row=dict(frame=t,r=r,coords=c.tolist(),score=float(e['score']),upper=float(e['upper']),kind='cadence',prefilter=score,_event=e,_patches=witness[i])
        if i<len(pa):
            row['priority']=names[key];selected_p[key].append(row);admitted_p+=1
        else:
            row['macro']=list(key);selected_g[key].append(row)
    for d in (selected_p,selected_g):
        for v in d.values():v.sort(key=lambda h:h['score'],reverse=True)
    def select(d):
        out=[]
        while d and len(out)<max_hypotheses:
            # Priority original iterates numeric track indices on score ties.
            ordered=sorted(sorted(d),key=lambda k:d[k][0]['score'],reverse=True)
            for k in ordered:
                if len(out)>=max_hypotheses:break
                out.append(d[k].pop(0))
                if not d[k]:del d[k]
        return out
    po=select(selected_p);go=select(selected_g)
    pr=dict(status='SCANNED',tracks=P,prefilter=pc,verified=len(pa),admitted=admitted_p,hypotheses=len(po),regions=len({v['priority'] for v in po})) if P else dict(status='NO_TRACKS',hypotheses=0)
    gr=dict(status='SCANNED',groups=n,tiles=K,prefilter_candidates=gc,prefilter_sectors=sectors,verified=len(ga),hypotheses=len(go),verified_sectors=len({tuple(v['macro']) for v in go})) if generic else dict(status='GRID_BUDGET',hypotheses=0)
    return po,go,pr,gr
