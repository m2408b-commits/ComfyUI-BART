"""Research only. Dense, full-resolution texture recurrence and balanced coverage.
Uses identical six-frame acceptance gates as R61, not anatomy labels.
Cheap prefilter uses full-frame bands instead of repeatedly filtering tiles.
"""
import numpy as np
from scipy.ndimage import gaussian_filter,uniform_filter
from collections import defaultdict,deque
from .core import patch
from .cadence import event_from_six
from .geometry import pair_context

def scan(gray,N,H,W,*,budget=96,max_hypotheses=16,pulse=(0,4,8),stride=32):
    n=(N-5)//17;r=23
    if N!=17*n+5 or n<3 or len(pulse)!=3 or min(pulse)<0 or max(pulse)>11 or not 1<=budget<=192:return [],{'status':'UNSUPPORTED_GEOMETRY'}
    # Exact same 37x37 inner target footprint; step 32 avoids gaps.
    # Uniformly distribute endpoints in the valid interior.
    xs=np.arange(r+8,W-r-8,stride);ys=np.arange(r+8,H-r-8,stride)
    X,Y=np.meshgrid(xs,ys);x=X.ravel();y=Y.ravel();K=len(x)
    if K==0 or K>2600:return [],{'status':'GRID_BUDGET'}
    e=np.empty((n,12,K),'f');signal=np.empty_like(e);low=np.empty_like(e)
    def local_rms(v):
        # 37x37 mean around each centre, same 5-pixel crop as R61.
        result=uniform_filter(v*v,size=37,mode='nearest')
        return np.sqrt(np.maximum(result[y,x],0))
    def bands(t):
        a=np.asarray(gray(t),'f');l=gaussian_filter(a,2.4,mode='nearest');h=a-gaussian_filter(a,1.25,mode='nearest')
        return l,h,local_rms(h)
    for g in range(n):
        pl,ph,pr=bands(g*17+4)
        for j in range(12):
            vl,vh,vr=bands(g*17+5+j);s=(vr+pr)*.5
            e[g,j]=local_rms(vh-ph)/np.maximum(s,.001)
            signal[g,j]=s;low[g,j]=local_rms(vl-pl)
            pl,ph,pr=vl,vh,vr
    control=[i for i in range(12) if i not in pulse]
    ratio=np.median(e[:,pulse,:],axis=1)/np.maximum(np.median(e[:,control,:],axis=1),1e-5)
    buckets=defaultdict(list);candidates=0
    # 6x4 spatial macro tiles; budget is distributed across all sectors
    # without any prior knowledge of where the face/body lies.
    for g in range(n):
        other=np.delete(ratio,g,axis=0);admitted=(np.median(other,axis=0)>=1.4)&(np.mean(other>1,axis=0)>=.75)
        for j in pulse:
            t=g*17+5+j
            if pair_context(t,N,5*n+2) is None:continue
            q=e[g,j]/np.maximum(np.median(e[g,control],axis=0),1e-5)
            for k in np.flatnonzero(admitted & (q>=1.6) & (signal[g,j]>=.004) & (low[g,j]<=.035)):
                macro=(int(6*x[k]//W),int(4*y[k]//H))
                buckets[macro].append((float(q[k]*signal[g,j,k]),t,int(k)))
                candidates+=1
    # One strongest candidate per sector first; no globally bright region
    # can consume the entire budget. Within a sector diversify time and
    # local centres. Exact acceptance thresholds are unchanged.
    buckets={k:deque(sorted(v,reverse=True)) for k,v in buckets.items()}
    keys=sorted(buckets,key=lambda k:buckets[k][0][0],reverse=True)
    tested=0;seen=[];selected=defaultdict(list);attempts=defaultdict(int)
    while tested<budget and keys:
        remain=[]
        for macro in keys:
            dq=buckets[macro]
            while dq:
                score,t,k=dq.popleft();cx,cy=int(x[k]),int(y[k])
                if attempts[(macro,t)]>=2:continue
                if any(abs(t-tt)<=3 and max(abs(cx-xx),abs(cy-yy))<r for tt,xx,yy in seen):continue
                break
            else:continue
            if tested>=budget:break
            tested+=1;attempts[(macro,t)]+=1;seen.append((t,cx,cy))
            coords=np.array([[cx,cy]]*6,'f');ps=[patch(np.asarray(gray(j),'f'),cx,cy,r) for j in range(t-3,t+3)]
            event,meas=event_from_six(ps)
            if event is not None:
                selected[macro].append(dict(frame=t,r=r,coords=coords.tolist(),score=float(event['score']),upper=float(event['upper']),kind='cadence',prefilter=score,macro=list(macro)))
            if dq:remain.append(macro)
        keys=remain
    # Fair selection among verified sectors, then next best per sector.
    for vs in selected.values():vs.sort(key=lambda v:v['score'],reverse=True)
    output=[]
    while selected and len(output)<max_hypotheses:
        ordered=sorted(selected,key=lambda k:selected[k][0]['score'],reverse=True)
        for key in ordered:
            if len(output)>=max_hypotheses:break
            output.append(selected[key].pop(0))
            if not selected[key]:del selected[key]
    return output,dict(status='SCANNED',groups=n,tiles=K,prefilter_candidates=candidates,prefilter_sectors=len(buckets),verified=tested,hypotheses=len(output),verified_sectors=len({tuple(v['macro']) for v in output}))
