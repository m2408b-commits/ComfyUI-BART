"""Measured shared probe + per-site candidate regulator.
Per-site response uses a local approximation, never an acceptance decision;
the exact full native decode validates every selected site and every outside pixel.
"""
import numpy as np
from .batch_math import optimize,gains
from .sparse_basis import rms
from .group_plan import eye

def propose(group,J,base_rms,base_size,min_pred=.65):
    E=np.stack([np.asarray(e['targets'])-e['baseline'] for e in group])
    S=len(group);J=np.asarray(J,'d')
    if J.ndim!=3 or J.shape[:2]!=(S,2) or not 1<=J.shape[2]<=3 or not np.isfinite(J).all():return None,dict(status='BAD_RESPONSE')
    D=J.shape[2];G=np.stack([e['G'][:D,:D] for e in group])
    Gglobal=np.stack([e['G'][:D,:D]*(e['D'].shape[0]*len(e['idx']))*e['unit']**2/(base_size*max(base_rms,1e-8)**2) for e in group])
    if np.linalg.norm(J)<1e-7:return None,dict(status='NO_CAUSAL_RESPONSE')
    choices=[]
    q,info=optimize(J,E,G,Gglobal.sum(axis=0))
    if q is not None and info.get('min_gain',0)>=min_pred:
        choices.append((list(range(S)),np.broadcast_to(q,(S,D)).copy(),'joint_measured',info['min_gain']))
    # Independent gains are approximate because the combined probe may
    # have cross-site response. Native full-clip validation is mandatory.
    qs=np.zeros((S,D),'d');ids=[];scores=[]
    for i in range(S):
        q,info=optimize(J[i:i+1],E[i:i+1],G[i:i+1],Gglobal[i])
        if q is not None and info.get('min_gain',0)>=min_pred:qs[i]=q;ids.append(i);scores.append(info['min_gain'])
    if ids:
        energy=float(np.einsum('si,sij,sj->',qs,Gglobal,qs));qs*=min(1.,.035/max(np.sqrt(max(0,energy)),1e-9))
        # Re-evaluate the exact scaled local predictions; discarded sites
        # are entirely outside the final allowed output union.
        pred=[float(np.min(gains(J[i:i+1],E[i:i+1],qs[i]))) for i in ids]
        ids=[i for i,v in zip(ids,pred) if v>=min_pred]
        if ids:
            floor=min(float(np.min(gains(J[i:i+1],E[i:i+1],qs[i]))) for i in ids)
            choices.append((ids,qs[ids].copy(),'local_response_approx',floor))
            strong=[i for i in ids if float(np.min(gains(J[i:i+1],E[i:i+1],qs[i])))>=.8]
            if strong and len(strong)<len(ids):
                best_floor=min(float(np.min(gains(J[i:i+1],E[i:i+1],qs[i]))) for i in strong)
                choices.append((strong,qs[strong].copy(),'local_response_approx',best_floor))
    if not choices:return None,dict(status='NO_PREDICTED_GAIN')
    # Prefer physically measured directions at equal site coverage.
    ids,coeff,method,floor=max(choices,key=lambda z:(z[3]>=.8,sum(eye(group[i]) for i in z[0]),sum(group[i]['priority'] is not None for i in z[0]),len(z[0]),z[3]+(.02 if z[2]=='joint_measured' else 0.)))
    coeff=np.pad(coeff,((0,0),(0,3-D)))
    return ([group[i] for i in ids],coeff),dict(status='PREDICTED_ONLY',method=method,predicted_min_gain=float(floor),predicted_sites=len(ids),measured_directions=D,coefficients=coeff.tolist())
