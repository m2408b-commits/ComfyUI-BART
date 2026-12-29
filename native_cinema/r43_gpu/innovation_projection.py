"""R40 experimental displacement estimator for accepted aperiodic candidates.
The nuisance basis comes exclusively from past model predictions plus reference;
it is projected out of the forward-model residual and its Jacobian, not output.
Cross-partition validation; periodic candidates never enter this branch.
"""
import numpy as np
from ..r32_trial.cross_reference import predict
from .common import local_priority
from .multi_final_wide import scan,compose

def refine_candidate(history,c,candidate):
    if candidate['info'].get('period')!=0:return candidate,{'status':'PERIODIC_UNCHANGED'}
    f=candidate['field'];T,H,W=f.shape[:3]
    meta=candidate['info'].get('refine_detail')
    if not meta:return candidate,{'status':'NO_SHAPE'}
    cy,cx,ly,lx,theta=meta['shape'];Y,X=np.mgrid[:H,:W]
    g=np.exp(-.5*((Y-cy)/np.exp(ly))**2-.5*((X-cx)/np.exp(lx))**2)
    roi=(g>.025)&(Y>0)&(Y<H-1)&(X>0)&(X<W-1)
    y,x=np.nonzero(roi);G=g[y,x];u,v=np.cos(theta),np.sin(theta)
    p=local_priority((T,H,W),*candidate['peak'],8)
    r=predict(history,c,p)
    if r is None:return candidate,{'status':'NO_REF'}
    sc=np.maximum(np.sqrt(np.mean((c-r)**2,axis=(1,2,3))),.02)[:,None,None]
    res=((c[:,:,y,x]-r[:,:,y,x])/sc).transpose(1,0,2).astype('d')
    base=r[:,:,y,x]
    terms=[]
    for sign in (-1,1):
        a,b=u*sign,v*sign;sx=1 if a>=0 else -1;sy=1 if b>=0 else -1
        rx=r[:,:,y,x+sx]-base;ry=r[:,:,y+sy,x]-base
        rxy=r[:,:,y+sy,x+sx]-r[:,:,y+sy,x]-r[:,:,y,x+sx]+base
        terms.append((((abs(a)*rx+abs(b)*ry)*G/sc).transpose(1,0,2).astype('d'),((abs(a*b)*rxy)*G**2/sc).transpose(1,0,2).astype('d')))
    # Past change patterns in the same spatial patch and same latent cell.
    # No current candidate, injected ground truth, future prediction or output in basis.
    diffs=[r-history[-1],history[-1]-history[-2],history[-2]-history[-3],history[-3]-history[-4]]
    N=np.stack([((a[:,:,y,x])/sc).transpose(1,0,2) for a in diffs],-1).astype('d')
    def prepare(ch,proj):
        RR=res[:,ch].reshape(T,-1)
        AB=[(a[:,ch].reshape(T,-1),b[:,ch].reshape(T,-1)) for a,b in terms]
        NN=N[:,ch].reshape(T,-1,N.shape[-1]);NN/=np.maximum(np.linalg.norm(NN,axis=1,keepdims=True),1e-8)
        M=np.linalg.inv(np.transpose(NN,(0,2,1))@NN+np.eye(NN.shape[-1])[None]*proj)
        def P(v):return v-np.einsum('tni,tij,tj->tn',NN,M,np.einsum('tni,tn->ti',NN,v),optimize=True)
        return P(RR),[(P(a),P(b)) for a,b in AB]
    def solve(data):
        rr,ab=data;seq=[];loss=[]
        for sign,(a,b) in zip((-1,1),ab):
            d0=np.sum(rr*a,axis=1);d1=np.sum(rr*b,axis=1);aa=np.sum(a*a,axis=1);abv=np.sum(a*b,axis=1);bb=np.sum(b*b,axis=1)
            s=np.clip(d0/np.maximum(aa,1e-9),0,.48)
            for _ in range(6):
                s=np.clip(s-(-d0+(aa-2*d1)*s+3*abv*s*s+2*bb*s*s*s)/np.maximum(aa-2*d1+6*abv*s+6*bb*s*s,.15*aa+1e-8),0,.48)
            seq.append(sign*s);loss.append(np.sum((rr-a*s[:,None]-b*s[:,None]**2)**2,axis=1))
        q=np.where(loss[0]<loss[1],seq[0],seq[1]);q[:3]=0;q[-2:]=0
        return q
    def error(data,q):
        rr,ab=data;s=np.abs(q)[:,None];a=np.where(q[:,None]>=0,ab[1][0],ab[0][0]);b=np.where(q[:,None]>=0,ab[1][1],ab[0][1])
        return np.sum((rr-a*s-b*s*s)[3:-2]**2)
    old=np.sum(f*g[None,:,:,None],axis=(1,2))/max(np.sum(g*g),1e-8)
    old=old@np.array([u,v])
    data=[prepare(slice(j,None,2),.12) for j in (0,1)]
    a,b=map(solve,data);co=float(a@b/max(np.linalg.norm(a)*np.linalg.norm(b),1e-8));q=(a+b)*.5
    ratios=[float(error(data[j],z)/max(error(data[j],old),1e-9)) for j,z in [(0,b),(1,a)]]
    qco=float(q@old/max(np.linalg.norm(q)*np.linalg.norm(old),1e-8))
    # Compare independent channels on projected residual. Must outperform the
    # established estimator on both, never accept an unstable change.
    info={'channel_agreement':co,'ratios':ratios,'old_agreement':qco}
    # Tighten gate only if data show an actual improvement.
    if co<.87 or qco<.85 or max(ratios)>=1.0 or not .72<np.linalg.norm(q)/max(np.linalg.norm(old),1e-8)<1.32:
        return candidate,{'status':'HOLDOUT_REJECT',**info}
    nf=q[:,None,None,None]*g[None,:,:,None]*np.array([u,v])[None,None,None]
    # Do not expand original support; one inverse and original hard limits.
    nf=np.where(np.any(f!=0,axis=-1)[...,None],nf,0).astype('f')
    ans={**candidate,'field':nf,'source':'R40_PROJECTED'}
    return ans,{'status':'PROJECTED',**info}

def correct(history,c):
    cs,_=scan(history,c);ans=[];log=[]
    for a in cs:
        b,d=refine_candidate(history,c,a);ans.append(b);log.append(d)
    o,info=compose(c,ans)
    return o,{'candidates':log,**info}
