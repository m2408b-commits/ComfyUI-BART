"""Energy-based cadence hypothesis; independent donor steps, no pixel target.
Optimize excess local detail-transition amplitude, not frame appearance.
Final native guard must preserve both frames' actual detail energy, coarse
structure, other transitions, spatial surroundings and donor frames.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from .transition import transform,warp
from .core import rms,cos

def bands(a):
    p=gaussian_filter(a,.8,mode='nearest');q=gaussian_filter(a,1.8,mode='nearest');return (a-p,p-q)

def aligned(patches,tr):return [warp(b,q) if j!=3 else b for j,(b,q) in enumerate(zip(patches,tr))]

def energy_steps(w,normalizers):
    r=np.s_[5:-5,5:-5];b=[bands(a) for a in w]
    return np.array([[rms((b[k+1][j]-b[k][j])[r])/normalizers[j] for j in range(2)] for k in range(5)],dtype='f')

def feature(patches,tr,normalizers):return energy_steps(aligned(patches,tr),normalizers)[2]

def event_from_six(patches,*,min_gain=.8):
    if len(patches)!=6:return None,{'status':'BAD_INPUT'}
    a=patches[3];r=np.s_[5:-5,5:-5]
    if any(p.shape!=a.shape or not np.isfinite(p).all() for p in patches):return None,{'status':'BAD_INPUT'}
    tr=[transform(a,b) if j!=3 else (0.,0.,1.,0.) for j,b in enumerate(patches)];w=aligned(patches,tr);bb=[bands(b) for b in w]
    norms=np.maximum([np.median([rms(b[j][r]) for b in bb]) for j in range(2)],1e-5);D=energy_steps(w,norms);L,A,R=D[0],D[2],D[4]
    # Active bands must show excess in both independent disjoint reference steps.
    # Require amplitude excess in both scale bands, not arbitrary chosen pixels.
    ratio=float(np.min(A/np.maximum(np.maximum(L,R),1e-5)));n1=rms(A-L);n2=rms(A-R);upper=1-rms(L-R)/max(n1+n2,1e-8)
    low=[gaussian_filter(b,2.4)[r] for b in w];A0=low[3]-low[3].mean();q=min(cos(A0,b-b.mean()) for b in low);lowdiff=max(rms(low[3]-b) for b in low);move=max(np.hypot(*v[:2]) for v in tr)
    res=dict(status='REJECT',upper=upper,ratio=ratio,coarse_agreement=q,low=lowdiff,move=move,normalizers=norms.tolist(),step_energy=D.tolist(),error_norms=[n1,n2]);
    # Predefined conservative conditions. This is a new scalar-energy target,
    # not relaxation of the failed signed-pixel witness criterion.
    if ratio<1.6 or min(n1,n2)<.15 or upper<min_gain or q<.92 or rms(A0)<.004 or lowdiff>.025 or move>1.5 or min(norms)<.0025:return None,res
    res['status']='CADENCE_HYPOTHESIS'
    return dict(baseline=A,targets=(L,R),region=np.ones(2,bool),score=float(min(n1,n2)*upper),upper=upper,transforms=tr,normalizers=norms,kind='cadence',reference_steps=D.copy()),res

def feature_pair(previous,current,transform_previous,normalizers):
    r=np.s_[5:-5,5:-5];a=bands(warp(previous,transform_previous));b=bands(current)
    return np.array([rms((b[j]-a[j])[r])/normalizers[j] for j in range(2)],'f')
