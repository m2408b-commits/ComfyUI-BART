"""RC21 independent stochastic-noise test on successive raw predictions.
Not a trained H3 classifier. No model calls, no oracle, no audio changes.
"""
import torch
from .engine_studio import bands

def rms(x):return x.square().mean().sqrt()
def crms(x):return x.square().mean((2,3,4),keepdim=True).sqrt()

class NoiseScan:
    def __init__(self):self.prev=None;self.diff=None;self.floor=None;self.reference=None;self.last_sigma=None;self.last_gap=None;self.streak=None
    @torch.no_grad()
    def measure(self,x,sigma=None):
        if self.prev is None:
            self.prev=x.clone();self.reference=x.clone();self.last_sigma=sigma;return None
        prev=self.prev;d=x-prev;old=self.diff;gap=None if sigma is None or self.last_sigma is None else abs(sigma-self.last_sigma)
        self.prev=x.clone();self.diff=d;oldgap=self.last_gap;self.last_gap=gap;self.last_sigma=sigma
        # Track raw reference, never a frozen first prediction or the applied output.
        ref=self.reference;self.reference=torch.lerp(ref,x,.30)
        dh=bands(d)[1];amp=crms(dh);base=crms(bands(x)[1]).clamp_min(.005)
        if self.floor is None:self.floor=amp.clone()
        if old is None:return None
        oh=bands(old)[1];oldamp=crms(oh).clamp_min(1e-6)
        cos=(dh*oh).mean((2,3,4),keepdim=True)/(amp*oldamp).clamp_min(1e-8)
        # Smooth denoising changes are correlated, stochastic changes reverse sign.
        # The observed ratio is allowed to fall as sigma intervals shorten.
        ratio=amp/oldamp;floor=self.floor.clamp_min(.005)
        evidence=(cos<-.20)&(amp>1.10*floor)&(amp>.12*base)&(ratio>.78)
        self.floor=torch.minimum(floor,amp.detach()).clamp_min(.005)
        self.streak=evidence.to(torch.int32) if self.streak is None else torch.where(evidence,self.streak+1,0)
        active=self.streak>=2
        # Reference follows coherent trajectory: extrapolate slow drift from two-step
        # differences, not from an early fixed anchor. Only remove high-frequency innovation.
        slope=(x-prev + old)*.5
        factor=.5 if gap is None or oldgap is None or oldgap<1e-8 else min(.75,max(0.,gap/oldgap*.5))
        expected=ref+factor*slope
        innovation=bands(x-expected)[1];scale=crms(innovation).clamp_min(.005)
        mask=active & (innovation.abs()>.65*scale)
        mask[:,:,0]=False;mask[:,:,-1]=False
        # Confidence is independent of synthetic classifier's softmax.
        trust=((-cos-.20)/.45).clamp(0,1)*((amp/floor-1.0)/.8).clamp(0,1)
        return dict(mask=mask,delta=torch.where(mask,-innovation,0.),trust=trust,expected=expected,active=int(active.sum()),cos=float(cos.mean()),ratio=float(ratio.mean()),max_ratio=float((amp/floor).max()),scale=scale)

@torch.no_grad()
def restore_noise(x,v,scan,rec,cap,weights,gain,phase):
    m=scan['mask'];rec.update(route='noise_independent',noise_channels=scan['active'],noise_cos=scan['cos'],noise_ratio=scan['ratio'],noise_floor_ratio=scan['max_ratio'],scan_voxels=int(m.any(1,keepdim=True).sum()))
    if not bool(m.any()):rec['reason']='noise_evidence_wait';return x,rec
    delta=scan['delta'];base=rms(v).clamp_min(1e-8);scale=scan['scale'];trust=scan['trust'];msp=m.any(1,keepdim=True)
    R=(delta.abs()/(.6*base)).clamp(0,1);T=(delta.abs()/scale/2).clamp(0,1);V=min(1.,max(0.,scan['ratio']-1.));w=weights
    alpha=(gain*(w[0]*R+w[1]*T+w[2]*V+w[3]*phase)*trust).clamp(0,1)*m
    rec.update(mask=msp,voxels=int(msp.sum()),trust=float(trust.expand_as(v)[m].mean()),local_temperature=float((delta.abs()/scale)[m].mean()),requested_rms=float(rms(alpha*delta)/base))
    # Verify high-frequency innovation, coherent reference projection and low-frequency
    # preservation. These are proxy safeguards, not proof of perceptual quality.
    ref=scan['expected'];q0=rms(bands(v-ref)[1][m]);lo0,hi0=bands(v);h0=rms(hi0);low0=rms(lo0).clamp_min(1e-8);hrf=bands(ref)[1];den=hrf.square().sum((2,3,4),keepdim=True).clamp_min(1e-8);coh0=(hi0*hrf).sum((2,3,4),keepdim=True)/den;act=m.any((2,3,4),keepdim=True)
    limited=alpha*(cap*base/rms(alpha*delta).clamp_min(1e-9)).clamp(max=1)
    for factor in (1.,.75,.5,.25,.125):
        dose=limited*factor;change=dose*delta
        y=torch.where(m,(v+change).to(x.dtype),x);yf=y.float();actual=rms(yf-v)/base;lo1,hi1=bands(yf);q1=rms(bands(yf-ref)[1][m]);hr=rms(hi1)/h0.clamp_min(1e-8);lr=rms(lo1-lo0)/low0;coh1=(hi1*hrf).sum((2,3,4),keepdim=True)/den;coh_change=((coh1-coh0).abs()/coh0.abs().clamp_min(.3))[act].max()
        if bool((actual>1e-9)&(actual<=cap+1e-6)&(q1<=q0*.995)&(hr>=.75)&(hr<=1.05)&(lr<=.04)&(coh_change<=.10)&torch.isfinite(y).all()) and torch.equal(y[~m],x[~m]):
            rec.update(actual=float(actual),reason='accepted',dose=dose.amax(1,keepdim=True),quality_before=float(q0),quality_after=float(q1),hf_ratio=float(hr),low_change=float(lr),coherent_change=float(coh_change));return y,rec
    rec.update(reason='verify_veto',quality_before=float(q0),quality_after=float(q1),hf_ratio=float(hr),low_change=float(lr),coherent_change=float(coh_change));return x,rec
