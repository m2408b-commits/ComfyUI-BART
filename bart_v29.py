"""V29 experimental causal post-CFG correction. No independent clean reference.
Uses raw denoised history, V25 high-band recovery, and a bounded phase ramp.
Only the validated H3 packed AV layout is edited. Default mode is shadow.
"""
import json, math
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import gaussian_filter, map_coordinates

DEFAULT={'mode':'shadow','strength':1.0,'relative_rms_limit':0.01}
def config():
    p=Path(__file__).with_name('bart_v29_config.json')
    if not p.exists(): return dict(DEFAULT,mode='off')
    x=json.loads(p.read_text(encoding='utf-8-sig'))
    if set(x)-set(DEFAULT): raise ValueError('V29: unexpected config keys')
    x={**DEFAULT,**x}
    if x['mode'] not in ('off','shadow','active'): raise ValueError('V29: invalid mode')
    for key,limit in [('strength',1.),('relative_rms_limit',.01)]:
        if type(x[key]) not in (int,float) or not 0<=x[key]<=limit: raise ValueError('V29: invalid '+key)
    return x

def hp(a): return a-gaussian_filter(a,(0,0,1.8,1.8))
def power(a):
    c,t,h,w=a.shape
    return np.mean(a.reshape(c,t,h//8,8,w//10,10)**2,axis=(3,5))
def field(obs,ref):
    a=gaussian_filter(ref,(0,0,1.3,1.3)); d=gaussian_filter(obs,(0,0,1.3,1.3))-a
    gy=-np.gradient(a,axis=-2);gx=-np.gradient(a,axis=-1)
    def pool(v):return gaussian_filter(v.mean(axis=0),(0,3,3))
    yy=pool(gy*gy)+1e-5;xx=pool(gx*gx)+1e-5;yx=pool(gy*gx);dy=pool(gy*d);dx=pool(gx*d)
    det=yy*xx-yx*yx
    return np.stack([np.clip((xx*dy-yx*dx)/det,-.95,.95),np.clip((yy*dx-yx*dy)/det,-.95,.95)])
def warp(ref,f):
    c,t,h,w=ref.shape;tt,yy,xx=np.meshgrid(np.arange(t),np.arange(h),np.arange(w),indexing='ij')
    return np.stack([map_coordinates(ch,[tt,yy-f[0],xx-f[1]],order=1,mode='nearest',prefilter=False) for ch in ref])
def rms(x):return float(np.sqrt(np.mean(np.square(x,dtype=np.float64))))
def recover(history,obs,sigma,settings):
    ref=history[-1]; recent=[hp(history[j]-history[j-1]) for j in range(1,len(history))]
    var=np.maximum(np.median(np.stack([power(a) for a in recent]),axis=0),1e-8)
    drift=np.median(np.stack([field(history[j],history[j-1]) for j in range(1,len(history))]),axis=0)
    f=field(obs,ref)-drift; mag=np.sqrt(np.sum(f*f,axis=0));f*=np.clip((mag-.035)/.07,0,1)[None]
    r=hp(obs-warp(ref,f));p=power(r)
    gate=np.clip(1-2*var/np.maximum(p,1e-8),0,.95)
    ratio=np.mean(power(gaussian_filter(r,(0,1.25,0,0))),axis=0,keepdims=True)/np.maximum(np.mean(p,axis=0,keepdims=True),1e-8)
    protect=np.clip((ratio-.25)/.23,0,1);gate*=1-protect
    g=gaussian_filter(np.repeat(np.repeat(gate,8,axis=-2),10,axis=-1),(0,0,1.,1.))
    # Conservative ramp: never assume an early prediction is clean.
    phase=float(np.clip((.96-sigma)/.35,0,1));delta=hp(g*r)*phase*settings['strength']
    limit=settings['relative_rms_limit']*rms(obs);before=rms(delta)
    if before>limit:delta*=limit/max(before,1e-12)
    return obs-delta, {'phase':phase,'gate_mean':float(gate.mean()),'protected_mean':float(protect.mean()),'relative_delta_rms':rms(delta)/max(rms(obs),1e-12),'capped':before>limit}

# Tiles: 17 temporal positions, 5x7 spatial cells, aggregated over 24 channels.
def tiles(a): return power(a).mean(axis=0)
def expand(a): return np.repeat(np.repeat(a,8,axis=-2),10,axis=-1)[None]
def signals(a):
    h=hp(a); cur=np.zeros_like(h);cur[:,1:-1]=h[:,2:]-2*h[:,1:-1]+h[:,:-2]
    cur[:,0]=cur[:,1];cur[:,-1]=cur[:,-2]
    energy=tiles(h)
    # Normalized temporal high-band curvature; proxy only, can include real motion.
    return np.log(np.maximum(tiles(cur),1e-8)/np.maximum(energy,1e-8)), np.log(np.maximum(energy,1e-8))

class Feedback:
    def __init__(self):self.gain=np.ones((17,5,7),np.float32)*.65;self.pending=None;self.prev=None;self.prev_sigma=None
    def observe(self,a,sigma):
        q,e=signals(a); info={'observed':False}
        if self.pending is not None:
            p=self.pending; mask=p['mask']; dq=q-p['q']; de=e-p['e']
            # Unedited cells as a local-run reference for typical denoising drift.
            # Not a paired counterfactual; trend may vary by region.
            control=~mask
            if np.count_nonzero(control)>=20 and np.any(mask):
                trend_q=float(np.median(dq[control])); trend_e=float(np.median(de[control])); rq=dq-trend_q; re=de-trend_e
                bad=mask&((rq>.035)|(re<-.045)); good=mask&(rq<-.035)&(re>=-.025)
                self.gain[bad]*=.5; self.gain[good]=np.minimum(self.gain[good]+.08,1.)
                neutral=mask&~bad&~good;self.gain[neutral]*=.92
                info={'observed':True,'edited_tiles':int(mask.sum()),'control_tiles':int(control.sum()),'braked_tiles':int(bad.sum()),'favored_tiles':int(good.sum()),'neutral_tiles':int(neutral.sum()),'median_relative_curvature_change':float(np.median(rq[mask])),'median_relative_detail_change':float(np.median(re[mask]))}
            else:
                self.gain[mask]*=.75;info={'observed':False,'reason':'insufficient_control_tiles','edited_tiles':int(mask.sum())}
        self.pending=None; self.prev=(q,e);self.prev_sigma=sigma
        return info
    def limit(self,a,proposed):
        delta=(proposed-a)*expand(self.gain)
        q,e=self.prev
        # Protect local high-frequency power and prevent a local increase in the curvature proxy.
        for _ in range(3):
            nq,ne=signals(a+delta)
            bad=(ne-e<math.log(.98))|(ne-e>math.log(1.02))|(nq-q>math.log(1.02))
            if not np.any(bad):break
            delta*=expand(np.where(bad,.25,1.).astype(np.float32))
        nq,ne=signals(a+delta)
        # If tile-boundary coupling still violates the guard, discard the entire proposal.
        rejected=bool(np.any((ne-e<math.log(.98)-1e-6)|(ne-e>math.log(1.02)+1e-6)|(nq-q>math.log(1.02)+1e-6)))
        if rejected:delta=np.zeros_like(delta)
        return delta,{'guard_rejected':rejected,'gain_mean':float(self.gain.mean()),'gain_min':float(self.gain.min()),'gain_max':float(self.gain.max())}
    def remember(self,a,delta):
        # Only tiles with a nontrivial local edit enter the next feedback comparison.
        mask=np.sqrt(tiles(delta)/np.maximum(tiles(a),1e-8))>=.0005
        if np.any(mask):self.pending={'q':self.prev[0].copy(),'e':self.prev[1].copy(),'mask':mask}
        return int(mask.sum())

class Controller:
    def __init__(self,settings):self.settings=settings;self.history=[];self.last_sigma=None;self.disabled=False;self.fb=Feedback()
    def run(self,args,shapes,sigma):
        x=args.get('denoised');mode=self.settings['mode'];info={'mode':mode,'applied':False}
        if mode=='off' or self.disabled:return x,dict(info,status='off_or_disabled')
        if not isinstance(x,torch.Tensor) or x.dtype!=torch.float32 or not x.is_contiguous() or shapes!=[[1,24,17,40,70],[1,32,2,93]] or tuple(x.shape)!=(1,1,1148352):
            return x,dict(info,status='unsupported_layout')
        if sigma is None or not math.isfinite(sigma) or not 0<=sigma<=1:return x,dict(info,status='unsupported_sigma')
        if self.last_sigma is not None and sigma>self.last_sigma+1e-6:self.history.clear();self.fb=Feedback()
        if self.last_sigma is not None and abs(sigma-self.last_sigma)<=1e-6:return x,dict(info,status='duplicate_sigma')
        self.last_sigma=sigma;n=24*17*40*70
        a=x[0,0,:n].detach().cpu().numpy().reshape(24,17,40,70).copy()
        if not np.isfinite(a).all():self.history.clear();self.fb=Feedback();return x,dict(info,status='nonfinite_input')
        h=self.history[:];self.history.append(a);self.history=self.history[-4:]
        if len(h)<4 or sigma>=.96:return x,dict(info,status='warmup')
        info['feedback']=self.fb.observe(a,sigma)
        y,stats=recover(h,a,sigma,self.settings);info.update(stats);info['proposed_relative_rms']=stats['relative_delta_rms']
        if not np.isfinite(y).all():self.disabled=True;return x,dict(info,status='nonfinite_proposal')
        delta,guard=self.fb.limit(a,y);info.update(guard)
        y=a+delta; d=y-a; rel=rms(d)/max(rms(a),1e-12); info['relative_delta_rms']=rel
        if not np.isfinite(y).all() or rel>self.settings['relative_rms_limit']+1e-7:self.disabled=True;return x,dict(info,status='final_guard_failed')
        if mode!='active' or rel==0:return x,dict(info,status='shadow' if mode=='shadow' else 'no_edit')
        result=x.clone();result[0,0,:n].copy_(torch.from_numpy(np.ascontiguousarray(y.reshape(-1))).to(x.device))
        info['feedback_tiles']=self.fb.remember(a,d)
        return result,dict(info,status='active',applied=True)
