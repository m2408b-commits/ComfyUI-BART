"""V28 experimental causal post-CFG correction. No independent clean reference.
Uses raw denoised history, V25 high-band recovery, and a bounded phase ramp.
Only the validated H3 packed AV layout is edited. Default mode is shadow.
"""
import json, math
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import gaussian_filter, map_coordinates

DEFAULT={'mode':'shadow','strength':1.0,'relative_rms_limit':0.02}
def config():
    p=Path(__file__).with_name('bart_v28_config.json')
    if not p.exists(): return dict(DEFAULT,mode='off')
    x=json.loads(p.read_text(encoding='utf-8-sig'))
    if set(x)-set(DEFAULT): raise ValueError('V28: unexpected config keys')
    x={**DEFAULT,**x}
    if x['mode'] not in ('off','shadow','active'): raise ValueError('V28: invalid mode')
    for key,limit in [('strength',1.),('relative_rms_limit',.02)]:
        if type(x[key]) not in (int,float) or not 0<=x[key]<=limit: raise ValueError('V28: invalid '+key)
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

class Controller:
    def __init__(self,settings):self.settings=settings;self.history=[];self.last_sigma=None;self.disabled=False
    def run(self,args,shapes,sigma):
        x=args.get('denoised'); mode=self.settings['mode'];info={'mode':mode,'applied':False}
        if mode=='off' or self.disabled:return x,dict(info,status='off_or_disabled')
        if not isinstance(x,torch.Tensor) or x.dtype!=torch.float32 or not x.is_contiguous() or shapes!=[[1,24,17,40,70],[1,32,2,93]] or tuple(x.shape)!=(1,1,1148352):
            return x,dict(info,status='unsupported_layout')
        if sigma is None or not math.isfinite(sigma) or not 0<=sigma<=1:return x,dict(info,status='unsupported_sigma')
        if self.last_sigma is not None and sigma>self.last_sigma+1e-6:self.history.clear()
        if self.last_sigma is not None and abs(sigma-self.last_sigma)<=1e-6:return x,dict(info,status='duplicate_sigma')
        self.last_sigma=sigma
        n=24*17*40*70
        a=x[0,0,:n].detach().cpu().numpy().reshape(24,17,40,70).copy()
        if not np.isfinite(a).all():self.history.clear();return x,dict(info,status='nonfinite_input')
        h=self.history[:];self.history.append(a);self.history=self.history[-4:]
        if len(h)<4 or sigma>=.96:return x,dict(info,status='warmup')
        y,stats=recover(h,a,sigma,self.settings);info.update(stats)
        if not np.isfinite(y).all():self.disabled=True;return x,dict(info,status='nonfinite_proposal')
        if mode!='active' or stats['relative_delta_rms']==0:return x,dict(info,status='shadow' if mode=='shadow' else 'no_edit')
        result=x.clone();result[0,0,:n].copy_(torch.from_numpy(np.ascontiguousarray(y.reshape(-1))).to(x.device))
        return result,dict(info,status='active',applied=True)
