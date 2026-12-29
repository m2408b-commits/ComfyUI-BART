"""One-shot A/B experiment in a real H3 sampler. No model or VAE calls here.
Core uses NumPy/SciPy CPU, adapter applies only selected video tokens.
No normal-render changes. Controlled injection is not a real defect repair.
"""
import json, hashlib, math, time
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from .anchor_cross import correct
MODES=('baseline','injected','corrected','natural')
WAVES=('aperiodic','p3')
TARGET=8

def digest(a):
    a=np.ascontiguousarray(a,dtype=np.float32)
    return hashlib.sha256(a.view(np.uint8)).hexdigest()

def rms(a):return float(np.sqrt(np.mean(np.square(a),dtype=np.float64)))

def validate_config(c):
    if not isinstance(c,dict):raise ValueError('configuration must be a JSON object')
    if set(c)-{'mode','wave','center_x','center_y'}:raise ValueError('unknown configuration key')
    if c.get('mode') not in MODES:raise ValueError(f'mode must be one of {MODES}')
    if c.get('wave','aperiodic') not in WAVES:raise ValueError('invalid test wave')
    out=dict(mode=c['mode'],wave=c.get('wave','aperiodic'))
    for k,default in [('center_x',29/60),('center_y',14/36)]:
        v=float(c.get(k,default))
        if not math.isfinite(v) or not .20<=v<=.80:raise ValueError(f'{k} must be 0.20..0.80')
        out[k]=v
    return out

def make_priority(shape,cfg):
    C,T,H,W=shape
    if C!=24 or T<24 or H<24 or W<24 or C*T*H*W>4_500_000:
        raise ValueError(f'R32 test supports C24/T>=24/H,W>=24/max 4.5M coefficients; got {shape}')
    cy=int(round(cfg['center_y']*H));cx=int(round(cfg['center_x']*W))
    if not 6<=cy<H-6 or not 6<=cx<W-6:raise ValueError('ROI too close to latent border')
    pri=np.ones((T,H,W),np.uint8);pri[:,cy-5:cy+6,cx-5:cx+6]=5
    return pri,(cy,cx)

def inject(base,pri,center,wave):
    C,T,H,W=base.shape;Y,X=np.mgrid[:H,:W];cy,cx=center
    # Deliberately controlled onset: only final denoised prediction, previous
    # three predictions untouched. Fixed field seed independent of model seed.
    g=np.exp(-.5*((Y-cy)/1.65)**2-.5*((X-cx)/(1.65*1.15))**2)
    if wave=='aperiodic':seq=np.random.default_rng(325813).uniform(-1,1,T)
    else:seq=np.cos(2*np.pi*np.arange(T)/3-.41)
    out=base.copy()
    for t in range(3,T-2):
        u=.36*seq[t]*np.cos(-.85)*g
        v=.36*seq[t]*np.sin(-.85)*g
        u=np.where(pri[t]==5,u,0);v=np.where(pri[t]==5,v,0)
        for ch in range(C):
            out[ch,t]=map_coordinates(base[ch,t],[Y+v,X+u],order=1,mode='nearest')
    assert np.array_equal(out[:,pri!=5],base[:,pri!=5])
    return out

def score(base,damaged,out,center):
    # Same ROI and metric as R31 lab. Return None if no nonzero injection.
    cy,cx=center
    sl=(slice(None),slice(None),slice(cy-5,cy+6),slice(cx-5,cx+6))
    b,d,o=base[sl],damaged[sl],out[sl]
    def grad(x):return np.concatenate([np.diff(x,axis=2).ravel(),np.diff(x,axis=3).ravel()])
    e0=rms(d-b);g0=rms(grad(d)-grad(b))
    if min(e0,g0)<=1e-10:return dict(removal=None,edge_removal=None,pass_80=False)
    removal=100*(1-rms(o-b)/e0);edge=100*(1-rms(grad(o)-grad(b))/g0)
    return dict(removal=removal,edge_removal=edge,pass_80=bool(removal>=80 and edge>=80),injected_rmse=e0,injected_gradient_rmse=g0)

class Trial:
    def __init__(self,cfg,metadata):
        self.cfg=validate_config(cfg);self.meta=dict(metadata);self.history=[];self.records=[]
        self.pri=None;self.center=None;self.pending=None;self.target_seen=False
        if int(self.meta.get('steps',0))!=TARGET or int(self.meta.get('clip_index',0))!=1:
            raise ValueError('R32 one-shot requires clip 1 and 8 steps')
        if (int(self.meta.get('width',0)),int(self.meta.get('height',0)))!=(960,576):
            raise ValueError('R32 first GPU experiment requires 960x576')

    def propose(self,raw,sigma):
        if self.pending is not None:raise RuntimeError('previous R32 call was not committed')
        if not isinstance(raw,np.ndarray) or raw.ndim!=4 or raw.dtype!=np.float32 or not np.isfinite(raw).all():
            raise ValueError('expected finite float32 raw C,T,H,W')
        k=len(self.records)+1
        if k>TARGET:raise RuntimeError('more than 8 post-CFG calls: test invalid')
        if not isinstance(sigma,(float,int)) or not math.isfinite(sigma) or sigma<0:raise ValueError('invalid denoising sigma')
        if self.records and sigma>=self.records[-1]['sigma']-1e-6:raise RuntimeError('non-decreasing sigma: test invalid')
        if self.pri is None:self.pri,self.center=make_priority(raw.shape,self.cfg)
        if raw.shape[1:]!=self.pri.shape or raw.shape[0]!=24:raise ValueError('raw shape changed')
        start=time.perf_counter();base=raw;d=raw;o=raw
        info={'status':'WARMUP' if k<TARGET else 'BASELINE'}
        if k==TARGET:
            self.target_seen=True
            mode=self.cfg['mode']
            if mode in ('injected','corrected'):
                d=inject(base,self.pri,self.center,self.cfg['wave'])
                o=d;info={'status':'INJECTED'}
            if mode in ('corrected','natural'):
                if len(self.history)!=3:raise RuntimeError('missing raw history')
                # Only this controlled test can assert "untouched by injection".
                # Natural route uses history as an unverified hypothesis;
                # no percentages or claim of correcting original defects.
                try:
                    o,mask,info=correct(self.history,d,self.pri,enabled=True)
                except (FloatingPointError,np.linalg.LinAlgError) as exc:
                    o=d;info={'status':'NUMERIC_REJECT','error':str(exc)}
                if not np.isfinite(o).all() or not np.array_equal(o[:,self.pri<5],d[:,self.pri<5]):
                    raise RuntimeError('unsafe experimental result')
        changed=np.any(o!=base,axis=0)
        if np.any(changed&(self.pri<5)):raise AssertionError('outside priority')
        self.pending=dict(k=k,sigma=float(sigma),base=base,damaged=d,proposal=o,info=info,changed=changed,elapsed=time.perf_counter()-start)
        return o,changed

    def commit(self,actual,injected_actual=None):
        # Actual means after destination-dtype conversion, not the float32
        # proposal. Quantization error is counted in the 80% test.
        p=self.pending
        if p is None:raise RuntimeError('no R32 pending call')
        b,d=p['base'],p['damaged'];actual=np.asarray(actual)
        if actual.shape!=b.shape or actual.dtype!=np.float32 or not np.isfinite(actual).all():
            raise ValueError('invalid committed tensor')
        if not np.array_equal(actual[:,~p['changed']],b[:,~p['changed']]):
            raise RuntimeError('outside proposed mask changed after device cast')
        changed=np.any(actual!=b,axis=0)
        damaged_device=d
        if p['k']==TARGET and self.cfg['mode']=='injected':damaged_device=actual
        elif p['k']==TARGET and self.cfg['mode']=='corrected' and injected_actual is not None:
            damaged_device=np.asarray(injected_actual)
            if damaged_device.shape!=b.shape or damaged_device.dtype!=np.float32 or not np.isfinite(damaged_device).all():
                raise ValueError('invalid cast injected reference')
            if not np.array_equal(damaged_device[:,self.pri<5],b[:,self.pri<5]):raise RuntimeError('injection cast modified exterior')
        info=p['info'];record=dict(k=p['k'],sigma=p['sigma'],shape=list(b.shape),raw_sha256=digest(b),damaged_sha256=digest(d),damaged_device_sha256=digest(damaged_device),actual_sha256=digest(actual),
            status=info['status'],tokens_changed=int(changed.sum()),tokens_repaired=int(np.any(actual!=damaged_device,axis=0).sum()) if self.cfg['mode'] in ('corrected','natural') else 0,outside_priority=int((changed&(self.pri<5)).sum()),math_wall_s=p['elapsed'],details=info)
        if p['k']==TARGET and self.cfg['mode'] in ('injected','corrected'):
            record.update(score(b,damaged_device,actual,self.center))
        self.records.append(record)
        self.history=(self.history+[b.copy()])[-3:]
        self.pending=None
        return record

    def finish(self,final_video=None):
        if self.pending is not None or len(self.records)!=TARGET or not self.target_seen:
            raise RuntimeError(f'R32 invalid trial: {len(self.records)} committed callbacks')
        return dict(schema=1,config=self.cfg,meta=self.meta,roi_center=list(self.center),records=self.records,
                    final_video_latent_sha256=digest(final_video) if final_video is not None else None,
                    note='Synthetically injected onset; natural mode has no clean ground truth. Final hash is internal sampler latent, not decoded video.')
