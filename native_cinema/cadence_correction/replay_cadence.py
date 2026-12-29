"""BART R63: scanner -> sparse latent probes -> regulator -> full native verification.
One measured group, up to 4 sites, no sampler reruns or pixel rewriting.
No correction accepted from simulation, predictions, or a partial VAE decode.
"""
from collections import OrderedDict
import time
import numpy as np
from .geometry import runtime_supported
from .dense_scan import scan as dense_scan
from .grid_scan import scan as fallback_scan
from .priority_scan import scan_priority
from .joint_scan import scan as joint_scan
from .locator_tracks import detect_tracks
from .group_plan import event_list,group as group_plan
from .regulator import propose
from .verification import feature,final_guard
from .latent_io import video_tensor,replace_video
from .sparse_basis import rms

FULL_LIMIT=4
WINDOW_LIMIT=4
PROBE_STEP=.025
CACHE_BYTES=64*1024**2
GIB=1024**3

def memory_limit(images):
    # On a known CPU output, allow longer Full HD only if the physical host
    # can comfortably accommodate candidate + VAE/transient memory. Unknown
    # devices or missing telemetry retain the smaller R61 limit.
    static=int(1.8*GIB);device=str(getattr(images,'device','')).lower()
    if device!='cpu':return static,'STATIC_LIMIT'
    try:
        import os,psutil
        free=int(psutil.virtual_memory().available)
        # Do not expand an unverified container memory budget. Windows is
        # the user's supported workstation; Linux conservatively retains R61.
        bound=int(4.5*GIB) if os.name=='nt' else static
        return min(bound,max(0,(free-2*GIB)//3)),'HOST_AVAILABLE'
    except (ImportError,AttributeError,OSError,ValueError,TypeError):return static,'STATIC_LIMIT'

def interrupt():
    import comfy.model_management as mm
    check=getattr(mm,'throw_exception_if_processing_interrupted',None)
    if callable(check):check()

def interrupted(exc):
    return any(c.__name__ in ('InterruptProcessingException','InterruptedError') for c in type(exc).__mro__)

def critical(exc):
    return interrupted(exc) or any(c.__name__ in ('OutOfMemoryError','CUDAOutOfMemoryError','MemoryError') for c in type(exc).__mro__) or 'out of memory' in str(exc).lower()

def rgb(img,k):
    return img[k].detach().to(device='cpu',dtype=__import__('torch').float32).contiguous().numpy()

class GrayCache:
    def __init__(self,img,maxbytes=CACHE_BYTES):
        self.img=img;self.limit=maxbytes;self.cache=OrderedDict();self.bytes=0;self.reads=0
    def __call__(self,k):
        interrupt()
        if k in self.cache:
            self.cache.move_to_end(k);return self.cache[k]
        a=rgb(self.img,k);self.reads+=1
        g=np.einsum('hwc,c->hw',a,np.array([.299,.587,.114],'f'))
        while self.cache and self.bytes+g.nbytes>self.limit:
            _,old=self.cache.popitem(last=False);self.bytes-=old.nbytes
        if g.nbytes<=self.limit:self.cache[k]=g;self.bytes+=g.nbytes
        return g
    def clear(self):self.cache.clear();self.bytes=0

def pack_sparse(latent,src,base,sites,coeff,torch,*,win=None,base_rms=None):
    """Only materialize actual crop; native cast validates every changed cell.
    Full accepted candidate retains original AV container, audio object, metadata.
    """
    C,T,h,w=base.shape
    if not sites or np.asarray(coeff).shape!=(len(sites),3):raise ValueError('invalid sparse coefficients')
    lo=win.lo if win else 0;hi=win.hi if win else T
    b=np.ascontiguousarray(base[:,lo:hi]);z=b.copy();f=z.reshape(C,-1);mask=np.zeros((hi-lo)*h*w,bool);allids=[]
    for e,q in zip(sites,coeff):
        idx=np.asarray(e['idx'],'int64')-lo*h*w
        if not len(idx) or idx.min()<0 or idx.max()>=mask.size or mask[idx].any():raise ValueError('invalid sparse group support')
        p=np.einsum('ckd,d->ck',e['D'],np.asarray(q,'f'))*e['unit']
        if not np.isfinite(p).all():raise ValueError('nonfinite sparse proposal')
        f[:,idx]+=p;mask[idx]=True;allids.append(idx)
    v=torch.from_numpy(z[None]).to(device=src.device,dtype=src.dtype)
    actual=v.detach().to(device='cpu',dtype=torch.float32).contiguous().numpy()[0]
    if not np.isfinite(actual).all():raise ValueError('nonfinite native proposal')
    diff=actual.reshape(C,-1)-b.reshape(C,-1);change=np.any(diff!=0,axis=0);n=int(change.sum())
    if np.any(change&~mask) or n>.02*T*h*w:raise ValueError('native sparse support exceeded')
    changed=np.flatnonzero(change)+lo*h*w
    if n and (changed.min()<3*h*w or changed.max()>=(T-2)*h*w):raise ValueError('protected latent boundary modified')
    br=base_rms if base_rms is not None else rms(base)
    relative=rms(diff)*np.sqrt(diff.size/base.size)/max(br,1e-8)
    if relative>.035+1e-8:raise ValueError('global native dose exceeded')
    for e,idx in zip(sites,allids):
        if rms(diff[:,idx])>.31*max(e['unit'],1e-8):raise ValueError('local native dose exceeded')
    if not n:return None,dict(changed_cells=0,relative_rms=0.)
    return ({'samples':v} if win else replace_video(latent,v,torch)),dict(changed_cells=n,relative_rms=float(relative))

def replay(latent,images,vae,*,enabled=False):
    original=(latent,images);report=dict(version='R63',status='OFF',applied=False,changed_cells=0,native_calls=0,window_calls=0,window_mode='OFF',stage_seconds={},decode_seconds=0.)
    if not enabled:return original,report
    def mark(name,t):report['stage_seconds'][name]=round(time.perf_counter()-t,4)
    try:
        import torch,nodes
        interrupt();start=time.perf_counter();src=video_tensor(latent,torch);N,H,W,C=images.shape
        limit,limit_mode=memory_limit(images);report.update(rgb_batch_bytes=int(N*H*W*12),rgb_batch_limit=limit,memory_limit_mode=limit_mode)
        if C!=3 or not 56<=N<=220 or H*W>1920*1088 or N*H*W*12>limit:
            return original,dict(report,status='SIZE_LIMIT',shape=list(images.shape))
        stock=runtime_supported(vae);report['stock_window_supported']=bool(stock);report['activation_dtype']=str(src.dtype)
        base=src.detach().to(device='cpu',dtype=torch.float32).contiguous().numpy()[0].copy()
        if not np.isfinite(base).all() or N!=17*((base.shape[1]-2)//5)+5 or (base.shape[1]-2)%5:return original,dict(report,status='GEOMETRY_MISMATCH')
        base_rms=rms(base);report.update(latent_shape=list(base.shape),decoded_shape=list(images.shape));mark('base',start)
        def decode(q,win=None):
            interrupt();c=nodes.NODE_CLASS_MAPPINGS['VAEDecode']
            if win is None:
                if report['native_calls']>=FULL_LIMIT:raise RuntimeError('full decode budget exhausted')
                report['native_calls']+=1;shape=tuple(images.shape)
            else:
                if report['window_calls']>=WINDOW_LIMIT:raise RuntimeError('window decode budget exhausted')
                report['window_calls']+=1;shape=(win.frames,H,W,3)
            print(f"[BART R63] VAE correction: full={report['native_calls']} window={report['window_calls']}",flush=True)
            t=time.perf_counter()
            try:out=getattr(c(),c.FUNCTION)(vae=vae,samples=q)[0]
            finally:report['decode_seconds']+=time.perf_counter()-t
            if tuple(out.shape)!=shape:raise ValueError('native decode shape differs')
            return out
        with torch.no_grad():
            start=time.perf_counter();cache=GrayCache(images)
            def anchors(k):interrupt();return rgb(images,k)
            tracks=detect_tracks(anchors,N,H,W)
            report['priority_tracks']=len(tracks);mark('locator',start)
            start=time.perf_counter()
            pri,gen,pm,gm=joint_scan(cache,N,H,W,tracks,budget=96,max_hypotheses=16)
            if gm.get('status')!='SCANNED':gen,gm=fallback_scan(cache,N,H,W,budget=96,max_hypotheses=16)
            interrupt();report.update(scanner={'priority':pm,'generic':gm},gray_reads=cache.reads);mark('scanner',start)
            if not pri and not gen:return original,dict(report,status='NO_SCANNER_HYPOTHESIS')
            start=time.perf_counter();es=event_list(base,pri+gen,cache,N,H,W,check=interrupt);g,win=group_plan(es,base)
            report['eligible_sites']=len(es);report['group']=[dict(frame=e['frame'],priority=e['priority'],score=e['score'],upper=e['upper'],cells=len(e['idx'])) for e in g]
            cache.clear();del es,tracks
            mark('group',start)
            if not g:return original,dict(report,status='NO_NATIVE_CANDIDATE')
            A=np.stack([e['baseline'] for e in g]);window_ok=False
            report.update(window_mode='FULL_ONLY',window_chunks=win.chunks,probe_sites=len(g),full_budget=FULL_LIMIT,window_budget=WINDOW_LIMIT)
            full_chunks=(base.shape[1]-2)//5
            # Calibration + one informative probe must cost less than one
            # full decode. Otherwise early-stop on short clips could be slower.
            if stock and win.hi-win.lo<base.shape[1] and 2*win.chunks<full_chunks:
                start=time.perf_counter()
                try:
                    w0=decode({'samples':src[:,:,win.lo:win.hi].contiguous()},win)
                    err=0.
                    for k in range(win.verify_lo,win.verify_hi):
                        interrupt();v=rms(rgb(images,win.offset+k)-rgb(w0,k))
                        if not np.isfinite(v):raise ValueError('nonfinite calibration frame')
                        err=max(err,v)
                    wc=GrayCache(w0,maxbytes=24*1024**2)
                    fe=np.stack([feature(wc,e,win.offset) for e in g])
                    ferr=np.array([rms(a-b) for a,b in zip(fe,A)])
                    lim=np.array([.01*min(rms(z-a) for z in e['targets']) for e,a in zip(g,A)])
                    window_ok=bool(np.isfinite(err) and np.isfinite(ferr).all() and err<=1e-5 and (ferr<=lim).all())
                    report.update(window_mode='CALIBRATED' if window_ok else 'FULL_FALLBACK',window_error=float(err),window_feature_errors=ferr.tolist(),window_feature_limits=lim.tolist())
                    wc.clear();del wc,w0
                except Exception as exc:
                    if critical(exc):raise
                    report.update(window_mode='FULL_FALLBACK',window_error_reason=str(exc))
                mark('window_calibration',start)
            # Three measured group directions; only after those is a proposal made.
            start=time.perf_counter();responses=[];proposal=None;info={};reg_time=0.
            for j in range(3):
                interrupt();q=np.zeros((len(g),3),'f');q[:,j]=PROBE_STEP
                selected_win=win if window_ok else None
                packed,meta=pack_sparse(latent,src,base,g,q,torch,win=selected_win,base_rms=base_rms)
                if packed is None:responses.append(np.zeros_like(A));continue
                try:out=decode(packed,selected_win)
                except Exception as exc:
                    if not window_ok or critical(exc):raise
                    window_ok=False;report.update(window_mode='PROBE_FAILED_FULL_FALLBACK',window_error_reason=str(exc))
                    del packed
                    packed,meta=pack_sparse(latent,src,base,g,q,torch,base_rms=base_rms)
                    if packed is None:responses.append(np.zeros_like(A));continue
                    out=decode(packed);selected_win=None
                oc=GrayCache(out,maxbytes=24*1024**2)
                y=np.stack([feature(oc,e,selected_win.offset if selected_win else 0) for e in g])
                oc.clear();del oc,out,packed
                if y.shape!=A.shape or not np.isfinite(y).all():return original,dict(report,status='BAD_RESPONSE')
                responses.append((y-A)/PROBE_STEP)
                if j<2:
                    # Only measured columns participate. Unmeasured
                    # coefficients are exactly zero, including any dose-metric
                    # nullspace. Early stop only at >=95% for EVERY site.
                    t0=time.perf_counter();trial,trial_info=propose(g,np.stack(responses,axis=-1),base_rms,base.size);reg_time+=time.perf_counter()-t0
                    if trial is not None and trial_info.get('predicted_min_gain',0)>=.95 and trial_info.get('predicted_sites')==len(g):
                        proposal,info=trial,trial_info;report['early_stop']=True;break
            report['measured_directions']=len(responses);report['early_stop']=report.get('early_stop',False)
            report['stage_seconds']['probes']=round(max(0.,time.perf_counter()-start-reg_time),4)
            if proposal is None:
                t0=time.perf_counter();proposal,info=propose(g,np.stack(responses,axis=-1),base_rms,base.size);reg_time+=time.perf_counter()-t0
            report['regulator']=info;report['stage_seconds']['regulator']=round(reg_time,4)
            if proposal is None:return original,dict(report,status=info['status'])
            sites,coef=proposal;report['proposed_sites']=len(sites)
            start=time.perf_counter();packed,meta=pack_sparse(latent,src,base,sites,coef,torch,base_rms=base_rms)
            if packed is None:return original,dict(report,status='NO_NATIVE_CHANGE')
            report['proposed_cells']=meta['changed_cells'];report['proposed_relative_rms']=meta['relative_rms'];out=decode(packed);mark('acceptance_decode',start)
            start=time.perf_counter();oc=GrayCache(out,maxbytes=24*1024**2)
            result=final_guard(sites,oc,lambda k:rgb(images,k),lambda k:rgb(out,k),N,H,W,check=interrupt);oc.clear();del oc
            report['verification']=result;mark('verification',start)
            if not result['passed']:return original,dict(report,status='REJECT_ACTUAL')
            report.update(status='CORRECTION_APPLIED',applied=True,changed_cells=meta['changed_cells'],accepted_sites=len(sites))
            return (packed,out),report
    except Exception as exc:
        if interrupted(exc):raise
        return original,dict(report,status='REJECTED_OR_FAILED',applied=False,error=f'{type(exc).__name__}: {exc}')
