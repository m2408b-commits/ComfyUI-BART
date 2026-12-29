"""Read-only RC23 telemetry. No VAE/model pass; CPU maps from existing RC22 scan.
Four 8-bit planes in a compact tiled lossless PNG, one event per evaluation.
"""
import base64, io, threading, time, uuid, logging
import numpy as np
from PIL import Image

EVENT='bart_xray_live'

def accepted_maps(c,pred,y,m,alpha,factor):
    # All arrays are already resident on CPU in RC22. Actual accepted support.
    changed=(y!=c)&m
    before=np.sum(np.where(m,(c-pred)**2,0),axis=0,dtype=np.float64)
    after=np.sum(np.where(m,(y-pred)**2,0),axis=0,dtype=np.float64)
    improvement=np.clip(1-np.sqrt(after/np.maximum(before,1e-20)),0,1)
    return {'applied':changed.any(axis=0),'dose':np.where(changed,alpha*factor,0).max(axis=0),'verify':np.where(changed.any(axis=0),improvement,0)}

def atlas(maps):
    detect=np.asarray(maps['detect']);t,h,w=detect.shape
    cols=min(t,8); rows=(t+cols-1)//cols
    # Fixed physical scales across steps: detect 0..16, dose/verify 0..1.
    # SCAN: 128 candidate; 255 actual accepted change; 0 outside.
    mask=np.where(maps.get('applied',False),255,np.where(maps['scan'],128,0)).astype(np.uint8)
    planes=[np.rint(np.clip(detect/16,0,1)*255).astype(np.uint8),mask]
    for key in ('dose','verify'):
        v=maps.get(key);planes.append(np.zeros_like(mask) if v is None else np.rint(np.clip(v,0,1)*255).astype(np.uint8))
    a=np.zeros((4*rows*h,cols*w),np.uint8)
    for j,plane in enumerate(planes):
        for k in range(t):
            yy=(j*rows+k//cols)*h;xx=(k%cols)*w;a[yy:yy+h,xx:xx+w]=plane[k]
    buf=io.BytesIO();Image.fromarray(a).save(buf,format='PNG',compress_level=1)
    return dict(png=base64.b64encode(buf.getvalue()).decode('ascii'),t=t,h=h,w=w,cols=cols,rows=rows)

def send(s,phase,**extra):
    from server import PromptServer
    server=PromptServer.instance
    client=getattr(s,'live_client',None)
    if not client:return
    server.send_sync(EVENT,dict(node_id=str(s.owner),clip=int(s.clip_index),run=s.live_run,phase=phase,**extra),client)

def begin(s):
    s.live_run=uuid.uuid4().hex;s.live_failed=False
    try:
        from server import PromptServer
        s.live_client=getattr(PromptServer.instance,'client_id',None)
        send(s,'start',steps=s.steps,cap=s.cap,threshold=s.threshold)
    except Exception as e:s.live_failed=True;logging.warning('[BART X-RAY LIVE] %s',e)

def publish_step(s,r,shape,sigma,elapsed):
    if s.live_failed:return
    started=time.perf_counter()
    maps=r.get('_live')
    maps_copy={k:(v.copy() if hasattr(v,'copy') else v) for k,v in maps.items()} if isinstance(maps,dict) else None
    meta=dict(step=s.calls,steps=s.steps,shape=list(shape),sigma=sigma,kind=r['kind'],route=r['route'],reason=r['reason'],voxels=r['voxels'],channels=r.get('noise_channels',0),actual=r['actual'],requested=r['requested_rms'],tau=r['local_temperature'],q0=r.get('quality_before',-1),q1=r.get('quality_after',-1),hf=r.get('hf_ratio',-1),applied=s.applied,rejected=s.rejected,hook_ms=elapsed*1000)
    def _bg():
        t0=time.perf_counter()
        try:
            payload=atlas(maps_copy) if maps_copy is not None else None
            send(s,'step',maps=payload,**meta)
        except Exception as e:
            s.live_failed=True;logging.warning('[BART X-RAY LIVE] %s',e)
        finally:
            s.live_seconds+=time.perf_counter()-t0
    threading.Thread(target=_bg,name='bart_xray_live',daemon=True).start()
    s.live_seconds+=time.perf_counter()-started

def finish(s):
    try:
        if not s.live_failed:send(s,'end',completed=s.completed,calls=s.calls,applied=s.applied,peak=s.peak,live_seconds=s.live_seconds)
    except Exception as e:logging.warning('[BART X-RAY LIVE] %s',e)
    finally:
        print(f'[BART X-RAY LIVE] telemetry_s={s.live_seconds:.3f} clip={s.clip_index}',flush=True);s.live_run=None
