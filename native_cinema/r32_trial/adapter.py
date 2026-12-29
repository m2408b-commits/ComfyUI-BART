"""Adapter for the verified R24 UnifiedSession. Loaded only with one-shot marker."""
import json,math,os,time,uuid
from pathlib import Path
import numpy as np
import torch
from ..engine_studio import view_video,replace_video
from .protocol import Trial

def json_safe(x):
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)

def write_json(path,d):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False,default=json_safe),encoding='utf-8')
    os.replace(tmp,path)

def video_cpu(v):
    if tuple(v.shape[:2])!=(1,24) or v.ndim!=5:raise ValueError('R32 expects [1,24,T,H,W]')
    if v.dtype not in (torch.float32,torch.float16,torch.bfloat16):raise ValueError('unsupported activation dtype')
    return v[0].detach().to(device='cpu',dtype=torch.float32).contiguous().numpy().copy()

def run_trial(session,base_outer,executor,noise,latent_image,sampler,sigmas,denoise_mask,callback,disable_pbar,seed,latent_shapes,marker):
    import folder_paths
    marker=Path(marker)
    if (marker.parent/'BART_CAPTURE_R21_ONCE.txt').is_file():raise RuntimeError('R32: disarm R21 capture before this test')
    runid=uuid.uuid4().hex[:12]
    used=marker.with_name(f'BART_R32_TRIAL.used-{runid}.json')
    # One claim per run, even if a test fails; requires re-arm.
    os.replace(marker,used)
    destination=Path(folder_paths.get_output_directory())/'BART_R32_GPU_TEST'
    destination.mkdir(parents=True,exist_ok=True)
    file=destination/f'R32_{runid}.json'
    prevlive=session.live;trial=None
    started=time.perf_counter()
    try:
        cfg=json.loads(used.read_text(encoding='utf-8-sig'))
        meta=dict(run_id=runid,seed=str(seed),width=session.width,height=session.height,steps=session.steps,clip_index=session.clip_index,
                  latent_shapes=[list(s) for s in latent_shapes] if latent_shapes is not None else None,
                  torch_version=str(torch.__version__),cuda_available=bool(torch.cuda.is_available()))
        if torch.cuda.is_available():meta['gpu']=str(torch.cuda.get_device_name())
        trial=Trial(cfg,meta)
        session._r32_trial=trial
        session.live=False # avoid publishing an R24 controller preview in this isolated test
        print(f'[BART R32 TRIAL] START {runid} mode={trial.cfg["mode"]} wave={trial.cfg["wave"]} seed={seed}; R24 controller BYPASSED; one clip, target call 8',flush=True)
        result=base_outer(executor,noise,latent_image,sampler,sigmas,denoise_mask,callback,disable_pbar,seed,latent_shapes=latent_shapes)
        final=None
        try:
            v,_=view_video(result,latent_shapes)
            final=video_cpu(v)
        except Exception as exc:
            print(f'[BART R32 TRIAL] final internal video hash unavailable: {exc}',flush=True)
        report=trial.finish(final)
        report.update(status='COMPLETED',sampler_wall_s=time.perf_counter()-started)
        write_json(file,report)
        print(f'[BART R32 TRIAL] COMPLETE mode={trial.cfg["mode"]} calls={len(trial.records)} file={file}',flush=True)
        return result
    except Exception as exc:
        write_json(file,dict(status='INVALID_OR_FAILED',run_id=runid,error=f'{type(exc).__name__}: {exc}',records=trial.records if trial else []))
        print(f'[BART R32 TRIAL] INVALID {runid}: {exc}; ordinary R24 remains available after marker consumption',flush=True)
        session.completed=False;session.engine_event('error')
        raise
    finally:
        session._r32_trial=None
        session.live=prevlive

@torch.no_grad()
def trial_post(session,args):
    start=time.perf_counter()
    x=args['denoised'];v,n=view_video(x,session.shapes)
    trial=session._r32_trial
    raw=video_cpu(v)
    if not trial.records:trial.meta.update(activation_dtype=str(v.dtype),activation_device=str(v.device))
    sigma=args.get('sigma',args.get('timestep'))
    if isinstance(sigma,torch.Tensor):sigma=float(sigma.flatten()[0]) if sigma.numel() else None
    proposal,mask=trial.propose(raw,sigma)
    result=x
    if mask.any():
        desired=torch.as_tensor(proposal[None],device=v.device,dtype=v.dtype)
        mask_t=torch.as_tensor(mask[None,None],device=v.device,dtype=torch.bool)
        selected=torch.where(mask_t,desired,v)
        result=replace_video(x,selected,n)
        # Re-read actually packed video in native dtype; no assumed cast fidelity.
        actual_v,_=view_video(result,session.shapes)
        actual=video_cpu(actual_v)
    else:
        actual=raw
    inj_ref=None
    if trial.pending['k']==8 and trial.cfg['mode']=='corrected':
        # Reproduce the injected branch's destination dtype without changing model output.
        d=trial.pending['damaged']
        inj_ref=torch.as_tensor(d,device='cpu',dtype=v.dtype).to(dtype=torch.float32).contiguous().numpy().copy()
    record=trial.commit(actual,inj_ref)
    session.calls+=1
    session.kind=record['status'];session.reasons[record['status']]+=1
    if trial.cfg['mode'] in ('corrected','natural') and record['status']=='APPLIED' and record['tokens_changed']:
        session.applied+=1;session.last_applied_route='R32_TEST'
    session.engine_seconds+=time.perf_counter()-start
    print(f'[BART R32 TRIAL] k={record["k"]} sigma={record["sigma"]:.6f} mode={trial.cfg["mode"]} status={record["status"]} tokens={record["tokens_changed"]} outside={record["outside_priority"]} raw_hash={record["raw_sha256"][:16]} removal={record.get("removal","n/a")} edge={record.get("edge_removal","n/a")} pass80={record.get("pass_80","n/a")}',flush=True)
    return result
