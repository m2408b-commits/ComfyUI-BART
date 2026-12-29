"""One-shot R33 lab. No model re-inference; decode variants from the same raw
latent. Standard clip remains A and never receives an experimental correction."""
import json,os,time,uuid,tempfile,shutil,copy
from pathlib import Path
import numpy as np
import torch
from ..engine_studio import view_video,replace_video
from ..r32_trial.adapter import video_cpu,write_json
from ..r32_trial.protocol import Trial,score,digest
from .core import prepare
from .pixel_metrics import regions,compare_frames,score_video

class CaptureTrial(Trial):
    def __init__(self,metadata):
        super().__init__({'mode':'baseline'},metadata);self.raw=[]
    def commit(self,actual,injected_actual=None):
        # Raw predictions from all eight steps; no intervention.
        self.raw.append(self.pending['base'].copy())
        return super().commit(actual,injected_actual)

def run_bridge(session,base_outer,executor,noise,latent_image,sampler,sigmas,denoise_mask,callback,disable_pbar,seed,latent_shapes,marker):
    import folder_paths
    marker=Path(marker);root=marker.parent
    if any((root/name).exists() for name in ('BART_R32_TRIAL.json','BART_CAPTURE_R21_ONCE.txt')):raise RuntimeError('R33: conflicting marker')
    runid=uuid.uuid4().hex[:12];used=root/f'BART_R33_BRIDGE.used-{runid}.json';os.replace(marker,used)
    dest=Path(folder_paths.get_output_directory())/'BART_R33_FINAL_BRIDGE'/runid;dest.mkdir(parents=True,exist_ok=False)
    report=dest/'R33_REPORT.json';before=session.live;started=time.perf_counter();trial=None
    try:
        cfg=json.loads(used.read_text(encoding='utf-8-sig'))
        if set(cfg)!= {'wave','region'} or cfg['wave'] not in ('aperiodic','p3') or cfg['region'] not in ('eye_left','eye_center','eye_right'):raise ValueError('invalid bridge config')
        meta=dict(run_id=runid,seed=str(seed),width=session.width,height=session.height,steps=session.steps,clip_index=session.clip_index,latent_shapes=[list(s) for s in latent_shapes],torch_version=str(torch.__version__),cuda_available=bool(torch.cuda.is_available()))
        if torch.cuda.is_available():meta['gpu']=str(torch.cuda.get_device_name())
        trial=CaptureTrial(meta);session._r32_trial=trial;session.live=False
        print('[BART R33] one-shot baseline sampler; eight raw predictions; no R24 correction',flush=True)
        result=base_outer(executor,noise,latent_image,sampler,sigmas,denoise_mask,callback,disable_pbar,seed,latent_shapes=latent_shapes)
        v,_=view_video(result,latent_shapes);final=video_cpu(v);r=trial.finish(final)
        if any(x['raw_sha256']!=x['actual_sha256'] for x in r['records']):raise RuntimeError('baseline modified during sampling')
        session._r33_bridge=dict(history=trial.raw,final=final,shapes=latent_shapes,report=report,config=cfg,sampler_report=r,sampler_wall_s=time.perf_counter()-started)
        write_json(report,dict(status='SAMPLER_DONE_AWAITING_VAE',config=cfg,sampler=r));return result
    except Exception as exc:
        write_json(report,dict(status='INVALID_SAMPLER',error=f'{type(exc).__name__}: {exc}'));session.completed=False;session.engine_event('error');raise
    finally:session._r32_trial=None;session.live=before

def _public_video(latent,shapes):
    """The sampler callback sees packed AV tensors; the public LATENT is
    Comfy H3 NestedTensor with two component tensors (see BartV31PreserveAudio).
    Keep the format boundary explicit and verify both component shapes.
    """
    if not isinstance(latent,dict) or 'samples' not in latent:
        raise ValueError('R33.1: expected public LATENT dictionary')
    samples=latent['samples']
    if getattr(samples,'is_nested',False) and hasattr(samples,'tensors'):
        parts=samples.tensors
        if len(parts)!=2 or len(shapes)!=2:
            raise ValueError('R33.1: H3 nested latent must contain video and audio')
        if any(not isinstance(x,torch.Tensor) for x in parts):
            raise ValueError('R33.1: nested components must be tensors')
        if tuple(parts[0].shape)!=tuple(shapes[0]) or tuple(parts[1].shape)!=tuple(shapes[1]):
            raise ValueError(f'R33.1: nested component shapes {list(tuple(x.shape) for x in parts)} do not match {shapes}')
        return parts[0],{'format':'comfy_nested_av','video_shape':list(parts[0].shape),'audio_shape':list(parts[1].shape),'container_type':type(samples).__name__}
    # Legacy packed tensor stays supported only via the already validated
    # internal adapter. An unknown object must not be interpreted by guessing.
    if isinstance(samples,torch.Tensor) and not getattr(samples,'is_nested',False):
        v,_=view_video(samples,shapes)
        if tuple(v.shape)!=tuple(shapes[0]):raise ValueError('R33.1: packed video shape mismatch')
        return v,{'format':'packed_tensor','video_shape':list(v.shape),'container_type':type(samples).__name__}
    raise ValueError(f'R33.1: unsupported public LATENT format {type(samples).__module__}.{type(samples).__name__}, nested={getattr(samples,"is_nested",False)}, has_tensors={hasattr(samples,"tensors")}')

def _with_video(latent,shapes,desired):
    v,layout=_public_video(latent,shapes);new=torch.as_tensor(desired[None],device=v.device,dtype=v.dtype)
    if tuple(new.shape)!=tuple(v.shape):raise ValueError('R33.1: replacement video shape mismatch')
    samples=latent['samples']
    if layout['format']=='comfy_nested_av':
        old_video,old_audio=samples.tensors
        replaced=copy.copy(samples)
        if replaced is samples:raise ValueError('R33.1: nested copy did not create an independent container')
        # Same exact pattern as the existing H3 BartV31PreserveAudio node.
        replaced.tensors=[new,old_audio]
        if samples.tensors[0] is not old_video or samples.tensors[1] is not old_audio or replaced.tensors[1] is not old_audio:
            raise RuntimeError('R33.1: nested replacement altered baseline or audio')
    else:
        _,n=view_video(samples,shapes);replaced=replace_video(samples,new,n)
    ans=dict(latent,samples=replaced);actual,_=_public_video(ans,shapes)
    return ans,video_cpu(actual)

def _decode(vae,latent):
    import nodes
    klass=nodes.NODE_CLASS_MAPPINGS['VAEDecode'];node=klass();values=getattr(node,klass.FUNCTION)(vae=vae,samples=latent)
    if not isinstance(values,(list,tuple)) or len(values)<1:raise RuntimeError('VAEDecode returned unexpected value')
    img=values[0]
    if not isinstance(img,torch.Tensor) or img.ndim!=4 or img.shape[-1]!=3 or img.shape[0]<2 or tuple(img.shape[1:3])!=(576,960) or img.shape[0]>256:raise ValueError(f'unsupported decoded image shape {getattr(img,"shape",None)}')
    return img.detach().to(device='cpu',dtype=torch.float32).contiguous().numpy()

def _preview(frames,dest,name):
    from PIL import Image,ImageDraw
    indices=sorted(set([0,len(frames)//4,len(frames)//2,3*len(frames)//4,len(frames)-1]))
    # Native resolution fixed face-area crop, not presented as tracked landmarks.
    sheet=Image.new('RGB',(360*len(indices),320));draw=ImageDraw.Draw(sheet)
    for i,k in enumerate(indices):
        im=np.clip(np.rint(frames[k,65:365,310:670]*255),0,255).astype('uint8');sheet.paste(Image.fromarray(im),(360*i,20));draw.text((360*i+5,3),f'{name} / frame {k}',fill='white')
    sheet.save(dest/f'{name}_FACE_RAW_PREVIEW.png')

@torch.no_grad()
def verify_bridge(latent,witness,vae):
    data=witness._r33_bridge;witness._r33_bridge=None
    report=data['report'];dest=report.parent;started=time.perf_counter()
    summary=dict(status='INVALID_VAE',adapter_version='R33.1',config=data['config'],sampler=data['sampler_report'],sampler_wall_s=data['sampler_wall_s'])
    try:
        summary['stage']='public_layout'
        if vae is None:raise ValueError('R33 graph did not supply the actual video VAE')
        v,layout=_public_video(latent,data['shapes']);summary['public_latent_layout']=layout;base=video_cpu(v)
        print('[BART R33.1] public layout verified:',layout,flush=True)
        summary['stage']='prepare_variants'
        variants,details=prepare(data['history'],data['final'],base,**data['config']);summary.update(details)
        del data['history'],data['final']
        if not np.array_equal(variants['A'],base):raise AssertionError('baseline changed')
        priority=(slice(None),slice(None),slice(details['center'][0]-5,details['center'][0]+6),slice(details['center'][1]-5,details['center'][1]+6))
        mask=np.zeros(base.shape[1:],bool);mask[priority[1:]]=True
        # Convert B/C to actual VAE-input dtype before scoring. Verify exterior.
        summary['stage']='pack_variants';packed={};actual={}
        for name in ('B','C','D'):
            if np.array_equal(variants[name],base):packed[name]=latent;actual[name]=base
            else:packed[name],actual[name]=_with_video(latent,data['shapes'],variants[name])
            if name in ('B','C') and not np.array_equal(actual[name][:,~mask],base[:,~mask]):raise ValueError('controlled VAE input exterior altered')
        summary['controlled_actual_dtype']=score(base,actual['B'],actual['C'],tuple(details['center']))
        summary['vae_input_hashes']={k:digest(x) for k,x in {'A':base,**actual}.items()};summary['natural_tokens_changed']=int(np.any(actual['D']!=base,axis=0).sum());summary['actual_dtype']=str(v.dtype)
        # Store only A float raw frames temporarily on disk, one decode at a time.
        # Repeat A establishes the actual decoder's numerical floor.
        if shutil.disk_usage(dest).free < 3*1024**3:raise OSError('R33 requires 3 GiB free disk for raw decoder comparison')
        with tempfile.TemporaryDirectory(prefix='r33_raw_',dir=dest) as tmp:
            summary['stage']='decode_A'
            a=_decode(vae,latent);roi=regions(a.shape[1],a.shape[2],details['center'],base.shape);summary['decoded_shape']=list(a.shape);ref=np.lib.format.open_memmap(Path(tmp)/'A.npy',mode='w+',dtype='float32',shape=a.shape);ref[:]=a;ref.flush();_preview(a,dest,'A')
            try:
                from .pixel_diagnostic import inspect_eye_crop
                summary['pixel_periodic_diagnostic']=inspect_eye_crop(a,details['center'],base.shape)
            except Exception as exc:
                summary['pixel_periodic_diagnostic']={'status':'DIAGNOSTIC_UNAVAILABLE','error':str(exc)}
            del a
            metrics={}
            for name in ('A_repeat','B','C','D'):
                if name=='D' and summary['natural_tokens_changed']==0:
                    metrics[name]={k:{m:0. for m in ('rmse','edge_rmse','temporal_rmse')} for k in roi};continue
                summary['stage']='decode_'+name
                print(f'[BART R33] decoding {name} (raw, pre-MP4)',flush=True)
                img=_decode(vae,latent if name=='A_repeat' else packed[name]);metrics[name]=compare_frames(ref,img,roi)
                if name!='A_repeat':_preview(img,dest,name)
                del img
            summary['raw_vae_metrics']=metrics;summary['raw_video_score']=score_video(metrics['B'],metrics['C'],metrics['A_repeat']);del ref
        summary['stage']='completed';summary['status']='COMPLETED'
        frame=summary['raw_video_score']['frame'];summary['global_nonworsening']=all(frame[k]['remaining']<=frame[k]['damage']+frame[k]['repeat_floor'] for k in ('rmse','edge_rmse','temporal_rmse'))
        summary['controlled_gate']=bool(summary['controlled_actual_dtype']['pass_80'] and summary['raw_video_score']['priority']['pass_80'] and summary['global_nonworsening']);summary['natural_ground_truth_available']=False
        summary['note']='Final VAE controlled onset only. Fixed approximate ROI, not verified anatomical tracking. Natural no-reference quality unproven. Normal clip A unchanged.'
    except Exception as exc:
        summary['error']=f'{type(exc).__name__}: {exc}';print('[BART R33] DIAGNOSTIC FAILED; original clip A unchanged:',summary['error'],flush=True)
    finally:
        summary['diagnostic_wall_s']=time.perf_counter()-started
        try:write_json(report,summary);print('[BART R33]',summary['status'],report,flush=True)
        except Exception as exc:print('[BART R33] REPORT WRITE FAILED; A unchanged:',exc,flush=True)
