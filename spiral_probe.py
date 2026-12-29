"""BART Spiral GPU A/B experiment. Experimental, not a validated video-restoration method."""
from pathlib import Path
import json
import time
import math
import uuid
import torch
import folder_paths
from safetensors.torch import load_file
from .spiral_memory import unpack_video, memory_mix


# Previous BART builds used a fictitious path that the native engine never creates.
# The native engine stores approved clip latents in BART_V3/<project>/objects/<hash>.
BART_SPIRAL_BUILD = "V34-R4-GPU-CACHED-PREVIEW-20261210"
AUTO_REFERENCE = "AUTO_PREVIOUS_APPROVED"
DEFAULT_REFERENCE = AUTO_REFERENCE
LEGACY_FAKE_REFERENCE = "BART_Long_Movie_30/latents/clip_00001.safetensors"

print(f"[BART SPIRAL] {BART_SPIRAL_BUILD} loaded (AUTO reference enabled)", flush=True)


def _safe_path(relative):
    """Normalize AUTO or a reference under ComfyUI/output; reject traversal.

    Also recover the single fictitious legacy filename generated in old BART JSONs.
    This fallback is deliberately narrow; arbitrary nonexistent files still error.
    """
    if not isinstance(relative, str):
        raise ValueError('BART Spiral: reference must be text; use AUTO_PREVIOUS_APPROVED')
    raw = relative.strip().strip('\"').strip("'").strip()
    if raw.upper() in ('AUTO', 'AUTO_PREVIOUS_APPROVED'):
        return None, AUTO_REFERENCE
    raw = raw.replace('\\', '/')
    root = Path(folder_paths.get_output_directory()).resolve()
    if raw.lower() == LEGACY_FAKE_REFERENCE.lower() and not (root / raw).exists():
        return None, AUTO_REFERENCE
    # Accept a relative path with optional output/ prefix.
    if raw.lower().startswith('output/'):
        raw = raw[7:]
    if not raw:
        raise ValueError('BART Spiral: empty reference; use AUTO_PREVIOUS_APPROVED')
    user_path = Path(raw)
    p = (user_path if user_path.is_absolute() else root / user_path).resolve()
    if not p.is_relative_to(root):
        raise ValueError('BART Spiral: reference path must be under ComfyUI/output; use AUTO_PREVIOUS_APPROVED')
    if p.suffix.lower() != '.safetensors':
        raise ValueError('BART Spiral: reference must be a .safetensors file; use AUTO_PREVIOUS_APPROVED')
    return p, p.relative_to(root).as_posix()


def _log(event):
    folder = Path(folder_paths.get_output_directory()) / 'BART_SPIRAL_GPU_PROBE'
    folder.mkdir(parents=True, exist_ok=True)
    entry = dict(timestamp=time.strftime('%Y-%m-%d %H:%M:%S'), **event)
    with (folder / 'events.jsonl').open('a', encoding='utf8') as h:
        h.write(json.dumps(entry, ensure_ascii=False, default=str) + '\n')


def _align(x, ref):
    """Global time shifts only. NOT per-object motion compensation/optical flow."""
    if x.ndim != 5 or x.shape != ref.shape:
        raise ValueError('Spiral temporal alignment requires equal 5D tensors')
    if x.shape[2] < 3:
        return ref, 0
    candidates = (
        (0, ref),
        (-1, torch.cat([ref[:,:,1:2], ref[:,:,1:]], dim=2)),
        (1, torch.cat([ref[:,:,:-1], ref[:,:,-2:-1]], dim=2))
    )
    with torch.no_grad():
        patch = x[:,:,1:-1,::4,::4].float().detach()
        losses = [float((patch - r[:,:,1:-1,::4,::4].float().detach()).square().mean()) for _,r in candidates]
        index = min(range(len(losses)), key=losses.__getitem__)
    k, out = candidates[index]
    return out, k


def spiral_mix(x, ref, alpha, threshold, temporal_alignment, deferred=False):
    if not isinstance(x, torch.Tensor) or x.ndim != 5 or ref.shape != x.shape:
        raise ValueError('BART Spiral: expected equal 5D video tensors')
    if not 0 <= alpha <= 0.1 or not 0.1 <= threshold <= 10.0:
        raise ValueError('BART Spiral: invalid parameters')
    ref = ref.to(x.device, x.dtype)
    # No GPU-to-CPU scalar reductions inside the model callback.
    if alpha == 0:
        return x, dict(shift=0, active=0., delta_rms=0.)
    ref, shift = _align(x,ref) if temporal_alignment else (ref,0)
    with torch.no_grad():
        valid = torch.isfinite(x) & torch.isfinite(ref)
        diff = torch.where(valid, ref - x, torch.zeros_like(x))
        norm = ref.float().std().clamp_min(1e-6)
        err = diff.float().square().mean(dim=1,keepdim=True).sqrt()/norm
        gate = (1-err/float(threshold)).clamp(0,1).to(x.dtype)
        gate = gate * valid.all(dim=1,keepdim=True).to(gate.dtype)
    out=x + float(alpha)*gate*diff
    metrics=dict(shift=shift, active=(gate>0).float().mean(),
                 delta_rms=(out.float()-x.float()).square().mean().sqrt())
    if not deferred:metrics={k:(float(v) if isinstance(v,torch.Tensor) else v) for k,v in metrics.items()}
    return out,metrics


def _automatic_reference(project):
    """Use exactly the previous approved latent; never guess a filename."""
    if not isinstance(project, str) or not project:
        return {'bart_spiral_path': AUTO_REFERENCE, 'bart_spiral_project':project,
                'bart_spiral_status': 'CONFIG_ONLY'}, 'AUTO: reference resolved in BART Director'
    from .native_cinema.engine import project_at, unpack
    p = project_at(project)
    if not p.state.exists():
        reason = 'NO_PROJECT'
    else:
        s = p.read()
        if not s.get('approved'):
            reason = 'NO_APPROVED_CLIP'
        else:
            entry = s['approved'][-1]
            obj = entry['objects']['latent']
            tensors = unpack(p.get(obj))  # hash verified by CinemaProject.get
            video = tensors.get('video')
            if not isinstance(video, torch.Tensor) or video.ndim != 5 or video.shape[1] != 24:
                raise ValueError('BART Spiral: approved clip has invalid H3 video latent')
            if not bool(torch.isfinite(video).all()):
                raise ValueError('BART Spiral: approved video latent is non-finite')
            _log(dict(event='AUTO_LOADED', project=project,
                      previous_clip=int(entry['index']), shape=list(video.shape),
                      reference_object=obj))
            return {'samples':video, 'bart_spiral_path':AUTO_REFERENCE, 'bart_spiral_project':project,
                    'bart_spiral_mode':'AUTO_PREVIOUS', 'bart_spiral_reference_object':obj}, \
                   f'AUTO: previous approved clip {entry["index"]} {tuple(video.shape)}'
    _log(dict(event='AUTO_NOT_AVAILABLE', project=project, reason=reason))
    return {'bart_spiral_path': AUTO_REFERENCE, 'bart_spiral_project':project, 'bart_spiral_status': reason}, \
           f'AUTO: {reason} (first clip uses unmodified H3 model)'


class BartSpiralReferenceLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'path_in_output': ('STRING', {'default': DEFAULT_REFERENCE})},
                'optional': {'project': ('STRING', {'default': ''})}}
    RETURN_TYPES=('LATENT', 'STRING')
    RETURN_NAMES=('REFERENCE','INFO')
    FUNCTION='execute'
    CATEGORY='BART / Spiral Test'
    def execute(self, path_in_output, project=''):
        p, relative = _safe_path(path_in_output)
        if relative == AUTO_REFERENCE:
            if str(path_in_output).strip() != AUTO_REFERENCE:
                _log(dict(event='REFERENCE_ALIAS_RECOVERED', original=str(path_in_output), normalized=AUTO_REFERENCE))
            return _automatic_reference(project)
        if not p.is_file():
            raise ValueError(f'BART Spiral: missing explicit reference: {relative}. Use {AUTO_REFERENCE} for BART clips.')
        data=load_file(str(p),device='cpu')
        for key in ('video','samples','latent','latents'):
            if key in data:
                x=data[key]
                if x.ndim != 5 or not bool(torch.isfinite(x).all()):
                    raise ValueError(f'BART Spiral: invalid {key} tensor shape/data')
                _log(dict(event='LOADED', source=relative, shape=list(x.shape), key=key))
                return ({'samples':x, 'bart_spiral_path':relative,
                         'bart_spiral_mode':'EXPLICIT'},
                        f'{relative}: {key} {tuple(x.shape)}')
        raise ValueError(f'BART Spiral: no 5D video latent key in {relative}')


class BartSpiralModelHook:
    """When MODEL is absent, acts as a config bridge to BART V3 Director."""
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'reference': ('LATENT',),
            'enabled': ('BOOLEAN',{'default':False}),
            'alpha': ('FLOAT',{'default':0.03,'min':0.,'max':0.1,'step':0.01}),
            'start_call': ('INT',{'default':7,'min':1,'max':300}),
            'end_call': ('INT',{'default':19,'min':1,'max':300}),
            'every_n_calls': ('INT',{'default':5,'min':1,'max':100}),
            'threshold': ('FLOAT',{'default':2.,'min':0.1,'max':10.,'step':0.1}),
            'temporal_alignment': ('BOOLEAN',{'default':True}),
            'intra_clip_memory': ('BOOLEAN',{'default':False}),
            'memory_alpha': ('FLOAT',{'default':0.015,'min':0.,'max':0.05,'step':0.005}),
            'memory_threshold': ('FLOAT',{'default':0.75,'min':0.05,'max':4.,'step':0.05})},
            'optional': {'model':('MODEL',)}}
    RETURN_TYPES=('MODEL','STRING','LATENT')
    RETURN_NAMES=('MODEL','SPIRAL_CONFIG','REFERENCE')
    FUNCTION='execute'
    CATEGORY='BART / Spiral Test'
    def execute(self, reference, enabled, alpha, start_call, end_call, every_n_calls, threshold, temporal_alignment, intra_clip_memory=False, memory_alpha=0.015, memory_threshold=0.75, model=None):
        if not isinstance(reference,dict):
            raise ValueError('BART Spiral: connect H3 Reference Loader to REFERENCE')
        if reference.get('bart_spiral_path') != AUTO_REFERENCE and not isinstance(reference.get('samples'),torch.Tensor):
            raise ValueError('BART Spiral: manual reference must contain a video tensor')
        relative=reference.get('bart_spiral_path')
        if relative is None:
            raise ValueError('BART Spiral: reference has no loader source path')
        _, relative=_safe_path(relative)
        cfg=dict(version=1, reference_path=relative, enabled=bool(enabled),alpha=float(alpha),
                 start_call=int(start_call),end_call=int(end_call),every_n_calls=int(every_n_calls),
                 threshold=float(threshold),temporal_alignment=bool(temporal_alignment),
                 intra_clip_memory=bool(intra_clip_memory),memory_alpha=float(memory_alpha),
                 memory_threshold=float(memory_threshold))
        validate_config(cfg)
        print(f"[BART SPIRAL] R4 BRIDGE enabled={cfg['enabled']} memory={cfg['intra_clip_memory']} alpha={cfg['alpha']} memory_alpha={cfg['memory_alpha']}", flush=True)
        _log(dict(event='CONFIG_BRIDGE', build=BART_SPIRAL_BUILD, config=dict(cfg)))
        updated=_attach(model,reference,**{k:cfg[k] for k in ('enabled','alpha','start_call','end_call','every_n_calls','threshold','temporal_alignment','intra_clip_memory','memory_alpha','memory_threshold')}) if model is not None else None
        return (updated,json.dumps(cfg,ensure_ascii=False),reference)


def validate_config(cfg):
    if not isinstance(cfg,dict) or cfg.get('version') != 1:
        raise ValueError('BART Spiral: invalid config version')
    _, _ = _safe_path(cfg.get('reference_path'))
    if not isinstance(cfg.get('enabled'),bool) or not isinstance(cfg.get('temporal_alignment'),bool):
        raise ValueError('BART Spiral: expected boolean switches')
    cfg.setdefault('intra_clip_memory',False)
    cfg.setdefault('memory_alpha',0.015)
    cfg.setdefault('memory_threshold',0.75)
    if type(cfg['intra_clip_memory']) is not bool:
        raise ValueError('BART Spiral: invalid intra_clip_memory toggle')
    if type(cfg['memory_alpha']) not in (int,float) or not 0<=cfg['memory_alpha']<=0.05:
        raise ValueError('BART Spiral: memory_alpha out of range')
    if type(cfg['memory_threshold']) not in (int,float) or not 0.05<=cfg['memory_threshold']<=4.0:
        raise ValueError('BART Spiral: memory_threshold out of range')
    for key in ('alpha','threshold'):
        if type(cfg.get(key)) not in (int,float): raise ValueError(f'BART Spiral: invalid {key}')
    if not 0 <= cfg['alpha'] <= .1 or not .1<=cfg['threshold']<=10.:
        raise ValueError('BART Spiral: strength or threshold outside safe test limits')
    for key in ('start_call','end_call','every_n_calls'):
        if type(cfg.get(key)) is not int or not 1<=cfg[key]<=300:
            raise ValueError(f'BART Spiral: invalid {key}')
    if cfg['start_call']>cfg['end_call']:
        raise ValueError('BART Spiral: start_call must not exceed end_call')
    return cfg


def _mix_h3_denoised(x, reference, alpha, threshold, temporal_alignment, latent_shapes=None, deferred=False):
    """Return a modified *video* prediction while preserving packed H3 audio exactly.

    ComfyUI H3 CFGGuider packs [B,24,T,H,W] and [B,32,...] into [B,1,N].
    A direct 5D-only hook never runs on this representation.
    """
    ref = reference['samples']
    mode = reference.get('bart_spiral_mode', 'EXPLICIT')
    if not isinstance(x,torch.Tensor):
        raise ValueError('unsupported H3 denoised type')
    if latent_shapes is not None and len(latent_shapes) >= 2 and x.ndim == 3:
        v_shape = tuple(latent_shapes[0])
        a_shape = tuple(latent_shapes[1])
        if len(v_shape)!=5 or v_shape[1]!=24 or x.shape[:2]!=(v_shape[0],1):
            raise ValueError('invalid H3 packed shape metadata')
        n=math.prod(v_shape[1:]); na=math.prod(a_shape[1:])
        if x.shape[-1] != n+na:
            raise ValueError('H3 video/audio packed length does not match shapes')
        video = x[..., :n].reshape(v_shape)
        audio = x[..., n:]
    elif x.ndim == 5:
        video = x; audio = None; n = None
    else:
        raise ValueError(f'unsupported denoised shape {tuple(x.shape)} (missing packed latent_shapes?)')
    if not isinstance(ref,torch.Tensor) or ref.ndim!=5:
        raise ValueError('missing 5D reference video')
    if video.shape[0:2]!=ref.shape[0:2] or video.shape[-2:]!=ref.shape[-2:]:
        raise ValueError(f'reference video channels/resolution differ: {tuple(ref.shape)} vs {tuple(video.shape)}')
    if mode=='AUTO_PREVIOUS':
        # Only the preceding approved clip's tail is relevant at a continuation boundary.
        # Never paste a past scene over the entire new video: that creates ghosting.
        overlap=min(2,int(video.shape[2]),int(ref.shape[2]))
        if overlap<1:raise ValueError('empty temporal reference')
        piece=video[:,:,:overlap]
        ref_piece=ref[:,:,-overlap:]
        corrected,metrics=spiral_mix(piece,ref_piece,alpha,threshold,
                                     temporal_alignment and overlap>=3, deferred=deferred)
        new_video=video.clone()
        new_video[:,:,:overlap]=corrected
        metrics['boundary_latent_frames']=overlap
    else:
        if tuple(ref.shape)!=tuple(video.shape):
            raise ValueError(f'explicit reference shape differs: {tuple(ref.shape)} vs {tuple(video.shape)}')
        new_video,metrics=spiral_mix(video,ref,alpha,threshold,temporal_alignment,deferred=deferred)
        metrics['boundary_latent_frames']=None
    if audio is None:return new_video,metrics
    out=torch.cat((new_video.reshape(x.shape[0],1,n),audio),dim=-1)
    return out,metrics


def _latent_shapes(args):
    raw_model=args.get('model')
    shapes=getattr(raw_model,'latent_shapes',None)
    if shapes is None and isinstance(args.get('model_options'),dict):
        shapes=args['model_options'].get('latent_shapes')
    return shapes


def _attach(model, reference, enabled, alpha, start_call, end_call, every_n_calls,
            threshold, temporal_alignment, intra_clip_memory=False,
            memory_alpha=0.015, memory_threshold=0.75):
    """Low-sync H3 post-CFG hook: GPU memory stays on GPU, metrics are deferred.

    This is still experimental x0 smoothing. Do not equate APPLIED with quality gain.
    ComfyUI's native live-preview OUTER_SAMPLE wrapper is not modified here.
    """
    if not enabled:
        return model
    if not hasattr(model,'clone') or not hasattr(model,'set_model_sampler_post_cfg_function'):
        raise ValueError('BART Spiral: model does not support the post-CFG callback')
    has_reference=isinstance(reference.get('samples'),torch.Tensor)
    if not has_reference and not intra_clip_memory:
        _log(dict(event='SKIPPED_NO_REFERENCE',reason=reference.get('bart_spiral_status','UNKNOWN')))
        return model
    reference_cpu=dict(reference)
    if has_reference:
        reference_cpu['samples']=reference['samples'].detach().cpu() # once, at setup
    patched=model.clone()
    run_id=uuid.uuid4().hex[:12]
    project=reference.get('bart_spiral_project','')
    state={'counter':0,'warned_shape':False,'memory_prev':None,'cached_reference':None,
           'pending':[],'gpu_device':None,'stats':{'calls':0,'memory':0,'boundary':0}}
    _log(dict(event='ENABLED',build=BART_SPIRAL_BUILD,run_id=run_id,project=project,
              shape=list(reference_cpu['samples'].shape) if has_reference else None,
              mode=reference.get('bart_spiral_mode'),alpha=alpha,from_call=start_call,
              to_call=end_call,every_n_calls=every_n_calls,
              intra_clip_memory=bool(intra_clip_memory),memory_alpha=memory_alpha,
              memory_threshold=memory_threshold))
    print(f'[BART SPIRAL] R4 HOOK active memory={bool(intra_clip_memory)} '
          f'previous_clip={has_reference}, interval={start_call}..{end_call}/{every_n_calls}',flush=True)

    def drain():
        # Never synchronize a live GPU stream to print diagnostic scalars.
        for item in list(state['pending']):
            end_event=item['event']
            if end_event is not None and not end_event.query():
                continue
            state['pending'].remove(item)
            gpu_ms=round(item['start'].elapsed_time(end_event),3) if end_event is not None else None
            for name,metrics in item['methods']:
                delta=metrics.get('delta_rms',0)
                delta=float(delta) if isinstance(delta,torch.Tensor) else float(delta)
                vals={k:(float(v) if isinstance(v,torch.Tensor) else v) for k,v in metrics.items()}
                event = ('APPLIED' if name=='boundary' else 'MEMORY_APPLIED') if delta>0 else ('NO_EFFECT' if name=='boundary' else 'MEMORY_NO_EFFECT')
                if delta>0:state['stats'][name]+=1
                _log(dict(event=event,build=BART_SPIRAL_BUILD,run_id=run_id,project=project,
                          method='PREVIOUS_CLIP_BOUNDARY' if name=='boundary' else 'SAME_CLIP_PREVIOUS_X0',
                          call=item['step'],cpu_enqueue_ms=round(item['cpu_ms'],3),gpu_ms=gpu_ms,
                          packed=item['packed'],**vals))

    def hook(args):
        x=args.get('denoised')
        if not isinstance(x,torch.Tensor):return x
        # Querying finished CUDA events is nonblocking and does not interfere
        # with Live Preview's own outer-sample wrapper.
        drain()
        state['counter']+=1
        step=state['counter']
        state['stats']['calls']+=1
        shapes=_latent_shapes(args)
        should_apply=(start_call<=step<=end_call and (step-start_call)%every_n_calls==0)
        old_video=state['memory_prev']
        if intra_clip_memory:
            try:
                current_video,_=unpack_video(x,shapes)
                # Critical R3 fix: never copy each x0 prediction to CPU!
                state['memory_prev']=current_video.detach().to(dtype=torch.float16,copy=True)
            except (ValueError,TypeError,RuntimeError) as err:
                if not state['warned_shape']:
                    _log(dict(event='MEMORY_UNAVAILABLE',build=BART_SPIRAL_BUILD,run_id=run_id,
                              project=project,call=step,error=str(err)))
                    state['warned_shape']=True
                state['memory_prev']=None
        if not should_apply:
            return x

        tick=time.perf_counter()
        on_gpu=x.is_cuda
        start_evt=end_evt=None
        if on_gpu:
            start_evt=torch.cuda.Event(enable_timing=True)
            end_evt=torch.cuda.Event(enable_timing=True)
            start_evt.record(torch.cuda.current_stream(x.device))
        updated=x
        methods=[]
        if has_reference:
            try:
                if state['cached_reference'] is None or state['cached_reference']['samples'].device!=x.device:
                    state['cached_reference']=dict(reference_cpu,samples=reference_cpu['samples'].to(
                        device=x.device,dtype=x.dtype,non_blocking=True))
                    _log(dict(event='REFERENCE_GPU_CACHED',build=BART_SPIRAL_BUILD,
                              run_id=run_id,project=project,shape=list(state['cached_reference']['samples'].shape)))
                updated,metrics=_mix_h3_denoised(updated,state['cached_reference'],alpha,threshold,
                                                  temporal_alignment,shapes,deferred=True)
                methods.append(('boundary',metrics))
            except (ValueError,RuntimeError,TypeError) as err:
                _log(dict(event='BOUNDARY_SKIPPED_ERROR',build=BART_SPIRAL_BUILD,
                          run_id=run_id,project=project,call=step,error=str(err)))
        if intra_clip_memory and old_video is not None:
            try:
                updated,metrics=memory_mix(updated,old_video,shapes,alpha=memory_alpha,
                                            threshold=memory_threshold,deferred=True)
                methods.append(('memory',metrics))
            except (ValueError,RuntimeError,TypeError) as err:
                _log(dict(event='MEMORY_SKIPPED_ERROR',build=BART_SPIRAL_BUILD,
                          run_id=run_id,project=project,call=step,error=str(err)))
        if on_gpu:end_evt.record(torch.cuda.current_stream(x.device))
        if methods:
            state['pending'].append(dict(step=step,event=end_evt,start=start_evt,methods=methods,
                                         cpu_ms=(time.perf_counter()-tick)*1000,
                                         packed=(x.ndim==3)))
        if step>=end_call+2:
            drain()
        return updated
    patched.set_model_sampler_post_cfg_function(hook)
    return patched


NODE_CLASS_MAPPINGS={'BartSpiralReferenceLoader':BartSpiralReferenceLoader,'BartSpiralModelHook':BartSpiralModelHook}
NODE_DISPLAY_NAME_MAPPINGS={'BartSpiralReferenceLoader':'H3 Reference Loader 𝘽𝘼𝙍𝙏','BartSpiralModelHook':'Spiral MODEL Probe 𝘽𝘼𝙍𝙏'}
