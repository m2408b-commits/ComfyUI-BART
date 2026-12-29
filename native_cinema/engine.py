"""BART V3 orchestration: independent code using public ComfyUI native nodes."""
import hashlib, json, re, uuid, tempfile, os
from pathlib import Path
from .core import CinemaProject, StateError, canonical, atomic

MODELS=('minimax_h3_ref2va_pruned_int8_convrot.safetensors','minimax_h3_ref2va_pruned_w6a8.safetensors','minimax_h3_ref2va_pruned_fp8_scaled.safetensors','minimax_h3_ref2va_pruned_bf16.safetensors','minimax_h3_ref2va_bf16.safetensors','minimax_h3_ref2va_int8_convrot.safetensors')
CLIP='qwen3vl_32b_minimax_h3_int8_convrot.safetensors'
VIDEO_VAE='minimax_h3_video_vae_fp16.safetensors'
AUDIO_VAE='minimax_h3_audio_vae_fp32.safetensors'
NATIVE=('UNETLoader','CLIPLoader','VAELoader','MiniMaxH3ReferenceToVideo','RandomNoise','KSamplerSelect','BasicScheduler','BasicGuider','SamplerCustomAdvanced','VAEDecode','VAEDecodeAudio','CreateVideo')
DEFAULT_SCRIPT='Cinematic, photorealistic shot of a stone castle in a forest at sunrise. Slow stable camera movement, natural light and realistic detail. Ambient birds and wind.\n===\nContinue the same shot with a smooth forward camera movement towards the castle gate. Maintain lighting and scene identity.\n===\nContinue the same shot through the gate, revealing the courtyard. Natural ambient sound.'

def split_scenes(text):
    scenes=[s.strip() for s in re.split(r'^\s*={3,}\s*$',text,flags=re.M) if s.strip()]
    if not 1<=len(scenes)<=128: raise ValueError('BART: očekávám 1–128 neprázdných scén oddělených ===.')
    return scenes

def project_at(name):
    import folder_paths
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',name): raise ValueError('BART: název projektu smí obsahovat jen A-Z, čísla, _ a -.')
    return NativeProject(Path(folder_paths.get_output_directory())/'BART_V3'/name)

class NativeProject(CinemaProject):
    ARTIFACTS={'video','latent','motion','metadata'}
    def context(self):
        s=self.read();i=len(s['approved'])
        if i>=len(s['spec']['scenes']): raise StateError('Projekt je dokončen.')
        prev=s['approved'][-1] if i else None
        return {'index':i+1,'prompt':s['spec']['scenes'][i],'previous':prev['objects'] if prev else {},'settings':s['spec']['settings'],'revision':s['revision']}
    def publish(self, obj, label):
        b=self.get(obj); out=self.root/'renders';out.mkdir(exist_ok=True)
        path=out/f'{label}_{obj[:12]}.mp4'
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=obj: atomic(path,b)
        return path

def pack(tensors):
    from safetensors.torch import save
    return save({k:v.detach().cpu().contiguous().clone() for k,v in tensors.items()})
def unpack(data):
    from safetensors.torch import load
    return load(data)
def master_bytes(image):
    import torch
    if image is None:return b'BART_TEXT_ONLY_V3'
    if image.ndim!=4 or image.shape[-1]!=3 or image.shape[0]<1 or not torch.isfinite(image[:1]).all(): raise ValueError('BART: reference musí být platný RGB IMAGE.')
    return pack({'image':image[:1].float()})

def sampling_choices(kind):
    try:
        import nodes
        cls=nodes.NODE_CLASS_MAPPINGS.get('KSamplerSelect' if kind=='sampler' else 'BasicScheduler')
        field='sampler_name' if kind=='sampler' else 'scheduler'
        if cls is not None and hasattr(cls,'INPUT_TYPES'):
            values=cls.INPUT_TYPES()['required'][field][0]
            if isinstance(values,(list,tuple)) and values:return list(values)
    except (ImportError,KeyError,AttributeError,TypeError):pass
    try:
        import comfy.samplers as cs
    except ImportError:
        return ['res_multistep','euler'] if kind=='sampler' else ['simple','beta','normal']
    values=list(cs.KSampler.SAMPLERS if kind=='sampler' else cs.KSampler.SCHEDULERS)
    if not values: raise RuntimeError('BART: empty ComfyUI '+kind+' registry')
    return values

def sampling_schema(kind,preferred):
    values=sampling_choices(kind)
    return (values,{'default':preferred if preferred in values else values[0]})

def validate_settings(settings):
    w,h,n=settings['width'],settings['height'],settings['frames']
    if w%32 or h%32 or not 256<=w<=1920 or not 256<=h<=1920 or w*h>1920*1088:raise ValueError('BART: rozměry musí být násobky 32, maximálně plocha 1920×1088.')
    if not 39<=n<=719 or (n-5)%17:raise ValueError('BART: délka musí být 39–719 snímků na mřížce 17k+5.')
    if settings['model'].replace('\\','/').rsplit('/',1)[-1] not in MODELS:raise ValueError('BART: vyber čistý oficiální REF2VA checkpoint, ne Turbo/merge.')
    if not 1<=settings['steps']<=50:raise ValueError('BART: počet kroků musí být 1–50.')
    if settings['motion'] not in ('OFF','VIDEO_REF'):raise ValueError('BART: neplatný režim paměti.')

def model_preflight(settings):
    import folder_paths,nodes
    missing=[n for n in NATIVE if n not in nodes.NODE_CLASS_MAPPINGS]
    if missing:raise RuntimeError('BART: aktualizuj ComfyUI, chybí: '+', '.join(missing))
    for key,folders in [('model',('diffusion_models','unet')),('clip',('text_encoders','clip')),('video_vae',('vae',)),('audio_vae',('vae',))]:
        available=set()
        for folder in folders:
            try:available.update(folder_paths.get_filename_list(folder))
            except (KeyError,ValueError):pass
        if key=='model' and settings[key].startswith('checkpoints|'):
            if settings[key].split('|',1)[1] not in folder_paths.get_filename_list('checkpoints'):raise FileNotFoundError(settings[key])
            continue
        if settings[key] not in available:raise FileNotFoundError(f'BART: chybí {key}: {settings[key]}')

def compose_prompt(scene, has_image, has_motion):
    intro=[]
    if has_image:intro.append('Use <Picture 1> as the stable visual identity and appearance reference.')
    if has_motion:intro.append('Continue naturally from the ending motion, camera direction and environment of <Video 1>. Do not replay the reference; generate the next moment.')
    return '\n'.join(intro+[scene])

def build_graph(g, project, ctx, has_image, has_motion):
    """Construct only native sampling nodes and our storage adapters; no Extender."""
    s=ctx['settings']; add=g.node
    model=add('UNETLoader','model',unet_name=s['model'],weight_dtype='default').out(0)
    clip=add('CLIPLoader','text',clip_name=s['clip'],type='minimax',device='default').out(0)
    vae=add('VAELoader','video_vae',vae_name=s['video_vae']).out(0)
    avae=add('VAELoader','audio_vae',vae_name=s['audio_vae']).out(0)
    kw={'clip':clip,'vae':vae,'audio_vae':avae,'prompt':compose_prompt(ctx['prompt'],has_image,has_motion),'width':s['width'],'height':s['height'],'length':s['frames'],'ref_image_size':'match'}
    if has_image or has_motion:
        refs=add('BartV3ReadMemory','memory',project=project,revision=ctx['revision'])
        if has_image:kw['ref_images.ref_image_0']=refs.out(0)
        if has_motion:kw['ref_videos.ref_video_0']=refs.out(1)
    cond=add('MiniMaxH3ReferenceToVideo','condition',**kw)
    guide=add('BasicGuider','guide',model=model,conditioning=cond.out(0)).out(0)
    seed=(s['seed']+ctx['index']-1+s.get('attempt',0))%(2**64)
    noise=add('RandomNoise','noise',noise_seed=seed).out(0)
    sampler=add('KSamplerSelect','sampler',sampler_name=s['sampler']).out(0)
    sigmas=add('BasicScheduler','schedule',model=model,scheduler=s['scheduler'],steps=s['steps'],denoise=1.0).out(0)
    latent=add('SamplerCustomAdvanced','sample',noise=noise,guider=guide,sampler=sampler,sigmas=sigmas,latent_image=cond.out(1)).out(0)
    images=add('BARTFastVAEDecode','decode_video',samples=latent,vae=vae,sharpen_strength=0.15).out(0)
    audio=add('VAEDecodeAudio','decode_audio',samples=latent,vae=avae).out(0)
    video=add('CreateVideo','mux',images=images,audio=audio,fps=24.0).out(0)
    final=add('BartV3StageClip','stage',project=project,revision=ctx['revision'],index=ctx['index'],seed=str(seed),latent=latent,images=images,video=video)
    return {'result':(final.out(0),final.out(1)), 'expand':g.finalize()}

class BartV3ReadMemory:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'project':('STRING',),'revision':('INT',)}}
    RETURN_TYPES=('IMAGE','IMAGE');FUNCTION='run';CATEGORY='BART/Native Cinema/internal'
    @classmethod
    def IS_CHANGED(cls,**kw):return float('nan')
    def run(self,project,revision):
        p=project_at(project);s=p.read()
        if s['revision']!=revision:raise StateError('BART: stav projektu se mezitím změnil.')
        raw=p.get(s['spec']['master']); image=None if raw==b'BART_TEXT_ONLY_V3' else unpack(raw)['image']
        tail=unpack(p.get(s['approved'][-1]['objects']['motion']))['frames'].float().div_(255) if s['approved'] else None
        return image,tail

def pack_latent(latent):
    import torch
    x=latent['samples']
    if not getattr(x,'is_nested',False):raise ValueError('BART: očekávám společný H3 audio-video latent.')
    parts=getattr(x,'tensors',None)
    if parts is None:parts=x.unbind()
    if len(parts)!=2 or parts[0].ndim!=5 or parts[0].shape[1]!=24 or parts[1].shape[1]!=32:raise ValueError('BART: neočekávaná H3 latentní struktura.')
    if not all(torch.isfinite(t).all() for t in parts):raise ValueError('BART: latent obsahuje NaN/Inf.')
    return pack({'video':parts[0],'audio':parts[1]})

def adaptive_motion_tail(images):
    """Choose a native-grid, contiguous suffix without loading another AI model.

    This is a lightweight CPU heuristic, NOT a perceptual face-quality model or
    a temporal-overlap generator. Never select an earlier interval that would
    silently jump backwards in time. Keep a minimum of 39 frames for H3.
    """
    import torch
    from time import perf_counter
    started=perf_counter()
    n=int(images.shape[0])
    if n<39:raise ValueError('BART: pohybová paměť vyžaduje alespoň 39 snímků.')
    candidates=[x for x in (39,56,73,90) if x<=n]
    # Analyze at most 90 frames; sample only a tiny luminance thumbnail.
    # Device-to-CPU transfer is <1 MB, even for Full HD generation.
    with torch.no_grad():
        sample=images[-min(n,90):,::max(1,images.shape[1]//48),::max(1,images.shape[2]//48),:3]
        # Cap spatial samples in case of unusually large dimensions.
        sample=sample[:,:48,:48].detach().to(device='cpu',dtype=torch.float32)
        lum=(sample[...,0]*.299+sample[...,1]*.587+sample[...,2]*.114)
        change=(lum[1:]-lum[:-1]).abs().mean(dim=(1,2)) if len(lum)>1 else torch.zeros(1)
        # Frame-to-frame differences indicate activity, not necessarily errors.
        motion=float(change.median()) if change.numel() else 0.0
        # Instability proxy: unusually large abrupt jumps near the boundary.
        recent=change[-min(8,len(change)):]
        spike=float(recent.max()) if recent.numel() else 0.0
        baseline=max(0.012, motion)
        unstable=bool(spike>max(.18,baseline*5))
    if n==39:chosen=39
    elif unstable:chosen=39
    elif motion>.09:chosen=min(39,candidates[-1])
    elif motion>.035:chosen=max(x for x in candidates if x<=56)
    elif motion>.012:chosen=max(x for x in candidates if x<=73)
    else:chosen=candidates[-1]
    # All selected frames are contiguous and end on the final actual frame.
    # Bound transient float allocations to four frames. Copy before in-place
    # arithmetic: decoded images may also be used by the video encoder.
    src=images[-chosen:].detach()
    tail=torch.empty(src.shape, dtype=torch.uint8, device='cpu')
    for i in range(0,chosen,4):
        chunk=src[i:i+4].to(device='cpu',copy=True)
        chunk.clamp_(0,1).mul_(255).round_()
        tail[i:i+4].copy_(chunk)
    diagnostics={'algorithm':'adaptive_cpu_v1','available_frames':n,'tail_frames':chosen,
                 'median_motion':round(motion,6),'boundary_spike':round(spike,6),
                 'boundary_unstable':unstable,'quality_limit':'heuristic_only_no_face_validation',
                 'analysis_ms':round((perf_counter()-started)*1000,2),'tail_start_frame':n-chosen,
                 'tail_end_frame':n-1,'selection_policy':'contiguous_suffix'}
    return tail,diagnostics


class BartV3StageClip:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'project':('STRING',),'revision':('INT',),'index':('INT',),'seed':('STRING',),'latent':('LATENT',),'images':('IMAGE',),'video':('VIDEO',)}}
    RETURN_TYPES=('STRING','STRING');RETURN_NAMES=('VIDEO_PATH','STATUS');FUNCTION='run';CATEGORY='BART/Native Cinema/internal'
    @classmethod
    def IS_CHANGED(cls,**kw):return float('nan')
    def run(self,project,revision,index,seed,latent,images,video):
        import torch
        from time import perf_counter
        from comfy_api.latest import Types
        started=perf_counter(); last=started
        from .performance import log as perf_log
        perf_log('video_stage_enter',clip_index=index,image_shape=list(images.shape))
        def timing(label):
            nonlocal last
            now=perf_counter(); print(f'[BART APPROVAL PERF] clip={index} {label}={now-last:.3f}s total={now-started:.3f}s',flush=True); last=now
        p=project_at(project);ctx=p.context()
        if ctx['revision']!=revision or ctx['index']!=index or p.read()['pending']:raise StateError('BART: zastaralý kandidát.')
        if images.ndim!=4 or images.shape[-1]!=3 or images.shape[0]<39 or not all(torch.isfinite(chunk).all() for chunk in images.split(8)):raise ValueError('BART: neplatné dekódované snímky.')
        timing('validate_frames')
        selected, motion_info=adaptive_motion_tail(images)
        timing('motion_tail')
        print(f'[BART TEMPORAL] Klip {index}: dostupných={motion_info["available_frames"]}, '
              f'uloženo={motion_info["tail_frames"]}, rozsah={motion_info["tail_start_frame"]}..{motion_info["tail_end_frame"]}, '
              f'pohyb={motion_info["median_motion"]:.6f}, skok={motion_info["boundary_spike"]:.6f}, '
              f'nestabilní={"ANO" if motion_info["boundary_unstable"] else "NE"}, '
              f'analýza={motion_info["analysis_ms"]:.2f} ms; použití při generování dalšího klipu zatím neověřeno',flush=True)
        tail=pack({'frames':selected})
        timing('pack_motion')
        lat=pack_latent(latent)
        timing('pack_latent')
        with tempfile.TemporaryDirectory(dir=p.root) as tmp:
            file=Path(tmp)/'candidate.mp4'
            video.save_to(str(file),format=Types.VideoContainer('mp4'),codec=Types.VideoCodec('h264'))
            timing('encode_mp4')
            data=file.read_bytes()
            timing('read_mp4')
            if not data:raise StateError('BART: prázdné video.')
        meta=canonical({'index':index,'seed':seed,'frames':int(images.shape[0]),'fps':24,'shape':list(images.shape),'motion':'decoded_video_reference_not_latent_fusion','tail_dtype':'uint8','tail_frames':motion_info['tail_frames'],'adaptive_motion':motion_info})
        ctx['actual_seed']=seed
        token=p.stage(ctx,{'video':data,'latent':lat,'motion':tail,'metadata':meta})
        timing('store_and_verify')
        candidate=p.read()['pending']; path=p.publish(candidate['objects']['video'],f'candidate_{index:03d}')
        timing('publish_preview')
        return str(path),f'Klip {index} čeká na schválení. Token: {token}'

class BartNativeCinemaStudioV3:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'project':('STRING',{'default':'Cinema_V3_Test'}),'action':(['GENERATE','APPROVE','REJECT','INVALIDATE_FROM','EXPORT','STATUS'],),'approval_token':('STRING',{'default':''}),'invalidate_from':('INT',{'default':1,'min':1,'max':128}),'scene_script':('STRING',{'multiline':True,'default':DEFAULT_SCRIPT}),'model':('STRING',{'default':MODELS[0]}),'clip':('STRING',{'default':CLIP}),'video_vae':('STRING',{'default':VIDEO_VAE}),'audio_vae':('STRING',{'default':AUDIO_VAE}),'width':('INT',{'default':1120,'min':256,'max':1920,'step':32}),'height':('INT',{'default':640,'min':256,'max':1920,'step':32}),'frames':('INT',{'default':124,'min':39,'max':719,'step':17}),'steps':('INT',{'default':25,'min':1,'max':50}),'seed':('INT',{'default':123456,'min':0,'max':2**64-1,'control_after_generate':False}),'sampler':sampling_schema('sampler','res_multistep'),'scheduler':sampling_schema('scheduler','simple'),'motion':(['OFF','VIDEO_REF'],),'attempt':('INT',{'default':0,'min':0,'max':100000})},'optional':{'reference_image':('IMAGE',)}}
    RETURN_TYPES=('STRING','STRING');RETURN_NAMES=('VIDEO_PATH','STATUS');FUNCTION='run';CATEGORY='BART/Native Cinema'
    @classmethod
    def IS_CHANGED(cls,**kw):return float('nan')
    def run(self,project,action,approval_token,invalidate_from,scene_script,model,clip,video_vae,audio_vae,width,height,frames,steps,seed,sampler,scheduler,motion,attempt,reference_image=None):
        p=project_at(project)
        if action!='GENERATE':
            if not p.state.exists():raise StateError('BART: projekt zatím neexistuje.')
            if action in ('APPROVE','REJECT'):
                p.decide(approval_token.strip(),action=='APPROVE')
                if action=='APPROVE':
                    # Gallery detector runs only after a committed approval; it is CPU-only.
                    from .character_memory import on_approved
                    on_approved(project,len(p.read()['approved']))
            elif action=='INVALIDATE_FROM':p.invalidate_from(invalidate_from)
            elif action=='EXPORT':return export_project(p)
            s=p.read();pending=s['pending'];last=pending or (s['approved'][-1] if s['approved'] else None)
            path=str(p.publish(last['objects']['video'],f'candidate_{last["index"]:03d}')) if last else ''
            return path,f'Schváleno {len(s["approved"])}/{len(s["spec"]["scenes"])}; '+(f'čeká klip {pending["index"]}; token: {pending["token"]}' if pending else 'žádný čekající klip')
        settings=dict(model=model,clip=clip,video_vae=video_vae,audio_vae=audio_vae,width=width,height=height,frames=frames,steps=steps,seed=seed,sampler=sampler,scheduler=scheduler,motion=motion)
        validate_settings(settings);model_preflight(settings)
        master=master_bytes(reference_image);s=p.initialize(split_scenes(scene_script),master,settings)
        if s['pending']:raise StateError('BART: nejdřív schval nebo zamítni čekající klip jeho tokenem.')
        ctx=p.context();ctx['settings']=dict(ctx['settings'],attempt=attempt)
        from comfy_execution.graph_utils import GraphBuilder
        return build_graph(GraphBuilder(),project,ctx,master!=b'BART_TEXT_ONLY_V3',bool(ctx['previous']) and motion=='VIDEO_REF')

def export_project(p):
    from ..nodes import video_join as join
    import shutil
    with p.lock():
        s=p.read()
        if not s['approved']:raise StateError('BART: není schválený žádný klip.')
        paths=[p.publish(a['objects']['video'],f'approved_{a["index"]:03d}') for a in s['approved']]
        target=p.root/'renders'/f'film_{s["revision"]:06d}.mp4';tmp=target.with_name(f'.{uuid.uuid4().hex}.mp4')
        try:
            ps=[join.probe(x) for x in paths]
            copy=join.compatible(ps,'mp4')
            exe=shutil.which('ffmpeg') or join.export.executable('mp4','h264',True)
            if copy:join.concat(exe,paths,tmp)
            else:join.encode(exe,paths,ps,tmp,18,'cinema')
            os.replace(tmp,target)
        finally:tmp.unlink(missing_ok=True)
        return str(target),f'Export {len(paths)} schválených klipů. Bez automatického prolínání či ořezu švů.'

class BartV3CinemaOutput:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'video_path':('STRING',{'forceInput':True}),'status':('STRING',{'forceInput':True})}}
    RETURN_TYPES=();FUNCTION='show';OUTPUT_NODE=True;CATEGORY='BART/Native Cinema'
    @classmethod
    def IS_CHANGED(cls,**kw):return float('nan')
    def show(self,video_path,status):
        import folder_paths
        root=Path(folder_paths.get_output_directory()).resolve();path=Path(video_path).resolve() if video_path else None
        payload={'status':[status]}
        if path:
            rel=path.relative_to(root)
            if rel.parts[0]!='BART_V3' or path.suffix.lower()!='.mp4' or not path.is_file():raise ValueError('BART: neplatný výstup.')
            payload['video']=[{'filename':path.name,'subfolder':str(rel.parent).replace('\\','/'),'type':'output'}]
        return {'ui':payload}
