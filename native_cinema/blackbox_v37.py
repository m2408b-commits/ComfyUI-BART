"""Passive, opt-in telemetry for the BART integrated Director. No model edits."""
import hashlib,json,logging,os,re,uuid
from pathlib import Path
from .blackbox_v37_core import BlackBox, attach
LOG=logging.getLogger(__name__)
CONFIG=Path(__file__).resolve().parents[1]/'bart_blackbox_v37_config.json'
LIMIT=256*1024**2
LABELS={'main_sample','refine_sample','before_decode','main_decoded','final_decoded'}

def atomic(p,data):
    p=Path(p); tmp=p.with_name('.'+p.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with tmp.open('xb') as f:f.write(data)
        os.replace(tmp,p)
    finally:tmp.unlink(missing_ok=True)

def jsonfile(p,data):atomic(p,json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False).encode('utf-8'))

def root():
    import folder_paths
    return Path(folder_paths.get_output_directory())/'BART_BLACK_BOX_V37'

def reserve(project,ctx,spiral=None):
    """At most 3 attempted generations per activation, including failures; no project mutation."""
    try:
        if not CONFIG.is_file():return None
        cfg=json.loads(CONFIG.read_text(encoding='utf-8-sig'))
        if cfg.get('enabled') is not True:return None
        epoch=cfg['epoch']
        if not re.fullmatch('[a-f0-9]{32}',epoch):raise ValueError('invalid epoch')
        if spiral and spiral.get('enabled'):
            print('[BART BLACK BOX V37] skipped: active Spiral; original path unchanged',flush=True);return None
        parent=root()/epoch;parent.mkdir(parents=True,exist_ok=True)
        for i in range(1,4):
            p=parent/f'run_{i:02d}'
            try:p.mkdir()
            except FileExistsError:continue
            s=ctx['settings']; seed=(s['seed']+ctx['index']-1+s.get('attempt',0))%(2**64)
            meta={k:s.get(k) for k in ('model','video_vae','audio_vae','width','height','frames','steps','sampler','scheduler','motion','refiner','optimization','loras','attempt')}
            meta.update(project=project,clip=ctx['index'],revision=ctx['revision'],seed=str(seed),prompt_sha256=hashlib.sha256(ctx['prompt'].encode()).hexdigest(),film_cut=bool(ctx.get('film_cut')),schema=1,notes='Passive telemetry; callback sigma is nominal; no extra inference; old Probe A omitted for this capture.')
            jsonfile(p/'capture.json',meta)
            print(f'[BART BLACK BOX V37] CAPTURE {i}/3 clip={ctx["index"]} path={p}',flush=True)
            return f'{epoch}/run_{i:02d}'
        print('[BART BLACK BOX V37] limit 3/3; ordinary path restored',flush=True)
    except Exception as exc:LOG.warning('[BART BLACK BOX V37] reservation skipped: %s',exc)
    return None

def location(token):
    if not re.fullmatch(r'[a-f0-9]{32}/run_0[123]',token):raise ValueError('invalid capture token')
    p=root()/token
    if not (p/'capture.json').is_file():raise ValueError('capture not reserved')
    return p

class BartV37BlackBoxAttach:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'model':('MODEL',),'token':('STRING',),'stage':('STRING',)}}
    RETURN_TYPES=('MODEL',);FUNCTION='run';CATEGORY='BART/Native Cinema/internal'
    def run(self,model,token,stage):
        try:
            if stage not in ('main','refiner'):raise ValueError('unknown stage')
            p=location(token);m=json.loads((p/'capture.json').read_text(encoding='utf8'));r=m.get('refiner') or {}
            rec=BlackBox(p/stage,enabled=True,clip=m['clip'],stage=stage,seed_label=m['seed'],model_label=(r.get('refiner_model') or m['model']) if stage=='refiner' else m['model'],sampler_label=(r.get('sampler') or m['sampler']) if stage=='refiner' else m['sampler'],scheduler_label=(r.get('scheduler') or m['scheduler']) if stage=='refiner' else m['scheduler'],input_id=token,max_runs=1,max_steps=20,budget=LIMIT)
            return (attach(model,rec),)
        except Exception as exc:
            LOG.warning('[BART BLACK BOX V37] attach skipped: %s',exc);return (model,)

def record_latent(p,latent,label):
    import torch
    from safetensors.torch import save
    x=latent['samples'];parts=getattr(x,'tensors',None)
    if parts is None:
        if not getattr(x,'is_nested',False):raise ValueError('expected nested AV latent')
        parts=x.unbind()
    if len(parts)!=2 or parts[0].ndim!=5 or parts[0].shape[1]!=24 or parts[1].ndim!=4 or parts[1].shape[1]!=32:raise ValueError('unknown AV structure')
    if sum(t.numel()*t.element_size() for t in parts)+65536>LIMIT:raise ValueError('latent exceeds cap')
    data={k:t.detach().to('cpu',copy=True).contiguous() for k,t in zip(('video','audio'),parts)}
    if not all(bool(torch.isfinite(t).all()) for t in data.values()):raise ValueError('nonfinite latent')
    raw=save(data);atomic(p/(label+'.safetensors'),raw)
    jsonfile(p/(label+'.json'),{'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw),'tensors':{k:{'shape':list(t.shape),'dtype':str(t.dtype)} for k,t in data.items()}})

class BartV37BlackBoxLatent:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'latent':('LATENT',),'token':('STRING',),'label':('STRING',)}}
    RETURN_TYPES=('LATENT',);FUNCTION='run';CATEGORY='BART/Native Cinema/internal'
    def run(self,latent,token,label):
        try:
            if label not in LABELS:raise ValueError('invalid label')
            record_latent(location(token),latent,label)
        except Exception as exc:LOG.warning('[BART BLACK BOX V37] latent capture skipped: %s',exc)
        return (latent,)

def record_images(p,images,label):
    import torch
    from safetensors.torch import save
    if images.ndim!=4 or images.shape[-1]!=3 or len(images)<1:raise ValueError('unknown IMAGE format')
    p=p/label;p.mkdir(exist_ok=False)
    n,h,w,c=images.shape;framebytes=h*w*c; exact=sorted({0,n//2,n-1})
    # Full native resolution. Preserve three original floating frames, and all 8-bit frames when within budget.
    exact_cost=len(exact)*framebytes*images.element_size()+65536
    if exact_cost>LIMIT//2:exact=[];exact_cost=0
    max_n=min(n,max(0,(LIMIT-exact_cost-1024**2)//(framebytes+256)))
    if max_n<1:raise ValueError('image exceeds capture budget')
    idx=sorted({round(i*(n-1)/max(1,max_n-1)) for i in range(max_n)})
    files=[]; used=0
    def write(name,data,indices,kind):
        nonlocal used
        raw=save({'frames':data.contiguous()})
        if used+len(raw)>LIMIT:raise ValueError('frame capture cap')
        atomic(p/name,raw);used+=len(raw);files.append(dict(file=name,indices=indices,kind=kind,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
    for i in exact:
        t=images[i:i+1].detach().to('cpu',copy=True)
        if not bool(torch.isfinite(t).all()):raise ValueError('nonfinite image')
        write(f'exact_{i:04d}.safetensors',t,[i],'original_dtype')
    for j in range(0,len(idx),8):
        ids=idx[j:j+8];frames=[]
        for i in ids:
            t=images[i:i+1].detach().to('cpu',dtype=torch.float32,copy=True)
            if not bool(torch.isfinite(t).all()):raise ValueError('nonfinite image')
            frames.append(t.clamp(0,1).mul(255).round().to(torch.uint8))
        write(f'rgb_{j:04d}.safetensors',torch.cat(frames),ids,'rgb8_round_clamp')
    jsonfile(p/'frames.json',dict(shape=list(images.shape),original_dtype=str(images.dtype),indices=idx,all_frames=len(idx)==n,exact_indices=exact,bytes=used,files=files,semantics='Decoded image before video encoding. RGB8 is rounded/clamped; exact samples retain original dtype.'))

class BartV37BlackBoxImages:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'images':('IMAGE',),'token':('STRING',),'label':('STRING',)}}
    RETURN_TYPES=('IMAGE',);FUNCTION='run';CATEGORY='BART/Native Cinema/internal'
    def run(self,images,token,label):
        try:
            if label not in LABELS:raise ValueError('invalid label')
            record_images(location(token),images,label)
            print(f'[BART BLACK BOX V37] {label} saved',flush=True)
        except Exception as exc:LOG.warning('[BART BLACK BOX V37] image capture skipped: %s',exc)
        return (images,)
