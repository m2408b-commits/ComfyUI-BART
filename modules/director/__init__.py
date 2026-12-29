import os, re, json
from functools import lru_cache
from pathlib import Path
import folder_paths
import comfy.sd
import torch
from aiohttp import web
from server import PromptServer

DEFAULT = 'diffusion_models||minimax_h3_ref2va_int8_convrot.safetensors'
DTYPES = ['default','fp8_e4m3fn','fp8_e4m3fn_fast','fp8_e5m2']
KINDS = ('diffusion_models','checkpoints')

def roots(kind):
    return list(folder_paths.get_folder_paths(kind))

def resolve(key):
    kind, slot, rel = key.split('|',2)
    if kind not in KINDS or not rel or Path(rel).is_absolute() or '..' in Path(rel.replace('\\','/')).parts:
        raise ValueError('BART: Neplatný výběr modelu.')
    if slot == '':
        p=folder_paths.get_full_path(kind,rel)
        if not p: raise FileNotFoundError(rel)
        return kind,Path(p)
    rr=roots(kind); i=int(slot)
    if i<0 or i>=len(rr): raise ValueError('BART: Složka se změnila; obnov seznam.')
    base=Path(rr[i]).resolve(); path=base/rel
    # Registered model roots can contain symlinks, as in Stability Matrix.
    if not path.is_file(): raise FileNotFoundError(rel)
    return kind,path

# Read only the bounded Safetensors JSON header, not tensor data.
# Native ComfyUI identifies MiniMax H3 by video_patch_proj + condition_proj,
# and distinguishes the AV model by audio_patch_proj.
@lru_cache(maxsize=512)
def _architecture(path, size, mtime_ns):
    if Path(path).suffix.lower() not in ('.safetensors', '.sft'):
        return 'unknown'
    try:
        with open(path, 'rb') as f:
            n = int.from_bytes(f.read(8), 'little')
            if not 2 <= n <= min(100_000_000, size - 8):
                return 'unknown'
            raw = f.read(n)
            if len(raw) != n:
                return 'unknown'
            header = json.loads(raw)
        if not isinstance(header, dict):
            return 'unknown'
        keys = {k for k,v in header.items() if k != '__metadata__' and isinstance(v,dict) and 'shape' in v and 'data_offsets' in v}
        for key in keys:
            if not key.endswith('video_patch_proj.weight'):
                continue
            prefix = key[:-len('video_patch_proj.weight')]
            if prefix and not prefix.endswith('.'):
                continue
            if prefix+'condition_proj.weight' in keys:
                return 'h3_av' if prefix+'audio_patch_proj.weight' in keys else 'h3_image'
        return 'other' if keys else 'unknown'
    except (OSError, ValueError, TypeError, UnicodeError):
        return 'unknown'

def architecture(path, stat=None):
    try:
        stat = stat or path.stat()
        return _architecture(str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    except OSError:
        return 'unknown'


def _safe_int(value):
    try:
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            return int(value)
        s = str(value).strip()
        if not s:
            return None
        return int(float(s))
    except (TypeError, ValueError, OverflowError):
        return None

def _safe_float(value):
    try:
        if isinstance(value, bool):
            return None
        n = float(value)
        return n if __import__('math').isfinite(n) else None
    except (TypeError, ValueError, OverflowError):
        return None

def _profile_from_mapping(data):
    if not isinstance(data, dict):
        return {}
    out = {}
    for key, value in data.items():
        lk = str(key).strip().lower()
        if lk in {'steps', 'step', 'num_steps', 'sample_steps', 'sampling_steps', 'recommended_steps', 'num_inference_steps', 'inference_steps'}:
            n = _safe_int(value)
            if n is not None:
                out['steps'] = n
        elif lk in {'cfg', 'cfg_scale', 'guidance', 'guidance_scale'}:
            n = _safe_float(value)
            if n is not None:
                out['cfg'] = n
        elif lk in {'sampler', 'sampler_name', 'sampling_method', 'k_sampler'}:
            s = str(value).strip()
            if s:
                out['sampler'] = s
        elif lk in {'scheduler', 'scheduler_name', 'schedule', 'sampling_schedule'}:
            s = str(value).strip()
            if s:
                out['scheduler'] = s
    return out

def _merge_profile(dst, src):
    for k in ('steps', 'cfg', 'sampler', 'scheduler'):
        if k not in dst and k in src:
            dst[k] = src[k]

@lru_cache(maxsize=512)
def _metadata_profile(path, size, mtime_ns):
    if Path(path).suffix.lower() not in ('.safetensors', '.sft'):
        return {}
    try:
        with open(path, 'rb') as f:
            n = int.from_bytes(f.read(8), 'little')
            if not 2 <= n <= min(100_000_000, size - 8):
                return {}
            raw = f.read(n)
            if len(raw) != n:
                return {}
            header = json.loads(raw)
        md = header.get('__metadata__')
        if not isinstance(md, dict):
            return {}
        out = _profile_from_mapping(md)
        for value in md.values():
            if isinstance(value, dict):
                _merge_profile(out, _profile_from_mapping(value))
            elif isinstance(value, str):
                s = value.strip()
                if s.startswith('{') and s.endswith('}'):
                    try:
                        nested = json.loads(s)
                    except (TypeError, ValueError):
                        nested = None
                    if isinstance(nested, dict):
                        _merge_profile(out, _profile_from_mapping(nested))
        return out
    except (OSError, ValueError, TypeError, UnicodeError):
        return {}

def metadata_profile(path, stat=None):
    try:
        stat = stat or path.stat()
        return _metadata_profile(str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    except OSError:
        return {}

def catalog():
    out=[]; seen=set()
    for kind in KINDS:
        for i,root in enumerate(roots(kind)):
            root=Path(root)
            category='Checkpoints' if kind=='checkpoints' else ('UNET' if root.name.lower()=='unet' else 'Diffusion Models' if root.name.lower()=='diffusion_models' else 'Ostatní složky')
            for directory,dirs,files in os.walk(root,followlinks=False):
                dirs[:]=[d for d in dirs if not d.startswith('.')]
                for f in files:
                    p=Path(directory)/f
                    if p.suffix.lower() not in {'.safetensors','.ckpt','.pt','.pt2','.bin','.pth','.sft','.gguf'}:continue
                    try:
                        stat=p.stat(); real=str(p.resolve()); rel=p.relative_to(root).as_posix()
                    except OSError:continue
                    # Keep entries in different categories so folder filters still work.
                    if (category,real) in seen:continue
                    seen.add((category,real)); low=rel.lower(); arch=architecture(p,stat)
                    out.append({'key':f'{kind}|{i}|{rel}','name':rel,'category':'GGUF' if p.suffix.lower()=='.gguf' else category,'folder':root.name,'bytes':stat.st_size,'h3':arch=='h3_av', 'architecture':arch, 'gguf':p.suffix.lower()=='.gguf','quant':next((x.upper() for x in ['int8','fp8','bf16','fp16','fp32','q4','q5','q8'] if x in low),'nezjištěno'),'metadata_profile':metadata_profile(p,stat)})
    return sorted(out,key=lambda x:(x['category'],x['name'].lower()))

@PromptServer.instance.routes.get('/bart_h3_director/models')
async def models(request):
    import asyncio
    return web.json_response(await asyncio.to_thread(catalog))

class BartH3DirectorConsole:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'model_key':('STRING',{'default':DEFAULT}), 'weight_dtype':(DTYPES,), 'allow_unverified':('BOOLEAN',{'default':False})}}
    RETURN_TYPES=('MODEL',)
    FUNCTION='load'
    CATEGORY='BART CINEMA/H3'
    DESCRIPTION='H3 Director Console; model loader and frontend control panel for the BART FIELD FIX workflow.'
    @classmethod
    def IS_CHANGED(cls,model_key,weight_dtype,allow_unverified):
        try:
            _,p=resolve(model_key);s=p.stat();return str(p.resolve())+':'+str(s.st_mtime_ns)+':'+str(s.st_size)
        except Exception:return float('nan')
    def load(self,model_key,weight_dtype,allow_unverified=False):
        kind,p=resolve(model_key)
        if p.suffix.lower()=='.gguf':raise ValueError('BART: GGUF vyžaduje samostatný kompatibilní GGUF loader; v této verzi jen katalog.')
        if not allow_unverified and architecture(p) != 'h3_av':raise ValueError('BART: Hlavička nepotvrzuje MiniMax H3 video/audio. Ověř kompatibilitu nebo povol neověřený model.')
        options={}
        if weight_dtype in ('fp8_e4m3fn','fp8_e4m3fn_fast'):options['dtype']=torch.float8_e4m3fn
        if weight_dtype=='fp8_e4m3fn_fast':options['fp8_optimizations']=True
        if weight_dtype=='fp8_e5m2':options['dtype']=torch.float8_e5m2
        if kind=='checkpoints':
            if weight_dtype!='default':raise ValueError('BART: Pro checkpoint vyber Weight Dtype = default.')
            try: model=comfy.sd.load_diffusion_model(str(p),model_options=options)
            except (RuntimeError,ValueError): model=None
            if model is None:
                model=comfy.sd.load_checkpoint_guess_config(str(p),output_vae=False,output_clip=False,embedding_directory=folder_paths.get_folder_paths('embeddings'))[0]
        else:model=comfy.sd.load_diffusion_model(str(p),model_options=options)
        if model is None:raise RuntimeError('BART: Model se nepodařilo načíst.')
        return (model,)

NODE_CLASS_MAPPINGS={'BartH3DirectorConsole':BartH3DirectorConsole}
NODE_DISPLAY_NAME_MAPPINGS={'BartH3DirectorConsole':'H3 Director Console 𝘽𝘼𝙍𝙏'}
WEB_DIRECTORY='./web'

# V3.1 model browser: exact loader filenames, local file sizes and sidecar icons.
# This endpoint never loads weights and does not expose absolute paths.
V31_FOLDERS={'model':'diffusion_models','clip':'text_encoders','vae':'vae','sam3':'checkpoints','loras':'loras'}
def v31_catalog():
    out={}
    for key,folder in V31_FOLDERS.items():
        rows=[]
        for name in sorted(set(folder_paths.get_filename_list(folder)),key=str.casefold):
            path=folder_paths.get_full_path(folder,name)
            if not path:continue
            try:
                p=Path(path);s=p.stat()
                if not p.is_file():continue
            except OSError:continue
            low=name.lower()
            if key=='model':
                suf=p.suffix.lower()
                if suf in ('.safetensors','.sft'):
                    arch=architecture(p,s)
                    if arch!='h3_av':continue
                elif suf=='.gguf':
                    if not any(t in low for t in ('minimax','h3','ref2va','fl2va','eros')) or any(t in low for t in ('krea','flux','image')):continue
                else:
                    continue
            rows.append({'name':name,'kind':('other' if p.suffix.lower()=='.gguf' else 'diffusion') if key=='model' else key,'selectable':key!='model' or p.suffix.lower() in ('.safetensors','.sft'),'bytes':s.st_size,'quant':next((x.upper() for x in ('w6a8','int8','fp8','bf16','fp16','fp32') if x in low),'—'),'metadata_profile':metadata_profile(p,s) if key=='model' else {}})
        out[key]=rows
    existing={x['name'] for x in out['model']}
    for row in out['sam3']:
        path=folder_paths.get_full_path('checkpoints',row['name'])
        if path and architecture(Path(path))=='h3_av':
            out['model'].append(dict(row,name='checkpoints|'+row['name'],kind='checkpoints',selectable=True,metadata_profile=metadata_profile(Path(path))))
    # Use the same registered ComfyUI sampler/scheduler lists that the backend
    # uses for KSamplerSelect and BasicScheduler. These fields are additive;
    # existing Director/Refiner catalog consumers remain compatible.
    import comfy.samplers
    out['refiner_samplers']=list(comfy.samplers.KSampler.SAMPLERS)
    out['refiner_schedulers']=list(comfy.samplers.KSampler.SCHEDULERS)
    return out

@PromptServer.instance.routes.get('/bart/v31/catalog')
async def v31_catalog_route(request):
    import asyncio
    return web.json_response(await asyncio.to_thread(v31_catalog))

def v31_thumbnail(kind,name):
    from PIL import Image,ImageOps
    from io import BytesIO
    if not name:return None
    folder=V31_FOLDERS.get(kind)
    if kind=='model' and name.startswith('checkpoints|'):folder='checkpoints';name=name.split('|',1)[1]
    elif kind=='model' and name.startswith('diffusion_models||'):folder='diffusion_models';name=name.split('||',1)[1]
    if not folder:return None
    folders=[folder]+(['unet'] if folder=='diffusion_models' else [])
    path=None
    norm_name=name.replace('/','\\')
    alt_name=name.replace('\\','/')
    for fld in folders:
        try:
            avail=folder_paths.get_filename_list(fld)
        except Exception:
            continue
        hit=next((x for x in avail if x==name or x==norm_name or x==alt_name or x.replace('\\','/')==alt_name),None)
        if hit:
            path=folder_paths.get_full_path(fld,hit)
            if path:break
    if not path:return None
    model=Path(path);parent=model.parent.resolve()
    exts={'.png','.jpg','.jpeg','.webp','.bmp'}
    stems={model.stem.lower(),model.name.lower(),(model.stem+'.preview').lower(),(model.name+'.preview').lower()}
    candidates=[]
    for stem in (model.stem,model.name):
        for tag in ('','.preview'):
            for ext in ('.png','.jpg','.jpeg','.webp','.PNG','.JPG','.JPEG','.WEBP'):
                candidates.append(model.parent/(stem+tag+ext))
    try:
        for entry in parent.iterdir():
            if entry.is_file() and entry.suffix.lower() in exts and entry.stem.lower() in stems:
                if entry not in candidates:candidates.append(entry)
    except OSError:
        pass
    for p in candidates:
        try:
            if not p.is_file() or p.resolve().parent!=parent:continue
            with Image.open(p) as im:
                if im.width*im.height>50_000_000:continue
                im=ImageOps.exif_transpose(im);im.thumbnail((256,256));b=BytesIO();im.convert('RGBA').save(b,format='PNG');return b.getvalue()
        except (OSError,ValueError,Image.DecompressionBombError):pass
    return None

@PromptServer.instance.routes.get('/bart/v31/model-thumbnail')
async def v31_thumbnail_route(request):
    import asyncio
    data=await asyncio.to_thread(v31_thumbnail,request.query.get('kind',''),request.query.get('name',''))
    hdrs={'Cache-Control':'no-store, no-cache, must-revalidate'}
    return web.Response(body=data,content_type='image/png',headers=hdrs) if data else web.Response(status=404,headers=hdrs)

@PromptServer.instance.routes.get('/bart/v31/project-status')
async def v31_project_status(request):
    name=request.query.get('project','')
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',name):return web.json_response({'error':'Neplatný název projektu'},status=400)
    p=Path(folder_paths.get_output_directory())/'BART_V3'/name/'project.json'
    if not p.is_file():return web.json_response({'exists':False,'approved':0,'pending':None,'total':None})
    try:
        state=json.loads(p.read_text(encoding='utf-8'));pending=state.get('pending')
        # Never present phantom approvals from stale or inconsistent project state.
        approved=state['approved']
        if not isinstance(approved,list) or not isinstance(state.get('spec',{}).get('scenes'),list):
            raise ValueError('invalid project state')
        for expected,record in enumerate(approved,1):
            video_id=record['objects']['video']
            if record['index']!=expected or not re.fullmatch(r'[a-f0-9]{64}',video_id) or not (p.parent/'objects'/video_id).is_file():
                raise ValueError('invalid approved clip chain')
        if pending:
            video_id=pending['objects']['video']
            if pending['index']!=len(approved)+1 or not re.fullmatch(r'[a-f0-9]{64}',video_id) or not (p.parent/'objects'/video_id).is_file():
                raise ValueError('invalid pending clip')
        review=None
        if pending:
            obj=pending['objects']['video']; index=int(pending['index'])
            if not re.fullmatch(r'[a-f0-9]{64}',obj):raise ValueError('object id')
            filename=f'candidate_{index:03d}_{obj[:12]}.mp4'
            review={'index':index,'token':pending['token'],'video':{'filename':filename,'subfolder':f'BART_V3/{name}/renders','type':'output'} if (p.parent/'renders'/filename).is_file() else None}
        return web.json_response({'exists':True,'approved':len(approved),'total':len(state['spec']['scenes']),'pending':review,'revision':state['revision'],'master':state['spec']['master'],'next_index':len(approved)+1,'clip_history':[{'index':a['index'],'generation':a.get('generation')} for a in approved]+([{'index':pending['index'],'generation':pending.get('generation')}] if pending else [])})
    except (OSError,ValueError,KeyError,TypeError):return web.json_response({'error':'Nelze ověřit stav projektu nebo skutečné video. Žádné schválení nebylo změněno.'},status=409)


@PromptServer.instance.routes.get('/bart/v31/project-reference')
async def v31_project_reference(request):
    import asyncio, hashlib
    from io import BytesIO
    name=request.query.get('project','')
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',name):return web.Response(status=400)
    def read():
        from PIL import Image
        from safetensors.torch import load
        root=Path(folder_paths.get_output_directory())/'BART_V3'/name
        state=json.loads((root/'project.json').read_text(encoding='utf-8'))
        key=state['spec']['master']
        if not re.fullmatch(r'[a-f0-9]{64}',key):raise ValueError('object id')
        data=(root/'objects'/key).read_bytes()
        if hashlib.sha256(data).hexdigest()!=key:raise ValueError('reference checksum')
        tensors=load(data);x=tensors.get('reference_image',tensors.get('image'))
        if x is None:return None
        img=Image.fromarray(x[0].detach().cpu().float().clamp(0,1).mul(255).byte().numpy(),'RGB')
        img.thumbnail((512,512));buf=BytesIO();img.save(buf,format='PNG');return buf.getvalue()
    try:data=await asyncio.to_thread(read)
    except (OSError,ValueError,KeyError,TypeError,RuntimeError):return web.Response(status=404)
    return web.Response(body=data,content_type='image/png',headers={'Cache-Control':'no-store'}) if data else web.Response(status=404)


@PromptServer.instance.routes.get('/bart/v31/approved-last-frame')
async def v31_approved_last_frame(request):
    import asyncio, hashlib
    from io import BytesIO
    name=request.query.get('project','');raw=request.query.get('index','')
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',name) or not re.fullmatch(r'[1-9][0-9]?',raw):return web.Response(status=400)
    def read():
        from PIL import Image
        from safetensors.torch import load
        root=Path(folder_paths.get_output_directory())/'BART_V3'/name
        state=json.loads((root/'project.json').read_text(encoding='utf-8'));index=int(raw)
        if index>len(state['approved']):return None
        record=state['approved'][index-1]
        if record['index']!=index:return None
        key=record['objects']['motion']
        if not re.fullmatch(r'[a-f0-9]{64}',key):raise ValueError('object id')
        data=(root/'objects'/key).read_bytes()
        if hashlib.sha256(data).hexdigest()!=key:raise ValueError('motion checksum')
        frames=load(data)['frames']
        if frames.ndim!=4 or frames.shape[-1]!=3 or not len(frames):return None
        # Exactly the same stored UINT8 last frame used by the FL2VA motion reader.
        import torch
        if frames.dtype!=torch.uint8:return None
        img=Image.fromarray(frames[-1].contiguous().numpy(),'RGB');img.thumbnail((768,768));buf=BytesIO();img.save(buf,format='PNG');return buf.getvalue()
    try:data=await asyncio.to_thread(read)
    except (OSError,ValueError,KeyError,TypeError,RuntimeError,IndexError):return web.Response(status=404)
    return web.Response(body=data,content_type='image/png',headers={'Cache-Control':'no-store'}) if data else web.Response(status=404)
