"""Optional final video processing; no upstream request when switched off."""
import json, os, hashlib, shutil, subprocess
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from . import video_export as export

EXTS={'.mp4','.mkv','.mov','.webm','.avi','.m4v'}

def defaults():
    return dict(enabled=False,file='',latent=False,ai=True,rife=True,hdr=False,
        model='minimax_h3_ref2va_int8_convrot.safetensors',vae='minimax_h3_video_vae_fp16.safetensors',audio_vae='minimax_h3_audio_vae_fp32.safetensors',
        latent_model='minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors',method='ic',lora='open_h3_regenerate_2k_r256pp_bf16.safetensors',megapixels=1.,denoise=.8,sharpness=1.,
        ai_model='2xLiveActionV1_SPAN_490000.pth',batch=2,resolution='4K',width=3840,height=2160,
        rife_model='rife49.pth',multiplier=2,rife_batch=1,peak=1000,encoding='mkv/h265',quality=18,prefix='BART_Long_Movie_30/upscaled/clip',cleanup=True)

def parse(raw):
    x=json.loads(raw)
    if not isinstance(x,dict):raise ValueError('BART Upscale: neplatné nastavení')
    d=defaults();d.update({k:v for k,v in x.items() if k in d});return d

def resolve(name):
    import folder_paths
    kind,sep,rel=name.partition(':')
    if not sep or kind not in ('input','output'):raise ValueError('BART Upscale: vyber soubor z input nebo output')
    root=Path(folder_paths.get_input_directory() if kind=='input' else folder_paths.get_output_directory()).resolve()
    p=(root/rel).resolve()
    if not p.is_relative_to(root) or not p.is_file() or p.suffix.lower() not in EXTS:raise ValueError('BART Upscale: neplatný video soubor: '+name)
    return p

def emit(event,owner,**data):
    try:
        from server import PromptServer
        PromptServer.instance.send_sync(event,dict(node_id=str(owner),**data))
    except Exception:pass

def target_dimensions(w,h,res,width,height):
    if res=='native':return w,h
    if res=='custom':
        bw,bh=int(width),int(height)
        if not 16<=bw<=8192 or not 16<=bh<=8192:raise ValueError('BART Upscale: rozměry 16–8192')
    else:
        bw,bh={'1080p':(1920,1080),'1440p':(2560,1440),'4K':(3840,2160)}[res]
    if res!='custom' and h>w:bw,bh=bh,bw
    scale=min(bw/w,bh/h)
    return max(2,round(w*scale/2)*2),max(2,round(h*scale/2)*2)

def cadence(frames,count,multiplier):
    import torch
    desired=int(count)*int(multiplier)
    if len(frames)<1 or desired<1:raise ValueError('BART Upscale: prázdné snímky')
    if len(frames)>desired:return frames[:desired]
    if len(frames)<desired:
        if desired-len(frames)>max(16,desired//8):raise ValueError('BART Upscale: nečekaný počet snímků, nelze zachovat synchronizaci')
        return torch.cat((frames,frames[-1:].expand(desired-len(frames),*frames.shape[1:])),dim=0)
    return frames

class BartCinemaUpscale:
    @classmethod
    # VIDEO and video_path are alternative, optional sources.  Neither may be
    # lazily requested as a pair: ComfyUI 0.48 tries to strengthen a missing
    # optional VIDEO socket and rejects the graph before run() can use the
    # connected video_path.  Ordinary optional inputs correctly accept None.
    def INPUT_TYPES(cls):return {'required':{'settings':('STRING',{'default':json.dumps(defaults()),'multiline':False})},'optional':{'video':('VIDEO',),'video_path':('STRING',{'forceInput':True})},'hidden':{'unique_id':'UNIQUE_ID'}}
    RETURN_TYPES=('STRING',);RETURN_NAMES=('Soubor',);FUNCTION='run';CATEGORY='BART/Video';OUTPUT_NODE=True
    @classmethod
    def IS_CHANGED(cls,settings,**kw):
        d=parse(settings)
        if d['enabled'] and d['file']:
            try:p=resolve(d['file']);s=p.stat();return repr((settings,s.st_size,s.st_mtime_ns))
            except Exception:return float('nan')
        return hashlib.sha256(settings.encode()).hexdigest()
    def run(self,settings,video=None,unique_id=None,video_path=None):
        d=parse(settings);owner=str(unique_id)
        if not d['enabled']:
            emit('bart_upscale_plan',owner,nodes={},skipped=list(range(6)),disabled=True)
            return ('',)
        # Fail before any heavy processing if incompatible settings/dependencies.
        if d['hdr'] and not shutil.which('ffprobe'):raise RuntimeError('BART HDR10: FFprobe musí být dostupný v PATH pro kontrolu metadat.')
        fmt,codec=('mkv','h265') if d['hdr'] else d['encoding'].split('/')
        if d['hdr'] and d['encoding'] in ('mp4/h265','mkv/h265'):fmt=d['encoding'].split('/')[0]
        export.executable(fmt,codec,True)
        if d['file']:
            from comfy_api.latest import InputImpl
            video=InputImpl.VideoFromFile(str(resolve(d['file'])))
        if video is None and video_path:
            from ..native_cinema.integrated import BartV3VideoFromPath
            video=BartV3VideoFromPath().run(video_path)[0]
        if video is None:raise ValueError('BART Upscale: chybí video z H3 nebo soubor')
        if video.get_bit_depth()!=8:raise ValueError('BART Upscale: aktuálně vstup pouze 8bit SDR; již HDR zdroj nepřeváděj znovu.')
        from comfy_execution.graph_utils import GraphBuilder
        import nodes
        g=GraphBuilder();stages={}
        def add(kind,id,stage,**kw):
            if kind not in nodes.NODE_CLASS_MAPPINGS:raise ValueError('BART Upscale: chybí uzel '+kind)
            n=g.node(kind,id,**kw);stages[n.id]=stage;return n
        source=add('BartUpscaleDecode','decode',0,video=video,owner=owner)
        images,audio,fps,count=source.out(0),source.out(1),source.out(2),source.out(3)
        if d['cleanup']:
            images=add('BartUpscaleCleanup','cleanup',0,images=images).out(0)
        if d['latent']:
            import folder_paths
            if d['method']=='ic' and 'ref2va' not in d['model'].lower():raise ValueError('BART Upscale IC: vyber čistý oficiální ref2va model bez LoRA.')
            if d['method'] not in ('ic','regen2k'):raise ValueError('BART Upscale: neplatná metoda')
            if d['method']=='regen2k' and d['lora'] not in folder_paths.get_filename_list('loras'):raise ValueError('BART Upscale Regen2K: chybí vybraná LoRA; použij IC nebo doplň soubor.')
            m=add('UNETLoader','h3model',1,unet_name=d['model'],weight_dtype='default').out(0)
            v=add('VAELoader','h3vae',1,vae_name=d['vae']).out(0)
            av=add('VAELoader','h3audio',1,vae_name=d['audio_vae']).out(0)
            kw=dict(model=m,vae=v,images=images,audio=audio,fps=fps,audio_vae=av,upscale_model=d['latent_model'],megapixels=float(d['megapixels']),denoise=float(d['denoise']),lora=d['lora'],tile_tokens=0,sampler_name='euler',redraw_seed=42,attention='sparse',chunk_join='stepped',chunking=True,tiling=True,redraw_start=.6,redraw_steps='3 (recipe)',method=d['method'],sharpness=float(d['sharpness']),face_pass='off')
            images=add('H3VideoUpsampler','latent',1,**kw).out(0)
            images=add('BartUpscaleCadence','latent_timing',1,images=images,count=count,multiplier=1).out(0)
        if d['rife']:
            if int(d['multiplier']) not in (2,3,4):raise ValueError('BART Upscale: RIFE 2×, 3× nebo 4×')
            images=add('RIFE VFI','rife',2,frames=images,ckpt_name=d['rife_model'],clear_cache_after_n_frames=20,multiplier=int(d['multiplier']),fast_mode=True,ensemble=False,scale_factor=1.0,dtype='bfloat16',torch_compile=False,batch_size=int(d['rife_batch'])).out(0)
            images=add('BartUpscaleCadence','rife_timing',2,images=images,count=count,multiplier=int(d['multiplier'])).out(0)
        if d['ai']:
            up=add('UpscaleModelLoader','aimodel',3,model_name=d['ai_model']).out(0)
            images=add('ImageUpscaleWithModelBatched','ai',3,upscale_model=up,images=images,per_batch=int(d['batch']),downscale_ratio=1.0,downscale_method='lanczos',precision='bfloat16').out(0)
        if d['resolution']!='native':
            images=add('BartUpscaleResize','resize',3,images=images,resolution=d['resolution'],width=int(d['width']),height=int(d['height'])).out(0)
        if d['hdr']:
            if not 400<=int(d['peak'])<=2000:raise ValueError('BART HDR10: špičkový jas 400–2000 nitů')
            images=add('RTXTrueHDR','hdr',4,images=images,contrast=100,saturation=100,middle_gray=50,luminance=int(d['peak']),debanding=True,output_colorspace='HDR PQ').out(0)
        finish=add('BartUpscaleFinish','finish',5,images=images,audio=audio,fps=fps,multiplier=int(d['multiplier']) if d['rife'] else 1,fmt=fmt,codec=codec,quality=int(d['quality']),prefix=d['prefix'],peak=int(d['peak']) if d['hdr'] else 0,owner=owner)
        skipped=[i for i,on in enumerate((True,d['latent'],d['rife'],d['ai'] or d['resolution']!='native',d['hdr'],True)) if not on]
        emit('bart_upscale_plan',owner,nodes=stages,skipped=skipped,disabled=False)
        return {'result':(finish.out(0),),'expand':g.finalize()}

class BartUpscaleDecode:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'video':('VIDEO',),'owner':('STRING',)}}
    RETURN_TYPES=('IMAGE','AUDIO','FLOAT','INT');FUNCTION='run';CATEGORY='BART/Video/internal'
    def run(self,video,owner):
        c=video.get_components();images=c.images
        if len(images)<1:raise ValueError('BART Upscale: video bez snímků')
        emit('bart_upscale_source',owner,width=int(images.shape[2]),height=int(images.shape[1]),fps=float(c.frame_rate),count=len(images))
        return images,c.audio,float(c.frame_rate),len(images)

class BartUpscaleCleanup:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'images':('IMAGE',)}}
    RETURN_TYPES=('IMAGE',);FUNCTION='run';CATEGORY='BART/Video/internal'
    def run(self,images):
        import gc,comfy.model_management as mm
        mm.unload_all_models();mm.soft_empty_cache();gc.collect();return (images,)

class BartUpscaleCadence:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'images':('IMAGE',),'count':('INT',),'multiplier':('INT',)}}
    RETURN_TYPES=('IMAGE',);FUNCTION='run';CATEGORY='BART/Video/internal'
    def run(self,images,count,multiplier):return (cadence(images,count,multiplier),)

class BartUpscaleResize:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'images':('IMAGE',),'resolution':('STRING',),'width':('INT',),'height':('INT',)}}
    RETURN_TYPES=('IMAGE',);FUNCTION='run';CATEGORY='BART/Video/internal'
    def run(self,images,resolution,width,height):
        import comfy.utils,torch
        h,w=images.shape[1:3];tw,th=target_dimensions(w,h,resolution,width,height)
        if (w,h)==(tw,th):return (images,)
        # Output tensor on CPU; process only a small batch at a time.
        out=torch.empty((len(images),th,tw,3),dtype=images.dtype,device='cpu')
        for i in range(0,len(images),2):
            out[i:i+2]=comfy.utils.common_upscale(images[i:i+2].movedim(-1,1),tw,th,'lanczos','disabled').movedim(1,-1).cpu()
        return (out,)

class BartUpscaleFinish:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'images':('IMAGE',),'audio':('AUDIO',),'fps':('FLOAT',),'multiplier':('INT',),'fmt':('STRING',),'codec':('STRING',),'quality':('INT',),'prefix':('STRING',),'peak':('INT',),'owner':('STRING',)}}
    RETURN_TYPES=('STRING',);FUNCTION='run';CATEGORY='BART/Video/internal'
    def run(self,images,audio,fps,multiplier,fmt,codec,quality,prefix,peak,owner):
        import folder_paths
        from comfy.model_management import throw_exception_if_processing_interrupted as check
        h,w=images.shape[1:3];folder,name,counter,subfolder,_=folder_paths.get_save_image_path(prefix,folder_paths.get_output_directory(),w,h)
        os.makedirs(folder,exist_ok=True)
        while True:
            filename=f'{name}_{counter:05d}_.{fmt}';dest=Path(folder)/filename
            try:fd=os.open(dest,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd);break
            except FileExistsError:counter+=1
        try:
            c=SimpleNamespace(images=images,audio=audio,frame_rate=Fraction(fps).limit_denominator(100000)*multiplier)
            meta=export.encode(c,dest,fmt,codec,quality,check,hdr_peak=peak)
        except BaseException:dest.unlink(missing_ok=True);raise
        from ..native_cinema.output_cleanup import record_generated
        record_generated(dest)
        descriptor=dict(filename=filename,subfolder=subfolder,type='output',**meta)
        emit('bart_upscale_result',owner,video=descriptor)
        return {'ui':{'videos':[descriptor]},'result':(str(dest),)}

NODE_CLASS_MAPPINGS={c.__name__:c for c in (BartCinemaUpscale,BartUpscaleDecode,BartUpscaleCleanup,BartUpscaleCadence,BartUpscaleResize,BartUpscaleFinish)}
NODE_DISPLAY_NAME_MAPPINGS={'BartCinemaUpscale':'H3 Cinema Upscale Studio 𝘽𝘼𝙍𝙏'}

# File browser and lightweight GPU telemetry; no changes to processing nodes.
def file_catalog():
    import folder_paths
    result=[]
    for kind,root in [('input',folder_paths.get_input_directory()),('output',folder_paths.get_output_directory())]:
        root=Path(root).resolve()
        for p in root.rglob('*'):
            try:
                if p.suffix.lower() not in EXTS or not p.is_file() or not p.resolve().is_relative_to(root):continue
                st=p.stat();rel=p.relative_to(root)
                result.append(dict(value=kind+':'+rel.as_posix(),folder=kind+':'+('' if rel.parent==Path('.') else rel.parent.as_posix()),name=p.name,size=st.st_size,modified=st.st_mtime))
            except OSError:pass
    return sorted(result,key=lambda x:x['modified'],reverse=True)

def poster(name):
    p=resolve(name)
    exe=shutil.which('ffmpeg')
    if not exe:
        import imageio_ffmpeg
        exe=imageio_ffmpeg.get_ffmpeg_exe()
    r=subprocess.run([exe,'-nostdin','-v','error','-i',str(p),'-map','0:v:0','-frames:v','1','-vf','scale=640:360:force_original_aspect_ratio=decrease','-f','image2pipe','-vcodec','mjpeg','pipe:1'],capture_output=True,timeout=15,check=True)
    if not r.stdout:raise ValueError('Náhled není dostupný')
    return r.stdout

def gpu_memory():
    # Query the CUDA device chosen by ComfyUI, not the allocator's reserved bytes.
    try:
        import torch
        import comfy.model_management as mm
        device=mm.get_torch_device()
        if getattr(device,'type',None)!='cuda' or not torch.cuda.is_available():return {'available':False}
        free,total=torch.cuda.mem_get_info(device)
        if total<=0:return {'available':False}
        return dict(available=True,name=torch.cuda.get_device_name(device),total=int(total),free=int(free),used=int(total-free))
    except Exception:return {'available':False}

def upload_target(filename):
    import folder_paths,uuid
    # Client-side paths are never used as server paths. No existing file overwritten.
    name=filename.replace('\\','/').split('/')[-1]
    ext=Path(name).suffix.lower()
    if ext not in EXTS:raise ValueError('Nepodporovaný formát videa')
    stem=''.join(c if c.isalnum() or c in '-_ .' else '_' for c in Path(name).stem).strip(' .')[:100] or 'video'
    root=Path(folder_paths.get_input_directory()).resolve();folder=root/'BART_UPSCALE_INPUT';folder.mkdir(exist_ok=True)
    if not folder.resolve().is_relative_to(root):raise ValueError('Neplatná cílová složka')
    dest=folder/(stem+'_'+uuid.uuid4().hex[:12]+ext)
    return dest,'input:'+dest.relative_to(root).as_posix()

try:
    from server import PromptServer
    from aiohttp import web
    import asyncio
    @PromptServer.instance.routes.get('/bart/upscale/files')
    async def files_route(request):return web.json_response([x['value'] for x in (await asyncio.to_thread(file_catalog))[:1000]])
    @PromptServer.instance.routes.get('/bart/upscale/catalog')
    async def catalog_route(request):return web.json_response(await asyncio.to_thread(file_catalog))
    @PromptServer.instance.routes.get('/bart/upscale/poster')
    async def poster_route(request):
        try:return web.Response(body=await asyncio.to_thread(poster,request.query.get('file','')),content_type='image/jpeg',headers={'Cache-Control':'no-store'})
        except Exception:return web.Response(status=404)
    @PromptServer.instance.routes.get('/bart/upscale/vram')
    async def vram_route(request):return web.json_response(await asyncio.to_thread(gpu_memory),headers={'Cache-Control':'no-store'})
    @PromptServer.instance.routes.post('/bart/upscale/upload')
    async def upload_route(request):
        dest=None;complete=False;total=0
        try:
            reader=await request.multipart();part=await reader.next()
            if part is None or part.name!='video' or not part.filename:raise ValueError('Vyber video soubor')
            dest,value=upload_target(part.filename)
            with dest.open('xb') as f:
                while True:
                    chunk=await part.read_chunk(size=1024*1024)
                    if not chunk:break
                    total+=len(chunk)
                    if total>8*1024**3:raise ValueError('Limit nahrávání je 8 GiB')
                    await asyncio.to_thread(f.write,chunk)
            if not total:raise ValueError('Prázdný soubor')
            complete=True
            return web.json_response(dict(value=value))
        except (ValueError,OSError) as exc:return web.json_response(dict(error=str(exc)),status=400)
        finally:
            if dest is not None and not complete:dest.unlink(missing_ok=True)
except (ImportError,AttributeError):pass
