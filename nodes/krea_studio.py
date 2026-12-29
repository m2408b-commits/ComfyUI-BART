"""One Picture 1 source; expand Krea graph only on the generation path."""
import json, hashlib
from .reference_studio import resolve, read_picture

def defaults():
    return dict(engine='krea',engine_profiles={},file='',image_to_image=False,reference_files=[],prompt='',translate=False,unet='WKB-KREA2-V3-int8.safetensors',dtype='default',clip='qwen3vl_4b_fp8_scaled.safetensors',clip_type='krea2',vae='qwenImageVAE.safetensors',width=1920,height=1080,seed=667587980005337,sampler='euler',scheduler='sgm_uniform',steps=8,cfg=1.0,denoise=1.0,loras=[dict(enabled=False,name='zy_Cinematic_Shot_K2.safetensors',model=3.,clip=3.)]+[dict(enabled=False,name='',model=1.,clip=1.) for _ in range(9)],upscaler_enabled=False,upscaler_method='lanczos',upscaler_scale=2.0,hires=True,upscale='4x-UltraMix_Balanced.pth',hires_width=1920,hires_height=1080,hires_seed=56744376192455,hires_sampler='res_multistep',hires_scheduler='beta',hires_steps=3,hires_denoise=.25,cleanup=True,save=True,prefix='BART_Long_Movie_30/images/Picture_1')

def parse(raw):
    data=json.loads(raw)
    if not isinstance(data,dict):raise ValueError('BART Krea: neplatné nastavení')
    d=defaults();d.update({k:v for k,v in data.items() if k in d and k not in ('loras','reference_files')})
    if isinstance(data.get('reference_files'),list):d['reference_files']=[str(x) for x in data['reference_files'][:3] if isinstance(x,str) and x.strip()]
    for i,slot in enumerate(data.get('loras',[])[:10]):
        if isinstance(slot,dict):d['loras'][i].update(slot)
    return d

def emit(uid,**data):
    try:
        from server import PromptServer
        PromptServer.instance.send_sync('bart_krea_plan',dict(node_id=str(uid),**data))
    except Exception:pass

class BartKreaImageStudio:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'settings':('STRING',{'default':json.dumps(defaults()),'multiline':False})},'optional':{'picture_2':('IMAGE',),'picture_3':('IMAGE',),'picture_4':('IMAGE',)},'hidden':{'unique_id':'UNIQUE_ID'}}
    RETURN_TYPES=('IMAGE',);RETURN_NAMES=('Picture 1',);FUNCTION='run';CATEGORY='BART/Image'
    @classmethod
    def IS_CHANGED(cls,settings,**kw):
        d=parse(settings)
        use_mm_refs=(d['engine']=='minimax' and bool(d['reference_files']) and (d['image_to_image'] or not d['file']))
        files_to_check=([d['file']] if d['file'] else [])+(d['reference_files'] if (d['image_to_image'] or use_mm_refs) else [])
        if not files_to_check:return hashlib.sha256(settings.encode()).hexdigest()
        try:
            sig=[hashlib.sha256(settings.encode()).hexdigest()]
            for fn in files_to_check:
                p=resolve(fn);s=p.stat();sig.append((fn,s.st_size,s.st_mtime_ns))
            return repr(tuple(sig))
        except Exception:return float('nan')
    def run(self,settings,picture_2=None,picture_3=None,picture_4=None,unique_id=None):
        d=parse(settings)
        wired_refs=[img for img in (picture_2,picture_3,picture_4) if img is not None]
        ref_files=d['reference_files'] if not wired_refs else []
        has_refs=bool(wired_refs or ref_files)
        if d['file'] and not d['image_to_image']:
            try:return {'result':(read_picture(resolve(d['file'])),)}
            except Exception as e:raise ValueError(f'BART Krea — Picture 1: {e}') from e
        if d['image_to_image'] and not d['file'] and not has_refs:
            raise ValueError('BART: Image-to-Image vyžaduje fotografii nebo aktivní obrázky v Reference Studiu.')
        if d['image_to_image'] and d['file']:resolve(d['file'])
        if d['image_to_image'] or (d['engine']=='minimax' and ref_files):
            for rf in ref_files:resolve(rf)
        from comfy_execution.graph_utils import GraphBuilder
        import nodes
        if d['engine']=='minimax':return self.run_minimax(d,unique_id,nodes,GraphBuilder,wired_refs=wired_refs,ref_files=ref_files)
        if d['engine']=='moss':return self.run_moss(d,unique_id,nodes,GraphBuilder)
        if d['engine']!='krea':raise ValueError('BART Image: neznámý motor')
        for k in ('width','height') + (('hires_width','hires_height') if d['hires'] else ()):
            if type(d[k]) is not int or not 16<=d[k]<=8192 or d[k]%8:raise ValueError('BART Krea: rozměry musí být násobky 8 (16–8192).')
        if not str(d['prompt']).strip():raise ValueError('BART Krea: zadej prompt nebo vyber fotografii z disku.')
        g=GraphBuilder(); stages={}; activity={}
        def add(kind,id,**kw):
            if kind not in nodes.NODE_CLASS_MAPPINGS:raise ValueError(f'BART Krea: chybí uzel {kind}.')
            n=g.node(kind,id,**kw)
            stages[n.id]=0 if id in ('model','clip','vae') else 1 if id.startswith('lora') else 2 if id.startswith(('ref_','source_')) else 3 if id in ('prompt','guider') else 6 if id=='finish' else 5 if id.startswith(('hires','up','base_scale')) else 4
            # Only actual phase work, not independent scheduling/noise/loader prerequisites.
            if id in ('model','clip'): activity[n.id]=0
            elif id.startswith('lora'): activity[n.id]=1
            elif id.startswith(('ref_','source_')): activity[n.id]=2
            elif id in ('prompt','guider'): activity[n.id]=3
            elif id in ('basesample','decode'): activity[n.id]=4
            elif id in ('base_scale','upscale','hires_scale','hires_encode','hiressample','hires_decode'): activity[n.id]=5
            elif id=='finish': activity[n.id]=6
            return n
        m=add('UNETLoader','model',unet_name=d['unet'],weight_dtype=d['dtype']).out(0)
        c=add('CLIPLoader','clip',clip_name=d['clip'],type=d['clip_type'],device='default').out(0)
        v=add('VAELoader','vae',vae_name=d['vae']).out(0)
        for i,l in enumerate(d['loras'][:10]):
            if not l.get('enabled'):continue
            if not l.get('name') or l['name']=='None':raise ValueError(f'BART Krea: aktivní LoRA {i+1} nemá soubor.')
            a=add('LoraLoader',f'lora{i}',model=m,clip=c,lora_name=l['name'],strength_model=float(l['model']),strength_clip=float(l['clip']));m,c=a.out(0),a.out(1)
        prompt=d['prompt']
        if d['translate']:
            from ..modules.prompt_studio.studio import translate
            prompt=translate(prompt)
        if d['image_to_image'] and not d['file']:
            raise ValueError('BART Krea: Image-to-Image vyžaduje fotografii z disku (Reference Studio je jen pro MiniMax H3 REF2VA).')
        cond=add('CLIPTextEncode','prompt',clip=c,text=prompt).out(0)
        if 'ForecastCache' in getattr(nodes, 'NODE_CLASS_MAPPINGS', {}) and int(d.get('steps', 8)) >= 6:
            m=add('ForecastCache','forecast_cache',model=m,reuse_threshold=0.20,start_percent=0.15,end_percent=0.90,max_skip=3).out(0)
            print('[BART IMAGE STUDIO] ComfyUI v0.50 ForecastCache ACTIVE (still: thr=0.20, max_skip=3)',flush=True)
        guider=add('BasicGuider','guider',model=m,conditioning=cond).out(0)
        def sample(tag,latent,seed,sampler,scheduler,steps,denoise):
            noise=add('RandomNoise',tag+'noise',noise_seed=int(seed)).out(0)
            sel=add('KSamplerSelect',tag+'sampler',sampler_name=sampler).out(0)
            sig=add('BasicScheduler',tag+'scheduler',model=m,scheduler=scheduler,steps=int(steps),denoise=float(denoise)).out(0)
            return add('SamplerCustomAdvanced',tag+'sample',noise=noise,guider=guider,sampler=sel,sigmas=sig,latent_image=latent).out(0)
        if d['image_to_image']:
            image=add('LoadImage','source_image',image=d['file']).out(0)
            image=add('ImageScale','source_scale',image=image,upscale_method='lanczos',width=d['width'],height=d['height'],crop='center').out(0)
            latent=add('VAEEncode','source_encode',pixels=image,vae=v).out(0)
        else:
            latent=add('EmptySD3LatentImage','latent',width=d['width'],height=d['height'],batch_size=1).out(0)
        z=sample('base',latent,d['seed'],d['sampler'],d['scheduler'],d['steps'],d['denoise'])
        before=add('VAEDecode','decode',samples=z,vae=v).out(0); final=before
        before_ref=before
        if d['hires']:
            scaled=add('ImageScale','base_scale',image=before,upscale_method='lanczos',width=d['width'],height=d['height'],crop='center').out(0)
            up=add('UpscaleModelLoader','upmodel',model_name=d['upscale']).out(0)
            scaled=add('ImageUpscaleWithModel','upscale',upscale_model=up,image=scaled).out(0)
            scaled=add('ImageScale','hires_scale',image=scaled,upscale_method='lanczos',width=d['hires_width'],height=d['hires_height'],crop='disabled').out(0)
            z=add('VAEEncode','hires_encode',pixels=scaled,vae=v).out(0)
            z=sample('hires',z,d['hires_seed'],d['hires_sampler'],d['hires_scheduler'],d['hires_steps'],d['hires_denoise'])
            final=add('VAEDecode','hires_decode',samples=z,vae=v).out(0)
            before_ref=scaled
        if d.get('upscaler_enabled'):
            up_img=final
            if d.get('upscale'):
                up_model=add('UpscaleModelLoader','standalone_upmodel',model_name=d['upscale']).out(0)
                up_img=add('ImageUpscaleWithModel','standalone_upscale',upscale_model=up_model,image=up_img).out(0)
            scale_factor=max(0.25,min(8.0,float(d.get('upscaler_scale') or 1.0)))
            method=str(d.get('upscaler_method') or 'lanczos')
            if abs(scale_factor-1.0)>1e-3 or not d.get('upscale'):
                up_img=add('ImageScaleBy','standalone_scale',image=up_img,upscale_method=method,scale_by=scale_factor).out(0)
            final=up_img
        end=add('BartKreaImageFinish','finish',image=final,before=before_ref,save=bool(d['save']),prefix=d['prefix'],cleanup=bool(d['cleanup']),owner=str(unique_id))
        emit(unique_id,nodes=stages,activity_nodes=activity,skipped=([1] if not any(l.get('enabled') for l in d['loras'][:10]) else []) + ([2] if not d['image_to_image'] else []) + ([5] if (not d['hires'] and not d.get('upscaler_enabled')) else []))
        return {'result':(end.out(0),),'expand':g.finalize()}

    def run_minimax(self,d,uid,nodes,GraphBuilder,wired_refs=(),ref_files=()):
        import folder_paths
        from ..native_cinema.performance import log
        log('minimax_image_graph_start',owner=str(uid),width=int(d['width']),height=int(d['height']),steps=int(d['steps']),model=d['unet'],clip=d['clip'],cleanup=bool(d['cleanup']))
        if not str(d['prompt']).strip():raise ValueError('BART MiniMax: zadej prompt.')
        for key,folder in [('unet','diffusion_models'),('clip','text_encoders'),('vae','vae')]:
            if d[key] not in folder_paths.get_filename_list(folder):raise ValueError(f'BART MiniMax: chybí model {d[key]} ({folder}).')
        g=GraphBuilder(); stages={}
        def add(kind,id,stage,**kw):
            if kind not in nodes.NODE_CLASS_MAPPINGS:raise ValueError(f'BART MiniMax: chybí nativní uzel {kind}; aktualizuj ComfyUI.')
            n=g.node(kind,id,**kw);stages[n.id]=stage;return n
        prompt=d['prompt']
        if d['translate']:
            from ..modules.prompt_studio.studio import translate
            prompt=translate(prompt)
        w,h=(int(d[k]) for k in ('width','height'))
        if not (32<=w<=8192 and 32<=h<=8192):raise ValueError('BART MiniMax: rozměry mimo rozsah.')
        mm_refs=[]
        if d['image_to_image'] and d['file']:
            mm_refs.append(add('LoadImage','mm_source_image',2,image=d['file']).out(0))
        if d['image_to_image'] or wired_refs or ref_files:
            for idx,img_t in enumerate(wired_refs):
                mm_refs.append(img_t)
            for idx,rf in enumerate(ref_files):
                mm_refs.append(add('LoadImage',f'mm_ref_load_{idx}',2,image=rf).out(0))
            mm_refs=mm_refs[:4]
        if mm_refs:
            # REF2VA native reference-to-image path (5-frame minimum H3 grid -> single clean frame)
            vaes=folder_paths.get_filename_list('vae')
            v_name=d['vae']
            if 'video' not in v_name.lower():
                v_name=next((x for x in vaes if 'minimax' in x.lower() and 'video' in x.lower()), v_name)
            a_name=next((x for x in vaes if 'minimax' in x.lower() and 'audio' in x.lower()), None)
            if not a_name:raise ValueError('BART MiniMax REF2VA: chybí audio VAE (minimax_h3_audio_vae_fp32.safetensors).')
            m=add('UNETLoader','model',0,unet_name=d['unet'],weight_dtype=d['dtype']).out(0)
            c=add('CLIPLoader','clip',0,clip_name=d['clip'],type='minimax',device='default').out(0)
            v=add('VAELoader','vae',0,vae_name=v_name).out(0)
            av=add('VAELoader','audio_vae',0,vae_name=a_name).out(0)
            kw={'clip':c,'vae':v,'audio_vae':av,'prompt':prompt,'width':round(w/32)*32,'height':round(h/32)*32,'length':5,'ref_image_size':'match'}
            for idx,r_img in enumerate(mm_refs):
                kw[f'ref_images.ref_image_{idx}']=r_img
            print(f"[BART IMAGE STUDIO] engine=minimax_ref2va total_refs={len(mm_refs)} model={d['unet']} vae={v_name} audio_vae={a_name}",flush=True)
            cond_node=add('MiniMaxH3ReferenceToVideo','prompt',3,**kw)
            if 'ForecastCache' in getattr(nodes, 'NODE_CLASS_MAPPINGS', {}) and int(d.get('steps', 8)) >= 6:
                m=add('ForecastCache','forecast_cache',0,model=m,reuse_threshold=0.20,start_percent=0.15,end_percent=0.90,max_skip=3).out(0)
                print('[BART IMAGE STUDIO] ComfyUI v0.50 ForecastCache ACTIVE (minimax ref2va: thr=0.20, max_skip=3)',flush=True)
            guide=add('BasicGuider','guider',3,model=m,conditioning=cond_node.out(0)).out(0)
            noise=add('RandomNoise','basenoise',4,noise_seed=int(d['seed'])).out(0)
            sel=add('KSamplerSelect','basesampler',4,sampler_name=d['sampler']).out(0)
            sig=add('BasicScheduler','basescheduler',4,model=m,scheduler=d['scheduler'],steps=int(d['steps']),denoise=1.0).out(0)
            z=add('SamplerCustomAdvanced','basesample',4,noise=noise,guider=guide,sampler=sel,sigmas=sig,latent_image=cond_node.out(1)).out(0)
            image=add('VAEDecode','decode',4,samples=z,vae=v).out(0)
        else:
            m=add('UNETLoader','model',0,unet_name=d['unet'],weight_dtype=d['dtype']).out(0)
            c=add('CLIPLoader','clip',0,clip_name=d['clip'],type='minimax',device='default').out(0)
            v=add('VAELoader','vae',0,vae_name=d['vae']).out(0)
            a=add('MiniMaxH3ImageConditioning','prompt',3,clip=c,vae=v,prompt=prompt,width=round(w/32)*32,height=round(h/32)*32)
            neg=add('ConditioningZeroOut','negative',3,conditioning=a.out(0)).out(0)
            if 'ForecastCache' in getattr(nodes, 'NODE_CLASS_MAPPINGS', {}) and int(d.get('steps', 8)) >= 6:
                m=add('ForecastCache','forecast_cache',0,model=m,reuse_threshold=0.20,start_percent=0.15,end_percent=0.90,max_skip=3).out(0)
                print('[BART IMAGE STUDIO] ComfyUI v0.50 ForecastCache ACTIVE (minimax still: thr=0.20, max_skip=3)',flush=True)
            z=add('KSampler','basesample',4,model=m,positive=a.out(0),negative=neg,latent_image=a.out(1),seed=int(d['seed']),steps=int(d['steps']),cfg=float(d['cfg']),sampler_name=d['sampler'],scheduler=d['scheduler'],denoise=float(d['denoise'])).out(0)
            image=add('VAEDecode','decode',4,samples=z,vae=v).out(0)
        if w%32 or h%32:image=add('ImageScale','exact_size',4,image=image,upscale_method='lanczos',width=w,height=h,crop='center').out(0)
        before_mm=image
        if d.get('upscaler_enabled'):
            up_img=image
            if d.get('upscale'):
                up_model=add('UpscaleModelLoader','mm_upmodel',5,model_name=d['upscale']).out(0)
                up_img=add('ImageUpscaleWithModel','mm_upscale',5,upscale_model=up_model,image=up_img).out(0)
            scale_factor=max(0.25,min(8.0,float(d.get('upscaler_scale') or 1.0)))
            method=str(d.get('upscaler_method') or 'lanczos')
            if abs(scale_factor-1.0)>1e-3 or not d.get('upscale'):
                up_img=add('ImageScaleBy','mm_scale',5,image=up_img,upscale_method=method,scale_by=scale_factor).out(0)
            image=up_img
        end=add('BartKreaImageFinish','finish',6,image=image,before=before_mm,save=bool(d['save']),prefix=d['prefix'],cleanup=bool(d['cleanup']),owner=str(uid),stage_engine='minimax')
        emit(uid,nodes=stages,activity_nodes=stages,skipped=[1]+([2] if not mm_refs else [])+([5] if not d.get('upscaler_enabled') else []))
        return {'result':(end.out(0),),'expand':g.finalize()}

    def run_moss(self,d,uid,nodes,GraphBuilder):
        import folder_paths
        if not str(d['prompt']).strip():raise ValueError('BART MOSS: zadej prompt nebo vyber fotografii z disku.')
        for key,label,folders in [('unet','UNET model',('diffusion_models','unet')),('clip','CLIP / Text Encoder',('text_encoders','clip')),('vae','VAE model',('vae',))]:
            val=str(d.get(key) or '').strip()
            if not val:raise ValueError(f'BART MOSS: není vybraný {label}. Stáhni model, klikni Obnovit a vyber ho v seznamu.')
            avail=set()
            for fl in folders:
                try:avail.update(folder_paths.get_filename_list(fl))
                except Exception:pass
            if avail and val not in avail:raise ValueError(f'BART MOSS: chybí {label} ({val}). Klikni Obnovit seznamy.')
        for k in ('width','height') + (('hires_width','hires_height') if d['hires'] else ()):
            if type(d[k]) is not int or not 16<=d[k]<=8192 or d[k]%8:raise ValueError('BART MOSS: rozměry musí být násobky 8 (16–8192).')
        if d['image_to_image'] and not d['file']:
            raise ValueError('BART MOSS: Image-to-Image vyžaduje fotografii z disku.')
        g=GraphBuilder(); stages={}; activity={}
        def add(kind,id,**kw):
            if kind not in nodes.NODE_CLASS_MAPPINGS:raise ValueError(f'BART MOSS: chybí nativní uzel {kind}; aktualizuj ComfyUI.')
            n=g.node(kind,id,**kw)
            stages[n.id]=0 if id in ('model','clip','vae','forecast_cache') else 1 if id.startswith('lora') else 2 if id.startswith(('ref_','source_')) else 3 if id in ('prompt','negative') else 6 if id=='finish' else 5 if id.startswith(('hires','up','base_scale','standalone_')) else 4
            if id in ('model','clip'): activity[n.id]=0
            elif id.startswith('lora'): activity[n.id]=1
            elif id.startswith(('ref_','source_')): activity[n.id]=2
            elif id in ('prompt','negative'): activity[n.id]=3
            elif id in ('basesample','decode'): activity[n.id]=4
            elif id in ('base_scale','upscale','hires_scale','hires_encode','hiressample','hires_decode','standalone_upscale','standalone_scale'): activity[n.id]=5
            elif id=='finish': activity[n.id]=6
            return n
        clip_type=str(d.get('clip_type') or '').strip()
        if not clip_type:
            try:
                ct_choices=_combo_choices(nodes.NODE_CLASS_MAPPINGS['CLIPLoader'].INPUT_TYPES().get('required',{}).get('type')) or []
            except Exception:
                ct_choices=[]
            clip_type=next((x for x in ('moss','moss_image','qwen_image','flux2','flux') if x in ct_choices), ct_choices[0] if ct_choices else 'qwen_image')
        m=add('UNETLoader','model',unet_name=d['unet'],weight_dtype=d['dtype']).out(0)
        c=add('CLIPLoader','clip',clip_name=d['clip'],type=clip_type,device='default').out(0)
        v=add('VAELoader','vae',vae_name=d['vae']).out(0)
        for i,l in enumerate(d['loras'][:10]):
            if not l.get('enabled'):continue
            if not l.get('name') or l['name']=='None':raise ValueError(f'BART MOSS: aktivní LoRA {i+1} nemá soubor.')
            a=add('LoraLoader',f'lora{i}',model=m,clip=c,lora_name=l['name'],strength_model=float(l['model']),strength_clip=float(l['clip']));m,c=a.out(0),a.out(1)
        prompt=d['prompt']
        if d['translate']:
            from ..modules.prompt_studio.studio import translate
            prompt=translate(prompt)
        pos=add('CLIPTextEncode','prompt',clip=c,text=prompt).out(0)
        neg=add('ConditioningZeroOut','negative',conditioning=pos).out(0)
        if 'ForecastCache' in getattr(nodes, 'NODE_CLASS_MAPPINGS', {}) and int(d.get('steps', 25)) >= 6:
            m=add('ForecastCache','forecast_cache',model=m,reuse_threshold=0.20,start_percent=0.15,end_percent=0.90,max_skip=3).out(0)
            print('[BART IMAGE STUDIO] ComfyUI v0.50 ForecastCache ACTIVE (moss still: thr=0.20, max_skip=3)',flush=True)
        if d['image_to_image']:
            image=add('LoadImage','source_image',image=d['file']).out(0)
            image=add('ImageScale','source_scale',image=image,upscale_method='lanczos',width=d['width'],height=d['height'],crop='center').out(0)
            latent=add('VAEEncode','source_encode',pixels=image,vae=v).out(0)
        else:
            lat_node='EmptyFlux2LatentImage' if 'EmptyFlux2LatentImage' in nodes.NODE_CLASS_MAPPINGS else 'EmptySD3LatentImage'
            latent=add(lat_node,'latent',width=d['width'],height=d['height'],batch_size=1).out(0)
        z=add('KSampler','basesample',model=m,positive=pos,negative=neg,latent_image=latent,seed=int(d['seed']),steps=int(d['steps']),cfg=float(d['cfg']),sampler_name=d['sampler'],scheduler=d['scheduler'],denoise=float(d['denoise'])).out(0)
        before=add('VAEDecode','decode',samples=z,vae=v).out(0); final=before; before_ref=before
        if d['hires']:
            scaled=add('ImageScale','base_scale',image=before,upscale_method='lanczos',width=d['width'],height=d['height'],crop='center').out(0)
            if d.get('upscale'):
                up=add('UpscaleModelLoader','upmodel',model_name=d['upscale']).out(0)
                scaled=add('ImageUpscaleWithModel','upscale',upscale_model=up,image=scaled).out(0)
            scaled=add('ImageScale','hires_scale',image=scaled,upscale_method='lanczos',width=d['hires_width'],height=d['hires_height'],crop='disabled').out(0)
            hz=add('VAEEncode','hires_encode',pixels=scaled,vae=v).out(0)
            hz=add('KSampler','hiressample',model=m,positive=pos,negative=neg,latent_image=hz,seed=int(d['hires_seed']),steps=int(d['hires_steps']),cfg=float(d['cfg']),sampler_name=d['hires_sampler'],scheduler=d['hires_scheduler'],denoise=float(d['hires_denoise'])).out(0)
            final=add('VAEDecode','hires_decode',samples=hz,vae=v).out(0)
            before_ref=scaled
        if d.get('upscaler_enabled'):
            up_img=final
            if d.get('upscale'):
                up_model=add('UpscaleModelLoader','standalone_upmodel',model_name=d['upscale']).out(0)
                up_img=add('ImageUpscaleWithModel','standalone_upscale',upscale_model=up_model,image=up_img).out(0)
            scale_factor=max(0.25,min(8.0,float(d.get('upscaler_scale') or 1.0)))
            method=str(d.get('upscaler_method') or 'lanczos')
            if abs(scale_factor-1.0)>1e-3 or not d.get('upscale'):
                up_img=add('ImageScaleBy','standalone_scale',image=up_img,upscale_method=method,scale_by=scale_factor).out(0)
            final=up_img
        end=add('BartKreaImageFinish','finish',image=final,before=before_ref,save=bool(d['save']),prefix=d['prefix'],cleanup=bool(d['cleanup']),owner=str(uid),stage_engine='moss')
        emit(uid,nodes=stages,activity_nodes=activity,skipped=([1] if not any(l.get('enabled') for l in d['loras'][:10]) else []) + ([2] if not d['image_to_image'] else []) + ([5] if (not d['hires'] and not d.get('upscaler_enabled')) else []))
        return {'result':(end.out(0),),'expand':g.finalize()}

class BartKreaImageFinish:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'image':('IMAGE',),'before':('IMAGE',),'save':('BOOLEAN',),'prefix':('STRING',),'cleanup':('BOOLEAN',),'owner':('STRING',)},'optional':{'stage_engine':('STRING',{'default':'krea'})},'hidden':{'prompt':'PROMPT','extra_pnginfo':'EXTRA_PNGINFO'}}
    RETURN_TYPES=('IMAGE',);FUNCTION='run';CATEGORY='BART/Image/internal'
    def run(self,image,before,save,prefix,cleanup,owner,prompt=None,extra_pnginfo=None,stage_engine='krea'):
        import nodes
        from ..native_cinema.performance import log,request_post_prompt_cleanup
        if stage_engine=='minimax':log('minimax_image_finish_enter',owner=owner)
        if hasattr(image,'shape') and len(image.shape)==4 and image.shape[0]>1:
            image=image[-1:]
            before=before[-1:] if hasattr(before,'shape') and len(before.shape)==4 and before.shape[0]>1 else image
        # PreviewImage/SaveImage write standard ComfyUI media descriptors, no extra output branch.
        first=nodes.PreviewImage().save_images(before)['ui']['images']
        last=(nodes.SaveImage().save_images(image,filename_prefix=prefix,prompt=prompt,extra_pnginfo=extra_pnginfo) if save else nodes.PreviewImage().save_images(image))['ui']['images']
        from ..native_cinema.output_cleanup import record_descriptors
        record_descriptors(first+last)
        try:
            from server import PromptServer
            PromptServer.instance.send_sync('bart_krea_preview',dict(node_id=owner,before=first,after=last))
        except Exception:pass
        if cleanup:
            # Standalone Image Studio uses a unique root id for each job;
            # cache entries can retain offloaded H3/CLIP weights in host RAM.
            # Use native post-prompt cleanup instead of resetting a live graph.
            deferred=False
            if stage_engine=='minimax' and str(owner).startswith('bart-krea-'):
                try:
                    from server import PromptServer
                    deferred=request_post_prompt_cleanup(PromptServer.instance)
                except Exception:pass
            if deferred:
                log('minimax_image_cleanup_deferred',owner=owner,policy='unload_and_clear_execution_cache_after_prompt')
            else:
                import gc, comfy.model_management as mm
                mm.unload_all_models();mm.soft_empty_cache();gc.collect()
                if stage_engine=='minimax':log('minimax_image_cleanup_legacy',owner=owner,policy='unload_only_no_mid_prompt_cache_reset')
        elif stage_engine=='minimax':log('minimax_image_cleanup_disabled',owner=owner)
        return {'result':(image,), 'ui':{'images':last,'bart_before':first}}

NODE_CLASS_MAPPINGS={'BartKreaImageStudio':BartKreaImageStudio,'BartKreaImageFinish':BartKreaImageFinish}
NODE_DISPLAY_NAME_MAPPINGS={'BartKreaImageStudio':'BART Image Studio','BartKreaImageFinish':'BART Image Finish'}


# Read-only local sidecar previews. Never load a model or look up a remote image.
def lora_thumbnail(name):
    import folder_paths
    from pathlib import Path
    from PIL import Image, ImageOps
    from io import BytesIO
    if not name or name not in folder_paths.get_filename_list('loras'):
        return None
    path=folder_paths.get_full_path('loras',name)
    if not path:return None
    model=Path(path)
    parent=model.parent.resolve()
    stems=(model.stem,model.name)
    for tag in ('.preview',''):
        for stem in stems:
            for ext in ('.png','.jpg','.jpeg','.webp','.PNG','.JPG','.JPEG','.WEBP'):
                candidate=model.parent/(stem+tag+ext)
                try:
                    if not candidate.is_file() or candidate.resolve().parent!=parent:continue
                    with Image.open(candidate) as img:
                        if img.width*img.height>50_000_000:continue
                        img=ImageOps.exif_transpose(img)
                        img.thumbnail((160,160),Image.Resampling.LANCZOS)
                        # Keep transparency when a LoRA icon has it.
                        buf=BytesIO();img.convert('RGBA').save(buf,format='PNG');return buf.getvalue()
                except (OSError,ValueError,Image.DecompressionBombError):continue
    return None

def _combo_choices(spec):
    if isinstance(spec, (list, tuple)) and spec:
        value = spec[0] if isinstance(spec[0], (list, tuple)) else (spec[1].get('options') if spec[0] == 'COMBO' and len(spec)>1 and isinstance(spec[1], dict) else None)
    elif isinstance(spec, dict):
        value = spec.get('options')
    else:
        value = None
    return list(dict.fromkeys(x for x in value if isinstance(x,str))) if isinstance(value,(list,tuple)) else None


def krea_catalog():
    """Read actual installed node options; do not load models or accept file paths."""
    import nodes
    import folder_paths
    import comfy.samplers as samplers
    fields = {'UNETLoader': ('unet_name','weight_dtype'), 'CLIPLoader': ('clip_name','type'), 'VAELoader': ('vae_name',), 'LoraLoader': ('lora_name',), 'KSamplerSelect': ('sampler_name',), 'BasicScheduler': ('scheduler',), 'UpscaleModelLoader': ('model_name',)}
    fallback = {('KSamplerSelect','sampler_name'): lambda: samplers.KSampler.SAMPLERS, ('BasicScheduler','scheduler'): lambda: samplers.KSampler.SCHEDULERS, ('UpscaleModelLoader','model_name'): lambda: folder_paths.get_filename_list('upscale_models')}
    result = {}
    for kind, keys in fields.items():
        values = result[kind] = {}
        try:
            schema = nodes.NODE_CLASS_MAPPINGS[kind].INPUT_TYPES()
            inputs = {**schema.get('optional',{}), **schema.get('required',{})}
        except Exception:
            inputs = {}
        for key in keys:
            choices = _combo_choices(inputs.get(key))
            if choices is None and (kind,key) in fallback and kind in nodes.NODE_CLASS_MAPPINGS:
                try:
                    choices = [x for x in fallback[kind,key]() if isinstance(x,str)]
                except Exception:
                    pass
            if choices is not None:
                values[key] = choices
    unet_arch = {}
    try:
        from pathlib import Path as _Path
        from ..modules.director import architecture as _dir_arch
        for uname in result.get('UNETLoader', {}).get('unet_name', []):
            upath = folder_paths.get_full_path('diffusion_models', uname)
            if not upath:
                try:
                    upath = folder_paths.get_full_path('unet', uname)
                except Exception:
                    upath = None
            if upath:
                unet_arch[uname] = _dir_arch(_Path(upath))
    except Exception as _exc:
        print(f'[BART Krea] unet_arch scan error: {_exc}', flush=True)
    result['unet_arch'] = unet_arch
    return result

try:
    from server import PromptServer
    from aiohttp import web
    import asyncio
    @PromptServer.instance.routes.get('/bart/krea/catalog')
    async def krea_catalog_route(request):
        return web.json_response(await asyncio.to_thread(krea_catalog), headers={'Cache-Control':'no-store'})
    @PromptServer.instance.routes.get('/bart/krea/lora-thumbnail')
    async def lora_thumbnail_route(request):
        data=await asyncio.to_thread(lora_thumbnail,request.query.get('name',''))
        if data is None:return web.Response(status=404,headers={'Cache-Control':'no-store'})
        return web.Response(body=data,content_type='image/png',headers={'Cache-Control':'no-store'})
except (ImportError,AttributeError):pass
