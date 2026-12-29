"""Presentation adapters for the independent native Cinema engine.
No sampling change when optional modules are switched off.
"""
import base64, io, json, math
from pathlib import Path
from . import engine as e

PREVIEW_DEFAULTS = dict(enabled=True,max_resolution=1280,jpeg_quality=80,suppress_default_preview=False,preview_frames=120,preview_fps=24,tiny_vae='taeh3.safetensors')
REFINER_DEFAULTS = dict(enabled=False,model='sam3.1_multiplex_fp16.safetensors',text='main subject',threshold=.5,iterations=2,expand=5,blur=5,steps=8,denoise=.25,refiner_model='',sampler='res_multistep',scheduler='simple',invert=False,frame=0,latent_mask_enabled=False,latent_mode='temporal',latent_strength=0.12,latent_threshold=2.5,mask_source='sam3',sam_enabled=None,l05_live=False,microlaser_r22=False,detail_stabilization=False,anatomy_protection=False)

def check_model_alias(settings, allow=False):
    """Keep the old strict pure-checkpoint policy unless explicitly overridden.
    Architecture checks cannot certify that weights are unmodified.
    """
    name=settings['model']; base=name.replace('\\','/').rsplit('/',1)[-1]
    if base in e.MODELS and not name.startswith('checkpoints|'):
        return e.validate_settings(settings)
    if not base.lower().endswith(('.safetensors','.sft')):
        raise ValueError('BART: vyber H3 diffusion model ve formátu safetensors.')
    import folder_paths
    import nodes
    cls=nodes.NODE_CLASS_MAPPINGS.get('BartH3DirectorConsole')
    if cls is None:raise ValueError('BART: chybí původní ověřovač architektury H3 Director.')
    import sys
    module=sys.modules.get(cls.__module__);arch=getattr(module,'architecture',None)
    folder,filename=('checkpoints',name.split('|',1)[1]) if name.startswith('checkpoints|') else ('diffusion_models',name)
    path=folder_paths.get_full_path(folder,filename)
    if not path or arch is None or arch(Path(path))!='h3_av':raise ValueError('BART: hlavička nestandardního modelu nepotvrdila H3 audio/video.')
    e.validate_settings(dict(settings,model=e.MODELS[0]))

def read_preview(raw):
    if raw is None:return None
    x=json.loads(raw); allowed=set(PREVIEW_DEFAULTS)|{'owner'}
    if not isinstance(x,dict) or set(x)!=allowed or not isinstance(x['owner'],str) or not x['owner'] or type(x['enabled']) is not bool:raise ValueError('BART: neplatný paket náhledu.')
    for key,lo,hi in [('max_resolution',0,4096),('jpeg_quality',30,100),('preview_frames',1,1024),('preview_fps',1,60)]:
        if type(x[key]) is not int or not lo<=x[key]<=hi:raise ValueError('BART: neplatný parametr náhledu '+key)
    if type(x['suppress_default_preview']) is not bool or not isinstance(x['tiny_vae'],str):raise ValueError('BART: neplatný Tiny VAE.')
    return x if x['enabled'] else None

class BartV31LivePreviewSettings:
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        names=['none']+list(folder_paths.get_filename_list('vae_approx'))
        return {'required':{'max_resolution':('INT',{'default':1280,'min':0,'max':4096,'step':8}),'jpeg_quality':('INT',{'default':80,'min':30,'max':100}),'suppress_default_preview':('BOOLEAN',{'default':False}),'preview_frames':('INT',{'default':120,'min':1,'max':1024}),'preview_fps':('INT',{'default':24,'min':1,'max':60}),'tiny_vae':(names,{'default':'taeh3.safetensors' if 'taeh3.safetensors' in names else 'none'}),'enabled':('BOOLEAN',{'default':True})},'hidden':{'unique_id':'UNIQUE_ID'}}
    RETURN_TYPES=('STRING',);RETURN_NAMES=('PREVIEW_CONFIG',);FUNCTION='run';CATEGORY='BART/Native Cinema'
    def run(self,unique_id=None,**kw):
        return (json.dumps(dict(kw,owner=str(unique_id)),ensure_ascii=False),)

class BartV31PreviewAttach:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'model':('MODEL',),'settings':('STRING',)}}
    RETURN_TYPES=('MODEL',);FUNCTION='run';CATEGORY='BART/Native Cinema/internal'
    def run(self,model,settings):
        x=read_preview(settings)
        if not x:return (model,)
        import nodes
        cls=nodes.NODE_CLASS_MAPPINGS.get('BartLiveVideoPreview')
        if cls is None:raise RuntimeError('BART: chybí původní Live Video Preview; vypni náhled nebo oprav instalaci.')
        return cls().attach(model=model,unique_id=x['owner'],**{k:x[k] for k in PREVIEW_DEFAULTS if k!='enabled'})

# Opt-in adapter for the established V2 SAM3 masking and native H3 refiner.
# Neither the segmentation nor the second sampler is constructed when disabled.
REFINER_NODES=('CheckpointLoaderSimple','CLIPTextEncode','SAM3_Detect','GrowMaskWithBlur','H3VideoLock','H3BlendLatentsByFrames')
def read_refiner(raw):
    if raw is None:return None,None
    p=json.loads(raw);x=p.get('settings');owner=p.get('owner')
    if not isinstance(x,dict) or not isinstance(owner,str) or not owner:raise ValueError('BART: neplatný paket Refineru.')
    unknown=set(x)-set(REFINER_DEFAULTS)
    if unknown:raise ValueError('BART: neznámé položky Refineru: '+', '.join(sorted(unknown)))
    x={**REFINER_DEFAULTS,**x}
    if type(x['enabled']) is not bool or type(x['latent_mask_enabled']) is not bool or type(x['l05_live']) is not bool or type(x['microlaser_r22']) is not bool or type(x['detail_stabilization']) is not bool or type(x['anatomy_protection']) is not bool:raise ValueError('BART: neplatný paket Refineru.')
    if x['latent_mode'] not in ('temporal','l05'):raise ValueError('BART: neplatný režim latentní masky.')
    if x['mask_source'] not in ('sam3','none'):raise ValueError('BART: neplatný zdroj masky.')
    for key,lo,hi in [('latent_strength',0.,.25),('latent_threshold',1.,8.)]:
        if type(x[key]) not in (int,float) or not math.isfinite(x[key]) or not lo<=x[key]<=hi:raise ValueError('BART: neplatná latentní maska '+key)
    if x['sam_enabled'] is not None and type(x['sam_enabled']) is not bool:raise ValueError('BART: neplatný SAM přepínač.')
    # A standalone LDST option can be active with SAM, Refiner and L05 off.
    if not x['detail_stabilization'] or not x['anatomy_protection']:
        x.pop('anatomy_protection')
    if not x['detail_stabilization']:
        x.pop('detail_stabilization')
        if not x['enabled'] and not x['latent_mask_enabled'] and not sam_active(x):return None,None
    for k,lo,hi in [('threshold',0.,1.),('denoise',.05,.5)]:
        if type(x[k]) not in (int,float) or not math.isfinite(x[k]) or not lo<=x[k]<=hi:raise ValueError('BART: neplatný Refiner '+k)
    for k,lo,hi in [('iterations',0,8),('expand',0,64),('blur',0,64),('steps',1,30),('frame',0,361)]:
        if type(x[k]) is not int or not lo<=x[k]<=hi:raise ValueError('BART: neplatný Refiner '+k)
    if not isinstance(x['model'],str) or not x['model'] or not isinstance(x['text'],str) or not x['text'].strip() or type(x['invert']) is not bool:raise ValueError('BART: neplatný model/prompt SAM3.')
    for key in ('refiner_model','sampler','scheduler'):
        if not isinstance(x[key],str):raise ValueError('BART: neplatný Refiner '+key)
    return x,owner

def read_director_refiner(raw, studio_engine):
    """R15 motor switch is authoritative, including saved R12/R14 packets."""
    if raw is None:
        if not studio_engine:return None,None
        defaults = dict(REFINER_DEFAULTS, latent_mask_enabled=True, latent_mode='l05')
        defaults.pop('detail_stabilization')
        defaults.pop('anatomy_protection')
        return defaults,None
    packet=json.loads(raw)
    x=packet.get('settings')
    if not isinstance(x,dict):raise ValueError('BART: neplatný paket Refineru.')
    # Validate the original boolean/mode instead of silently accepting malformed data.
    if 'latent_mask_enabled' in x and type(x['latent_mask_enabled']) is not bool:raise ValueError('BART: neplatný přepínač latentní masky.')
    if 'latent_mode' in x and x['latent_mode'] not in ('temporal','l05'):raise ValueError('BART: neplatný režim latentní masky.')
    if studio_engine:
        x={**x,'latent_mask_enabled':True,'latent_mode':'l05'}
    elif x.get('latent_mode')=='l05':
        x={**x,'latent_mask_enabled':False,'l05_live':False}
    packet['settings']=x
    return read_refiner(json.dumps(packet))


def sam_active(x):
    return bool(x.get('sam_enabled')) if x.get('sam_enabled') is not None else bool(x['enabled'] and x['mask_source']=='sam3')

def refiner_preflight(x):
    if x is None or not (x['enabled'] or sam_active(x)):return
    import nodes,folder_paths
    required=(REFINER_NODES if x['enabled'] else REFINER_NODES[:4]) if sam_active(x) else ()
    absent=[n for n in required if n not in nodes.NODE_CLASS_MAPPINGS]
    if absent:raise RuntimeError('BART Refiner: chybí '+', '.join(absent)+'. Vypni Refiner nebo doinstaluj původní závislosti V2.')
    if sam_active(x) and x['model'] not in folder_paths.get_filename_list('checkpoints'):raise FileNotFoundError('BART Refiner: chybí SAM3 checkpoint '+x['model'])
    ref=x.get('refiner_model','').strip() if x['enabled'] else ''
    if ref:
        if ref.startswith('checkpoints|'):
            name=ref.split('|',1)[1]
            if name not in folder_paths.get_filename_list('checkpoints'):raise FileNotFoundError('BART Refiner: chybí H3 checkpoint '+name)
        elif ref not in folder_paths.get_filename_list('diffusion_models'):
            raise FileNotFoundError('BART Refiner: chybí diffusion model '+ref)

class BartV31RefinerSettings:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'settings':('STRING',{'default':json.dumps(REFINER_DEFAULTS)})},'hidden':{'unique_id':'UNIQUE_ID'}}
    RETURN_TYPES=('STRING',);RETURN_NAMES=('REFINER_CONFIG',);FUNCTION='run';CATEGORY='BART/Native Cinema'
    def run(self,settings,unique_id=None):
        parsed=json.loads(settings)
        if not isinstance(parsed,dict):raise ValueError('BART: neplatné nastavení Refineru.')
        unknown=set(parsed)-set(REFINER_DEFAULTS)
        if unknown:raise ValueError('BART: neznámé položky Refineru: '+', '.join(sorted(unknown)))
        return (json.dumps({'settings':{**REFINER_DEFAULTS,**parsed},'owner':str(unique_id)},ensure_ascii=False),)

class BartV31RefinerPhase:
    """Pass-through phase notification, preserving the latent exactly (no GPU work)."""
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'latent':('LATENT',),'owner':('STRING',),'phase':(['start','end'],)}}
    RETURN_TYPES=('LATENT',);FUNCTION='run';CATEGORY='BART/Native Cinema/internal'
    def run(self,latent,owner,phase):
        try:
            from server import PromptServer
            instance=getattr(PromptServer,'instance',None)
            if instance is not None:
                instance.send_sync('bart_v31_refiner_phase',{'node_id':str(owner),'phase':str(phase)},instance.client_id)
        except Exception as exc:
            import logging
            logging.warning('[BART Refiner phase] %s',exc)
        return (latent,)

class BartV31MaskMonitor:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'mask':('MASK',),'owner':('STRING',),'frame':('INT',)}}
    RETURN_TYPES=('MASK',);FUNCTION='run';CATEGORY='BART/Native Cinema/internal'
    @classmethod
    def IS_CHANGED(cls,**kw):return float('nan')
    def run(self,mask,owner,frame):
        # The visualizer never modifies the mask passed to H3VideoLock.
        try:
            from PIL import Image
            from server import PromptServer
            m=mask if mask.ndim==3 else mask.unsqueeze(0) if mask.ndim==2 else None
            if m is None or not len(m):raise ValueError('neplatný tvar masky')
            i=min(max(0,frame),len(m)-1);img=Image.fromarray(m[i].detach().cpu().float().clamp(0,1).mul(255).byte().numpy(),'L');img.thumbnail((1024,1024));buf=io.BytesIO();img.save(buf,format='PNG')
            PromptServer.instance.send_sync('bart_v31_mask',{'node_id':owner,'image':base64.b64encode(buf.getvalue()).decode('ascii'),'frame':i,'count':len(m)},PromptServer.instance.client_id)
        except Exception as exc:
            import logging
            logging.warning('[BART V3.1 mask preview] %s',exc)
        return (mask,)

class BartV31MaskWitness:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'latent':('LATENT',),'mask':('MASK',)}}
    RETURN_TYPES=('LATENT',);FUNCTION='run';CATEGORY='BART/Native Cinema/internal'
    def run(self,latent,mask):return (latent,)

def add_sam_mask(g,x,owner,vae,latent,bb_token=None):
    add=g.node
    frames=add('VAEDecode','refine_mask_decode',samples=latent,vae=vae).out(0)
    if bb_token:frames=add('BartV37BlackBoxImages','refine_bb_main_decoded',images=frames,token=bb_token,label='main_decoded').out(0)
    sam=add('CheckpointLoaderSimple','refine_sam3',ckpt_name=x['model'])
    text=add('CLIPTextEncode','refine_text',clip=sam.out(1),text=x['text']).out(0)
    mask=add('SAM3_Detect','refine_mask',model=sam.out(0),image=frames,conditioning=text,threshold=x['threshold'],refine_iterations=x['iterations'],individual_masks=False).out(0)
    mask=add('GrowMaskWithBlur','refine_soft_mask',mask=mask,expand=x['expand'],incremental_expandrate=0,tapered_corners=True,flip_input=False,blur_radius=x['blur'],lerp_alpha=1.,decay_factor=1.,fill_holes=False).out(0)
    mask=add('BartV31MaskMonitor','refine_mask_preview',mask=mask,owner=owner,frame=x['frame']).out(0)
    return mask

def add_refiner(g,s,x,owner,model,vae,condition,latent,sampler,seed,bb_token=None):
    """Use established public/native node contracts; preserve original audio.
    Opt-in integration, not evidence of improved image quality.
    """
    add=g.node
    latent=add('BartV31RefinerPhase','refine_activity_start',latent=latent,owner=owner,phase='start').out(0)
    mask=None
    if sam_active(x):
        mask=add_sam_mask(g,x,owner,vae,latent,bb_token=bb_token)
        locked=add('H3VideoLock','refine_lock',latent=latent,mask=mask,invert_mask=x['invert']).out(0)
    else:
        # Full-frame Refiner; no SAM3, no fake mask, and no H3VideoLock.
        locked=latent
    ref_model=model
    ref_model_name=x.get('refiner_model','').strip()
    if ref_model_name:
        ref_model=(add('BartH3DirectorConsole','refine_model_override',model_key='checkpoints||'+ref_model_name.split('|',1)[1],weight_dtype='default',allow_unverified=False) if ref_model_name.startswith('checkpoints|') else add('UNETLoader','refine_model_override',unet_name=ref_model_name,weight_dtype='default')).out(0)
    ref_sampler=sampler
    sampler_name=x.get('sampler','').strip()
    if sampler_name:
        ref_sampler=add('KSamplerSelect','refine_sampler_override',sampler_name=sampler_name).out(0)
    scheduler_name=x.get('scheduler','').strip() or s['scheduler']
    if bb_token:ref_model=add('BartV37BlackBoxAttach','refine_bb_attach',model=ref_model,token=bb_token,stage='refiner').out(0)
    # No Turbo checkpoint/LoRA by default; optional model override is explicit.
    guide=add('BasicGuider','refine_guide',model=ref_model,conditioning=condition).out(0)
    sigmas=add('BasicScheduler','refine_schedule',model=ref_model,scheduler=scheduler_name,steps=x['steps'],denoise=float(x['denoise'])).out(0)
    noise=add('RandomNoise','refine_noise',noise_seed=(seed+1)%(2**64)).out(0)
    refined=add('SamplerCustomAdvanced','refine_sample',noise=noise,guider=guide,sampler=ref_sampler,sigmas=sigmas,latent_image=locked).out(0)
    if bb_token:refined=add('BartV37BlackBoxLatent','refine_bb_sample',latent=refined,token=bb_token,label='refine_sample').out(0)
    refined=add('BartV31RefinerPhase','refine_activity_end',latent=refined,owner=owner,phase='end').out(0)
    if mask is None:
        return add('BartV31PreserveAudio','refine_preserve_audio',original=latent,refined=refined).out(0)
    return add('H3BlendLatentsByFrames','refine_preserve_audio',latent1=latent,latent2=refined,mask=mask,keyframes=f'0:1, {s["frames"]-1}:1',duration=s['frames']/24.,fps=24,interpolation='linear',audio_source='latent1',blend_audio=False).out(0)


class BartV31EnhancementsPanel:
    """Frontend-only controller. It never schedules a second sampler by itself."""
    @classmethod
    def INPUT_TYPES(cls):return {'required':{}}
    RETURN_TYPES=();FUNCTION='run';CATEGORY='BART/Native Cinema'
    def run(self):return ()

class BartV31PreserveAudio:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'original':('LATENT',),'refined':('LATENT',)}}
    RETURN_TYPES=('LATENT',);FUNCTION='run';CATEGORY='BART/Native Cinema/internal'
    def run(self,original,refined):
        import copy
        a=original['samples'];b=refined['samples']
        if not (getattr(a,'is_nested',False) and getattr(b,'is_nested',False) and hasattr(a,'tensors') and hasattr(b,'tensors')):
            raise ValueError('BART: nepodporovaný H3 AV obal Refineru.')
        if len(a.tensors)!=2 or len(b.tensors)!=2 or a.tensors[0].shape!=b.tensors[0].shape:
            raise ValueError('BART: neslučitelný Refiner latent.')
        y=copy.copy(b);y.tensors=[b.tensors[0],a.tensors[1]]
        return (dict(refined,samples=y),)
