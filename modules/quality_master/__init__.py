"""Experimental MiniMax H3 reference-guided denoised-prediction correction."""
import logging
import math
import torch
import torch.nn.functional as F

LOG = logging.getLogger('H3AdaptiveReferenceLock')


def blur(x, k=3):
    return F.avg_pool2d(x, k, stride=1, padding=k//2, count_include_pad=False)


def pulse_index(sigmas, sigma, interval):
    """Return nominal step number only on scheduled pulses, not intermediate solver evaluations."""
    if not torch.is_tensor(sigmas) or sigmas.numel() < 2 or not torch.is_tensor(sigma):
        return None
    schedule = sigmas.detach().flatten().float()
    n = schedule.numel() - 1
    s = sigma.detach().flatten()[0].to(schedule)
    indices = sorted({min(n - 1, max(0, math.ceil(n * p / 100) - 1))
                      for p in list(range(interval, 100, interval)) + [100]})
    targets = schedule[indices]
    hits = torch.isclose(targets, s, rtol=2e-5, atol=1e-7).nonzero().flatten()
    if hits.numel() == 0:
        return None
    return indices[int(hits[0])], n


def ref_stats(reference):
    r = reference.float()
    mu = r.mean((-2, -1), keepdim=True)
    sd = r.std((-2, -1), unbiased=False, keepdim=True).clamp_min(1e-4)
    energy = (r - blur(r)).square().mean((-2, -1), keepdim=True).sqrt()
    return mu, sd, energy


@torch.no_grad()
def correct_video(video, reference, stats, color, detail, spatial, tail, chunk):
    # Input B,C,T,H,W. Output is a view into a cloned packed tensor; edit it in place.
    b, c, t, h, w = video.shape
    ref = reference.to(device=video.device, dtype=torch.float32)
    mu, sd, energy = [v.to(device=video.device, dtype=torch.float32) for v in stats]
    # Compare detail at the actual video latent grid; never amplify beyond the
    # reference simply because its encoding had a different spatial resolution.
    aligned = F.interpolate(ref, (h, w), mode='bilinear', align_corners=False)
    aligned_low = blur(aligned)
    ref_fine = aligned - aligned_low
    ref_mid = aligned_low - blur(aligned, 5)
    fine_target = ref_fine.square().mean((-2,-1), keepdim=True).sqrt()
    mid_target = ref_mid.square().mean((-2,-1), keepdim=True).sqrt()
    aligned_mu = aligned.mean((-2,-1), keepdim=True)
    aligned_sd = aligned.std((-2,-1), unbiased=False, keepdim=True).clamp_min(1e-4)
    for i in range(0, t, chunk):
        j = min(t, i + chunk)
        # Work on a small temporal slice; no full video decode or duplicate model.
        v = video[:, :, i:j].permute(0, 2, 1, 3, 4).reshape(-1, c, h, w).float()
        vm = v.mean((-2, -1), keepdim=True)
        vs = v.std((-2, -1), unbiased=False, keepdim=True).clamp_min(1e-4)
        low = blur(v)
        hp = v - low
        time = torch.arange(i, j, device=v.device, dtype=v.dtype)
        # Avoid aggressive changes in the first two latent time slices, where
        # the previous shot is normally carried. This is a taper, not a mask.
        guard = (0.25 + 0.75 * (time / 2).clamp(0, 1))
        strength = ((1 + tail * time / max(t-1, 1)) * guard).repeat(b).view(-1,1,1,1)
        # Shift latent channel statistics gently; not a literal RGB color match.
        shift = (mu - vm).clamp(-0.5 * vs, 0.5 * vs)
        contrast = (sd / vs - 1).clamp(-0.20, 0.20)
        delta = color * (shift + contrast * (v - vm))
        # Only boost existing detail if its RMS is below the reference; cap gain.
        ve = hp.square().mean((-2,-1), keepdim=True).sqrt().clamp_min(1e-4)
        # Two frequency bands, each boosted only where the reference indicates
        # a deficit. Limit gain and suppress amplification of isolated spikes.
        fine_deficit = (fine_target / ve - 1).clamp(0, 1)
        mid = low - blur(v, 5)
        me = mid.square().mean((-2,-1), keepdim=True).sqrt().clamp_min(1e-4)
        mid_deficit = (mid_target / me - 1).clamp(0, 1)
        fine = hp.clamp(-2.5 * ve, 2.5 * ve)
        middle = mid.clamp(-2.5 * me, 2.5 * me)
        delta = delta + detail * (fine_deficit * fine + 0.45 * mid_deficit * middle)
        if spatial > 0:
            # Weak soft mask from local latent similarity. No alignment/motion estimation.
            q = (low - vm) / vs
            r = (aligned_low - aligned_mu) / aligned_sd
            cos = F.cosine_similarity(q, r, dim=1, eps=1e-5).unsqueeze(1)
            mask = ((cos - 0.80) / 0.20).clamp(0, 1).square()
            diff = (aligned - v).clamp(-0.5 * vs, 0.5 * vs)
            delta = delta + spatial * mask * diff
        delta = (delta * strength).clamp(-0.18 * vs, 0.18 * vs)
        updated = torch.where(torch.isfinite(delta), v + delta, v)
        video[:, :, i:j].copy_(updated.reshape(b, j-i, c, h, w).permute(0,2,1,3,4).to(video.dtype))
    return video


class ReferenceHook:
    def __init__(self, reference, color, detail, spatial, tail, interval, chunk, debug):
        self.ref = reference.detach().cpu().contiguous().float()
        self.stats = ref_stats(self.ref)
        self.color, self.detail, self.spatial, self.tail = color, detail, spatial, tail
        self.interval, self.chunk, self.debug = interval, chunk, debug
        self.warned = False

    def __call__(self, args):
        x = args['denoised']
        options = args.get('model_options', {}).get('transformer_options', {})
        pulse = pulse_index(options.get('sample_sigmas'), args.get('sigma'), self.interval)
        if pulse is None:
            return x
        shapes = getattr(args.get('model'), 'latent_shapes', None)
        # ComfyUI H3 uses a flat pack: video [B,24,T,H,W], audio [B,32,2,T].
        if (not shapes or len(shapes) != 2 or len(shapes[0]) != 5 or shapes[0][1] != 24
                or len(shapes[1]) != 4 or tuple(shapes[1][1:3]) != (32,2)
                or x.ndim != 3 or x.shape[1] != 1 or x.shape[-1] != sum(math.prod(s[1:]) for s in shapes)):
            if not self.warned:
                LOG.warning('H3 Adaptive Reference Lock: unsupported packed latent layout; correction skipped.')
                self.warned = True
            return x
        cut = math.prod(shapes[0][1:])
        out = x.clone()
        video = out[..., :cut].reshape(x.shape[0], *shapes[0][1:])
        correct_video(video, self.ref, self.stats, self.color, self.detail, self.spatial, self.tail, self.chunk)
        if self.debug:
            LOG.info('H3 Adaptive Reference Lock: pulse %d/%d, video %s; audio unchanged', pulse[0]+1, pulse[1], tuple(video.shape))
        return out


class H3AdaptiveReferenceLock:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'model': ('MODEL',), 'image': ('IMAGE',), 'vae': ('VAE',),
            'enabled': ('BOOLEAN', {'default': True}),
            'color_strength': ('FLOAT', {'default': 0.06, 'min': 0., 'max': 0.20, 'step': 0.01}),
            'detail_strength': ('FLOAT', {'default': 0.18, 'min': 0., 'max': 0.30, 'step': 0.01}),
            'spatial_strength': ('FLOAT', {'default': 0.01, 'min': 0., 'max': 0.15, 'step': 0.01}),
            'tail_boost': ('FLOAT', {'default': 0.45, 'min': 0., 'max': 1., 'step': 0.05}),
            'interval_percent': ('INT', {'default': 25, 'min': 10, 'max': 100, 'step': 5}),
            'reference_max_edge': ('INT', {'default': 768, 'min': 128, 'max': 768, 'step': 32}),
            'latent_chunk': ('INT', {'default': 1, 'min': 1, 'max': 16, 'step': 1}),
            'debug_log': ('BOOLEAN', {'default': True}),
        }}
    RETURN_TYPES = ('MODEL',)
    RETURN_NAMES = ('MODEL',)
    FUNCTION = 'patch'
    CATEGORY = 'MiniMax H3/Reference Lock'
    DESCRIPTION = 'Experimental low-memory reference correction of H3 video x0 at nominal sampler pulses. Keeps audio intact.'

    @torch.no_grad()
    def patch(self, model, image, vae, enabled, color_strength, detail_strength, spatial_strength, tail_boost,
              interval_percent, reference_max_edge, latent_chunk, debug_log):
        if not enabled or max(color_strength, detail_strength, spatial_strength) == 0:
            return (model,)
        base = getattr(model, 'model', None)
        if 'minimaxh3' not in type(base).__name__.lower() or 'image' in type(base).__name__.lower():
            raise ValueError('H3 Adaptive Reference Lock requires native ComfyUI MiniMax H3 video MODEL.')
        h,w = image.shape[1:3]
        scale = min(1.0, reference_max_edge / max(h,w))
        h,w = max(32, round(h*scale/32)*32), max(32, round(w*scale/32)*32)
        img = F.interpolate(image[:1, :, :, :3].movedim(-1,1).float().cpu(), (h,w), mode='bilinear', align_corners=False, antialias=True).movedim(1,-1)
        z = vae.encode(img)
        if not torch.is_tensor(z) or z.ndim != 5 or z.shape[1] != 24:
            raise ValueError('H3 Adaptive Reference Lock: connect the H3 VIDEO VAE, not audio/image VAE.')
        z = z.detach().float().cpu()
        # Use the same model latent format as the sampler's video stream.
        z = base.latent_format.process_in(z)
        if not torch.isfinite(z).all():
            raise ValueError('H3 Adaptive Reference Lock: non-finite reference latent.')
        ref = z[:, :, :1].squeeze(2).contiguous()
        patched = model.clone()
        hook = ReferenceHook(ref, color_strength, detail_strength, spatial_strength, tail_boost, interval_percent, latent_chunk, debug_log)
        patched.set_model_sampler_post_cfg_function(hook, disable_cfg1_optimization=False)
        LOG.info('H3 Adaptive Reference Lock: reference %dx%d, latent %s; patch enabled', w,h,tuple(ref.shape))
        return (patched,)


NODE_CLASS_MAPPINGS = {'H3AdaptiveReferenceLock': H3AdaptiveReferenceLock}
NODE_DISPLAY_NAME_MAPPINGS = {'H3AdaptiveReferenceLock': 'H3 Adaptive Reference Lock v0.2 (Long Chain)'}

# PRO: separate node ID preserves the old workflow's widget ordering.
import base64
import hashlib
import io
from pathlib import Path
import weakref
from PIL import Image, ImageOps


def _send(node_id, **data):
    try:
        from server import PromptServer
        server = PromptServer.instance
        server.send_sync('bart_h3_reference_lock', dict(node_id=str(node_id), **data), server.client_id)
    except Exception as exc:
        LOG.debug('Reference Lock UI event unavailable: %s', exc)


def _files():
    import folder_paths
    root = Path(folder_paths.get_input_directory())
    return ['none'] + sorted(p.name for p in root.iterdir() if p.is_file() and p.suffix.lower() in {'.png','.jpg','.jpeg','.webp','.bmp','.tif','.tiff'})


def _path(name):
    import folder_paths
    root = Path(folder_paths.get_input_directory()).resolve()
    p = (root / name).resolve()
    if name == 'none' or p.parent != root or not p.is_file():
        raise ValueError('BART Reference Lock: vyber platnou fotografii ze složky input.')
    return p


def _read_image(name):
    import numpy as np
    with Image.open(_path(name)) as im:
        arr = np.array(ImageOps.exif_transpose(im).convert('RGB'), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def _thumbnail(img):
    import numpy as np
    arr = (img[0].detach().cpu().clamp(0,1).numpy()*255).astype(np.uint8)
    im = Image.fromarray(arr); im.thumbnail((320, 220))
    buf = io.BytesIO(); im.save(buf, format='JPEG', quality=82)
    return base64.b64encode(buf.getvalue()).decode('ascii')


class ProRun(ReferenceHook):
    def __init__(self, reference, color, detail, spatial, tail, chunk, debug, node_id, clip, thumb, label, enabled):
        super().__init__(reference, color, detail, spatial, tail, 25, chunk, debug)
        self.node_id, self.clip, self.thumb, self.label, self.enabled = node_id, clip, thumb, label, enabled
        self.active = False
        self.done = set()
        self.total = 0
        self.schedule = None
        self.shapes = None
        self.bad_layout = False

    def emit(self, status, **kwargs):
        _send(self.node_id, status=status, clip=self.clip, total=self.total, applied=sorted(self.done), **kwargs)

    def outer(self, executor, noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes=None):
        self.total = max(0, int(sigmas.numel())-1)
        self.schedule = sigmas.detach()
        self.shapes = latent_shapes
        self.done.clear(); self.bad_layout = False; self.active = True
        self.emit('running', step=0, image=self.thumb, reference=self.label, enabled=self.enabled)
        def cb(step, x0, x, total_steps):
            self.emit('running', step=int(step)+1, enabled=self.enabled)
            if callback is not None:
                return callback(step, x0, x, total_steps)
        try:
            result = executor(noise, latent_image, sampler, sigmas, denoise_mask, cb, disable_pbar, seed, latent_shapes=latent_shapes)
            status = 'disabled' if not self.enabled else 'done' if len(self.done)==4 else 'partial'
            self.emit(status, step=self.total, enabled=self.enabled, warning='Nepodporovaný latent' if self.bad_layout else '')
            return result
        except BaseException:
            self.emit('error', enabled=self.enabled)
            raise
        finally:
            self.active = False; self.schedule = None; self.shapes = None

    def __call__(self, args):
        x = args['denoised']
        if not self.active or not self.enabled or self.bad_layout or len(self.done)==4:
            return x
        pulse = pulse_index(self.schedule, args.get('sigma'), 25)
        if pulse is None:
            return x
        idx,n = pulse
        marks = [p for p in (25,50,75,100) if max(0,math.ceil(n*p/100)-1)==idx and p not in self.done]
        if not marks:
            return x
        shapes = getattr(args.get('model'), 'latent_shapes', None)
        if shapes is None: shapes = self.shapes
        if (not shapes or len(shapes)!=2 or len(shapes[0])!=5 or shapes[0][1]!=24 or len(shapes[1])!=4 or tuple(shapes[1][1:3])!=(32,2) or x.ndim!=3 or x.shape[1]!=1 or x.shape[-1]!=sum(math.prod(s[1:]) for s in shapes)):
            self.bad_layout = True
            self.emit('unsupported', step=idx+1, enabled=True, warning='Nepodporovaný formát H3 AV latentu; korekce přeskočena.')
            LOG.warning('BART H3 PRO: unsupported packed AV layout; no correction')
            return x
        cut=math.prod(shapes[0][1:]); out=x.clone()
        video=out[..., :cut].reshape(x.shape[0], *shapes[0][1:])
        correct_video(video,self.ref,self.stats,self.color,self.detail,self.spatial,self.tail,self.chunk)
        self.done.update(marks)
        self.emit('pulse', step=idx+1, enabled=True, pulse=marks)
        if self.debug: LOG.info('BART H3 PRO clip %s: pulse %s at %s/%s; audio unchanged',self.clip,marks,idx+1,n)
        return out


class BartH3ReferenceLockPRO:
    @classmethod
    def INPUT_TYPES(cls):
        opts = H3AdaptiveReferenceLock.INPUT_TYPES()['required'].copy()
        opts.pop('image'); opts.pop('interval_percent')
        return {'required': {'model':opts.pop('model'), 'vae':opts.pop('vae'),
                'reference_source': (['connected','file'], {'default':'connected'}),
                'reference_file': (_files(), {'default':'none'}), **opts},
                'optional': {'image':('IMAGE',{'lazy':True}), 'clip_index':('INT',{'default':1,'min':1,'max':30,'forceInput':False})},
                'hidden':{'unique_id':'UNIQUE_ID'}}
    RETURN_TYPES=('MODEL',)
    RETURN_NAMES=('MODEL',)
    FUNCTION='patch'
    CATEGORY='BART/Reference Lock'
    DESCRIPTION='BART H3 PRO: four reference correction milestones, actual sampler progress, original reference and clip index.'

    @classmethod
    def IS_CHANGED(cls, reference_source, reference_file, **kwargs):
        if reference_source == 'file':
            try:
                p=_path(reference_file)
                with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
            except Exception: return float('nan')
        return 'connected'

    def check_lazy_status(self, reference_source, image=None, **kwargs):
        if reference_source=='connected' and image is None: return ['image']
        return []

    @torch.no_grad()
    def patch(self, model, vae, reference_source, reference_file, enabled, color_strength, detail_strength, spatial_strength, tail_boost, reference_max_edge, latent_chunk, debug_log, image=None, clip_index=1, unique_id=None):
        import comfy.patcher_extension
        clip=int(clip_index)
        if not 1<=clip<=30: raise ValueError('BART H3 PRO: číslo klipu musí být 1–30.')
        active=bool(enabled and max(color_strength,detail_strength,spatial_strength)>0)
        _send(unique_id,status='preparing',clip=clip,total=0,applied=[],step=0,enabled=active)
        try:
            img = _read_image(reference_file) if reference_source=='file' else image
            if img is None: raise ValueError('BART H3 PRO: připoj IMAGE nebo vyber fotografii ze složky input.')
            base=getattr(model,'model',None)
            h,w=img.shape[1:3]; scale=min(1.,reference_max_edge/max(h,w))
            h,w=max(32,round(h*scale/32)*32),max(32,round(w*scale/32)*32)
            img=F.interpolate(img[:1,:,:,:3].movedim(-1,1).detach().float().cpu(),(h,w),mode='bilinear',align_corners=False,antialias=True).movedim(1,-1).contiguous()
            thumb=_thumbnail(img); label=reference_file if reference_source=='file' else 'Vstup IMAGE (Disk / Krea)'
            if active:
                if 'minimaxh3' not in type(base).__name__.lower() or 'image' in type(base).__name__.lower(): raise ValueError('BART H3 PRO requires native MiniMax H3 video MODEL.')
                digest=hashlib.sha256(img.numpy().tobytes()).hexdigest()
                cache=getattr(self,'_reference_cache',None)
                if cache is not None and cache[0]==digest and cache[1]() is vae and cache[2]() is base.latent_format:
                    ref=cache[3]
                else:
                    z=vae.encode(img)
                    if not torch.is_tensor(z) or z.ndim!=5 or z.shape[1]!=24: raise ValueError('BART H3 PRO: připoj H3 video VAE.')
                    z=base.latent_format.process_in(z.detach().float().cpu())
                    if not torch.isfinite(z).all(): raise ValueError('BART H3 PRO: neplatný referenční latent.')
                    ref=z[:,:,0].contiguous()
                    self._reference_cache=(digest,weakref.ref(vae),weakref.ref(base.latent_format),ref)
            else:
                ref=torch.zeros((1,24,1,1))
            run=ProRun(ref,color_strength,detail_strength,spatial_strength,tail_boost,latent_chunk,debug_log,unique_id,clip,thumb,label,active)
            patched=model.clone()
            if active: patched.set_model_sampler_post_cfg_function(run,disable_cfg1_optimization=False)
            patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE,'bart_h3_reference_lock_pro',run.outer)
            run.emit('ready',step=0,image=thumb,reference=label,enabled=active)
            return (patched,)
        except BaseException:
            _send(unique_id,status='error',clip=clip,total=0,applied=[],enabled=active)
            raise


NODE_CLASS_MAPPINGS['BartH3ReferenceLockPRO']=BartH3ReferenceLockPRO
NODE_DISPLAY_NAME_MAPPINGS['BartH3ReferenceLockPRO']='BART H3 Adaptive Reference Lock PRO'
WEB_DIRECTORY='./web'

# New node class; the two older class IDs remain available for saved workflows.
from . import quality_master as qm


class QualityRun(ProRun):
    def __init__(self, *args, key, folder, triple, mix, protect, temporal, optimize, strength, ram, vram, latent_format, **kwargs):
        super().__init__(*args, **kwargs)
        self.key,self.folder,self.triple,self.mix=key,folder,triple,mix
        self.protect,self.temporal=protect,temporal
        self.optimize,self.strength,self.ram,self.vram=optimize,strength,ram,vram
        self.latent_format=latent_format
        self.previous=None;self.memory={};self.ratio=None;self.released=0;self.clean_count=0;self.warnings=[]

    def emit(self,status,**kwargs):
        previous=self.previous or {}
        data=dict(memory=self.memory,detail_ratio=self.ratio,released_total=self.released,clean_count=self.clean_count,
                  master=self.enabled,quality=previous.get('quality') is not None,motion=previous.get('tail') is not None,
                  previous_clip=previous.get('clip'),optimization=self.optimize,warning='; '.join(self.warnings))
        data.update(kwargs)
        super().emit(status,**data)

    def monitor(self,device,allow_cleanup=False,end=False):
        try:
            self.memory=qm.cleanup(device,self.optimize and allow_cleanup,self.strength,self.ram,self.vram,end)
            self.released+=self.memory.get('released',0)
            self.clean_count+=bool(self.memory.get('actions'))
        except Exception as exc:
            LOG.warning('BART memory housekeeping skipped: %s',exc)
            if 'Čištění paměti selhalo' not in self.warnings:self.warnings.append('Čištění paměti selhalo')

    def outer(self,executor,noise,latent_image,sampler,sigmas,denoise_mask,callback,disable_pbar,seed,latent_shapes=None):
        self.total=max(0,int(sigmas.numel())-1);self.schedule=sigmas.detach();self.shapes=latent_shapes
        self.done.clear();self.bad_layout=False;self.active=True;self.ratio=None;self.clean_count=0;self.released=0;self.warnings=[]
        source_clip=getattr(self,"context_source_clip",self.clip-1)
        self.previous=qm.load_state(self.key,source_clip+1,self.folder) if self.triple and self.enabled and source_clip>0 else None
        if self.enabled and self.triple and source_clip>0 and self.previous is None:self.warnings.append('TLM35: chybí kompatibilní paměť zdrojového klipu – jen MASTER')
        if self.enabled and self.triple:LOG.info('BART TLM35: clip=%s source=%s QUALITY=%s TAIL=%s',self.clip,source_clip,bool(self.previous and self.previous.get('quality') is not None),bool(self.previous and self.previous.get('tail') is not None))
        dev=getattr(noise,'device',None)
        self.monitor(dev);self.emit('running',step=0,image=self.thumb,reference=self.label,enabled=self.enabled)
        cleaned=set()
        def cb(step,x0,x,total_steps):
            # Callback after solver evaluation; no active tensors are deleted.
            new=self.done-cleaned
            callback_device=getattr(x,'device',dev)
            if new:
                self.monitor(callback_device,True);cleaned.update(new)
            self.emit('running',step=int(step)+1,enabled=self.enabled)
            if callback is not None:return callback(step,x0,x,total_steps)
        try:
            result=executor(noise,latent_image,sampler,sigmas,denoise_mask,cb,disable_pbar,seed,latent_shapes=latent_shapes)
            # Only completed full-denoise runs can populate the next clip's memory.
            final=qm.video_view(result,latent_shapes)
            if self.triple and self.enabled and not self.bad_layout and final is not None and sigmas.numel()>1 and float(sigmas[-1])==0:
                try:
                    state=qm.build_state(final,self.ref,self.previous,self.clip,self.latent_format)
                    if state is not None:
                        qm.save_state(self.key,state,self.folder)
                        LOG.info('BART TLM35: saved clip=%s quality_index=%s tail=%s score=%s',self.clip,state.get('quality_index'),state['tail'].shape[2],state.get('score'))
                        self.emit('memory_saved',step=self.total,enabled=self.enabled,saved_clip=self.clip,saved_quality=state['quality'] is not None)
                    else:self.warnings.append('Paměť nového klipu nebyla uložena')
                except Exception as exc:
                    LOG.warning('BART memory checkpoint skipped: %s',exc);self.warnings.append('Uložení paměti selhalo')
            elif self.triple and self.enabled:self.warnings.append('Paměť nebyla aktualizována (neúplný/nepodporovaný běh)')
            self.monitor(getattr(result,'device',dev),True,True)
            self.emit('disabled' if not self.enabled else 'done' if len(self.done)==4 else 'partial',step=self.total,enabled=self.enabled)
            return result
        except BaseException:
            self.emit('error',enabled=self.enabled);raise
        finally:
            self.active=False;self.schedule=None;self.shapes=None;self.previous=None

    @torch.no_grad()
    def __call__(self,args):
        x=args['denoised']
        if not self.active or not self.enabled or self.bad_layout or len(self.done)==4:return x
        pulse=pulse_index(self.schedule,args.get('sigma'),25)
        if pulse is None:return x
        idx,n=pulse
        marks=[p for p in (25,50,75,100) if max(0,math.ceil(n*p/100)-1)==idx and p not in self.done]
        if not marks:return x
        shapes=getattr(args.get('model'),'latent_shapes',None) or self.shapes
        original=qm.video_view(x,shapes)
        # Context-window patches may expose a sliced shape: never use the full
        # run's temporal index on a different window.
        if original is None or (self.shapes is not None and tuple(map(tuple,shapes))!=tuple(map(tuple,self.shapes))):
            self.bad_layout=True;self.warnings.append('Nepodporovaný AV layout nebo context window; korekce přeskočena')
            self.emit('unsupported',step=idx+1,enabled=True);return x
        protect=self.protect if getattr(self,"context_source_clip",self.clip-1)>0 else 0
        if protect>=original.shape[2]:
            self.warnings.append('Celý klip je chráněný; korekce neprovedena');self.bad_layout=True;return x
        out=x.clone();video=qm.video_view(out,shapes)
        self.ratio=qm.correct(video,self.ref,self.previous,self.latent_format,marks,self.color,self.detail,self.spatial,self.tail,1,protect,self.mix,self.temporal)
        self.done.update(marks);self.emit('pulse',step=idx+1,enabled=True,pulse=marks)
        if self.debug:LOG.info('BART Quality Master clip %d: %s, step %d/%d',self.clip,marks,idx+1,n)
        return out


class ReferenceSafeQualityRun(QualityRun):
    """Native sampler first. Reference encoding and optional finish happen afterwards."""
    def __init__(self, *args, reference_image, vae, policy, **kwargs):
        super().__init__(*args, **kwargs)
        self.reference_image, self.vae, self.policy = reference_image, vae, policy
        self.checked = set()
        self.finished = False
        self.ref_ready = False
        self.memory36_targets=None

    def emit(self, status, **kwargs):
        kwargs.update(reference_policy=self.policy, checked=sorted(self.checked), finish_applied=self.finished)
        super().emit(status, **kwargs)

    @torch.no_grad()
    def prepare_reference(self):
        if self.ref_ready:
            return
        z = self.vae.encode(self.reference_image)
        if not torch.is_tensor(z) or z.ndim != 5 or z.shape[1] != 24:
            raise ValueError('BART Quality Master: připoj H3 video VAE.')
        z = self.latent_format.process_in(z.detach().float().cpu())
        if not torch.isfinite(z).all():
            raise ValueError('BART Quality Master: neplatný referenční latent.')
        self.ref = z[:,:,0].contiguous()
        self.ref_ready = True

    @torch.no_grad()
    def __call__(self,args):
        x=args['denoised']
        if self.policy!='memory36' or not self.active or self.memory36_targets is None:return x
        pulse=pulse_index(self.schedule,args.get('sigma'),25)
        if pulse is None:return x
        idx,n=pulse
        marks=[p for p in (50,75) if max(0,math.ceil(n*p/100)-1)==idx and p not in self.done]
        if not marks:return x
        shapes=getattr(args.get('model'),'latent_shapes',None) or self.shapes
        if not shapes or tuple(map(tuple,shapes))!=tuple(map(tuple,self.shapes)):
            raise RuntimeError('BART TLM36: unexpected context-window layout')
        out,rms=qm.memory36_correct(x,shapes,self.memory36_targets,max(7,self.protect),self.mix)
        self.done.update(marks)
        LOG.info('BART TLM36: clip=%s pulse=%s step=%s/%s x0_delta_rms=%.8f applied=%s',self.clip,marks,idx+1,n,rms,rms>0)
        self.emit('pulse',step=idx+1,enabled=True,pulse=marks)
        return out

    @torch.no_grad()
    def outer(self, executor, noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes=None):
        self.total=max(0,int(sigmas.numel())-1)
        self.done.clear(); self.checked.clear(); self.finished=False; self.bad_layout=False
        self.ratio=None; self.clean_count=0; self.released=0; self.warnings=[]; self.previous=None
        self.active=False; self.memory36_targets=None; self.schedule=sigmas.detach(); self.shapes=latent_shapes
        source_clip=getattr(self,'context_source_clip',self.clip-1)
        dev=getattr(noise,'device',None)
        self.monitor(dev)
        self.emit('running',step=0,image=self.thumb,reference=self.label,enabled=self.enabled)
        def cb(step,x0,x,total_steps):
            # Progress only; never edit x0, noise, conditioning or the callback payload.
            if self.enabled and total_steps>0:
                self.checked.update(p for p in (25,50,75,100) if (int(step)+1)*100>=p*total_steps)
            self.emit('running',step=int(step)+1,enabled=self.enabled)
            if callback is not None:
                return callback(step,x0,x,total_steps)
        try:
            if self.policy in ('native39','native40') and self.enabled and self.triple and source_clip>0 and self.mix>0:
                from .native_memory import require_verified
                require_verified(getattr(self,'native39_guard',None), self.clip, source_clip)
            if self.policy=='memory36' and self.enabled and self.triple and source_clip>0 and self.mix>0:
                if denoise_mask is not None or not bool(sigmas.numel()>1 and float(sigmas[0])>=.99 and float(sigmas[-1])==0):raise RuntimeError('BART TLM36: masked or partial schedule unsupported')
                video=qm.video_view(noise,latent_shapes)
                if video is None or video.shape[2]<=max(7,self.protect):raise RuntimeError('BART TLM36: unsupported AV layout or fully protected video')
                self.previous=qm.load_state(self.key,source_clip+1,self.folder)
                if self.previous is None:raise RuntimeError('BART TLM36: compatible source memory missing')
                self.prepare_reference()
                self.memory36_targets,origin=qm.memory36_target(self.ref,self.previous,self.latent_format,*video.shape[-2:])
                self.active=True
                LOG.info('BART TLM36: clip=%s source=%s QUALITY=%s protected=%s strength=%.3f noise=unchanged',self.clip,source_clip,origin,max(7,self.protect),self.mix)
            if self.policy in ('imprint','xray') and self.enabled and self.triple and source_clip>0 and self.mix>0:
                try:
                    if denoise_mask is not None or not bool(sigmas.numel()>1 and float(sigmas[0])>=.99 and float(sigmas[-1])==0):
                        raise ValueError(f'Masked or partial schedule: mask={denoise_mask is not None}, first_sigma={float(sigmas[0])}, last_sigma={float(sigmas[-1])}')
                    else:
                        self.previous=qm.load_state(self.key,source_clip+1,self.folder)
                        if self.previous is not None and self.previous.get('quality') is None:
                            # Keep the source clip tail, but recover last valid QUALITY in the same project.
                            for older in range(source_clip-1,0,-1):
                                old=qm.load_state(self.key,older+1,self.folder)
                                if old and old.get('quality') is not None:
                                    self.previous=dict(self.previous,quality=old['quality']);break
                        if self.previous is not None:
                            LOG.info('BART CUBE V1 DIAG: source=%s QUALITY=%s TAIL=%s noise_shape=%s latent_shapes=%s',source_clip,self.previous.get('quality') is not None,self.previous.get('tail') is not None,getattr(noise,'shape',None),latent_shapes)
                            self.prepare_reference()
                            if self.policy=='imprint' and self.previous.get('quality') is None:
                                self.previous=qm.recover_quality_from_tail(self.previous,self.ref,self.latent_format)
                                LOG.warning('BART CUBE V1 RECOVERY: QUALITY fallback from source TAIL; tail_index=%s distance=%.6f (not validated QUALITY)',self.previous['quality_tail_index'],self.previous['quality_recovery_distance'])
                            fn=qm.xray_noise if self.policy=='xray' else qm.imprint_noise
                            noise,delta=fn(noise,latent_shapes,self.ref,self.previous,self.latent_format,self.mix,self.protect)
                            LOG.info('BART %s: clip=%s source=%s applied=%s strength=%.3f noise_delta_rms=%s','X-RAY V1' if self.policy=='xray' else 'CUBE V1',self.clip,source_clip,delta is not None,self.mix,delta)
                        else:raise ValueError('Compatible source memory missing')
                except Exception as exc:
                    LOG.error('BART %s DIAG: aborted before sampling: %s',self.policy,exc)
                    raise RuntimeError(f'BART {self.policy} DIAG: {exc}') from exc
            elif self.policy in ('imprint','xray'):LOG.info('BART %s: clip=%s clean start or disabled','X-RAY V1' if self.policy=='xray' else 'CUBE V1',self.clip)
            result=executor(noise,latent_image,sampler,sigmas,denoise_mask,cb,disable_pbar,seed,latent_shapes=latent_shapes)
            if self.policy in ('native39','native40') and self.enabled and self.triple and source_clip>0 and self.mix>0:
                LOG.info('BART NATIVE39/40 FIX: sampling finished clip=%s motion_source=%s quality_source=%s index=%s guider_verified=True',self.clip,source_clip,self.native39_guard['quality_source'],self.native39_guard['index'])
            if self.policy=='memory36' and self.active and self.done!={50,75}:
                raise RuntimeError(f'BART TLM36: expected pulses 50/75, got {sorted(self.done)}')
            final=qm.video_view(result,latent_shapes)
            full=bool(sigmas.numel()>1 and float(sigmas[-1])==0)
            if self.enabled and full and final is not None and (self.triple or self.policy=='finish'):
                try:
                    self.prepare_reference()
                    if self.triple and source_clip>0:
                        self.previous=qm.load_state(self.key,source_clip+1,self.folder)
                        if self.previous is None:self.warnings.append('TLM35: chybí kompatibilní paměť zdrojového klipu – jen MASTER')
                    if self.triple:LOG.info('BART TLM35: clip=%s source=%s QUALITY=%s TAIL=%s policy=%s',self.clip,source_clip,bool(self.previous and self.previous.get('quality') is not None),bool(self.previous and self.previous.get('tail') is not None),self.policy)
                    if self.policy=='finish':
                        # Never change masked runs or the first native latent slice.
                        protect=max(1,self.protect if source_clip>0 else 0)
                        if denoise_mask is not None:
                            self.warnings.append('Maskovaný běh – finální korekce přeskočena')
                        elif protect<final.shape[2] and max(self.color,self.detail)>0:
                            result2,ratio=qm.reference_safe_finish(result,latent_shapes,self.ref,self.latent_format,self.color,self.detail,protect,self.previous,self.mix)
                            self.finished=result2 is not result
                            if self.triple:LOG.info('BART TLM35: finish applied=%s memory_mix=%.3f compatible_previous=%s',self.finished,self.mix,self.previous is not None and self.previous['tail'].shape[-2:]==final.shape[-2:])
                            self.ratio=ratio
                            result=result2
                            final=qm.video_view(result,latent_shapes)
                        else:self.warnings.append('Finální korekce nemá nechráněný úsek nebo je nulová')
                    if self.triple:
                        state=qm.build_state(final,self.ref,self.previous,self.clip,self.latent_format, candidate_start=max(7,self.protect) if self.policy in ("memory36","native37","native38","native39","native40") and source_clip>0 else 1, adaptive=self.policy in ("native38","native39","native40"))
                        if state is not None:
                            qm.save_state(self.key,state,self.folder)
                            LOG.info('BART TLM35: saved clip=%s quality_index=%s tail=%s score=%s',self.clip,state.get('quality_index'),state['tail'].shape[2],state.get('score'))
                            LOG.info('BART TLM36 memory: clip=%s candidate_index=%s candidate_distance=%s accepted=%s',self.clip,state.get('candidate_index'),state.get('candidate_distance'),state['quality'] is not None)
                            self.emit('memory_saved',step=self.total,enabled=self.enabled,saved_clip=self.clip,saved_quality=state['quality'] is not None)
                        else:self.warnings.append('Paměť nového klipu nebyla uložena')
                except Exception as exc:
                    LOG.warning('BART native reference: post-sample work skipped: %s',exc)
                    self.warnings.append('Následné zpracování selhalo – zůstává dokončený výstup')
            elif self.enabled and (self.triple or self.policy=='finish'):
                self.warnings.append('Neúplný/nepodporovaný běh – následné zpracování přeskočeno')
            self.monitor(getattr(result,'device',dev),True,True)
            self.emit('native_done' if self.enabled else 'disabled',step=self.total,enabled=self.enabled)
            return result
        except BaseException:
            self.emit('error',enabled=self.enabled);raise
        finally:
            self.previous=None; self.active=False; self.memory36_targets=None; self.schedule=None; self.shapes=None


class BartH3QualityMaster(BartH3ReferenceLockPRO):
    @classmethod
    def INPUT_TYPES(cls):
        schema=super().INPUT_TYPES();r=schema['required'];r.pop('latent_chunk');schema['hidden']['prompt']='PROMPT'
        r['spatial_strength'][1]['default']=0.0
        r.update({
          'triple_memory':('BOOLEAN',{'default':True}),
          'project_id':('STRING',{'default':'BART_Long_Movie_30'}),
          'persistent_memory':('BOOLEAN',{'default':True}),
          'memory_mix':('FLOAT',{'default':.25,'min':0.,'max':.5,'step':.01}),
          'protect_latent_slices':('INT',{'default':6,'min':0,'max':64}),
          'temporal_smoothing':('BOOLEAN',{'default':True}),
          'optimization_enabled':('BOOLEAN',{'default':False}),
          'optimization_strength':('INT',{'default':35,'min':0,'max':100,'step':5}),
          'ram_cleanup':('BOOLEAN',{'default':True}),
          'vram_cleanup':('BOOLEAN',{'default':True}),
        })
        return schema
    DESCRIPTION='Quality-first H3: phase-specific x0 correction, bounded triple memory, optional non-lossy housekeeping; experimental.'

    @torch.no_grad()
    def patch(self,model,vae,reference_source,reference_file,enabled,color_strength,detail_strength,spatial_strength,tail_boost,reference_max_edge,debug_log,triple_memory,project_id,persistent_memory,memory_mix,protect_latent_slices,temporal_smoothing,optimization_enabled,optimization_strength,ram_cleanup,vram_cleanup,image=None,clip_index=1,unique_id=None,_context_source_clip=None,_reference_policy="legacy",_prompt=None,_latent_prefix='',prompt=None):
        import comfy.patcher_extension
        import folder_paths
        clip=int(clip_index)
        if not 1<=clip<=30:raise ValueError('BART Quality Master: clip_index must be 1–30.')
        safe=_reference_policy in ("native","finish","imprint","xray","memory36","native37","native38","native39","native40")
        active=bool(enabled and (safe or triple_memory or max(color_strength,detail_strength,spatial_strength)>0))
        _send(unique_id,status='preparing',clip=clip,total=0,applied=[],step=0,enabled=active)
        try:
            img=_read_image(reference_file) if reference_source=='file' else image
            if img is None:raise ValueError('BART Quality Master: vyber referenci nebo připoj IMAGE.')
            base=getattr(model,'model',None);fmt=getattr(base,'latent_format',None)
            h,w=img.shape[1:3];scale=min(1.,reference_max_edge/max(h,w));h,w=max(32,round(h*scale/32)*32),max(32,round(w*scale/32)*32)
            img=F.interpolate(img[:1,:,:,:3].movedim(-1,1).detach().float().cpu(),(h,w),mode='bilinear',align_corners=False,antialias=True).movedim(1,-1).contiguous()
            digest=hashlib.sha256(str(tuple(img.shape)).encode()+img.numpy().tobytes()).hexdigest()
            thumb=_thumbnail(img);label=reference_file if reference_source=='file' else 'Vstup IMAGE (Disk / Krea)'
            if active and not safe:
                if 'minimaxh3' not in type(base).__name__.lower() or 'image' in type(base).__name__.lower():raise ValueError('BART Quality Master requires native H3 video MODEL.')
                cache=getattr(self,'_reference_cache',None)
                if cache is not None and cache[0]==digest and cache[1]() is vae and cache[2]() is fmt:ref=cache[3]
                else:
                    z=vae.encode(img)
                    if not torch.is_tensor(z) or z.ndim!=5 or z.shape[1]!=24:raise ValueError('BART Quality Master: připoj H3 video VAE.')
                    z=fmt.process_in(z.detach().float().cpu())
                    if not torch.isfinite(z).all():raise ValueError('BART Quality Master: neplatný referenční latent.')
                    ref=z[:,:,0].contiguous();self._reference_cache=(digest,weakref.ref(vae),weakref.ref(fmt),ref)
            else:ref=torch.zeros((1,24,1,1))
            key=qm.memory_identity(_prompt if _prompt is not None else prompt,unique_id,project_id,_latent_prefix,digest,base,fmt) if active and triple_memory else None
            if key is None:
                # Never reuse unknown model provenance, even in RAM.
                key=qm.uuid.uuid4().hex
                persistent_memory=False
            folder=Path(folder_paths.get_output_directory())/'bart_quality_memory_v35' if persistent_memory else None
            if active and triple_memory:LOG.info('BART TLM35: clip=%s key=%s persistent=%s policy=%s',clip,key[:12],persistent_memory,_reference_policy)
            run_class=ReferenceSafeQualityRun if safe else QualityRun
            extra=dict(reference_image=img,vae=vae,policy=_reference_policy) if safe else {}
            run=run_class(ref,color_strength,detail_strength,spatial_strength,tail_boost,1,debug_log,unique_id,clip,thumb,label,active,
                key=key,folder=folder,triple=triple_memory,mix=memory_mix,protect=protect_latent_slices,temporal=temporal_smoothing,
                optimize=optimization_enabled,strength=optimization_strength,ram=ram_cleanup,vram=vram_cleanup,latent_format=fmt,**extra)
            if _context_source_clip is not None:run.context_source_clip=int(_context_source_clip)
            patched=model.clone()
            if _reference_policy in ("native37","native38","native39","native40") and active and triple_memory and memory_mix>0 and (_context_source_clip or 0)>0:
                from .native_memory import build_reference
                state=qm.load_state(key,int(_context_source_clip)+1,folder)
                if state is None:raise RuntimeError("BART NATIVE37: compatible source memory missing")
                if _reference_policy in ("native38","native39","native40") and state.get("selection_version")!=38:
                    raise RuntimeError("BART NATIVE38: regenerate source clip in TLM38 mode first")
                if _reference_policy in ("native39","native40"):
                    from .native_memory import select_anchored_state
                    anchor=select_anchored_state(key,int(_context_source_clip),folder,qm.load_state,state)
                    patched._bart_native37=build_reference(anchor,fmt) if anchor is not None else None
                    if _reference_policy=='native40':
                        from .native_memory import build_hybrid
                        patched._bart_native37,anchor=build_hybrid(key,int(_context_source_clip),folder,qm.load_state,state,fmt)
                    # The exact expected reference travels with the model to the actual guider.
                    guard=dict(clip=clip,motion_source=int(_context_source_clip),quality_source=anchor['clip'] if anchor is not None else None,index=anchor['quality_index'] if anchor is not None else None,memory=patched._bart_native37,verified=False)
                    patched._bart_native39_guard=guard
                    run.native39_guard=guard
                    LOG.info("BART NATIVE39: motion_source=%s quality_source=%s index=%s fallback=%s",_context_source_clip,anchor['clip'] if anchor is not None else None,anchor['quality_index'] if anchor is not None else None,"none" if anchor is not None else "MASTER_ONLY")
                else:
                    patched._bart_native37=build_reference(state,fmt)
                if _reference_policy=="native38":
                    LOG.info("BART NATIVE38: adaptive source=%s index=%s score=%s",state['clip'],patched._bart_native37['index'],state.get('candidate_score'))
            if active and (not safe or _reference_policy=="memory36"):patched.set_model_sampler_post_cfg_function(run,disable_cfg1_optimization=False)
            patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE,'bart_h3_quality_master',run.outer)
            run.emit('ready',step=0,image=thumb,reference=label,enabled=active)
            return (patched,)
        except BaseException:
            _send(unique_id,status='error',clip=clip,total=0,applied=[],enabled=active);raise


NODE_CLASS_MAPPINGS['BartH3QualityMaster']=BartH3QualityMaster
NODE_DISPLAY_NAME_MAPPINGS['BartH3QualityMaster']='BART H3 Reference Lock PRO v0.4 • Quality MASTER'


# v0.5: clip selection is the single source of truth; never resolve index 0
# as the newest file. The context adapter explicitly skips trim on clean starts.
def context_selection(clip, mode, manual):
    clip=int(clip)
    if not 1<=clip<=30: raise ValueError('BART: číslo klipu musí být 1–30.')
    if mode=='off' or (mode=='auto' and clip==1): return 0
    if mode=='auto': return clip-1
    if mode=='manual':
        manual=int(manual)
        if not 1<=manual<=30: raise ValueError('BART: index zdrojového latentu musí být 1–30.')
        if manual==clip: raise ValueError('BART: zdrojový klip nesmí být stejný jako právě generovaný klip.')
        return manual
    raise ValueError('BART: neznámý režim kontextu.')


def context_path(prefix, index):
    import folder_paths
    root=Path(folder_paths.get_output_directory()).resolve()
    base=(root/prefix).resolve()
    if not base.is_relative_to(root) or base==root: raise ValueError('BART: prefix musí být uvnitř output.')
    candidates=[Path(str(base)+f'_{index:05d}.safetensors'),Path(str(base)+f'_clip{index:03d}.safetensors')]
    # Do not follow an individual checkpoint symlink outside output.
    return next((p for p in candidates if p.is_file() and p.resolve().is_relative_to(root)),None)


def auto_clip_state(prefix):
    """Resume from the newest checkpoint of this exact output prefix.

    Never wrap to clip 1 or overwrite clip 30. The UI only previews this
    decision; the executor repeats it immediately before generating.
    """
    existing = [i for i in range(1,31) if context_path(prefix,i) is not None]
    latest = max(existing,default=0)
    return {'latest':latest,'next':latest+1 if latest<30 else None,
            'saved':existing,'complete':latest==30}


def resolve_clip_index(clip, mode, prefix):
    if mode != 'auto':
        return int(clip)
    state = auto_clip_state(prefix)
    if state['next'] is None:
        raise ValueError('BART AUTO: latent klipu 30 již existuje. Použij ruční režim nebo nový prefix projektu.')
    return state['next']


# Read-only local ComfyUI endpoint: only checkpoint indices, never file contents.
try:
    from server import PromptServer
    from aiohttp import web
    @PromptServer.instance.routes.get('/bart/quality-master/next')
    async def quality_master_next_route(request):
        prefix=request.query.get('prefix','')
        if not prefix or len(prefix)>1024:
            return web.json_response({'error':'BART: neplatný prefix latentů.'},status=400)
        try:
            return web.json_response(auto_clip_state(prefix),headers={'Cache-Control':'no-store'})
        except (ValueError,OSError) as exc:
            return web.json_response({'error':str(exc)},status=400)
except (ImportError,AttributeError):
    pass


def read_context(clip,mode,manual,prefix):
    idx=context_selection(clip,mode,manual)
    if not idx:return None,0,'VYPNUTO' if mode=='off' else 'ČISTÝ START • klip 1'
    p=context_path(prefix,idx)
    if p is None:return None,0,f'CHYBÍ LATENT {idx:02d} • čistý start'
    # Use the installed H3 loader so AV representation follows its version.
    import nodes
    import inspect
    cls=nodes.NODE_CLASS_MAPPINGS.get('MiniMaxH3MotionContextLoadLatent')
    if cls is None:raise RuntimeError('BART: chybí H3 Motion Context loader.')
    fn=getattr(cls(),cls.FUNCTION)
    kw={'latent_path':str(p),'clip_index':idx}
    parameters=inspect.signature(fn).parameters
    if 'stock_format' in parameters:kw['stock_format']=False
    if 'folder' in parameters:kw['folder']='output'
    try: result=fn(**kw)[0]
    except FileNotFoundError:return None,0,f'CHYBÍ LATENT {idx:02d} • čistý start'
    if result is None: return None,0,f'LATENT {idx:02d} NENÍ DOSTUPNÝ • čistý start'
    return result,idx,f'NAČTEN LATENT {idx:02d} • {p.name}'


class BartH3QualityMasterV05(BartH3QualityMaster):
    @classmethod
    def INPUT_TYPES(cls):
        schema=super().INPUT_TYPES(); r=schema['required'];schema['optional'].pop('clip_index')
        r.update({'clip_index':('INT',{'default':1,'min':1,'max':30}),
                  'context_mode':(['auto','manual','off'],{'default':'auto'}),
                  'context_clip':('INT',{'default':1,'min':1,'max':30}),
                  'latent_prefix':('STRING',{'default':'BART_Long_Movie_30/latents/clip'}),
                  'reference_policy':(['native','finish','imprint','xray','memory36','legacy','native37','native38','native39','native40'],{'default':'native'})})
        return schema
    RETURN_TYPES=('MODEL','INT','LATENT','STRING')
    RETURN_NAMES=('MODEL','CLIP_INDEX','CONTEXT_LATENT','LATENT_PREFIX')
    DESCRIPTION='Quality Master v0.5: AUTO resumes from latest saved latent at execution; manual/off use selected clip.'
    @classmethod
    def IS_CHANGED(cls,reference_source,reference_file,clip_index=1,context_mode='auto',context_clip=1,latent_prefix='BART_Long_Movie_30/latents/clip',**kwargs):
        # AUTO is resolved at execution, not while submitting the queue.
        # Re-evaluate every run so queued jobs can use the previous saved latent.
        if context_mode=='auto':return float('nan')
        # Never cache an unresolved slot; also detect overwritten checkpoints.
        idx=context_selection(clip_index,context_mode,context_clip)
        p=context_path(latent_prefix,idx) if idx else None
        if idx and p is None:return float('nan')
        identity=(str(p),p.stat().st_mtime_ns,p.stat().st_size) if p else ('none',)
        return repr((super().IS_CHANGED(reference_source,reference_file,**kwargs),identity))
    def patch(self,model,vae,reference_source,reference_file,enabled,color_strength,detail_strength,spatial_strength,tail_boost,reference_max_edge,debug_log,triple_memory,project_id,persistent_memory,memory_mix,protect_latent_slices,temporal_smoothing,optimization_enabled,optimization_strength,ram_cleanup,vram_cleanup,clip_index=1,context_mode='auto',context_clip=1,latent_prefix='BART_Long_Movie_30/latents/clip',image=None,unique_id=None,reference_policy='native',prompt=None):
        policy=reference_policy if reference_policy in ("native","finish","imprint","xray","memory36","native37","native38","native39","native40","legacy") else "native"
        LOG.info("[BART TLM36] selected policy=%s",policy)
        clip_index=resolve_clip_index(clip_index,context_mode,latent_prefix)
        latent,idx,message=read_context(clip_index,context_mode,context_clip,latent_prefix)
        if context_mode=='auto' and clip_index>1 and not idx:
            raise RuntimeError(f'BART AUTO: nelze načíst latent {clip_index-1:02d}. Generování zastaveno, aby nevznikl klip bez návaznosti.')
        _send(unique_id,status='context',clip=int(clip_index),context_mode=context_mode,context_message=message,context_loaded=bool(idx))
        LOG.info('BART context: %s',message)
        patched=super().patch(model,vae,reference_source,reference_file,enabled,color_strength,detail_strength,spatial_strength,tail_boost,reference_max_edge,debug_log,triple_memory,project_id,persistent_memory,memory_mix,protect_latent_slices,temporal_smoothing,optimization_enabled,optimization_strength,ram_cleanup,vram_cleanup,image=image,clip_index=clip_index,unique_id=unique_id,_context_source_clip=idx,_reference_policy=policy,_prompt=prompt,_latent_prefix=latent_prefix)[0]
        if policy in ("native37","native38","native39","native40") and enabled and triple_memory and memory_mix>0 and idx>0:
            if not isinstance(latent,dict):raise RuntimeError("BART NATIVE37: unsupported context carrier")
            if patched._bart_native37 is not None:
                latent=dict(latent, _bart_native37=patched._bart_native37)
        return patched,int(clip_index),latent,latent_prefix


class BartH3SafeMotionContext:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'conditioning':('CONDITIONING',),'vae':('VAE',),'latent':('LATENT',),
                            'context_length':('STRING',{'default':'22'}),'audio_context_length':('INT',{'default':24,'min':0,'max':4096})},
                'optional':{'context_latent':('LATENT',),'audio_vae':('VAE',)}}
    RETURN_TYPES=('CONDITIONING','INT')
    RETURN_NAMES=('conditioning','trim_frames')
    FUNCTION='apply'
    CATEGORY='BART/Reference Lock'
    def apply(self,conditioning,vae,latent,context_length='22',audio_context_length=24,context_latent=None,audio_vae=None):
        if context_latent is None:return conditioning,0
        import nodes
        cls=nodes.NODE_CLASS_MAPPINGS.get('MiniMaxH3MotionContext')
        if cls is None:raise RuntimeError('BART: chybí H3 Motion Context.')
        memory=context_latent.get('_bart_native37') if isinstance(context_latent,dict) else None
        if memory is not None:
            context_latent={k:v for k,v in context_latent.items() if k!='_bart_native37'}
        result=getattr(cls(),cls.FUNCTION)(conditioning=conditioning,vae=vae,latent=latent,context_length=context_length,audio_context_length=audio_context_length,context_latent=context_latent,audio_vae=audio_vae)
        if memory is None:return result
        from .native_memory import attach_reference
        cond,trim=result[0],result[1]
        return attach_reference(cond,memory),trim

NODE_CLASS_MAPPINGS.update(BartH3QualityMasterV05=BartH3QualityMasterV05,BartH3SafeMotionContext=BartH3SafeMotionContext)
NODE_DISPLAY_NAME_MAPPINGS.update(BartH3QualityMasterV05='H3 Reference Lock PRO v0.5 • Quality MASTER 𝘽𝘼𝙍𝙏',BartH3SafeMotionContext='BART H3 Safe Motion Context')

LOG.info("[BART X-RAY V1] backend loaded")

LOG.info("[BART TLM36] backend loaded")

LOG.info("[BART NATIVE37] backend loaded")

LOG.info("[BART NATIVE39] anchored QUALITY backend loaded")

LOG.info("[BART NATIVE39 FIX] guider receipt and sampler gate loaded")
