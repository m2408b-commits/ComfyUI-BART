"""Conservative G06 candidate; no SAGA, per-sample memory only."""
import math
import torch
import torch.nn.functional as F
def bands(z):
    # Spatial decomposition only; do not blur across time.
    b,c,t,h,w=z.shape
    x=z.permute(0,2,1,3,4).reshape(b*t,c,h,w)
    low=F.avg_pool2d(x,3,1,1,count_include_pad=False).reshape(b,t,c,h,w).permute(0,2,1,3,4)
    return low,z-low


def energy(z):
    # Local spatial neighborhood, across channels; no time averaging.
    b,_,t,h,w=z.shape
    p=z.square().mean(1,keepdim=True).permute(0,2,1,3,4).reshape(b*t,1,h,w)
    return F.avg_pool2d(p,3,1,1,count_include_pad=False).reshape(b,t,1,h,w).permute(0,2,1,3,4).clamp_min(1e-10).sqrt()


class G06:
 def __init__(self,gain=.45,decay=.04,motion=.35,tail=.25):self.motion=motion;self.tail=tail;self.gain=gain;self.decay=decay;self.ref=None;self.k=0
 @torch.no_grad()
 def step(self,z):
  l,h=bands(z); e=energy(h); self.k+=1
  if self.ref is None:self.ref=h.clone();self.low=l.clone();return z
  r=self.ref; el=energy(self.low); er=energy(r)
  drift=energy(l-self.low)/el.clamp_min(.05)
  cos=(h*r).sum(1,keepdim=True)/(h.square().sum(1,keepdim=True).sqrt()*r.square().sum(1,keepdim=True).sqrt()+1e-8)
  conf=(1-drift/.30).clamp(0,1)*((cos-.65)/.35).clamp(0,1)
  loss=(1-e/er.clamp_min(.02)).clamp(0,.8)
  t=torch.linspace(0,2,z.shape[2],device=z.device,dtype=z.dtype).view(1,1,-1,1,1);w=[(1-(t-i).abs()).clamp(0,1) for i in range(3)]
  rot=sum(v*(1 if i==(self.k-2)%3 else .75) for i,v in enumerate(w))
  gate=((loss-.15)/.25).clamp(0,1)*conf*rot
  if z.shape[2]>1:
   dh=h[:,:,1:]-h[:,:,:-1]; dr=r[:,:,1:]-r[:,:,:-1]
   mismatch=energy(dh-dr)/(energy(dh)+energy(dr)).clamp_min(.05)
   mismatch=torch.cat((mismatch[:,:,:1],mismatch),dim=2)
   gate=gate*(1-self.motion*mismatch.clamp(0,1))
  gate=gate*(1+self.tail*(t/2).square())
  d=self.gain*gate*h*(er/e.clamp_min(.02)-1).clamp(0,.8); d=d*(.01*z.square().mean().sqrt()/d.square().mean().sqrt().clamp_min(1e-9)).clamp(max=1)
  rate=(self.decay+.65*(1-conf))*(1-((loss-.04)/.18).clamp(0,1)*conf)
  self.ref=torch.lerp(r,h,rate.clamp(0,1)); self.low=torch.lerp(self.low,l,.4)
  return z+d

def view_video(x, shapes):
    if not isinstance(x, torch.Tensor) or not x.is_floating_point():
        raise ValueError('STUDIO: expected floating packed H3 AV tensor')
    if shapes is None or len(shapes) != 2:
        raise ValueError('STUDIO: missing H3 AV shape metadata')
    v, a = (tuple(map(int, s)) for s in shapes)
    if len(v)!=5 or len(a)!=4 or min(v+a)<1 or v[1]!=24 or a[1]!=32 or v[0]!=a[0]:
        raise ValueError('STUDIO: unsupported H3 AV layout')
    n, m = math.prod(v[1:]), math.prod(a[1:])
    if tuple(x.shape)!=(v[0],1,n+m):
        raise ValueError(f'STUDIO: packed H3 size mismatch {tuple(x.shape)} vs {v}, {a}')
    return x[:,:,:n].reshape(v), n


def replace_video(packed, v, n):
    out=packed.clone()
    out[:,:,:n]=v.reshape(packed.shape[0],1,n).to(packed.dtype)
    return out



class StudioSession:
    mode="G06 X-RAY + TLM + SPIRAL"
    def make_controller(self): return G06()
    def __init__(self,owner="",clip_index=0):
        self.owner=str(owner); self.clip_index=int(clip_index)
        self.active=False; self.completed=False; self.calls=0; self.applied=0; self.controller=None; self.shapes=None
    def notify(self,phase):
        if not self.owner:return
        try:
            from server import PromptServer
            instance=getattr(PromptServer,'instance',None)
            if instance is not None:instance.send_sync('bart_genesis_g06',{'node_id':self.owner,'clip_index':self.clip_index,'phase':phase,'calls':self.calls,'applied':self.applied},instance.client_id)
        except Exception as exc:
            import logging
            logging.warning('[BART G06 telemetry] %s',exc)
    def outer(self,executor,noise,latent_image,sampler,sigmas,denoise_mask,callback,disable_pbar,seed,latent_shapes=None):
        if self.active: raise RuntimeError('STUDIO: concurrent sampler reuse')
        self.completed=False; self.calls=0; self.applied=0
        view_video(noise,latent_shapes); view_video(latent_image,latent_shapes)
        if denoise_mask is not None: raise RuntimeError('STUDIO: masked sampling not validated; disable Engine Studio')
        self.shapes=latent_shapes; self.controller=self.make_controller(); self.active=True
        self.notify("running")
        try:
            print(f'[BART ENGINE STUDIO] ACTIVE {self.mode}; original noise',flush=True)
            result=executor(noise,latent_image,sampler,sigmas,denoise_mask,callback,disable_pbar,seed,latent_shapes=latent_shapes)
            if not self.calls: raise RuntimeError('STUDIO: missing denoising callbacks')
            self.completed=True
            print(f'[BART ENGINE STUDIO] DONE calls={self.calls} applied={self.applied}',flush=True)
            return result
        except Exception:
            self.notify("error")
            raise
        finally:
            self.active=False; self.shapes=None; self.controller=None
    @torch.no_grad()
    def post(self,args):
        if not self.active: raise RuntimeError('STUDIO: callback outside sampling')
        x=args['denoised']; v,n=view_video(x,self.shapes)
        if not bool(torch.isfinite(v).all()): raise RuntimeError('STUDIO: nonfinite input')
        out=self.controller.step(v.float()).to(v.dtype)
        if out.is_cuda:
            finite, unchanged = torch.stack((torch.isfinite(out).all(), torch.eq(out,v).all())).tolist()
        else:
            finite, unchanged = bool(torch.isfinite(out).all()), torch.equal(out,v)
        if not finite: raise RuntimeError('STUDIO: nonfinite output')
        self.calls+=1; self.applied+=int(not unchanged)
        return replace_video(x,out,n)

class LightSession(StudioSession):
    mode="LIGHT (no G06 corrections)"
    def make_controller(self): return None
    @torch.no_grad()
    def post(self,args):
        if not self.active: raise RuntimeError('LIGHT: callback outside sampling')
        x=args['denoised']; v,_=view_video(x,self.shapes)
        if not bool(torch.isfinite(v).all()): raise RuntimeError('LIGHT: nonfinite input')
        self.calls+=1
        return x

class BartStudioAttach:
    session_class=StudioSession
    @classmethod
    def INPUT_TYPES(cls): return {'required':{'model':('MODEL',)},'optional':{'owner':('STRING',{'default':''}),'clip_index':('INT',{'default':0,'min':0,'max':30})}}
    RETURN_TYPES=('MODEL','BART_STUDIO_WITNESS'); FUNCTION='run'; CATEGORY='BART/Native Cinema/internal'
    @classmethod
    def IS_CHANGED(cls,model,**kwargs): return float('nan')
    def run(self,model,owner="",clip_index=0):
        import comfy.patcher_extension as pe
        if any(model.model_options.get(k) for k in ('sampler_post_cfg_function','sampler_cfg_function','sampler_pre_cfg_function')): raise RuntimeError('STUDIO: conflicting guidance hook')
        patched=model.clone(); session=self.session_class(owner,clip_index)
        patched.add_wrapper_with_key(pe.WrappersMP.OUTER_SAMPLE,'bart_engine_studio',session.outer)
        patched.set_model_sampler_post_cfg_function(session.post,disable_cfg1_optimization=False)
        return patched,session

class BartStudioVerify:
    @classmethod
    def INPUT_TYPES(cls): return {'required':{'latent':('LATENT',),'witness':('BART_STUDIO_WITNESS',)}}
    RETURN_TYPES=('LATENT',); FUNCTION='run'; CATEGORY='BART/Native Cinema/internal'
    def run(self,latent,witness):
        if not witness.completed or not witness.calls: raise RuntimeError('STUDIO: sampler not verified')
        print(f'[BART ENGINE STUDIO] VERIFIED calls={witness.calls} applied={witness.applied}',flush=True)
        witness.notify('verified')
        return (latent,)

class BartLightAttach(BartStudioAttach):
    session_class=LightSession
