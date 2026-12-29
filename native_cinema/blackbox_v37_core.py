"""V37 passive sampler wrapper. Historical BART API only; no live ComfyUI validation.
No RNG use in torch, no writes to input tensors, no CFG hook, no extra model evaluations.
"""
import hashlib,json,logging,math,os,pathlib,time,uuid
import torch
from safetensors.torch import save
LOG=logging.getLogger(__name__)
KEY='bart_blackbox_v37'


def split(x, shapes):
    if not isinstance(x,torch.Tensor): raise TypeError('expected tensor')
    if x.ndim==5 and x.shape[1]==24: return {'video':x}
    if x.ndim!=3 or x.shape[1]!=1 or shapes is None or len(shapes)!=2: raise ValueError('unsupported H3 layout')
    v,a=[tuple(map(int,s)) for s in shapes]
    if len(v)!=5 or len(a)!=4 or min(v+a)<=0 or v[1]!=24 or a[1]!=32 or v[0]!=a[0] or v[0]!=x.shape[0]: raise ValueError('invalid H3 shapes')
    nv,na=math.prod(v[1:]),math.prod(a[1:])
    if x.shape[-1]!=nv+na: raise ValueError('invalid packed size')
    return {'video':x[:,:,:nv].reshape(v),'audio':x[:,:,nv:].reshape(a)}

class Session:
    def __init__(self,root,shapes,meta,budget):
        self.path=pathlib.Path(root)/('run_'+uuid.uuid4().hex)
        self.path.mkdir(parents=True,exist_ok=False)
        self.shapes=shapes; self.budget=budget; self.bytes=0; self.enabled=True; self.count=0; self.limit=False
        self.log=self.path/'manifest.jsonl'
        self.event('start',schema=1,**meta)
    def event(self,event,**data):
        with self.log.open('a',encoding='utf8') as f: f.write(json.dumps(dict(event=event,**data),allow_nan=False)+'\n')
    def fail(self,e):
        self.enabled=False
        try:self.event('capture_error',message=str(e)[:250])
        except Exception:pass
        LOG.warning('BART BLACK BOX V37 capture stopped: %s',e)
    def record(self,label,streams,reserve=0,**meta):
        if not self.enabled:return False
        try:
            parts={f'{name}_{k}':v for name,x in streams.items() for k,v in split(x,self.shapes).items()}
            bound=sum(v.numel()*v.element_size() for v in parts.values())+65536
            if self.bytes+bound+reserve>self.budget:
                self.limit=True;self.event('budget_skip',label=label);return False
            cpu={k:v.detach().to('cpu',copy=True).contiguous() for k,v in parts.items()}
            if not all(bool(torch.isfinite(v).all()) for v in cpu.values()):raise ValueError('nonfinite latent')
            raw=save(cpu); name=label+'.safetensors';tmp=self.path/(name+'.tmp')
            if self.bytes+len(raw)+reserve>self.budget:raise RuntimeError('serialized size beyond reserved budget')
            try:
                with tmp.open('xb') as f:f.write(raw)
                os.replace(tmp,self.path/name)
            finally:tmp.unlink(missing_ok=True)
            self.bytes+=len(raw);self.count+=1
            self.event('snapshot',label=label,file=name,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),tensors={k:{'shape':list(v.shape),'dtype':str(v.dtype)} for k,v in cpu.items()},**meta)
            return True
        except Exception as e:self.fail(e);return False
    def finish(self,status):
        try:self.event('finish',sampling_status=status,capture_status='error' if not self.enabled else 'partial_budget' if self.limit else 'ok',snapshots=self.count,tensor_bytes=self.bytes)
        except Exception as e:LOG.warning('BART BLACK BOX V37 manifest finish failed: %s',e)

class BlackBox:
    def __init__(self,root,*,enabled=False,clip=1,stage='main',seed_label='',model_label='',sampler_label='',scheduler_label='',input_id='',max_runs=3,max_steps=6,budget=128*1024**2):
        if not 1<=max_runs<=30 or not 1<=max_steps<=32 or budget<1:raise ValueError('invalid capture limits')
        self.root=pathlib.Path(root); self.enabled=enabled; self.max_runs=max_runs; self.max_steps=max_steps;self.budget=budget;self.runs=0
        self.meta=dict(clip=int(clip),stage=str(stage),seed_label=str(seed_label),model_label=str(model_label),sampler_label=str(sampler_label),scheduler_label=str(scheduler_label),input_id=str(input_id))
    def outer(self,executor,noise,latent_image,sampler,sigmas,denoise_mask,callback,disable_pbar,seed,latent_shapes=None):
        def execute(cb):return executor(noise,latent_image,sampler,sigmas,denoise_mask,cb,disable_pbar,seed,latent_shapes=latent_shapes)
        if not self.enabled or self.runs>=self.max_runs:return execute(callback)
        self.runs+=1;session=None
        try:
            schedule=sigmas.detach().cpu().reshape(-1).tolist();n=len(schedule)-1
            if n<1 or not all(math.isfinite(v) for v in schedule):raise ValueError('invalid schedule')
            marks={round(i*(n-1)/max(1,min(n,self.max_steps)-1)) for i in range(min(n,self.max_steps))}
            reserve=sum(v.numel()*v.element_size() for v in split(noise,latent_shapes).values())+65536
            session=Session(self.root,latent_shapes,dict(**self.meta,seed=None if seed is None else int(seed),schedule=schedule,callback_marks=sorted(marks),sampler_type=type(sampler).__name__,capture_semantics='outer_sample callback prediction and solver state; sigma schedule index is nominal, not guaranteed model call sigma; outer result is wrapper-local'),self.budget)
            session.record('inputs',{'noise':noise,'latent_image':latent_image},reserve=reserve)
        except Exception as e:
            if session:session.fail(e);session.finish('not_recorded')
            LOG.warning('BART BLACK BOX V37 unavailable: %s',e);return execute(callback)
        seen=set()
        def cb(step,x0,x,total_steps):
            # Never suppress or duplicate the original callback, including on failure.
            if session.enabled:
                try:
                    j=int(step)
                    if j in marks and j not in seen:
                        seen.add(j);session.record(f'step_{j:03d}',{'prediction':x0,'solver_state':x},reserve=reserve,step=j,total_steps=int(total_steps),nominal_sigma=schedule[j],nominal_next_sigma=schedule[j+1])
                except Exception as e:session.fail(e)
            if callback is not None:return callback(step,x0,x,total_steps)
        try:result=execute(cb)
        except BaseException:
            session.finish('aborted');raise
        session.record('outer_result',{'result':result});session.finish('returned');return result

def attach(model,recorder):
    """Explicit adapter for historical API. Do not silently overwrite a wrapper."""
    if not recorder.enabled:return model
    import comfy.patcher_extension as pe
    patched=model.clone()
    # Historical ModelPatcher add_wrapper_with_key; caller must attach exactly once.
    patched.add_wrapper_with_key(pe.WrappersMP.OUTER_SAMPLE,KEY,recorder.outer)
    return patched
