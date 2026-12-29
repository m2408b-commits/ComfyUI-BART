"""Independent clip orchestration. No Extender imports or source."""
from pathlib import Path
import hashlib, json, os, uuid, contextlib

class StateError(RuntimeError): pass

def digest(data): return hashlib.sha256(data).hexdigest()
def canonical(x): return json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False).encode('utf-8')

def atomic(path, data):
    tmp = path.with_name('.'+path.name+'.'+uuid.uuid4().hex)
    try:
        with tmp.open('xb') as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)

class CinemaProject:
    ARTIFACTS={"video","audio","motion","identity","micro"}
    def __init__(self, directory):
        self.root=Path(directory); self.root.mkdir(parents=True,exist_ok=True)
        self.blobs=self.root/'objects'; self.blobs.mkdir(exist_ok=True)
        self.state=self.root/'project.json'
    @contextlib.contextmanager
    def lock(self):
        p=self.root/'writer.lock'
        try: fd=os.open(p,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        except FileExistsError: raise StateError('Project locked; verify no writer before removing stale lock')
        try:
            os.close(fd); yield
        finally: p.unlink(missing_ok=True)
    def read(self): return json.loads(self.state.read_text(encoding='utf-8'))
    def save(self,s): atomic(self.state,canonical(s))
    def put(self,b):
        if not isinstance(b,bytes) or not b: raise ValueError('Nonempty serialized bytes required')
        h=digest(b); p=self.blobs/h
        if not p.exists(): atomic(p,b)
        if self.get(h)!=b: raise StateError('Object corruption')
        return h
    def get(self,h):
        if len(h)!=64 or any(c not in '0123456789abcdef' for c in h): raise StateError('Invalid object ID')
        b=(self.blobs/h).read_bytes()
        if digest(b)!=h: raise StateError('Object corruption')
        return b
    def initialize(self, scenes, master, settings):
        if not scenes or not all(isinstance(s,str) and s.strip() for s in scenes): raise ValueError('Empty scene')
        with self.lock():
            spec={'scenes':list(scenes),'master':self.put(master),'settings':settings}
            if self.state.exists():
                s=self.read()
                if s['spec']!=spec: raise StateError('Project specification changed; use a new project')
                return s
            s={'schema':1,'spec':spec,'approved':[],'pending':None,'revision':0}
            self.save(s); return s
    def context(self):
        s=self.read(); i=len(s['approved'])
        if i>=len(s['spec']['scenes']): raise StateError('Project complete')
        prev=s['approved'][-1] if i else None
        return {'index':i+1,'prompt':s['spec']['scenes'][i],'master':self.get(s['spec']['master']), 'previous':{k:self.get(v) for k,v in prev['objects'].items()} if prev else {},'settings':s['spec']['settings'],'revision':s['revision']}
    def stage(self, context, objects):
        if set(objects)!=self.ARTIFACTS: raise ValueError('Unexpected artifact set')
        with self.lock():
            s=self.read()
            if s['pending'] or context['revision']!=s['revision'] or context['index']!=len(s['approved'])+1 or context['index']>len(s['spec']['scenes']): raise StateError('Stale or pending candidate')
            candidate={'index':context['index'],'token':uuid.uuid4().hex,'objects':{k:self.put(v) for k,v in objects.items()}}
            # Preserve the actual generation settings with this immutable candidate.
            settings=context.get('settings',{})
            if 'model' in settings:
                mode=settings.get('image_input_mode','REFERENCE')
                exact=mode=='EXACT_START' and (context['index']==1 or settings.get('clip_mode_explicit',False))
                candidate['generation']={k:settings[k] for k in ('steps','sampler','scheduler','motion','frames') if k in settings}
                candidate['generation'].update(model=settings.get('start_frame_model') if exact else settings['model'], image_mode=mode if context['index']==1 or settings.get('clip_mode_explicit',False) else 'REFERENCE')
            if 'model' in settings:
                from .latent_continuity import signature
                candidate['latent_signature']=signature(settings,context['index'])
                candidate['generation']['latent_continuity_enabled']=bool(settings.get('latent_continuity_enabled',False))
                candidate['generation']['seed']=str(context.get('actual_seed',settings['seed']))
                candidate['generation']['studio_engine']=bool(settings.get('studio_engine',False))
            s['pending']=candidate; s['revision']+=1; self.save(s); return candidate['token']
    def decide(self, token, approve):
        with self.lock():
            s=self.read(); p=s['pending']
            if not p or p['token']!=token: raise StateError('Unknown candidate')
            if approve:
                for h in p['objects'].values(): self.get(h)
                s['approved'].append(p)
            s['pending']=None; s['revision']+=1; self.save(s)
    def invalidate_from(self,index):
        with self.lock():
            s=self.read()
            if not 1<=index<=len(s['approved'])+1: raise ValueError('Invalid clip index')
            s['approved']=s['approved'][:index-1]; s['pending']=None; s['revision']+=1; self.save(s)
    def generate_candidate(self, adapter):
        if self.read()['pending']: raise StateError('Decide pending candidate first')
        ctx=self.context(); return self.stage(ctx,adapter(ctx))
