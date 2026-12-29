"""Read-only execution telemetry for the native cinema expansion."""
def phase(name):
    if name.startswith('refine_'): return 'refiner'
    return {'sample':'sample','decode_video':'decode','decode_audio':'audio','mux':'mux','stage':'export'}.get(name,'prepare')

def announce(expansion, owner, project, ctx, timeline=None, default_frames=None, total=30):
    if owner is None:return
    try:
        from server import PromptServer
        server=PromptServer.instance
        if not server.client_id:return
        nodes={str(k):phase(str(k).split('.')[-1]) for k in expansion}
        server.send_sync('bart_cinema_progress',dict(owner=str(owner),project=project,index=ctx['index'],nodes=nodes,refiner=bool((ctx['settings'].get('refiner') or {}).get('enabled') or (ctx['settings'].get('refiner') or {}).get('sam_enabled')), settings={k:v for k,v in ctx['settings'].items() if k not in ('source','reference_layout','seed','attempt')}, timeline=timeline or {}, default_frames=default_frames, total=total),server.client_id)
    except Exception:
        import logging
        logging.exception('BART progress telemetry unavailable')

class BartCinemaProgress:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{}}
    RETURN_TYPES=();FUNCTION='noop';CATEGORY='BART/Native Cinema'
    def noop(self):return ()

# Passive wall-clock observation of ComfyUI execution events. No CUDA sync.
import time
import threading

class DirectorTiming:
    def __init__(self, clock=time.perf_counter, emit=print):
        self.clock=clock; self.emit=emit; self.lock=threading.RLock(); self.sessions={}
    def register(self, owner, project, index, expansion, prepare):
        with self.lock:
            self.sessions[str(owner)] = dict(project=project,index=index,nodes={str(k):str(k).split('.')[-1] for k in expansion},prepare=prepare, prompt=None, active=None, start=self.clock(), rows=[])
            while len(self.sessions)>32: self.sessions.pop(next(iter(self.sessions)))
    def event(self, event, data):
        if not isinstance(data,dict): return
        if event not in ('executing','execution_success','execution_error','execution_interrupted'): return
        pid=data.get('prompt_id'); node=data.get('node'); key=str(node)
        if pid is None: return
        with self.lock:
            now=self.clock()
            for owner,s in list(self.sessions.items()):
                matched=key in s['nodes']
                if s['prompt'] is None:
                    if event!='executing' or not matched: continue
                    s['prompt']=pid
                if s['prompt']!=pid: continue
                if s['active'] is not None:
                    name,start=s['active']; elapsed=now-start
                    s['rows'].append((name,elapsed)); self.emit(f"[BART DIRECTOR PERF] clip={s['index']} node={name} wall={elapsed:.3f}s")
                    s['active']=None
                if event=='executing' and matched:
                    s['active']=(s['nodes'][key],now)
                if event in ('execution_success','execution_error','execution_interrupted') or (event=='executing' and node is None):
                    total=sum(v for _,v in s['rows']); self.emit(f"[BART DIRECTOR PERF] clip={s['index']} observed={total:.3f}s prepare={s['prepare']:.3f}s terminal={event}")
                    self.sessions.pop(owner,None)

def register_timing(expansion,owner,project,index,prepare):
    if owner is None: return
    try:
        from server import PromptServer
        server=PromptServer.instance
        if not server.client_id: return
        if not hasattr(server,'_bart_rc6_timing'):
            tracker=DirectorTiming(); original=server.send_sync
            def observed(event,data,*args,**kwargs):
                try: tracker.event(event,data)
                except Exception: pass
                return original(event,data,*args,**kwargs)
            server.send_sync=observed
            server._bart_rc6_timing=tracker
        server._bart_rc6_timing.register(owner,project,index,expansion,prepare)
    except Exception:
        pass # telemetry must never prevent generation
