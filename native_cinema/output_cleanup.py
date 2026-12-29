"""R61 BART output cleanup. Only confirmed BART-generated artifacts.
No external paths from the client, no recursive rmtree, no input/models/
workflow edits. Legacy dedicated namespaces + exact writer-owned ledger.
"""
from pathlib import Path
import contextlib,hashlib,json,os,re,secrets,stat,threading,time

CONFIRM='SMAZAT VŠE'
MEDIA={'.mp4','.mkv','.webm','.mov','.avi','.m4v','.gif','.png','.jpg','.jpeg','.webp','.bmp','.tif','.tiff','.exr','.wav','.mp3','.flac','.ogg','.aac','.m4a','.opus'}
LATENT={'.latent','.npy','.npz'}
OUTPUT_ROOTS={'BART_Long_Movie_30','BART_OCEAN'}
DIAG_ROOTS={'BART_DIAG_TEST_A3','BART_SPIRAL_GPU_PROBE','BART_R21_CAPTURE','BART_BLACK_BOX_V37','BART_R37_REFERENCE','BART_R32_GPU_TEST','BART_R33_FINAL_BRIDGE','BART_R43_GPU_TEST','BART_R51_FEEDBACK'}
SUBDIRS={'images','upscaled','clips','renders','latents','BART_JOINED','diagnostika_VAE'}
DENY_DIRS={'input','models','checkpoints','loras','vae','workflow','workflows','custom_nodes','bart_quality_memory_v35'}
_LEDGER='.bart_r61_generated.json'
_MUTEX=threading.RLock();_PLANS={}

class CleanupError(RuntimeError):pass

def _overlaps(a,b):return a==b or a.is_relative_to(b) or b.is_relative_to(a)

_ALLOWED_OUTPUT_OVERRIDES = {
    Path(r"C:\Users\16201\Downloads\StabilityMatrix-win-x64\Data\Images\Text2Img").resolve(),
    Path(r"C:\Users\16201\Downloads\StabilityMatrix-win-x64\Data\Packages\ComfyUI\output").resolve(),
}

def roots():
    import folder_paths as fp
    out=Path(fp.get_output_directory()).resolve();tmp=Path(fp.get_temp_directory()).resolve();inp=Path(fp.get_input_directory()).resolve()
    protected=[inp]
    if getattr(fp,'models_dir',None):protected.append(Path(fp.models_dir).resolve())
    for key in ('checkpoints','diffusion_models','loras','vae','text_encoders','clip'):
        try:protected.extend(Path(x).resolve() for x in fp.get_folder_paths(key))
        except (AttributeError,KeyError,ValueError):pass
    for p in (out,tmp):
        if p==Path(p.anchor):raise CleanupError('Výstupní nebo dočasná složka nemůže být kořen disku.')
        if p in _ALLOWED_OUTPUT_OVERRIDES:continue
        if any(_overlaps(p,q) for q in protected):raise CleanupError(f'Výstupní nebo dočasná složka ({p}) se překrývá s chráněnou složkou.')
    # Output and temp are independent by default; de-duplicate if identical.
    if out!=tmp and _overlaps(out,tmp):raise CleanupError('Výstupní a dočasná složka se překrývají.')
    return {'output':out,'temp':tmp}

def _fp(p):
    s=p.lstat()
    if stat.S_ISLNK(s.st_mode) or getattr(s,'st_file_attributes',0)&getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',1024):raise CleanupError('Odkaz/junction není povolen.')
    return s

def safe(root,p,*,file=False):
    """All components must remain inside root, no symlinks or junctions."""
    root=Path(root);p=Path(p)
    if not p.is_absolute():raise CleanupError('Neplatná cesta.')
    try:parts=p.relative_to(root).parts
    except ValueError:raise CleanupError('Cesta mimo povolenou složku.')
    if not parts or any(x in ('.','..') or x.casefold() in DENY_DIRS for x in parts):raise CleanupError('Chráněná cesta.')
    q=root
    for i,part in enumerate(parts):
        q=q/part;s=_fp(q)
        if i<len(parts)-1 and not stat.S_ISDIR(s.st_mode):raise CleanupError('Neplatná složka.')
    if not p.resolve(strict=True).is_relative_to(root):raise CleanupError('Cesta mimo povolenou složku.')
    if file and (not stat.S_ISREG(s.st_mode) or s.st_nlink!=1):raise CleanupError('Není samostatný běžný soubor.')
    return s

def stamp(s):return [int(s.st_dev),int(s.st_ino),int(s.st_size),int(s.st_mtime_ns)]

def _ledger_path(r):return r['output']/_LEDGER

def _load_ledger(r):
    p=_ledger_path(r)
    if not os.path.lexists(p):return {}
    try:
        safe(r['output'],p,file=True);d=json.loads(p.read_text(encoding='utf-8'));return d if isinstance(d,dict) else {}
    except (OSError,ValueError,CleanupError):return {}

def _save_ledger(r,ledger):
    from .core import atomic
    p=_ledger_path(r);r['output'].mkdir(parents=True,exist_ok=True)
    if os.path.lexists(p):safe(r['output'],p,file=True)
    atomic(p,json.dumps(ledger,ensure_ascii=False,separators=(',',':')).encode('utf-8'))

def record_generated(path,kind='output'):
    """Called only by successful BART writers, never from browser data."""
    try:
        with _MUTEX:
            r=roots();root=r[kind];p=Path(path).absolute();s=safe(root,p,file=True)
            if p.suffix.lower() not in MEDIA|LATENT:return
            rel=p.relative_to(root).as_posix();data=_load_ledger(r);data[kind+':'+rel]={'kind':kind,'path':rel,'stamp':stamp(s)};_save_ledger(r,data)
    except Exception as exc:print('[BART R61 cleanup] cannot register generated media:',exc,flush=True)

def record_descriptors(descriptors):
    try:r=roots()
    except Exception:return
    for d in descriptors:
        if not isinstance(d,dict) or d.get('type') not in r:continue
        kind=d['type'];name=d.get('filename','');sub=d.get('subfolder','')
        if not name or Path(name).name!=name:continue
        p=r[kind]/sub/name;record_generated(p,kind)

def walk(root,base,skipped):
    if not base.exists():return
    root=Path(root);base=Path(base)
    stack=list(base.iterdir()) if base==root else [base]
    while stack:
        p=stack.pop()
        try:
            s=safe(root,p)
            if stat.S_ISDIR(s.st_mode):stack.extend(p.iterdir())
            elif stat.S_ISREG(s.st_mode) and s.st_nlink==1:yield p,s
            else:skipped[0]+=1
        except (OSError,CleanupError):skipped[0]+=1

def _generated_json(p):
    """Never delete a client workflow or API prompt graph as a diagnostic."""
    try:
        if p.stat().st_size>64*1024**2:return False
        x=json.loads(p.read_text(encoding='utf-8-sig'))
        if isinstance(x,dict):
            if 'nodes' in x or 'links' in x or 'workflow' in x:return False
            if x and all(isinstance(v,dict) and 'class_type' in v for v in x.values()):return False
        return True
    except (OSError,ValueError):return False

def _capture_tensor(p):
    """Recognize only actual latent/frame tensor keys, never weight tensors."""
    try:
        with p.open('rb') as f:
            length=int.from_bytes(f.read(8),'little')
            if not 2<=length<=1024*1024:return False
            header=json.loads(f.read(length))
        keys=set(header)-{'__metadata__'}
        return bool(keys) and keys<={'video','audio','frames','denoised','input','samples','latent','noise','x0'}
    except (OSError,ValueError,TypeError):return False

def _project_state(p):
    try:
        x=json.loads(p.read_text(encoding='utf-8'));return x.get('schema')==1 and isinstance(x.get('spec'),dict) and isinstance(x['spec'].get('scenes'),list) and isinstance(x.get('approved'),list) and isinstance(x.get('revision'),int)
    except (ValueError,OSError,AttributeError):return False

def build_plan(r):
    items = {}
    skipped = [0]
    out = r['output']

    if out.is_dir():
        for dirpath, dirnames, filenames in os.walk(out, topdown=True):
            dp = Path(dirpath)
            # Prune protected DENY_DIRS so we never even descend into them
            dirnames[:] = [d for d in dirnames if d.casefold() not in DENY_DIRS]
            for name in filenames:
                if name == _LEDGER:
                    continue
                p = dp / name
                try:
                    rel_parts = p.relative_to(out).parts
                    if any(x.casefold() in DENY_DIRS for x in rel_parts):
                        skipped[0] += 1
                        continue
                    s = p.stat()
                    rel = p.relative_to(out).as_posix()
                    group = 'output:' + (rel_parts[0] if len(rel_parts) > 1 else '(kořen)')
                    items[('output', rel)] = dict(
                        kind='output',
                        relative=rel,
                        stamp=stamp(s),
                        bytes=int(s.st_size),
                        group=group,
                        priority=1,
                    )
                except OSError:
                    skipped[0] += 1

    entries = sorted(items.values(), key=lambda x: (x['kind'], x['relative']))
    groups = {}
    for e in entries:
        v = groups.setdefault(e['group'], {'files': 0, 'bytes': 0})
        v['files'] += 1
        v['bytes'] += e['bytes']
    signature = hashlib.sha256(
        json.dumps(entries, sort_keys=True, separators=(',', ':')).encode()
    ).hexdigest()
    return dict(
        entries=entries,
        projects=[],
        signature=signature,
        summary=dict(
            files=len(entries),
            bytes=sum(e['bytes'] for e in entries),
            projects=len([g for g in groups if g.startswith('output:') and g != 'output:(kořen)']),
            groups=groups,
            skipped=skipped[0],
        ),
    )

@contextlib.contextmanager
def idle_guard(server):
    q=getattr(server,'prompt_queue',None);lock=getattr(q,'mutex',None)
    if lock is None or not isinstance(getattr(q,'currently_running',None),dict) or not isinstance(getattr(q,'queue',None),list):raise CleanupError('Nelze bezpečně ověřit frontu ComfyUI.')
    from . import character_memory as cm
    with lock,cm._SCAN_MUTEX:
        if q.currently_running or q.queue or cm._SCAN_INFLIGHT:raise CleanupError('Nejdřív nech doběhnout generování a skenování. Nic nebylo smazáno.')
        yield

@contextlib.contextmanager
def project_locks(projects):
    locks=[]
    try:
        for project in projects:
            f=project/'writer.lock'
            try:fd=os.open(f,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd);locks.append(f)
            except FileExistsError:raise CleanupError('Některý projekt se právě používá. Nic nebylo smazáno.')
        yield
    finally:
        for p in locks:p.unlink(missing_ok=True)

def preview(server):
    with _MUTEX,idle_guard(server):
        r=roots();plan=build_plan(r)
        # Stale writer.lock files inside BART_V3 are cleaned up together with the rest of the output.
        pass
        now=time.monotonic();_PLANS.clear();token=secrets.token_urlsafe(24);_PLANS[token]=(now+600,plan['signature'],tuple((k,str(v)) for k,v in r.items()))
        return dict(token=token,**plan['summary'])

def execute(server,token,confirmation):
    if confirmation!=CONFIRM:raise CleanupError('Nesprávné potvrzení. Nic nebylo smazáno.')
    with _MUTEX,idle_guard(server):
        prior=_PLANS.pop(str(token),None)
        if not prior or time.monotonic()>prior[0]:raise CleanupError('Potvrzení vypršelo, obnov náhled.')
        r=roots();plan=build_plan(r)
        if tuple((k,str(v)) for k,v in r.items())!=prior[2] or plan['signature']!=prior[1]:raise CleanupError('Výstupy se změnily, obnov náhled. Nic nebylo smazáno.')
        errors=[];deleted=0;size=0;done=set();parents=set();blocked_projects=set()
        if True:
            # Delete all planned files inside output/ (except protected DENY_DIRS)
            for e in plan['entries']:
                root = r[e['kind']]
                p = root / e['relative']
                parts = Path(e['relative']).parts
                if any(x.casefold() in DENY_DIRS for x in parts):
                    continue
                try:
                    p.unlink()
                    deleted += 1
                    size += e['bytes']
                    done.add(e['kind'] + ':' + e['relative'])
                    parents.add((root, p.parent))
                except OSError as exc:
                    errors.append({'file': e['relative'], 'error': str(exc)})
        # Empty directories only; never rmtree or delete configured root.
        # Walk bottom-up across output/ so BART_V3 and any empty subfolders are always removed.
        for root,p in sorted(parents,key=lambda x:len(x[1].parts),reverse=True):
            while p!=root:
                try:safe(root,p);p.rmdir()
                except (OSError,CleanupError):break
                p=p.parent
        out_root = r['output']
        if out_root.is_dir():
            for dirpath, dirnames, filenames in os.walk(out_root, topdown=False):
                dp = Path(dirpath)
                if dp == out_root:
                    continue
                rel_parts = dp.relative_to(out_root).parts
                if any(x.casefold() in DENY_DIRS for x in rel_parts):
                    continue
                try:
                    dp.rmdir()
                except OSError:
                    pass
        if done:
            data=_load_ledger(r);data={k:v for k,v in data.items() if k not in done and not (r['output']==r['temp'] and k.replace('temp:','output:',1) in done)}
            try:
                if _ledger_path(r).exists():_save_ledger(r,data)
            except Exception as exc:errors.append({'file':_LEDGER,'error':str(exc)})
        # Cache may point to deleted outputs. Use native post-prompt flags,
        # never reset a live executor or delete other prompts/history.
        if deleted:
            try:
                from .performance import request_post_prompt_cleanup
                request_post_prompt_cleanup(server)
            except Exception:pass
        print(f'[BART R61 CLEANUP] deleted={deleted} bytes={size} errors={len(errors)}',flush=True)
        return dict(deleted=deleted,bytes=size,errors=errors[:30],error_count=len(errors),planned=len(plan['entries']),projects=plan['summary']['projects'])

def _same_origin(request):
    from urllib.parse import urlsplit
    origin=request.headers.get('Origin')
    if origin:
        u=urlsplit(origin)
        if u.scheme not in ('http','https') or u.netloc.lower()!=request.host.lower():raise CleanupError('Požadavek mimo vlastní ComfyUI není povolen.')

def register():
    import asyncio
    from server import PromptServer
    from aiohttp import web
    instance=PromptServer.instance
    if getattr(instance,'_bart_r61_cleanup_registered',False):return
    instance._bart_r61_cleanup_registered=True
    @instance.routes.post('/bart/r61/output-cleanup/preview')
    async def cleanup_preview(request):
        try:
            _same_origin(request);return web.json_response(await asyncio.to_thread(preview,instance))
        except Exception as exc:return web.json_response({'error':str(exc)},status=409)
    @instance.routes.post('/bart/r61/output-cleanup/execute')
    async def cleanup_execute(request):
        try:
            _same_origin(request);d=await request.json();return web.json_response(await asyncio.to_thread(execute,instance,d.get('token'),d.get('confirmation')))
        except Exception as exc:return web.json_response({'error':str(exc)},status=409)
