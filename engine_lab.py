"""V16 passive capture. No tensor edits; bounded disk writes."""
import json, math, os
from pathlib import Path
import torch
from safetensors.torch import save_file

def video(x, shapes):
    if not isinstance(x, torch.Tensor): return None
    if x.ndim == 5 and x.shape[1] == 24: return x
    if x.ndim == 3 and shapes and len(shapes)==2:
        v,a=shapes
        if len(v)==5 and v[1]==24 and v[0]==a[0]==x.shape[0] and x.shape[1]==1 and all(i>0 for i in v+a) and math.prod(v)+math.prod(a)==x.numel():
            return x[:,:, :math.prod(v[1:])].reshape(v)
    return None

def capture(path, call, args, shapes):
    tensors={}
    for key in ('denoised','input'):
        v=video(args.get(key),shapes)
        if v is not None: tensors[key]=v.detach().to(device='cpu',copy=True).contiguous()
    if not tensors: return {'capture':'unsupported layout'}
    size=sum(t.numel()*t.element_size() for t in tensors.values())
    if size>32*1024**2: return {'capture':'per-call limit exceeded'}
    target=Path(path).with_suffix('')
    target.mkdir(exist_ok=True)
    f=target / f'{call:03d}.safetensors'
    tmp=f.with_suffix('.tmp')
    save_file(tensors,str(tmp)); os.replace(tmp,f)
    return {'capture':f.name,'capture_keys':list(tensors),'capture_bytes':size}

def register_routes():
    from server import PromptServer
    from aiohttp import web
    import folder_paths
    @PromptServer.instance.routes.get('/bart/engine_lab/latest')
    async def latest(request):
        root=Path(folder_paths.get_output_directory())/'BART_DIAG_TEST_A3'
        files=sorted(root.glob('testA3_*.jsonl'),key=lambda p:p.stat().st_mtime,reverse=True)
        if not files:return web.json_response({'text':'Čekám na diagnostiku.'})
        f=files[0]
        with f.open('rb') as h:
            h.seek(max(0,f.stat().st_size-512*1024)); raw=h.read().decode('utf-8',errors='replace')
        return web.json_response({'text':f.name+'\n'+raw})
