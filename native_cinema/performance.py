"""Read-only performance telemetry. No synchronization, no model loading.
Memory counters are snapshots, not proof of paging or a GPU benchmark.
"""
from time import perf_counter
import os,json

def snapshot():
    info={}
    try:
        import psutil
        p=psutil.Process(os.getpid());m=p.memory_info();v=psutil.virtual_memory();s=psutil.swap_memory()
        for k,b in [('rss',m.rss),('private',getattr(m,'private',0)),('system_available',v.available),('system_total',v.total),('swap_used',s.used)]:info[k+'_mib']=round(b/1048576,1)
        # Windows pagefile/private working set counters differ from Linux.
        for k in ('num_page_faults','pagefile','peak_pagefile'):
            if hasattr(m,k):info[k]=int(getattr(m,k))
        info['swap_sin_bytes']=int(s.sin);info['swap_sout_bytes']=int(s.sout)
    except Exception as exc:info['ram_unavailable']=type(exc).__name__
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            f,t=torch.cuda.mem_get_info();info.update(gpu_free_mib=round(f/1048576,1),gpu_total_mib=round(t/1048576,1),torch_allocated_mib=round(torch.cuda.memory_allocated()/1048576,1),torch_reserved_mib=round(torch.cuda.memory_reserved()/1048576,1))
    except Exception as exc:info['cuda_unavailable']=type(exc).__name__
    try:
        import comfy.model_management as mm
        loaded=getattr(mm,'current_loaded_models',None)
        if isinstance(loaded,(list,tuple)):info['comfy_loaded_model_count']=len(loaded)
    except Exception:pass
    return info

def log(phase,**fields):
    try:print('[BART PERF R52] '+json.dumps(dict(phase=phase,monotonic_s=round(perf_counter(),3),**fields,**snapshot()),ensure_ascii=True,default=str),flush=True)
    except Exception:pass

def request_post_prompt_cleanup(server):
    """Use Comfy's queue flags. Never invoke executor.reset() in the active graph.
    Caller only uses this for explicitly enabled standalone-image cleanup.
    The prompt worker consumes the flags after graph execution; this clears
    execution cache in addition to unloading models. No queue items deleted.
    """
    queue=getattr(server,'prompt_queue',None);set_flag=getattr(queue,'set_flag',None)
    if not callable(set_flag):return False
    try:
        set_flag('free_memory',True);set_flag('unload_models',True);return True
    except Exception:return False
