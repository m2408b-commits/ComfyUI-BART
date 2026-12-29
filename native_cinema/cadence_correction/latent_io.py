"""Public H3 LATENT container: never overwrite the existing video or audio."""
import copy


def video_tensor(latent,torch):
    s=latent['samples']
    if getattr(s,'is_nested',False):
        pts=getattr(s,'tensors',None)
        if not isinstance(pts,(tuple,list)) or len(pts)!=2:raise ValueError('unsupported H3 AV container')
        v,au=pts
        if not isinstance(au,torch.Tensor) or au.ndim!=4 or tuple(au.shape[:2])!=(1,32):raise ValueError('unsupported H3 audio shape')
    else:v=s
    if not isinstance(v,torch.Tensor) or v.ndim!=5 or tuple(v.shape[:2])!=(1,24) or v.dtype not in (torch.float32,torch.float16,torch.bfloat16):raise ValueError('unsupported H3 video latent')
    return v


def replace_video(latent,new,torch):
    old=video_tensor(latent,torch);s=latent['samples']
    if tuple(new.shape)!=tuple(old.shape) or new.dtype!=old.dtype or new.device!=old.device:raise ValueError('replacement shape/dtype/device mismatch')
    if getattr(s,'is_nested',False):
        prev,au=s.tensors;out=copy.copy(s)
        if out is s:raise ValueError('nested copy not independent')
        out.tensors=[new,au]
        if s.tensors[0] is not prev or s.tensors[1] is not au or out.tensors[1] is not au:raise ValueError('AV replacement changed original/audio')
    else:out=new
    result=dict(latent,samples=out)
    if video_tensor(result,torch) is not new:raise ValueError('video replacement verification failed')
    return result
