"""Research-only motion reference budget. The generation size and stored
approved clip never change. Native H3 compression grid, 32-pixel alignment.
No global model patch and no implicit quality tradeoff."""
import math

def latent_t(frames):
    if type(frames) is not int or frames < 5 or (frames-5)%17:
        raise ValueError('H3 temporal grid must be 17k+5')
    return 2+5*((frames-5)//17)

def video_rows(frames,width,height):
    if min(width,height)<32 or width%32 or height%32:
        raise ValueError('H3 32 px spatial alignment required')
    return latent_t(frames)*(width//32)*(height//32)

def size_for_scale(width,height,scale):
    if not (0<scale<=1) or min(width,height)<32:
        raise ValueError('invalid motion budget')
    # Never upscale. Prefer each axis close to its original aspect.
    w=max(32,min(width//32*32,round(width*scale/32)*32))
    h=max(32,min(height//32*32,round(height*scale/32)*32))
    # Avoid an unintended aspect change for small or portrait references.
    # Actual workflow source is already aligned to 32. Search only near
    # the requested scale; if no reasonably shaped grid exists retain full.
    ratio=width/height
    if abs((w/h)/ratio-1)<=.05:return w,h
    candidates=[]
    for a in range(max(32,w-32),min(width,w+32)+1,32):
        for b in range(max(32,h-32),min(height,h+32)+1,32):
            if abs((a/b)/ratio-1)<=.05:
                score=(a/width-scale)**2+(b/height-scale)**2
                candidates.append((score,a,b))
    return min(candidates)[1:] if candidates else (width,height)

def encoded_canvas(width,height):
    # Mirror native H3 video reference resizing; never upscale source area.
    ratio=width/height
    nw,nh=(768.*ratio,768.) if ratio>=1 else (768.,768./ratio)
    if nw*nh>768*1344:
        s=math.sqrt(768*1344/(nw*nh));nw*=s;nh*=s
    w,h=max(32,round(nw/32)*32),max(32,round(nh/32)*32)
    return (width,height) if width*height<w*h else (w,h)


def plan(frames,width,height,scale):
    bw,bh=encoded_canvas(width,height)
    # Scale relative to what H3 encodes, not a large input already auto-resized.
    w,h=(width,height) if scale==1. else size_for_scale(bw,bh,scale)
    aw,ah=encoded_canvas(w,h)
    before=video_rows(frames,bw,bh)
    after=video_rows(frames,aw,ah)
    return dict(frames=frames,source=[width,height],reference=[w,h],
                rows_before=before,rows_after=after,encoded_before=[bw,bh],encoded_after=[aw,ah],
                row_reduction=1-after/before,
                generation_size_unchanged=True,full_boundary_separate=True)

class BartR55MotionReference:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'images':('IMAGE',),'scale':('FLOAT',{'default':1.,'min':.5,'max':1.,'step':.01})}}
    RETURN_TYPES=('IMAGE',)
    FUNCTION='run'
    CATEGORY='BART/Native Cinema/internal'
    def run(self,images,scale=1.0):
        import torch
        import torch.nn.functional as F
        if images.ndim!=4 or images.shape[-1]!=3 or not images.is_floating_point():
            raise ValueError('BART: invalid motion reference')
        n,h,w,c=images.shape
        data=plan(n,w,h,scale)
        rw,rh=data['reference']
        if (rw,rh)==(w,h):return (images,)
        # No changes to images in-place. Chunked and CPU to avoid new VRAM pressure.
        result=torch.empty((n,rh,rw,c),dtype=images.dtype,device='cpu')
        for i in range(0,n,4):
            chunk=images[i:i+4].detach().to(device='cpu',dtype=torch.float32)
            value=F.interpolate(chunk.movedim(-1,1),size=(rh,rw),mode='bilinear',align_corners=False,antialias=True)
            result[i:i+4].copy_(value.movedim(1,-1))
        print('[BART MOTION BUDGET R55]',data,flush=True)
        return (result,)

def motion_from_stored_uint8(images,scale):
    import torch
    import torch.nn.functional as F
    if images.ndim!=4 or images.shape[-1]!=3 or images.dtype!=torch.uint8:
        raise ValueError('BART R56: expected stored uint8 RGB video')
    n,h,w,c=images.shape
    data=plan(n,w,h,scale);rw,rh=data['reference']
    boundary=images[-1:].float().div_(255).contiguous()
    if (rw,rh)==(w,h):
        return images.float().div_(255),boundary
    result=torch.empty((n,rh,rw,c),dtype=torch.float32,device='cpu')
    for i in range(0,n,4):
        chunk=images[i:i+4].detach().to(device='cpu',dtype=torch.float32).div_(255)
        value=F.interpolate(chunk.movedim(-1,1),size=(rh,rw),mode='bilinear',align_corners=False,antialias=True)
        result[i:i+4].copy_(value.movedim(1,-1))
    print('[BART MOTION BUDGET R56]',data,flush=True)
    return result,boundary


def trial_scale(root,ctx,settings,exact,blocked=False):
    """OFF by default; only continuation with approved video tail.
    No marker changes to existing diagnostic runs, cut or FL2VA."""
    import json
    marker=root/'BART_R55_MOTION_TRIAL.json'
    if blocked or exact or ctx.get('film_cut') or not ctx.get('previous') or settings.get('motion')!='VIDEO_REF' or not marker.is_file():
        return None
    d=json.loads(marker.read_text(encoding='utf-8'))
    if type(d) is not dict or set(d)!={'mode'} or d['mode'] not in ('baseline','balanced','compact'):
        raise ValueError('BART R55: specify baseline, balanced or compact mode')
    return {'baseline':1.,'balanced':.8,'compact':2/3}[d['mode']]

class BartR55ConditionAudit:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'conditioning':('CONDITIONING',),'clip_index':('INT',)}}
    RETURN_TYPES=('CONDITIONING',)
    FUNCTION='run'
    CATEGORY='BART/Native Cinema/internal'
    def run(self,conditioning,clip_index):
        from .performance import log
        # Read only actual shape metadata; do not touch payload/tensors.
        reports=[]
        for cond,options in conditioning:
            rows=0;blocks=[]
            for ref in options.get('minimax_refs',[]):
                kind=ref.get('kind');shape=getattr(ref.get('latent'),'shape',None)
                count=0
                if kind in ('image','video','video_audio'):
                    h=int(ref['latent_h']);w=int(ref['latent_w'])
                    t=1 if kind=='image' else int(ref['latent_t'])
                    count=t*(h//2)*(w//2)
                    rows+=count
                blocks.append(dict(kind=kind,shape=list(shape) if shape is not None else None,visual_rows=count))
            reports.append(dict(text_shape=list(cond.shape),visual_rows=rows,refs=blocks))
        log('r55_actual_reference_layout',clip_index=clip_index,conditioning=reports)
        return (conditioning,)


def normal_scale(ctx,settings,exact,blocked=False):
    """Balanced continuation only while the existing motor is ON. Never
    alter output size, external references, cuts, or service path."""
    # Full-resolution motion reference to prevent cumulative softening on long clips.
    return None
