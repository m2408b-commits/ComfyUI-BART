"""Experimental DiT-only native reference; no text-encoder reference is added."""
import logging
import torch
LOG=logging.getLogger('BART.Native37')

@torch.no_grad()
def build_reference(state,fmt):
    z=state.get('quality'); origin='QUALITY'; index=state.get('quality_index')
    if z is None:
        z=state.get('quality_candidate'); origin='UNVALIDATED_CANDIDATE'; index=state.get('candidate_index')
    if z is None:raise RuntimeError('BART NATIVE37: no saved QUALITY candidate')
    if z.ndim!=4 or tuple(z.shape[:2])!=(1,24):raise RuntimeError('BART NATIVE37: invalid memory shape')
    if not callable(getattr(fmt,'process_out',None)):raise RuntimeError('BART NATIVE37: missing latent format inverse')
    # QUALITY stored in model space. Native ref block expects VAE space.
    raw=fmt.process_out(z.detach().float().cpu().unsqueeze(2)).contiguous()
    if raw.shape!=z.unsqueeze(2).shape or not torch.isfinite(raw).all():raise RuntimeError('BART NATIVE37: invalid converted reference')
    h,w=raw.shape[-2:]
    if h%2 or w%2 or h*w//4>1024:raise RuntimeError('BART NATIVE37: reference exceeds 1024 token budget or odd spatial grid')
    return {'block':{'kind':'image','latent_h':h,'latent_w':w,'latent':raw},'source':state['clip'],'origin':origin,'index':index}

def attach_reference(conditioning,memory):
    if isinstance(memory,list):
        for item in memory: conditioning=attach_reference(conditioning,item)
        return conditioning
    if not isinstance(conditioning,(list,tuple)) or not conditioning:raise RuntimeError('BART NATIVE37: empty conditioning')
    out=[]
    for entry in conditioning:
        if len(entry)!=2 or not isinstance(entry[1],dict):raise RuntimeError('BART NATIVE37: unsupported conditioning')
        emb,meta=entry; refs=meta.get('minimax_refs'); kfs=meta.get('minimax_keyframes')
        if not isinstance(refs,(list,tuple)) or not any(r.get('kind')=='image' for r in refs):raise RuntimeError('BART NATIVE37: existing MASTER image reference required')
        if not kfs:raise RuntimeError('BART NATIVE37: Motion Context keyframes missing')
        block=memory['block']; new=dict(meta,minimax_refs=[*refs,dict(block)])
        out.append([emb,new])
    h,w=memory['block']['latent'].shape[-2:]
    LOG.info('BART NATIVE37: attached=True source=%s origin=%s index=%s extra_tokens=%s entries=%s DiT_only=True noise=unchanged x0=unchanged',memory['source'],memory['origin'],memory['index'],h*w//4,len(out))
    return out


def select_anchored_state(key, motion_source, folder, load_state, recent):
    """Use newest approved QUALITY of the same project/geometry; never promote a rejected candidate."""
    shape=tuple(recent['tail'].shape[-2:])
    for source in range(int(motion_source),0,-1):
        state=recent if source==motion_source else load_state(key,source+1,folder)
        if state is None or state.get('selection_version')!=38 or state.get('key')!=key or state.get('clip')!=source:
            continue
        z=state.get('quality')
        if not torch.is_tensor(z) or z.ndim!=4 or tuple(z.shape[:2])!=(1,24) or tuple(z.shape[-2:])!=shape or not torch.isfinite(z).all():
            continue
        if state.get('quality_index') is None or state.get('score') is None:
            continue
        return state
    return None


@torch.no_grad()
def verify_guider_conditioning(guard, conditioning):
    """Verify the actual input of FIX34, not just the selection/carrier."""
    guard['verified']=False
    memory=guard['memory']
    if not isinstance(conditioning,(tuple,list)) or not conditioning:
        raise RuntimeError('BART NATIVE39 FIX: empty guider conditioning')
    for entry in conditioning:
        if len(entry)!=2 or not isinstance(entry[1],dict):
            raise RuntimeError('BART NATIVE39 FIX: invalid guider conditioning')
        meta=entry[1]; refs=meta.get('minimax_refs')
        if not isinstance(refs,(tuple,list)) or not any(r.get('kind')=='image' for r in refs) or not meta.get('minimax_keyframes'):
            raise RuntimeError('BART NATIVE39 FIX: MASTER or Motion Context missing at guider')
        if memory is not None:
            memories=memory if isinstance(memory,list) else [memory]
            if len(refs)<len(memories)+1:raise RuntimeError('BART: reference missing at guider')
            for item,block in zip(memories,refs[-len(memories):]):
                expected=item['block']; got=block.get('latent'); want=expected['latent']
                if any(block.get(k)!=expected[k] for k in ('kind','latent_h','latent_w')) or not torch.is_tensor(got) or got.shape!=want.shape or got.dtype!=want.dtype or not torch.equal(got.detach().cpu(),want.detach().cpu()):
                    raise RuntimeError('BART: selected reference missing or changed at guider; sampling blocked')
    return len(conditioning)


def require_verified(guard,clip,motion_source):
    if not isinstance(guard,dict) or guard.get('clip')!=clip or guard.get('motion_source')!=motion_source or guard.get('verified') is not True:
        raise RuntimeError('BART NATIVE39 FIX: missing guider receipt; sampling blocked before step 1')
    LOG.info('BART NATIVE39 FIX: preflight clip=%s motion_source=%s quality_source=%s index=%s guider_verified=True fallback=%s',clip,motion_source,guard['quality_source'],guard['index'],'MASTER_ONLY' if guard['memory'] is None else 'none')


def build_hybrid(key, motion_source, folder, load_state, recent, fmt):
    """One approved anchor plus one most recent distinct candidate; no latent blending."""
    anchor=select_anchored_state(key,motion_source,folder,load_state,recent)
    refs=[build_reference(anchor,fmt)] if anchor is not None else []
    shape=tuple(recent['tail'].shape[-2:])
    for source in range(int(motion_source),0,-1):
        state=recent if source==motion_source else load_state(key,source+1,folder)
        if not state or state.get('key')!=key or state.get('clip')!=source or state.get('selection_version')!=38:continue
        z=state.get('quality')
        if z is None:z=state.get('quality_candidate')
        if not torch.is_tensor(z) or z.ndim!=4 or tuple(z.shape[:2])!=(1,24) or tuple(z.shape[-2:])!=shape or not torch.isfinite(z).all():continue
        item=build_reference(state,fmt)
        if any(torch.equal(item['block']['latent'],x['block']['latent']) for x in refs):continue
        refs.append(item);break
    if not refs:raise RuntimeError('BART NATIVE40: no compatible reference')
    LOG.info('BART NATIVE40: motion_source=%s references=%s extra_tokens=%s',motion_source,[(x['source'],x['origin'],x['index']) for x in refs],sum(x['block']['latent_h']*x['block']['latent_w']//4 for x in refs))
    return refs,anchor
