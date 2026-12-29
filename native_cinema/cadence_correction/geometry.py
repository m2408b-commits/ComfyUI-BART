"""Measured VAE feedback support. Stock chunk geometry is not a Jacobian.
No extrapolation to unknown decoder versions. Every direction is tested by
an actual full-length decode before a latent may be approved.
"""
import numpy as np


def stock_context(frame,frames,tokens):
    if tokens < 7 or (tokens-2)%5 or frames != 17*((tokens-2)//5)+5:
        return None
    if not 0 <= frame < frames:
        return None
    chunks=(tokens-2)//5
    g=min(frame//17,chunks-1)
    phase=frame-17*g
    # The first five outputs of a later group overlap the preceding group.
    start=5*g if not(g and phase<5) else 5*(g-1)
    end=min(tokens,5*g+7)
    nominal=min(tokens-1,5*g+(phase+3)//4)
    # Preserve the protected clip boundaries. The full VAE still receives
    # all original cells, including the protected ones.
    cells=np.arange(max(3,start),min(tokens-2,end))
    if len(cells)==0 or not 3<=nominal<tokens-2:
        return None
    return dict(cells=cells.tolist(),nominal=int(nominal),mode='stock_chunk',group=g,phase=phase)


def runtime_supported(vae):
    model=getattr(vae,'first_stage_model',None)
    if model is None:return False
    if getattr(model,'noncausal',None) is not False:return False
    for k,v in [('tokens_chunk_size',5),('token_overlap',2),('frame_pre_padding',3),('vae_ratio_t',4),('frame_overlap',5),('token_drop',3)]:
        if getattr(model,k,None)!=v:return False
    return True


def runtime_context(vae,frame,frames,tokens):
    return stock_context(frame,frames,tokens) if runtime_supported(vae) else None


def temporal_modes(ctx,tokens):
    """Independent central and flank hypotheses, with exact protected cells."""
    cells=np.array(ctx['cells'],dtype=int);t0=ctx['nominal']
    if not len(cells) or np.any(cells<3) or np.any(cells>=tokens-2) or t0 not in cells:
        return []
    modes=[]
    for center,sigma in [(t0,.85),(t0-1.6,1.0),(t0+1.6,1.0)]:
        w=np.exp(-.5*((cells-center)/sigma)**2);w[w<.08]=0
        if not np.any(w):continue
        w=w/max(w)
        q=np.zeros(tokens,'f');q[cells]=w
        if not any(np.allclose(q,x,atol=.03,rtol=0) for x in modes):modes.append(q)
    return modes

def pair_context(frame,frames,tokens):
    a=stock_context(frame-1,frames,tokens);b=stock_context(frame,frames,tokens)
    if a is None or b is None:return None
    return dict(b,cells=sorted(set(a['cells'])|set(b['cells'])),mode='stock_pair')
