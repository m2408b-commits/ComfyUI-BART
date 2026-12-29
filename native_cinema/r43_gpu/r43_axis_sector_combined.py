"""Experimental R42 research-only entry point: direct + moving fallback.
Explicit OFF by default. Memory is independent and opt-in."""
import numpy as np
from .hybrid_axis_sector import correct as direct
from .window_track_v2 import fallback
from .projected_memory import correct_memory

def correct(history,c,enabled=False,memory=False):
    if not enabled:return c,{'status':'OFF','chosen':[]}
    if not isinstance(c,np.ndarray) or c.ndim!=4 or c.dtype!=np.float32 or not np.isfinite(c).all() or len(history)<4:
        return c,{'status':'REJECT_INPUT','chosen':[]}
    if any(not isinstance(a,np.ndarray) or a.shape!=c.shape or a.dtype!=np.float32 or not np.isfinite(a).all() for a in history):
        return c,{'status':'REJECT_HISTORY','chosen':[]}
    v,info=direct(history,c,True)
    if info.get('chosen'):return v,info
    v,info=fallback(history,c)
    if info.get('chosen'):return v,info
    if memory:return correct_memory(history,c,True)
    return c,info
