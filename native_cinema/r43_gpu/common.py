import numpy as np
from ..r32_trial.inverse import inverse,rms
from .anchor_instrumented import correct as anchor
def local_priority(shape,cy,cx,r=5):
 T,H,W=shape; p=np.ones(shape,np.uint8)
 p[:,max(1,cy-r):min(H-1,cy+r+1),max(1,cx-r):min(W-1,cx+r+1)]=5
 return p

