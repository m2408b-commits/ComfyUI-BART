"""Stock chunk-aligned probe plan; never used as production output.
A window includes full seven-token decoder contexts and an earlier group
when the requested frame is blended. Its interior must be calibrated against
full native decode before use. Final candidate always receives full decode.
"""
from dataclasses import dataclass

@dataclass(frozen=True)
class Window:
    lo:int; hi:int; offset:int; local_frame:int; frames:int; verify_lo:int; verify_hi:int
    @property
    def chunks(self):return (self.hi-self.lo-2)//5


def plan(frame,nframes,tokens):
    if tokens<7 or (tokens-2)%5 or nframes!=17*((tokens-2)//5)+5 or not 0<=frame<nframes:return None
    n=(tokens-2)//5;g=min(frame//17,n-1);phase=frame-17*g
    # Blended phase demands previous chunk's two-token tail.
    start=g-1 if g>0 and phase<5 else g
    lo=5*start;hi=5*g+7;offset=17*start;count=17*(g-start+1)+5
    # The first overlap is missing previous context if start>0, and the
    # final overlap is not blended with the next chunk if end<full length.
    vl=5 if start else 0;vh=count if hi==tokens else count-5
    if not vl<=frame-offset<vh:return None
    return Window(lo,hi,offset,frame-offset,count,vl,vh)


def dependencies(frame,nframes,tokens):
    """symbolic stock context only (does not claim every cell is causal)."""
    if tokens<7 or (tokens-2)%5 or nframes!=17*((tokens-2)//5)+5 or not 0<=frame<nframes:return None
    n=(tokens-2)//5;g=min(frame//17,n-1);phase=frame-17*g;first=g-1 if g and phase<5 else g
    return tuple(range(first*5,g*5+7))

def pair_plan(frame,nframes,tokens):
    p=plan(frame-1,nframes,tokens);q=plan(frame,nframes,tokens)
    if p is None or q is None:return None
    lo=min(p.lo,q.lo);hi=max(p.hi,q.hi);offset=lo//5*17;count=17*((hi-lo-2)//5)+5;vl=5 if lo else 0;vh=count if hi==tokens else count-5
    if not vl<=frame-1-offset<frame-offset<vh:return None
    return Window(lo,hi,offset,frame-offset,count,vl,vh)
