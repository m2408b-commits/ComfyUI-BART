"""Raw RGB float metrics, no MP4 codec. Stream by frames; raw A memory map."""
import numpy as np

def regions(height,width,center,latent_shape):
    cy,cx=center;H,W=latent_shape[-2:];py=round(cy*height/H);px=round(cx*width/W);hy=round(5.5*height/H);hx=round(5.5*width/W)
    return {'frame':(slice(None),slice(None)),'priority':(slice(max(0,py-hy),min(height,py+hy)),slice(max(0,px-hx),min(width,px+hx)))}

def compare_frames(a,b,roi):
    """Return sum squares, counts, spatial gradients and temporal difference.
    a/b may be memmapped or normal [T,H,W,3] float arrays."""
    if a.shape!=b.shape or a.ndim!=4 or a.shape[-1]!=3 or len(a)<2:raise ValueError('incompatible raw RGB')
    ans={k:dict(sq=0.,n=0,edge_sq=0.,edge_n=0,time_sq=0.,time_n=0) for k in roi};prev=None
    for k in range(len(a)):
        x=np.asarray(a[k],dtype='f');y=np.asarray(b[k],dtype='f')
        if not (np.isfinite(x).all() and np.isfinite(y).all()):raise ValueError('nonfinite raw image')
        d=y-x
        for name,box in roi.items():
            v=d[box];r=ans[name];r['sq']+=float(np.sum(v*v,dtype='d'));r['n']+=v.size
            for ax in (0,1):
                g=np.diff(v,axis=ax);r['edge_sq']+=float(np.sum(g*g,dtype='d'));r['edge_n']+=g.size
            if prev is not None:
                g=v-prev[box];r['time_sq']+=float(np.sum(g*g,dtype='d'));r['time_n']+=g.size
        prev=d
    return {k:{name:float(np.sqrt(v[sq]/max(v[n],1))) for name,sq,n in [('rmse','sq','n'),('edge_rmse','edge_sq','edge_n'),('temporal_rmse','time_sq','time_n')]} for k,v in ans.items()}

def score_video(damaged,corrected,repeat):
    result={}
    for region,base in damaged.items():
        out={};reliable=True
        for key,b in base.items():
            c=corrected[region][key];noise=repeat[region][key];r=None if b<=1e-8 else 100*(1-c/b)
            out[key]={'damage':b,'remaining':c,'repeat_floor':noise,'removal':r}
            if b<=1e-8 or noise>.05*b:reliable=False
        out['repeat_reliable']=reliable;out['pass_80']=reliable and all(out[k]['removal'] is not None and out[k]['removal']>=80 for k in ('rmse','edge_rmse','temporal_rmse'));result[region]=out
    return result
