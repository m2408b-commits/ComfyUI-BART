"""Research R62 detector-to-priority bridge.
No recognition/identity embeddings. Tracks exist only for the current clip.
Detector failures must fall back to generic whole-frame scan.
"""
import numpy as np

def iou(a,b):
    ax,ay,aw,ah=a;bx,by,bw,bh=b
    area=max(0,min(ax+aw,bx+bw)-max(ax,bx))*max(0,min(ay+ah,by+bh)-max(ay,by))
    return area/max(1.,aw*ah+bw*bh-area)

def points(d):
    x,y,w,h=map(float,d['rect'])
    if min(w,h)<56:return {}
    lf=d.get('landmarks');p={}
    if lf is not None:
        a=np.asarray(lf,'f').reshape(-1)
        if len(a)>=14 and np.isfinite(a[4:14]).all():
            eyes=np.asarray([a[4:6],a[6:8]]);eyes=eyes[np.argsort(eyes[:,0])]
            mouth=.5*(a[10:12]+a[12:14]);mid=eyes.mean(axis=0);v=mouth-mid
            if .18*w<np.linalg.norm(eyes[1]-eyes[0])<.9*w and .15*h<np.linalg.norm(v)<.8*h:
                p={'left_eye':eyes[0],'right_eye':eyes[1],'mouth':mouth,
                   'forehead':mid-.65*v,'left_cheek':eyes[0]+.43*v,'right_cheek':eyes[1]+.43*v,
                   'hair_left':eyes[0]-.85*v,'hair_right':eyes[1]-.85*v}
    if not p:
        # Box-only detection is NOT an eye landmark. Fall back to broad
        # face regions and don't label/infer individual eyes.
        p={k:np.array([x+u*w,y+v*h],'f') for k,u,v in [('face_upper_left',.3,.28),('face_upper_right',.7,.28),('face_middle_left',.3,.56),('face_middle_right',.7,.56),('face_lower',.5,.76)]}
    return p

def from_anchors(anchors,N,H,W,*,max_gap=16,max_faces=2):
    if not anchors or anchors[0][0]!=0 or anchors[-1][0]!=N-1:return {}
    if any(b[0]<=a[0] or b[0]-a[0]>max_gap for a,b in zip(anchors,anchors[1:])):return {}
    # Start with largest detections; match through overlap, no identity ID.
    tracks=[]
    for d in sorted(anchors[0][1],key=lambda q:q['rect'][2]*q['rect'][3],reverse=True)[:max_faces]:
        tracks.append([(0,d)])
    for t,ds in anchors[1:]:
        seen=set()
        for tr in tracks:
            last,d=tr[-1]
            if t-last>max_gap:continue
            opts=[(iou(d['rect'],e['rect']),i,e) for i,e in enumerate(ds) if i not in seen]
            if not opts:continue
            q,i,e=max(opts,key=lambda x:x[0])
            if q>=.30:tr.append((t,e));seen.add(i)
    out={}
    for i,tr in enumerate(tracks):
        if tr[-1][0]!=N-1 or any(b[0]-a[0]>max_gap for a,b in zip(tr,tr[1:])):continue
        k=[t for t,d in tr];ps=[points(d) for t,d in tr]
        if not ps or any(not p for p in ps):continue
        shared=set.intersection(*(set(p) for p in ps))
        for name in sorted(shared):
            a=np.array([p[name] for p in ps])
            q=np.stack([np.interp(np.arange(N),k,a[:,j]) for j in range(2)],axis=1).astype('f')
            if np.isfinite(q).all() and (q[:,0]>=28).all() and (q[:,0]<W-28).all() and (q[:,1]>=28).all() and (q[:,1]<H-28).all():
                out[f'f{i}:{name}']=q
    return out

def detect_tracks(rgb,N,H,W,*,stride=8):
    """Use existing BART's local offline face locator; never downloads.
    OpenCV is optional and detection failure returns no tracks. Detection only; recognition helper and complementary Haar passes disabled.
    Haar remains a fallback when YuNet is unavailable or has no result.
    """
    try:
        import cv2
        from ..cpu_face_detector import CPUFaceFinder
        finder=CPUFaceFinder(cv2,try_download=False,recognition=False,complementary_haar=False)
    except Exception:return {}
    anchors=[]
    for t in sorted(set(range(0,N,stride))|{N-1}):
        f=np.asarray(rgb(t))
        if f.dtype!=np.uint8:f=np.clip(np.rint(f*255.),0,255).astype('u1')
        try:ds=finder.find(f)
        except Exception:return {}
        anchors.append((t,ds))
    return from_anchors(anchors,N,H,W)
