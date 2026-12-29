"""BART V09 CPU temporal evidence lab. READ-ONLY, not production quality approval.

Uses matched local structure where possible. If content/pose changes, only emits
uncertainty/review, not an assertion that the generator caused degradation.
Works on RGB float32 frames in [0,1], arrays (T,H,W,3).
"""
from __future__ import annotations
import math, json, time
import numpy as np
import cv2


def thumb(img, width=128):
    arr=np.asarray(img,dtype=np.float32)
    if arr.ndim!=3 or arr.shape[2]!=3: raise ValueError('frame must be H,W,3')
    w=width;h=max(16,int(round(arr.shape[0]*w/arr.shape[1])))
    x=cv2.resize(arr,(w,h),interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(x,cv2.COLOR_RGB2GRAY).astype(np.float32)


def patch_match(graya,grayb,blocks=4,corr_min=.56,shift=5):
    if graya.shape!=grayb.shape:raise ValueError('frame geometry mismatch')
    h,w=graya.shape;bh=h//blocks;bw=w//blocks
    seen=0;ok=[]
    for yi in range(blocks):
        for xi in range(blocks):
            y=yi*bh;x=xi*bw
            a=graya[y:y+bh,x:x+bw]
            # Skip uninformative/noisy dark patches.
            if a.std()<.018: continue
            con=float(np.percentile(a,90)-np.percentile(a,10))
            if con<.050:continue
            seen+=1;aa=(a-a.mean()).flatten();aa2=float(np.linalg.norm(aa))
            best=None
            for dy in (-shift,0,shift):
                for dx in (-shift,0,shift):
                    yy=y+dy;xx=x+dx
                    if yy<0 or xx<0 or yy+bh>h or xx+bw>w:continue
                    b=grayb[yy:yy+bh,xx:xx+bw]
                    bb=(b-b.mean()).flatten()
                    corr=float(np.dot(aa,bb)/max(aa2*np.linalg.norm(bb),1e-8))
                    if best is None or corr>best[0]: best=(corr,b)
            if best is None or best[0]<corr_min:continue
            corr,b=best
            def de(p):
                return (np.mean(np.abs(np.diff(p,axis=0)))+np.mean(np.abs(np.diff(p,axis=1))))*.5
            eda=float(de(a));edb=float(de(b))
            conb=float(np.percentile(b,90)-np.percentile(b,10))
            ok.append({'corr':corr,'brightness':float(b.mean()/max(a.mean(),.02)),
                      'contrast':conb/max(con,.02),
                      'edge_normalized':(edb/max(conb,.04))/max(eda/max(con,.04),.001)})
    required=max(4,int(math.ceil(seen*.40)))
    usable=len(ok)>=required and seen>=4
    out={'usable':bool(usable),'eligible':seen,'matched':len(ok),
         'coverage':round(len(ok)/max(seen,1),3),'required':required,
         'brightness':None,'contrast':None,'edge_normalized':None,'corr':None}
    if usable:
        for name in ('brightness','contrast','edge_normalized','corr'):
            out[name]=round(float(np.median([i[name] for i in ok])),5)
    return out


def global_texture(gray):
    p=np.asarray(gray,dtype=np.float32)
    contrast=float(np.percentile(p,90)-np.percentile(p,10))
    lap=float(np.mean(np.abs(np.diff(p,n=2,axis=0)))+np.mean(np.abs(np.diff(p,n=2,axis=1))))
    return lap/max(contrast,.04)


def _signatures(frames, max_samples=18):
    n=len(frames)
    idx=sorted(set([0,n-1]+np.linspace(0,n-1,min(n,max_samples),dtype=int).tolist()))
    arr={i:thumb(frames[i]) for i in idx}
    return idx,arr


def _trajectory(frames):
    idx,arr=_signatures(frames)
    steps=[]
    for a,b in zip(idx[:-1],idx[1:]):
        m=patch_match(arr[a],arr[b]);m.update({'start':a,'end':b})
        steps.append(m)
    good=[s for s in steps if s['usable']]
    coverage=len(good)/max(len(steps),1)
    # Full path only: no re-scaling or inventing matched brightness for gaps.
    complete=bool(len(good)==len(steps) and len(steps)>0)
    path_ratio=float(np.prod([s['brightness'] for s in good])) if complete else None
    path_detail=float(np.prod([s['edge_normalized'] for s in good])) if complete else None
    return {'steps_total':len(steps),'steps_matched':len(good),'match_fraction':round(coverage,3),
            'complete_matched_path':complete,'matched_luma_path_ratio':round(path_ratio,4) if path_ratio is not None else None,
            'matched_detail_path_ratio':round(path_detail,4) if path_detail is not None else None,
            'global_start_end_luma_ratio':round(float(arr[idx[-1]].mean()/max(arr[idx[0]].mean(),.02)),4),
            'first_gray':arr[idx[0]],'last_gray':arr[idx[-1]]}


def _validate_memory(memory,clip_index):
    if memory is None:return None
    if not isinstance(memory,dict) or memory.get('protocol')!='BART-V09-QUALITY-MEMORY-1':
        raise ValueError('incompatible V09 memory')
    if memory.get('last_clip_index')!=clip_index-1:
        raise ValueError('memory is not from preceding clip')
    if not math.isfinite(float(memory['cumulative_log_brightness'])):raise ValueError('invalid memory')
    if not isinstance(memory.get('complete'),bool):raise ValueError('invalid memory completeness')
    return memory


def scan(previous,current,clip_index=2,memory=None,master=None,early=.90,strong=.82,detail=.77):
    """Previous is previous clip RGB; current is new clip RGB. Optional memory tracked across clips.

    This is not a diagnosis of intent/cause. No latent edits or quality approvals.
    """
    t=time.perf_counter()
    prior=np.asarray(previous,dtype=np.float32)
    curr=np.asarray(current,dtype=np.float32)
    if len(prior)<1 or len(curr)<2:raise ValueError('not enough frames')
    if prior.ndim!=4 or curr.ndim!=4:raise ValueError('expected T,H,W,C')
    if not np.isfinite(curr).all() or not np.isfinite(prior).all():raise ValueError('nonfinite frames')
    if clip_index<2:raise ValueError('clip_index must be >=2')
    mem=_validate_memory(memory,clip_index)
    curr_traj=_trajectory(curr)
    # NOTE boundary is prior LAST -> current FIRST (not prior LAST -> current LAST).
    bd=patch_match(thumb(prior[-1]),curr_traj['first_gray'])
    prior_end_gray=thumb(prior[-1])
    bd['global_luma_ratio']=round(float(curr_traj['first_gray'].mean()/max(prior_end_gray.mean(),.02)),4)
    bd['unaligned_global_texture_ratio']=round(float(global_texture(curr_traj['first_gray'])/
                                                 max(global_texture(prior_end_gray),.001)),4)
    fixed=None
    if master is not None:
        m=np.asarray(master,dtype=np.float32)
        fixed=patch_match(thumb(m[-1] if m.ndim==4 else m),curr_traj['last_gray'])
    alerts=[];cautions=[]
    # Measured within-video drift, not claimed causal degradation.
    global_drift=curr_traj['global_start_end_luma_ratio']
    if curr_traj['complete_matched_path']:
        x=curr_traj['matched_luma_path_ratio']
        if x<strong:alerts.append('WITHIN_CLIP_ALIGNED_BRIGHTNESS_DROP_RISK')
        elif x<early:alerts.append('WITHIN_CLIP_ALIGNED_BRIGHTNESS_EARLY_RISK')
        if curr_traj['matched_detail_path_ratio']<detail:
            alerts.append('WITHIN_CLIP_ALIGNED_NORMALIZED_DETAIL_DROP_RISK')
    else:
        cautions.append('INCOMPLETE_TEMPORAL_MATCH_PATH')
        if global_drift<strong:alerts.append('WITHIN_CLIP_UNALIGNED_GLOBAL_DARKENING_UNCERTAIN_REVIEW')
    # Boundary detects an exposure shift that a within-clip self comparison misses.
    if bd['usable']:
        if bd['brightness']<strong:alerts.append('BOUNDARY_ALIGNED_BRIGHTNESS_DROP_RISK')
        elif bd['brightness']<early:alerts.append('BOUNDARY_ALIGNED_BRIGHTNESS_EARLY_RISK')
        if bd['edge_normalized']<detail:alerts.append('BOUNDARY_ALIGNED_DETAIL_DROP_RISK')
    else:
        cautions.append('BOUNDARY_UNMATCHED')
        if bd['global_luma_ratio']<strong:alerts.append('BOUNDARY_UNALIGNED_DARKENING_UNCERTAIN_REVIEW')
        if bd['unaligned_global_texture_ratio']<.62:
            alerts.append('BOUNDARY_UNALIGNED_DETAIL_DROP_UNCERTAIN_REVIEW')
    if fixed is not None and not fixed['usable']:cautions.append('MASTER_UNMATCHED')
    if fixed is not None and fixed['usable']:
        if fixed['brightness']<strong:alerts.append('MASTER_ALIGNED_BRIGHTNESS_DROP_RISK')
        elif fixed['brightness']<early:alerts.append('MASTER_ALIGNED_BRIGHTNESS_EARLY_RISK')
        if fixed['edge_normalized']<detail:alerts.append('MASTER_ALIGNED_DETAIL_DROP_RISK')
    # Incrementally propagate only *complete matched* evidence.
    measured_ok=bd['usable'] and curr_traj['complete_matched_path']
    if mem is not None and not mem['complete']: measured_ok=False
    if measured_ok:
        old=float(mem['cumulative_log_brightness']) if mem else 0.
        log=old+math.log(max(bd['brightness'],1e-6))+math.log(max(curr_traj['matched_luma_path_ratio'],1e-6))
        ratio=math.exp(max(-15,min(15,log)))
        if ratio<strong:alerts.append('CUMULATIVE_ALIGNED_BRIGHTNESS_DROP_RISK')
        elif ratio<early:alerts.append('CUMULATIVE_ALIGNED_BRIGHTNESS_EARLY_RISK')
        memory_out={'protocol':'BART-V09-QUALITY-MEMORY-1','last_clip_index':clip_index,
                    'cumulative_log_brightness':round(log,7),'complete':True}
    else:
        ratio=None
        cautions.append('CUMULATIVE_TREND_UNVERIFIED')
        memory_out={'protocol':'BART-V09-QUALITY-MEMORY-1','last_clip_index':clip_index,
                    'cumulative_log_brightness':float(mem['cumulative_log_brightness']) if mem else 0.,
                    'complete':False}
    status='CPU_REVIEW_REQUIRED' if alerts else ('CPU_MONITOR_UNCERTAIN' if cautions else 'CPU_MONITOR_PROVISIONAL')
    out={'protocol':'BART-V09-TEMPORAL-EVIDENCE-LAB','clip_index':clip_index,
         'status':status,'alerts':sorted(set(alerts)),'cautions':sorted(set(cautions)),
         'boundary':bd,'trajectory':{k:v for k,v in curr_traj.items() if not k.endswith('_gray')},
         'master':fixed,'cumulative_ratio':round(ratio,4) if ratio is not None else None,
         'memory_out':memory_out,'origin':'CPU_MATCHED_REGION_HEURISTIC_NOT_QWEN',
         'production_approved':False,'quality_approved':False,'latent_action':'NO_LATENT_EDIT',
         'cpu_ms':round((time.perf_counter()-t)*1000,2)}
    return out


def decode(path,side=256):
    cap=cv2.VideoCapture(str(path));frames=[]
    if not cap.isOpened():raise RuntimeError('Cannot open video: '+str(path))
    try:
        while True:
            ok,bgr=cap.read()
            if not ok:break
            h,w=bgr.shape[:2];factor=min(1.,side/max(w,h))
            bgr=cv2.resize(bgr,(int(round(w*factor)),int(round(h*factor))),interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
    finally:cap.release()
    return np.stack(frames).astype('float32')/255.

if __name__=='__main__':
    import sys
    a,b=map(decode,sys.argv[1:3]); print(json.dumps(scan(a,b),indent=2))
