"""Optional final native-latent feedback. OFF/no candidate/error => exact original.
Uses native ComfyUI VAEDecode for all physical probes and returns that decoded result.
"""
from pathlib import Path
import copy,json,time,uuid,os
import numpy as np
import torch
from .core import patch,hp,eye_evidence,solve,rms,cos,verify_far
ROOT=Path(__file__).resolve().parents[2]
MARKER='BART_R51_FEEDBACK.json'
OLD=('BART_R43_GPU_TEST.json','BART_R37_REF_TEST.json','BART_CAPTURE_R21_ONCE.txt','BART_R32_TRIAL.json','BART_R33_BRIDGE.json')

def active(root=ROOT):
 p=root/MARKER
 if not p.is_file():return False
 try:
  return json.loads(p.read_text(encoding='utf-8-sig'))=={'enabled':True} and not any((root/k).exists() for k in OLD)
 except (ValueError,OSError):return False

def as_frame(images,t):
 return images[t].detach().to(device='cpu',dtype=torch.float32).contiguous().numpy()
def luma(a):return (a[...,0]*.299+a[...,1]*.587+a[...,2]*.114).astype('f')
def track_eyes(images):
 import cv2
 from ..cpu_face_detector import model_path
 model=model_path('yunet_2026',False) or model_path('yunet',False)
 if model is None:raise ValueError('verified YuNet unavailable')
 N,H,W,_=images.shape;ratio=min(1.,640/max(H,W));sw,sh=round(W*ratio),round(H*ratio)
 detector=cv2.FaceDetectorYN.create(str(model),'',(sw,sh),score_threshold=.75,nms_threshold=.35,top_k=32,backend_id=cv2.dnn.DNN_BACKEND_OPENCV,target_id=cv2.dnn.DNN_TARGET_CPU)
 prev=None;out=[]
 for t in range(N):
  a=np.clip(as_frame(images,t)*255,0,255).astype('uint8');bgr=cv2.cvtColor(a,cv2.COLOR_RGB2BGR);small=cv2.resize(bgr,(sw,sh)) if ratio<1 else bgr
  _,faces=detector.detect(small);found=[]
  for f in faces if faces is not None else ():
   x,y,w,h=np.asarray(f[:4])/ratio;pts=np.asarray(f[4:14]).reshape(5,2)/ratio
   if w<80 or h<80 or f[14]<.75:continue
   eye=pts[:2];anchor=pts[2:].mean(0);found.append((float(w*h),anchor,eye,float(w)))
  # Multi-person ambiguity triggers a skip; do not jump between subjects.
  if len(found)!=1:out.append(None);prev=None;continue
  _,anchor,eyes,width=found[0]
  if prev is not None and np.linalg.norm(anchor-prev)>width*.16:out.append(None);prev=None;continue
  out.append((anchor,eyes,width));prev=anchor
 return out

def detect_event(images,track):
 N,H,W,_=images.shape;best=None;cache={}
 def gray(t):
  if t not in cache:cache[t]=luma(as_frame(images,t))
  return cache[t]
 for t in range(10,N-10):
  if any(track[k] is None for k in (t-2,t-1,t,t+1,t+2)):continue
  anchor,eyes,width=track[t];r=int(np.clip(width*.10,13,28))
  for j,xy in enumerate(eyes):
   x,y=map(float,xy)
   if x-r-4<0 or y-r-4<0 or x+r+4>=W or y+r+4>=H:continue
   a=patch(gray(t),x,y,r);donors=[];ok=True
   for k in (t-2,t-1,t+1,t+2):
    ant,ey,w=track[k];delta=ant-anchor
    # Stable face anchor; do not align away eye displacement using the eye itself.
    if np.linalg.norm(ey[j]-xy-delta)>max(2.5,width*.025) or abs(w/width-1)>.07:ok=False;break
    xx,yy=xy+delta
    if xx-r-2<0 or yy-r-2<0 or xx+r+2>=W or yy+r+2>=H:ok=False;break
    donors.append(patch(gray(k),xx,yy,r))
   if not ok:continue
   e=eye_evidence(a,donors[1],donors[2]);
   if e is None:continue
   far=verify_far(a,e,donors[0],donors[3]);
   if far is None:continue
   # Near witnesses choose the proposal; far witnesses can veto final output.
   event=dict(e,frame=t,x=x,y=y,r=r,frames=N,H=H,W=W,far=far)
   if best is None or event['score']>best['score']:best=event
  for k in list(cache):
   if k<t-2:del cache[k]
 return best

def native_decode(latent,vae):
 import nodes
 cls=nodes.NODE_CLASS_MAPPINGS['VAEDecode'];out=getattr(cls(),cls.FUNCTION)(vae=vae,samples=latent)
 if not isinstance(out,(tuple,list)) or not isinstance(out[0],torch.Tensor):raise ValueError('bad native VAEDecode')
 return out[0]

@torch.no_grad()
def run_feedback(latent,images,vae,project='',clip_index=1):
 report=dict(status='OFF',applied=False,calls=0,production_approved=False,clip_index=int(clip_index));result=(latent,images);dest=None
 if not active():return result
 t0=time.perf_counter()
 try:
  import folder_paths
  from ..r32_trial.adapter import video_cpu,write_json
  from ..r33_trial.adapter import _public_video,_with_video
  # Consume a single explicitly armed trial; no marker conflict and no other clip.
  run=uuid.uuid4().hex[:12];os.replace(ROOT/MARKER,ROOT/f'BART_R51_FEEDBACK.used-{run}.json');dest=Path(folder_paths.get_output_directory())/'BART_R51_FEEDBACK'/run;dest.mkdir(parents=True,exist_ok=False)
  s=latent.get('samples');parts=getattr(s,'tensors',None)
  if not getattr(s,'is_nested',False) or not isinstance(parts,(tuple,list)) or len(parts)!=2:raise ValueError('R51 needs verified H3 public AV NestedTensor')
  shapes=[tuple(x.shape) for x in parts];v,_=_public_video(latent,shapes);base=video_cpu(v)
  if base.ndim!=4 or base.shape[0]!=24 or not 12<=base.shape[1]<=64 or not np.isfinite(base).all():raise ValueError('unexpected public video latent')
  if images.ndim!=4 or images.shape[-1]!=3 or not 24<=images.shape[0]<=220 or images.shape[1]*images.shape[2]>960*576:raise ValueError('trial limited to native <=960x576, 24–220 frames')
  report.update(status='SCANNING',shape=list(base.shape),decoded_shape=list(images.shape),activation_dtype=str(v.dtype));print('[BART R51] scanner: actual decoded eye witnesses',flush=True)
  event=detect_event(images,track_eyes(images))
  if event is None:report['status']='NO_CANDIDATE';return result
  frame,x,y,r=event['frame'],event['x'],event['y'],event['r'];region=event['region'];report['event']={k:event[k] for k in ('frame','x','y','r','score','coefficients','donor_agreement','structural','error_agreement')}
  baseline=event['baseline'];far=event['far'];actual_calls=0
  def decode(delta):
   nonlocal actual_calls
   desired=base+delta;packed,actual=_with_video(latent,shapes,desired);changed=np.any(actual!=base,axis=0);expected=np.any(delta!=0,axis=0)
   if not np.isfinite(actual).all() or np.any(changed&~expected) or changed[:3].any() or changed[-2:].any() or changed.mean()>.02 or rms(actual-base)/max(rms(base),1e-8)>.035:raise ValueError('actual native dtype support/dose exceeded')
   if not changed.any():return (latent,images),baseline.copy()
   actual_calls+=1;report['calls']=actual_calls
   print(f'[BART R51] Native VAE probe {actual_calls}/8',flush=True);img=native_decode(packed,vae)
   if img.shape!=images.shape:raise ValueError('decoder changed the original dimensions')
   feat=hp(patch(luma(as_frame(img,frame)),x,y,r))
   return (packed,img),feat
  def guard(payload):
   packed,img=payload;new=patch(luma(as_frame(img,frame)),x,y,r);original=patch(luma(as_frame(images,frame)),x,y,r);change=rms(new-original)
   if change<1e-5:return {'pass':False,'reason':'no output change'}
   feat=hp(new);far_gains=[1-rms((a-feat)[region])/max(rms((a-baseline)[region]),1e-8) for a in far['targets']]
   from scipy.ndimage import gaussian_filter
   structure=rms(gaussian_filter(new-original,2.4))
   # Measure all frames, coarse spatial sampling, and exact original boundaries.
   # Outside eye ROI + temporal guard, require much smaller changes than the target.
   N,H,W,_=images.shape;sum2=0.;count=0;worst=0.;yy,xx=np.mgrid[:H:6,:W:6];mask=(abs(xx-x)>r*2)|(abs(yy-y)>r*2)
   for k in range(N):
    b=as_frame(images,k);a=as_frame(img,k)
    if not np.isfinite(a).all():return {'pass':False,'reason':'nonfinite decode'}
    diff=a[::6,::6]-b[::6,::6];outside=diff[mask] if abs(k-frame)<=9 else diff
    rr=rms(outside);worst=max(worst,rr);sum2+=float(np.sum(outside.astype('d')**2));count+=outside.size
   ratio=(sum2/max(count,1))**.5/max(change,1e-8)
   passed=min(far_gains)>=.80 and structure<=.012 and ratio<=.10 and worst<=max(.003,.22*change)
   return {'pass':bool(passed),'far_gains':far_gains,'low_frequency_change':structure,'spill_ratio':ratio,'max_outside_frame_rms':worst}
  payload,info=solve(base,event,decode,baseline,guard,max_calls=8,min_gain=.8);report.update(info);report['calls']=actual_calls
  if payload is not None:result=payload
 except Exception as exc:
  report.update(status='REJECTED_OR_FAILED',applied=False,error=f'{type(exc).__name__}: {exc}');result=(latent,images)
 finally:
  report['seconds']=time.perf_counter()-t0
  if dest is not None:
   try:write_json(dest/'R51_REPORT.json',report)
   except Exception as exc:print('[BART R51] report unavailable:',exc,flush=True);result=(latent,images)
  print('[BART R51]',report['status'],report.get('error',''),flush=True)
 return result

class BartR51Feedback:
 @classmethod
 def INPUT_TYPES(cls):return {'required':{'latent':('LATENT',),'images':('IMAGE',),'vae':('VAE',),'project':('STRING',),'clip_index':('INT',)}}
 RETURN_TYPES=('LATENT','IMAGE');FUNCTION='run';CATEGORY='BART/Native Cinema/internal'
 @classmethod
 def IS_CHANGED(cls,**kw):return float('nan')
 def run(self,latent,images,vae,project,clip_index):return run_feedback(latent,images,vae,project,clip_index)
