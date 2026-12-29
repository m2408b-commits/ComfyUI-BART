"""R51 native decoder feedback, compact CPU measurements; experimental.
No assumed decoder Jacobian: each search direction is physically measured.
Only two independent time-aligned witnesses may authorize a bounded proposal.
No eye pixels or audio are directly overwritten.
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter,map_coordinates

def rms(x):return float(np.sqrt(np.mean(np.asarray(x,dtype='d')**2)))
def hp(a):return a-gaussian_filter(a,1.25,mode='nearest')
def cos(a,b):return float(np.sum(a*b,dtype='d')/max(np.linalg.norm(a)*np.linalg.norm(b),1e-8))
def patch(gray,x,y,r):
 yy,xx=np.mgrid[-r:r+1,-r:r+1];return map_coordinates(gray,[yy+y,xx+x],order=1,mode='nearest').astype('f')
def align_photometric(a,b):
 al=gaussian_filter(a,2.4);bl=gaussian_filter(b,2.4);ac=al-al.mean();bc=bl-bl.mean()
 return (b-bl.mean())*float(np.clip(np.sum(ac*bc)/max(np.sum(bc*bc),1e-8),.8,1.2))+al.mean()

def eye_evidence(a,p,n):
 """Independent donor agreement + intensity/structural gate. No blink claim."""
 a=np.asarray(a,'f');p=align_photometric(a,p);n=align_photometric(a,n)
 if a.shape!=p.shape or a.shape!=n.shape or a.ndim!=2:return None
 A,P,N=hp(a),hp(p),hp(n);anchor=gaussian_filter(a,2.4);region=np.ones(a.shape,bool);region[:4]=region[-4:]=False;region[:,:4]=region[:,-4:]=False
 # Independent donors agree on high-frequency structure. The texture branch
 # estimates attenuation in the donor's carrier; fit and phase need to agree.
 q=[cos(A[region],x[region]) for x in (P,N)];w=cos(P[region],N[region]);low=[rms((anchor-gaussian_filter(z,2.4))[region]) for z in (p,n)]
 if w<.92 or min(q)<.80 or max(low)>.035 or min(rms(P[region]),rms(N[region]))<.008:return None
 e1=P-A;e2=N-A;agree=cos(e1[region],e2[region]);s1=rms(e1[region]);s2=rms(e2[region]);
 tex_co=[];tex_fit=[]
 for er,donor in ((e1,P),(e2,N)):
  v=hp(donor)[region];e=er[region];c=float(np.sum(e*v)/max(np.sum(v*v),1e-8));tex_co.append(c);tex_fit.append(1-rms(e-c*v)/max(rms(e),1e-8))
 tex=min(q)>.84 and min(tex_co)>=.10 and abs(tex_co[0]-tex_co[1])<=.18 and min(tex_fit)>=.06 and max(tex_co)<.75
 if tex:
  avg=np.array([np.mean(tex_co),0.,0.]);agree=max(agree,.1)
 else:
  if agree<.78 or min(s1,s2)<.0025 or max(s1,s2)>2.8*min(s1,s2) or max(low)>.025:return None
  gy,gx=np.gradient(A);B=np.stack([hp(A),gx,gy],axis=-1)[region].astype('d');co=[];fit=[]
  for er in (e1,e2):
   y=er[region];v=np.linalg.lstsq(B,y,rcond=.05)[0];co.append(v);fit.append(1-rms(y-B@v)/max(rms(y),1e-8))
  avg=(co[0]+co[1])*.5
  if min(fit)<.25 or cos(co[0],co[1])<.85 or not .22<=np.linalg.norm(avg[1:])<=1.5 or abs(avg[0])>1.5:return None
 return dict(targets=(P,N),baseline=A,region=region,score=float(min(s1,s2)*agree),coefficients=avg.tolist(),donor_agreement=w,structural=low,error_agreement=agree)

def verify_far(a,near,p,n):
 """Independent farther frames must support the same detail, without requiring
 them to exhibit the exact same attenuation estimate as adjacent frames."""
 A=near['baseline'];m=near['region'];ref=.5*(near['targets'][0]+near['targets'][1]);out=[]
 low=gaussian_filter(a,2.4)
 for b in (p,n):
  b=align_photometric(a,b);B=hp(b);e=(B-A)[m];expected=(ref-A)[m]
  if rms((low-gaussian_filter(b,2.4))[m])>.035 or cos(B[m],ref[m])<.90 or cos(e,expected)<.65 or rms(e)<.003:return None
  out.append(B)
 return dict(targets=tuple(out))

def build_directions(base,event,frames,H,W,extended=False):
 """Spatial/temporal guesses are ONLY search directions; verification is causal."""
 C,T,h,w=base.shape;t0=event.get('native_context',{}).get('nominal',-1);cy=event['y']*(h-1)/max(1,H-1);cx=event['x']*(w-1)/max(1,W-1)
 if t0<3 or t0>=T-2:return [],None
 Y,X=np.mgrid[:h,:w];g=np.exp(-.5*((Y-cy)/1.2)**2-.5*((X-cx)/1.2)**2).astype('f');g[(abs(Y-cy)>2.7)|(abs(X-cx)>2.7)]=0
 # R58: runtime-confirmed chunk context, not a single approximate time cell.
 if 'native_context' not in event:return [],None
 from .geometry import temporal_modes
 modes=temporal_modes(event['native_context'],T)
 if not modes:return [],None
 hf=base-gaussian_filter(base,(0,0,.8,.8),mode='nearest');gy=np.gradient(base,axis=2);gx=np.gradient(base,axis=3)
 fields=[hf,gx,gy];directions=[];support=np.zeros((T,h,w),bool)
 # First three response columns measure the central and two temporal flank
 # detail directions. Remaining columns test spatial displacement if needed.
 bases=[(hf,m) for m in modes]+[(gx,modes[0]),(gy,modes[0]),(np.gradient(gx,axis=3),modes[0])]
 for f,m in bases[:6 if extended else 3]:
  shape=m[:,None,None]*g[None];local=shape!=0;v=f*shape[None];n=rms(v[:,local])
  if n>1e-8:directions.append((v/n).astype('f'));support|=local

 return directions,support

def solve(base,event,decode,baseline_features,guard_fn,*,max_calls=8,min_gain=.80,min_pred=.65,probe=None):
 """3 native finite differences plus proposed native-dtype validation and optional single residual pass.
 decode(delta) must pack to real activation dtype and return measured feature patch.
 guard_fn(decoded) gives actual spill ratio and checks low-frequency structure.
 Returns accepted decoded payload only if measured reduction to BOTH donors passes.
 """
 dirs,support=build_directions(base,event,event['frames'],event['H'],event['W'],extended=True);info={'status':'NO_BASIS','calls':0,'applied':False}
 if not dirs or support is None:return None,info
 probe_fn=probe or decode
 region=event['region'];A=baseline_features;P,N=event['targets'];E=[x[region]-A[region] for x in (P,N)];n0=[rms(e) for e in E]
 if min(n0)<1e-6:return None,dict(info,status='NO_ERROR')
 unit=max(rms(base[:,support]),1e-6);step=.025*unit;J=[]
 for v in dirs[:min(3,max_calls-1)]:
  payload,y=probe_fn(step*v);info['calls']+=1
  if y.shape!=A.shape or not np.isfinite(y).all():return None,dict(info,status='BAD_RESPONSE')
  J.append(((y-A)[region]/step).astype('d'));del payload
 if not J:return None,info
 J=np.stack(J,axis=1);gram=J.T@J;diag=np.maximum(np.diag(gram),1e-10)
 # If the compact first estimate cannot explain >=85% of both witnesses,
 # measure three curvature responses instead of increasing an unsafe dose.
 c0=np.linalg.solve(gram+np.diag(.012*diag+.002*diag.mean()),J.T@((E[0]*n0[1]+E[1]*n0[0])/(n0[0]+n0[1])))
 if min(1-rms(e-J@c0)/v for e,v in zip(E,n0))<.85 and max_calls>=7:
  new=[]
  for v in dirs[len(c0):min(len(dirs),max_calls-1)]:
   payload,y=probe_fn(step*v);info['calls']+=1
   if y.shape!=A.shape or not np.isfinite(y).all():return None,dict(info,status='BAD_RESPONSE')
   new.append(((y-A)[region]/step).astype('d'));del payload
  if new:J=np.concatenate([J,np.stack(new,axis=1)],axis=1);gram=J.T@J;diag=np.maximum(np.diag(gram),1e-10)
 # This is a conservative compact version of R50 feedback (not full Walsh solver).
 if np.linalg.norm(J)<1e-7:return None,dict(info,status='NO_CAUSAL_RESPONSE')
 coef=np.linalg.solve(gram+np.diag(.012*diag+.002*diag.mean()),J.T@((E[0]*n0[1]+E[1]*n0[0])/(n0[0]+n0[1])))
 delta=np.einsum('k,kcthw->cthw',coef,np.asarray(dirs[:len(coef)])).astype('f')
 fac=min(1.,.30*unit/max(rms(delta[:,support]),1e-8),.035*max(rms(base),1e-8)/max(rms(delta),1e-8));coef*=fac;delta*=fac
 pred=[1-rms(e-J@coef)/v for e,v in zip(E,n0)];info['predicted']=pred
 if min(pred)<min_pred:return None,dict(info,status='NO_PREDICTED_GAIN')
 if not np.isfinite(delta).all() or np.any(delta[:,~support]) or support[:3].any() or support[-2:].any() or support.mean()>.15:return None,dict(info,status='BAD_SUPPORT')
 payload,y=decode(delta);info['calls']+=1
 if y.shape!=A.shape or not np.isfinite(y).all():return None,dict(info,status='BAD_RESPONSE')
 actual=[1-rms((x-y)[region])/v for x,v in zip((P,N),n0)];guard=guard_fn(payload);info.update(actual=actual,guard=guard,relative_rms=rms(delta)/max(rms(base),1e-8))
 if min(actual)>=min_gain and guard.get('pass',False):return payload,dict(info,status='EXPERIMENTAL_APPLIED',applied=True)
 # If first candidate actually improved and stayed local, solve its measured
 # residual once more. Never correct a rejected guard or exceed total dose.
 if info['calls']<max_calls and guard.get('pass',False) and min(actual)>=.60:
  rr=((P-y)[region]*n0[1]+(N-y)[region]*n0[0])/(n0[0]+n0[1])
  dc=np.linalg.solve(gram+np.diag(.006*diag+.001*diag.mean()),J.T@rr)
  next_delta=delta+np.einsum('k,kcthw->cthw',dc,np.asarray(dirs[:len(coef)])).astype('f')
  fac=min(1.,.30*unit/max(rms(next_delta[:,support]),1e-8),.035*max(rms(base),1e-8)/max(rms(next_delta),1e-8));next_delta*=fac
  if np.isfinite(next_delta).all() and not np.any(next_delta[:,~support]):
   del payload
   payload,y=decode(next_delta);info['calls']+=1
   if y.shape==A.shape and np.isfinite(y).all():
    gains=[1-rms((x-y)[region])/v for x,v in zip((P,N),n0)];guard2=guard_fn(payload);info['refined_actual']=gains;info['refined_guard']=guard2
    if min(gains)>=min_gain and guard2.get('pass',False):return payload,dict(info,status='EXPERIMENTAL_APPLIED',applied=True,actual=gains,guard=guard2,relative_rms=rms(next_delta)/max(rms(base),1e-8))
 return None,dict(info,status='REJECT_ACTUAL')
