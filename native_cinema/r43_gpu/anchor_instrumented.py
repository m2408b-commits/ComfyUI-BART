"""Experimental causal onset correction for trusted, aligned previous predictions.
This route is deliberately opt-in and does not replace existing temporal motor.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares
from ..r32_trial.cross_estimator import maps,flow,rms
from ..r32_trial.inverse import inverse
from ..r32_trial.refine_aperiodic import refine

def correct(history,c,priority,enabled=False):
 if not enabled:return c,np.zeros(c.shape[1:],bool),dict(status='OFF')
 if len(history)<3 or priority is None:return c,np.zeros(c.shape[1:],bool),dict(status='NO_REFERENCE')
 T,H,W=c.shape[1:];Y,X=np.mgrid[:H,:W]
 priority=np.asarray(priority)
 if priority.shape!=(T,H,W) or not np.isin(priority,np.arange(1,6)).all():raise ValueError("invalid priority")
 ret=maps(history,c,priority,patch=3)
 if ret is None:return c,np.zeros(c.shape[1:],bool),dict(status='NO_REFERENCE')
 ref,fields,hi,d=ret
 outside=priority<3
 ref_error=rms((ref-c)[:,outside])/max(rms(c[:,outside]),1e-8)
 # Prior prediction must be genuinely close in the untouched context.
 if ref_error>.095:return c,np.zeros(c.shape[1:],bool),dict(status='REFERENCE_NOT_STABLE',reference_error=ref_error)
 elig=(priority==5).any(0)
 good=elig&(d['z']>5.0)&(d['co']>.85)&(d['fit']>.12)
 score=d['score']*good
 cy,cx=np.unravel_index(score.argmax(),score.shape)
 if score[cy,cx]<2.0:return c,np.zeros(c.shape[1:],bool),dict(status='NO_EVIDENCE',score=float(score.max()))
 near=((Y-cy)**2+(X-cx)**2<=4)
 w=(score+.01*d['mag'])*near
 q=np.sum(hi.mean(0)*w[None,:,:,None],axis=(1,2))/max(w.sum(),1e-8)
 norm=np.sqrt(np.mean(np.sum(q[4:-4]**2,axis=-1)))
 if norm<.04:return c,np.zeros(c.shape[1:],bool),dict(status='NO_WAVE')
 wave=q/max(norm,1e-8)
 # Fine-scale shape from correlation with the confirmed high-frequency waveform.
 fine,_=flow(ref,c,patch=1)
 fine= fine-gaussian_filter(fine,(0,1.6,0,0,0),mode='nearest')
 a=np.mean(np.sum(fine.mean(0)[4:-4]*wave[4:-4,None,None,:],axis=-1),axis=0)
 roi=((Y-cy)**2+(X-cx)**2<=64)&(Y>0)&(Y<H-1)&(X>0)&(X<W-1)
 yy,xx=Y[roi],X[roi];target=a[roi]
 def bumpfun(p,y,x):
  amp,y0,x0,sy,sx,off,by,bx=p
  return amp*np.exp(-.5*((y-y0)/sy)**2-.5*((x-x0)/sx)**2)+off+by*(y-cy)/8+bx*(x-cx)/8
 lo=[.005,max(0,cy-2),max(0,cx-2),.5,.5,-1,-1,-1]
 hi2=[1.,min(H-1,cy+2),min(W-1,cx+2),5.5,5.5,1,1,1]
 init=np.clip([max(.03,a[cy,cx]),cy,cx,1.7,1.7,0,0,0],np.asarray(lo)+1e-5,np.asarray(hi2)-1e-5)
 f=least_squares(lambda p:bumpfun(p,yy,xx)-target,init,bounds=(lo,hi2),loss='soft_l1',f_scale=.025,max_nfev=70)
 p=f.x;plane=p[5]+p[6]*(Y-cy)/8+p[7]*(X-cx)/8
 bump=(bumpfun(p,Y,X)-plane)/p[0]
 D=np.stack([np.ones(len(yy)),(yy-cy)/8,(xx-cx)/8],axis=1)
 base=target-D@np.linalg.lstsq(D,target,rcond=None)[0]
 quality=1-np.sum((bumpfun(p,yy,xx)-target)**2)/max(np.sum(base*base),1e-8)
 if quality<.45:return c,np.zeros(c.shape[1:],bool),dict(status='BAD_SHAPE',quality=float(quality))
 # Fit actual subpixel displacement per time using the forward bilinear model.
 # Different channel partitions fitted independently; the clean anchor is not
 # copied into the output.  Normalize by cross-step residual scale.
 region=(bump>.035)&roi
 y,x=np.nonzero(region);B=bump[y,x][None]
 if len(y)<6:return c,np.zeros(c.shape[1:],bool),dict(status='SMALL_SUPPORT')
 scale=np.maximum(np.sqrt(np.mean((ref-c)**2,axis=(1,2,3))),.02)[:,None]
 rr=ref[:,:,y,x];obs=c[:,:,y,x]
 # fixed neighbors for forward mixing, relevant sign chosen inside model.
 rx={s:ref[:,:,y,x+s]-rr for s in (-1,1)}
 ry={s:ref[:,:,y+s,x]-rr for s in (-1,1)}
 rxy={(sx,sy):ref[:,:,y+sy,x+sx]-ref[:,:,y,x+sx]-ref[:,:,y+sy,x]+rr for sy in (-1,1) for sx in (-1,1)}
 out=np.zeros((2,T,2),'f');fits=np.zeros((2,T),'f')
 for t in range(3,T-2):
  for g in (0,1):
   ch=slice(g,None,2);sc=scale[ch]
   residual=(obs[ch,t]-rr[ch,t])/sc
   def err(q):
    ux,vy=q;sx=1 if ux>=0 else -1;sy=1 if vy>=0 else -1
    wx=np.clip(abs(ux)*B,0,.7);wy=np.clip(abs(vy)*B,0,.7)
    pred=(wx*rx[sx][ch,t]+wy*ry[sy][ch,t]+wx*wy*rxy[(sx,sy)][ch,t])/sc
    # weak prior toward the data-supported waveform; no clean target here.
    return (residual-pred).ravel()
   init=np.clip(q[t],-.5,.5)
   sol=least_squares(err,init,bounds=(-.65,.65),loss='soft_l1',f_scale=1.,max_nfev=18,diff_step=.005)
   out[g,t]=sol.x
   fits[g,t]=1-np.sum(err(sol.x)**2)/max(np.sum(residual**2),1e-8)
 # Channel agreement and high-frequency agreement with initial scanner.
 a,b=out;mean=out.mean(0);hp=mean-gaussian_filter(mean,(1.6,0),mode='nearest')
 def cos(a,b):return float(np.sum(a*b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-8))
 agreement=cos(a[4:-4],b[4:-4]);temporal=cos(hp[4:-4],q[4:-4])
 if agreement<.75 or temporal<.75 or np.min(np.mean(fits[:,4:-4],axis=1))<.035:
  return c,np.zeros(c.shape[1:],bool),dict(status='REJECT_FIT',agreement=agreement,temporal=temporal)
 # Estimate and remove only slowly varying bias attributable to denoising
 # prediction misregistration. Preserve a little long-period component.
 # Reject smooth or isolated motion, even when it differs from previous
 # predictions.  This is a conservative temporal guard, not semantics.
 series=mean[4:-4]-mean[4:-4].mean(0)
 e=np.sum(series*series,axis=-1);spread=float(np.sum(e)**2/max(np.sum(e*e)*len(e),1e-8))
 P=np.sum(abs(np.fft.rfft(series*np.hanning(len(series))[:,None],axis=0))**2,axis=-1)
 freq=np.fft.rfftfreq(len(series));hf=float(np.sum(P[freq>=.18])/max(np.sum(P[freq>=.045]),1e-8))
 # Additional independent repeated-direction reversal test, not a blanket
 # reduction in the high-frequency threshold. Preserve smooth and isolated motion.
 _,_,axes=np.linalg.svd(series,full_matrices=False)
 principal=series@axes[0];delta=np.diff(principal);strength=float(np.sqrt(np.mean(principal**2)))
 significant=(np.abs(delta[:-1])>.35*strength)&(np.abs(delta[1:])>.35*strength)
 reversals=float(np.sum(significant&(delta[:-1]*delta[1:]<0))/max(len(delta)-1,1))
 if not (hf>=.58 or (hf>=.40 and reversals>=.35)) or spread<.30:return c,np.zeros(c.shape[1:],bool),dict(status='REJECT_SMOOTH_OR_ISOLATED',hf=hf,spread=spread,reversals=reversals)
 # Blind recurrence detection on absolute reference-registered displacement.
 # Unlike early temporal scanners, use measured position rather than
 # integrated velocity, so we can recover the waveform with much less noise.
 ts=np.arange(4,T-4);mid=T//2
 choices=[]
 for period in range(2,min(17,T//3)):
  ta,tb=ts[ts<mid],ts[ts>=mid]
  if min(np.sum(ta%period==j) for j in range(period))<1 or min(np.sum(tb%period==j) for j in range(period))<1:continue
  pp=[]
  for tset in (ta,tb):
   pr=np.stack([mean[tset[tset%period==j]].mean(0) for j in range(period)])
   pp.append(pr-pr.mean(0))
  pa,pb=pp;pr=(pa+pb)*.5
  seq=pr[ts%period];target=mean[ts]-mean[ts].mean(0)
  rr=1-np.sum((seq-target)**2)/max(np.sum(target*target),1e-8)
  hc=cos(pa,pb)
  # Cross-predict every frame in the opposite half; a long period fitted
  # to just two cycles per half can otherwise mistake random jitter for
  # a recurring waveform. Evaluate each half independently.
  aa=mean[ta]-mean[ta].mean(0);bb=mean[tb]-mean[tb].mean(0)
  cv_a=1-np.sum((aa-pb[ta%period])**2)/max(np.sum(aa*aa),1e-8)
  cv_b=1-np.sum((bb-pa[tb%period])**2)/max(np.sum(bb*bb),1e-8)
  if rr>.55 and hc>.80 and min(cv_a,cv_b)>.65:
   choices.append((float(rr-.006*period),period,pr))
 period=0
 if choices:
  _,period,pr=max(choices,key=lambda a:a[0])
  U,S,Vt=np.linalg.svd(pr,full_matrices=False)
  if S[0]**2/max(np.sum(S*S),1e-8)>.90:pr=(U[:,:1]*S[:1])@Vt[:1]
  if period<=6:
   z=np.fft.rfft(pr,axis=0);h=np.zeros_like(z);h[1]=z[1]
   fund=np.fft.irfft(h,n=period,axis=0)
   if np.sum(fund*fund)/max(np.sum(pr*pr),1e-8)>.82:pr=fund
  mean=pr[np.arange(T)%period].astype('f')
 else:
  upd=refine(ref,c,p,mean,priority)
  if upd is not None:
   mean,bump,detail=upd
   region=(bump>.025)&roi
  else:
   mean-=.65*gaussian_filter(mean,(5.0,0),mode='nearest')
 field=mean[:,None,None,:]*bump[None,:,:,None]
 u,v=field[...,0].astype('f'),field[...,1].astype('f')
 m=region[None]&(np.hypot(u,v)>.006)&(priority>=3)
 m[:3]=False;m[-2:]=False
 if not m.any():return c,m,dict(status='NO_SUPPORT')
 # Check current against expected source under conservative gain, rather than
 # copying a reference tensor. No frame-to-frame averaging.
 local=region[None]&(priority>=3)
 # New regulator: validate displacement residual rather than distance
 # to an imperfect denoising reference (which may already lack sharpness).
 expected=field.astype('f')
 expected=expected-gaussian_filter(expected,(1.6,0,0,0),mode='nearest')
 core=local&(bump[None]>.20);core[:4]=False;core[-4:]=False
 den=np.sum(expected[core]**2)
 if den<1e-8:return c,np.zeros_like(m),dict(status='NO_CORE')
 def project(o):
  aq,_=flow(ref,o,patch=1)
  aq=aq-gaussian_filter(aq,(0,1.6,0,0,0),mode='nearest')
  return np.sum(aq[:,core]*expected[core][None],axis=(1,2))/den
 base=project(c)
 if np.min(base)<.3 or np.max(base)>2.0:return c,np.zeros_like(m),dict(status='REJECT_CURRENT')
 best=(np.inf,c,0.)
 for gain in (.65,.8,.9,1.,1.05,1.1,1.2):
  o=inverse(c,u*gain,v*gain,m)
  res=project(o)
  if (np.abs(res)>=np.abs(base)*.97).any():continue
  if not all(.97<=rms(np.diff(o,axis=ax))/max(rms(np.diff(c,axis=ax)),1e-8)<=1.075 for ax in (2,3)):continue
  value=float(np.max(np.abs(res-.04)))
  if value<best[0]:best=(value,o,gain)
 if best[2]==0:return c,np.zeros_like(m),dict(status='REJECT_DOSE')
 assert np.array_equal(best[1][:,~m],c[:,~m])
 return best[1],m,dict(field=np.stack([u*best[2],v*best[2]],-1),status='APPLIED',gain=best[2],agreement=agreement,temporal=temporal,quality=float(quality),hf=hf,spread=spread,reversals=reversals,reference_error=ref_error,period=period,refine_detail=locals().get('detail'),score=float(score.max()),peak=[int(cy),int(cx)],support=int(m.sum()))
