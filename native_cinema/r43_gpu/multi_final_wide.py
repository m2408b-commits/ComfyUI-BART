"""R36 full-frame late-onset localization; one inverse with nonoverlap arbitration."""
import numpy as np
from scipy.ndimage import maximum_filter
from .common import anchor,local_priority,inverse
from ..r32_trial.cross_estimator import maps,rms

def proposals(history,c,limit=12):
 T,H,W=c.shape[1:];global_context=np.ones((T,H,W),np.uint8)
 res=maps(history,c,global_context,patch=3)
 if res is None:return []
 ref,_,_,d=res
 if rms(ref-c)/max(rms(c),1e-8)>.095:return []
 score=d['score']*((d['z']>5)&(d['co']>.85)&(d['fit']>.12))
 score[:5]=score[-5:]=0;score[:,:5]=score[:,-5:]=0
 coords=np.argwhere((score==maximum_filter(score,size=5))&(score>=2.0))
 return [(int(y),int(x),float(score[y,x])) for y,x in sorted(coords,key=lambda xy:score[tuple(xy)],reverse=True)[:limit]]

def scan(history,c,priority=None,limit=12):
 if len(history)<3:return [],{'status':'NO_REFERENCE'}
 T,H,W=c.shape[1:]
 coords=proposals(history,c,limit)
 candidates=[];log=[]
 for y,x,strength in coords:
  if any((y-a['peak'][0])**2+(x-a['peak'][1])**2<36 for a in candidates):continue
  p=local_priority((T,H,W),y,x,5)
  o,mask,info=anchor(history,c,p,enabled=True)
  field=info.pop('field',None);log.append({'proposal':[y,x],**info})
  if field is None:continue
  field=np.where(mask[...,None],field,0)
  # If the accepted compact fit reaches its tile boundaries, expand the
  # local analysis region and rerun the original guarded estimator.
  a=np.linalg.norm(field,axis=-1).sum(0);Y,X=np.mgrid[:H,:W];den=max(a.sum(),1e-8)
  sy=np.sqrt(np.sum((Y-np.sum(Y*a)/den)**2*a)/den);sx=np.sqrt(np.sum((X-np.sum(X*a)/den)**2*a)/den)
  if max(sy,sx)>2.15:
   p2=local_priority((T,H,W),y,x,8);o2,m2,i2=anchor(history,c,p2,enabled=True);f2=i2.pop('field',None)
   if f2 is not None:
    f2=np.where(m2[...,None],f2,0);over=np.any(field!=0,axis=-1)&np.any(f2!=0,axis=-1);co=np.sum(field[over]*f2[over])/max(np.linalg.norm(field[over])*np.linalg.norm(f2[over]),1e-8)
    if co>.88 and i2['quality']>=info['quality']*.85:field=f2;info=i2;info['wide']=True
  candidates.append({'field':field,'peak':info['peak'],'strength':float(info['score']*info['agreement']*np.sqrt(info['quality'])),'source':'R33','info':info})
 return candidates,{'status':'CANDIDATES' if candidates else 'NO_CANDIDATE','candidates':log}

def compose(c,candidates,priority=None):
 T,H,W=c.shape[1:];f=np.zeros((T,H,W,2),'f');owner=np.full((T,H,W),-1,dtype=np.int16);quality=np.full((T,H,W),-np.inf,'f')
 accepted=[]
 for i,a in enumerate(sorted(candidates,key=lambda v:v['strength'],reverse=True)):
  field=a['field'];mask=np.any(field!=0,axis=-1);strength=a['strength'];take=mask&(strength>quality)
  if not take.any():continue
  # The stronger hypothesis wins overlap; no summing opposing vectors.
  f[take]=field[take];owner[take]=i;quality[take]=strength
  accepted.append({'peak':a['peak'],'source':a['source'],'support':int(take.sum()),'strength':strength})
 m=owner>=0
 o=inverse(c,f[...,0],f[...,1],m)
 assert np.array_equal(o[:,~m],c[:,~m])
 return o,{'status':'APPLIED' if m.any() else 'NO_CANDIDATE','accepted':accepted,'support':int(m.sum()),'changed':int(np.any(o!=c,axis=0).sum())}
