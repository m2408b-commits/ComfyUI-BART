"""Experimental blind motion scanner: sequential local registration, no reference video.
Runs only on an explicit crop (not semantic face detection)."""
import numpy as np
from scipy.ndimage import gaussian_filter,gaussian_filter1d,uniform_filter,map_coordinates,zoom

def register(a,b,window=13):
    # motion from image a coordinates toward b; coarse 2x then native refine
    h,w=a.shape
    u=np.zeros((h,w),'f');v=u.copy()
    for scale in (.5,1.):
        x=zoom(a,scale,order=1);y=zoom(b,scale,order=1);H,W=x.shape;yy,xx=np.mgrid[:H,:W].astype('f')
        U=zoom(u,scale,order=1)*scale;V=zoom(v,scale,order=1)*scale
        for i in range(3):
            z=map_coordinates(y,[yy+V,xx+U],order=1,mode='nearest');r=x-z;gy,gx=np.gradient((x+z)*.5)
            def pool(q):return uniform_filter(q,size=max(5,int(window*scale)//2*2+1),mode='nearest')
            A,B,C,D,E=map(pool,(gx*gx,gy*gy,gx*gy,gx*r,gy*r));reg=.03*(A+B)+.05;det=(A+reg)*(B+reg)-C*C
            du=((B+reg)*D-C*E)/det;dv=((A+reg)*E-C*D)/det
            U+=np.clip(du,-2,2);V+=np.clip(dv,-2,2)
        u=zoom(U,(h/H,w/W),order=1)[:h,:w]/scale;v=zoom(V,(h/H,w/W),order=1)[:h,:w]/scale
    return np.stack((u,v),-1)

def scan(rgb):
    grey=np.mean(rgb,axis=-1,dtype=np.float32)
    vel=np.stack([register(a,b) for a,b in zip(grey[:-1],grey[1:])]);
    # Integrate local velocities and subtract slowly varying trajectories.
    # For modest face motion, Eulerian coordinates are an approximation.
    track=np.concatenate([np.zeros_like(vel[:1]),np.cumsum(vel,axis=0)],axis=0)
    jitter=track-gaussian_filter1d(track,2.2,axis=0,mode='nearest')
    # Edge attenuation: no extrapolation into absent temporal evidence.
    jitter[:3]=0;jitter[-3:]=0
    return jitter,vel

def detect_periodic(j):
    """Find one coherent local oscillation. The two temporal halves must agree.
    Fixed thresholds selected on the development clip, not evidence of generality."""
    from scipy.optimize import least_squares
    T,H,W,_=j.shape;f=np.fft.rfftfreq(T);win=np.hanning(T).astype('f')
    P=np.abs(np.fft.rfft(j*win[:,None,None,None],axis=0))**2;E=P.sum(-1)
    ratio=E/(E[f>.09].sum(0)[None]+1e-8)
    r=gaussian_filter(ratio,(0,3,3));r[(f<.18)|(f>.50)]=0;r[:,:14]=r[:,-14:]=0;r[:,:,:14]=r[:,:,-14:]=0
    k,cy,cx=np.unravel_index(r.argmax(),r.shape);peak=float(r[k,cy,cx]);info={'spectral_peak':peak,'frequency':float(f[k]),'center':[int(cy),int(cx)]}
    if peak<.27:return None,{**info,'status':'NO_PERIODIC_EVIDENCE'}
    yy,xx=np.mgrid[:H,:W];circle=(xx-cx)**2+(yy-cy)**2<45**2
    iy,ix=np.nonzero(circle);vals=j[:,iy,ix];
    # Refine frequency by coherent projection in a small patch; train first half.
    w=np.exp(-((ix-cx)**2+(iy-cy)**2)/(2*10**2));series=np.sum(vals*w[None,:,None],axis=1)/w.sum();t=np.arange(T)
    def design(fr,tt):return np.stack([np.cos(2*np.pi*fr*tt),np.zeros(len(tt)) if fr==.5 else np.sin(2*np.pi*fr*tt),np.ones(len(tt)),(tt-T/2)/T],1)
    tt=t[4:T//2]
    def loss(fr):
        A=design(fr,tt);y=series[tt];b=np.linalg.lstsq(A,y,rcond=None)[0];return np.mean((y-A@b)**2)
    fs=np.linspace(max(.18,f[k]-.012),min(.5,f[k]+.012),49);fr=float(fs[np.argmin([loss(q) for q in fs])]);rational=1/round(1/fr)
    if abs(fr-rational)<.0015:fr=rational
    info['frequency']=fr
    # Phase and spatial shape agreement on independent frame halves.
    def coef(ts):return np.linalg.lstsq(design(fr,ts),vals[ts].reshape(len(ts),-1),rcond=None)[0][:2].reshape(2,len(iy),2).transpose(1,0,2).reshape(len(iy),4)
    a,b=coef(t[4:T//2]),coef(t[T//2:-4]);
    # remove plane component in spatially peripheral samples
    M=np.stack([np.ones(len(iy)),(iy-cy)/45,(ix-cx)/45],1);per=((iy-cy)**2+(ix-cx)**2)>32**2
    def without_plane(v):return v-M@np.linalg.lstsq(M[per],v[per],rcond=None)[0]
    a,b=without_plane(a),without_plane(b);near=((iy-cy)**2+(ix-cx)**2)<22**2
    agree=float(np.sum(a[near]*b[near])/max(np.linalg.norm(a[near])*np.linalg.norm(b[near]),1e-8));info['half_agreement']=agree
    if agree<.70:return None,{**info,'status':'HALF_REJECT'}
    mean=(a+b)*.5
    def bump(p):return np.exp(-.5*((iy-p[0])/p[2])**2-.5*((ix-p[1])/p[3])**2)
    def solve(p,data):
        g=bump(p);q=(g[:,None]*data).sum(0)/max(np.sum(g*g),1e-8);return g[:,None]*q,q
    # fit shape on alternating pixels and validate held-out checkerboard
    tr=(ix+iy)%2==0;te=~tr
    def fit(p):
        g=bump(p);co=(g[tr,None]*mean[tr]).sum(0)/max(np.sum(g[tr]**2),1e-8);return (mean[tr]-g[tr,None]*co).ravel()
    fitp=least_squares(fit,[cy,cx,12,12],bounds=([max(2,cy-15),max(2,cx-15),3,3],[min(H-3,cy+15),min(W-3,cx+15),30,30]),max_nfev=24).x
    g=bump(fitp);co=(g[tr,None]*mean[tr]).sum(0)/max(np.sum(g[tr]**2),1e-8);expl=1-np.sum((mean[te]-g[te,None]*co)**2)/max(np.sum(mean[te]**2),1e-8);info.update({'heldout_fit':float(expl),'fit_shape':fitp.tolist(),'amplitude':float(np.linalg.norm(co))})
    if expl<.45 or np.linalg.norm(co)<.10:return None,{**info,'status':'SHAPE_REJECT'}
    # Optical registration is smoothed by LK window. Shrink broadening modestly.
    sy,sx=fitp[2:];G=np.exp(-.5*((yy-fitp[0])/sy)**2-.5*((xx-fitp[1])/sx)**2);G[G<.015]=0
    wave=design(fr,t)[:,:2]@co.reshape(2,2);wave[:3]=0;wave[-3:]=0
    return (wave[:,None,None,:]*G[None,:,:,None]).astype('f'),{**info,'status':'CANDIDATE'}



def inspect_eye_crop(frames,center,latent_shape):
    py=int(center[0]*frames.shape[1]/latent_shape[-2]);px=int(center[1]*frames.shape[2]/latent_shape[-1]);
    y=max(0,min(frames.shape[1]-128,py-64));x=max(0,min(frames.shape[2]-256,px-128));a=np.asarray(frames[:,y:y+128,x:x+256],dtype='f')*255
    j,_=scan(a);candidate,info=detect_periodic(j);info.update({'pixel_crop':[x,y,x+256,y+128],'diagnostic_only':True,'candidate_motion_rms':None if candidate is None else float(np.sqrt(np.mean(candidate*candidate)))})
    return info
