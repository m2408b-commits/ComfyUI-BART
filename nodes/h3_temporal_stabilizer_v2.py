"""Motion-aligned four-phase detail consensus, CPU only."""
import numpy as np
from functools import lru_cache

def stabilize_frames(get_frame,n,strength=.80,detail_radius=1.2,motion_guard=.035,flow_scale=.5,sharpness_guard=1.0,period_mix=.85,progress=None):
    import cv2
    if n<3 or strength<=0:
        for i in range(n): yield get_frame(i)
        return
    h,w,_=get_frame(0).shape
    sw,sh=max(16,round(w*flow_scale)),max(16,round(h*flow_scale))
    xx,yy=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
    sx,sy=np.meshgrid(np.arange(sw,dtype=np.float32),np.arange(sh,dtype=np.float32))
    def warp(a,x,y): return cv2.remap(a,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT101)
    def energy(d):
        g=cv2.cvtColor(d,cv2.COLOR_RGB2GRAY)
        return cv2.boxFilter(g*g,-1,(9,9),normalize=True)
    @lru_cache(maxsize=5)
    def frame(i):
        a=np.ascontiguousarray(get_frame(i),dtype=np.float32)
        low=cv2.GaussianBlur(a,(0,0),detail_radius); d=a-low
        g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
        g=np.uint8(np.clip(cv2.resize(g,(sw,sh),interpolation=cv2.INTER_AREA)*255+.5,0,255))
        return a,low,d,g,energy(d)
    @lru_cache(maxsize=12)
    def adjacent(i,j): return cv2.calcOpticalFlowFarneback(frame(i)[3],frame(j)[3],None,.5,3,21,3,5,1.2,0)
    def flow(i,j):
        k=i+(1 if j>i else -1); f=adjacent(i,k)
        if k!=j: f=f+warp(adjacent(k,j),sx+f[...,0],sy+f[...,1])
        f=cv2.resize(f,(w,h)); f[...,0]*=w/sw; f[...,1]*=h/sh
        return f
    try:
        for i in range(n):
            a,low,d,_,ed=frame(i)
            if i==0 or i==n-1:
                yield a
                if progress: progress()
                continue
            accum=np.zeros_like(d); weights=np.zeros((h,w),np.float32); es=np.zeros_like(weights); near=[]
            for k,base in ((-1,1.),(1,1.),(-2,.5*period_mix),(2,.5*period_mix)):
                j=i+k
                if not 0<=j<n or base<=0: continue
                _,ol,od,_,oe=frame(j); f=flow(i,j); back=flow(j,i)
                x,y=xx+f[...,0],yy+f[...,1]
                err=np.linalg.norm(f+warp(back,x,y),axis=2)
                photo=np.mean(np.abs(low-warp(ol,x,y)),axis=2)
                conf=np.exp(-((photo/motion_guard)**2)-((err/1.5)**2))
                conf*=((x>=0)&(x<=w-1)&(y>=0)&(y<=h-1))
                wd=warp(od,x,y); conf*=np.exp(-np.mean(np.abs(wd-d),axis=2)/max(2*motion_guard,.001))
                if abs(k)==1: near.append(conf)
                q=conf*base; accum+=wd*q[...,None]; weights+=q; es+=warp(oe,x,y)*q
            target=accum/np.maximum(weights[...,None],1e-6)
            gate=np.minimum(near[0],near[1]) if len(near)==2 else np.zeros_like(weights)
            mix=d+(strength*gate)[...,None]*np.clip(target-d,-.06,.06)
            ref=(ed+es)/(1+weights)
            ratio=np.sqrt((ref+1e-6)/(energy(mix)+1e-6))
            gain=1+sharpness_guard*gate*(np.clip(ratio,.85,1.75)-1)
            restored=mix*gain[...,None]
            # Recover residual loss against motion-weighted temporal energy, with a small cap.
            actual=np.sqrt(energy(restored)+1e-6)
            wanted=np.sqrt(ref+1e-6)
            correction=float(np.clip(np.sum(wanted*gate)/max(np.sum(actual*gate),1e-6),.98,1.08))
            restored*=1+sharpness_guard*gate[...,None]*(correction-1)
            yield np.clip(low+restored,0,1).astype(np.float32,copy=False)
            if progress: progress()
    finally:
        frame.cache_clear(); adjacent.cache_clear()

class BartH3TemporalDetailStabilizerV2:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"images":("IMAGE",),"enabled":("BOOLEAN",{"default":True}),"strength":("FLOAT",{"default":.80,"min":0.,"max":1.,"step":.05}),"detail_radius":("FLOAT",{"default":1.2,"min":.5,"max":3.,"step":.1}),"motion_guard":("FLOAT",{"default":.035,"min":.005,"max":.15,"step":.005}),"flow_scale":("FLOAT",{"default":.5,"min":.25,"max":1.,"step":.25}),"sharpness_guard":("FLOAT",{"default":1.0,"min":0.,"max":1.,"step":.05}),"period_mix":("FLOAT",{"default":.85,"min":0.,"max":1.,"step":.05})}}
    RETURN_TYPES=("IMAGE",); RETURN_NAMES=("IMAGE",); FUNCTION="stabilize"; CATEGORY="BART/video"
    def stabilize(self,images,enabled=True,strength=.80,detail_radius=1.2,motion_guard=.035,flow_scale=.5,sharpness_guard=1.0,period_mix=.85):
        if not enabled or strength<=0 or len(images)<3: return (images,)
        if images.ndim!=4 or images.shape[-1]!=3: raise ValueError("BART V2 expects IMAGE [N,H,W,3]")
        import torch
        from comfy.utils import ProgressBar
        import comfy.model_management as mm
        out=torch.empty_like(images,device="cpu"); bar=ProgressBar(len(images))
        def get(i):
            mm.throw_exception_if_processing_interrupted(); return images[i].detach().cpu().float().numpy()
        def tick():
            mm.throw_exception_if_processing_interrupted(); bar.update(1)
        for i,a in enumerate(stabilize_frames(get,len(images),strength,detail_radius,motion_guard,flow_scale,sharpness_guard,period_mix,tick)): out[i]=torch.from_numpy(a)
        return (out,)
NODE_CLASS_MAPPINGS={"BartH3TemporalDetailStabilizerV2":BartH3TemporalDetailStabilizerV2}
NODE_DISPLAY_NAME_MAPPINGS={"BartH3TemporalDetailStabilizerV2":"H3 Temporal Detail Stabilizer V2 𝘽𝘼𝙍𝙏"}

class BartH3SavedLatentDecode:
    """Decode the H3 motion-context video tensor without running the diffusion model."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"vae":("VAE",),"latent_file":("STRING",{"default":"BART_Long_Movie_30/latents/clip_00001.safetensors"})}}
    RETURN_TYPES=("IMAGE",); RETURN_NAMES=("IMAGE",); FUNCTION="decode"; CATEGORY="BART/video"
    @classmethod
    def IS_CHANGED(cls,vae,latent_file):
        return float('nan')
    def decode(self,vae,latent_file):
        import os,torch,folder_paths
        from safetensors.torch import load_file
        path=os.path.abspath(os.path.join(folder_paths.get_output_directory(),latent_file))
        z=load_file(path,device='cpu').get('video')
        if z is None or z.ndim!=5 or z.shape[0]!=1 or z.shape[1]!=24:
            raise ValueError('BART: expected H3 motion-context video [1,24,T,H,W]')
        with torch.inference_mode():
            raw=vae.decode(z).detach().cpu()
            if raw.ndim==5 and raw.shape[0]==1: raw=raw[0]
            if raw.ndim!=4 or raw.shape[-1]!=3: raise RuntimeError(f'BART: unexpected decoded shape {tuple(raw.shape)}')
            return (raw.float().clamp(0,1),)
NODE_CLASS_MAPPINGS['BartH3SavedLatentDecode']=BartH3SavedLatentDecode
NODE_DISPLAY_NAME_MAPPINGS['BartH3SavedLatentDecode']='H3 Saved Latent Decode 𝘽𝘼𝙍𝙏'

class BartH3PNGOfflineSave:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"source_folder":("STRING",{"default":"BART_Long_Movie_30/diagnostika_VAE/FIX25"}),"source_prefix":("STRING",{"default":"offline_raw"}),"strength":("FLOAT",{"default":0.8,"min":0.,"max":1.,"step":0.05})}}
    RETURN_TYPES=(); FUNCTION="run"; OUTPUT_NODE=True; CATEGORY="BART/video"
    @classmethod
    def IS_CHANGED(cls,**kwargs): return float('nan')
    def run(self,source_folder,source_prefix,strength):
        from pathlib import Path
        from PIL import Image
        import folder_paths, re, uuid
        import comfy.model_management as mm
        from comfy.utils import ProgressBar
        root=Path(folder_paths.get_output_directory()); folder=root/source_folder
        files=sorted((f for f in folder.glob('*.png') if f.name.startswith(source_prefix)),key=lambda f:[int(x) if x.isdigit() else x for x in re.split(r'(\d+)',f.name)])
        if not files: raise RuntimeError(f'BART: no matching PNG in {folder}, prefix={source_prefix}')
        dest=root/'BART_Long_Movie_30'/'diagnostika_VAE'/'FIX26'/uuid.uuid4().hex[:8]; dest.mkdir(parents=True)
        print(f'[BART FIX26] {len(files)} source frames; saving to {dest}',flush=True)
        bar=ProgressBar(len(files))
        def get(i):
            mm.throw_exception_if_processing_interrupted()
            with Image.open(files[i]) as im: return np.asarray(im.convert('RGB'),dtype=np.float32)/255.
        count=0
        for i,a in enumerate(stabilize_frames(get,len(files),strength=strength)):
            mm.throw_exception_if_processing_interrupted()
            Image.fromarray(np.uint8(np.clip(a*255+.5,0,255))).save(dest/f'stabilized_{i+1:05d}.png')
            count+=1; bar.update(1)
            if count==1 or count%10==0: print(f'[BART FIX26] saved {count}/{len(files)}',flush=True)
        print(f'[BART FIX26] DONE {count}/{len(files)}: {dest}',flush=True)
        return {"ui":{"text":[f'Saved {count} PNG: {dest}']}}
NODE_CLASS_MAPPINGS['BartH3PNGOfflineSave']=BartH3PNGOfflineSave
NODE_DISPLAY_NAME_MAPPINGS['BartH3PNGOfflineSave']='H3 PNG Offline Save 𝘽𝘼𝙍𝙏'


class BartH3TemporalIntegrated(BartH3TemporalDetailStabilizerV2):
    @classmethod
    def INPUT_TYPES(cls):
        d=super().INPUT_TYPES(); d["required"]["save_png"]=("BOOLEAN", {"default":True}); return d
    def stabilize(self,images,enabled=True,strength=.80,detail_radius=1.2,motion_guard=.035,flow_scale=.5,sharpness_guard=1.0,period_mix=.85,save_png=True):
        import torch, folder_paths, uuid
        from pathlib import Path
        from PIL import Image
        import comfy.model_management as mm
        from comfy.utils import ProgressBar
        if not enabled: return (images,)
        if images.ndim!=4 or images.shape[-1]!=3: raise ValueError("BART expects NHWC RGB")
        dest=None
        if save_png:
            dest=Path(folder_paths.get_output_directory())/"BART_Long_Movie_30"/"diagnostika_VAE"/"FIX29"/uuid.uuid4().hex
            dest.mkdir(parents=True)
        out=torch.empty_like(images,device="cpu"); bar=ProgressBar(len(images))
        def get(i):
            mm.throw_exception_if_processing_interrupted()
            a=images[i].detach().cpu().float().numpy()
            return np.clip(np.floor(a*255+.5),0,255).astype(np.float32)/255.
        for i,a in enumerate(stabilize_frames(get,len(images),strength,detail_radius,motion_guard,flow_scale,sharpness_guard,period_mix)):
            mm.throw_exception_if_processing_interrupted()
            out[i]=torch.from_numpy(a)
            if dest is not None: Image.fromarray(np.uint8(np.clip(a*255+.5,0,255))).save(dest/f"stabilized_{i+1:05d}.png")
            bar.update(1)
        print(f"[BART FIX29] DONE {len(images)} frames; PNG: {dest}",flush=True)
        return (out,)
NODE_CLASS_MAPPINGS["BartH3TemporalIntegrated"]=BartH3TemporalIntegrated
NODE_DISPLAY_NAME_MAPPINGS["BartH3TemporalIntegrated"]="H3 Temporal Stabilizer FIX29 𝘽𝘼𝙍𝙏"
