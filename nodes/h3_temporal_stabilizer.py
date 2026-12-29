"""Motion-compensated temporal detail stabilization for IMAGE batches."""
import torch
import numpy as np

class BartH3TemporalDetailStabilizer:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "enabled": ("BOOLEAN", {"default": True}), "strength": ("FLOAT", {"default": 0.35, "min": 0., "max": 1., "step": 0.05}), "detail_radius": ("FLOAT", {"default": 1.2, "min": 0.5, "max": 3., "step": 0.1}), "motion_guard": ("FLOAT", {"default": 0.035, "min": 0.005, "max": 0.15, "step": 0.005}), "flow_scale": ("FLOAT", {"default": 0.5, "min": 0.25, "max": 1., "step": 0.25})}}
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("IMAGE",)
    FUNCTION = "stabilize"
    CATEGORY = "BART/video"
    def stabilize(self, images, enabled=True, strength=0.35, detail_radius=1.2, motion_guard=0.035, flow_scale=0.5):
        if not enabled or strength == 0 or len(images) < 3:
            return (images,)
        import cv2
        import comfy.model_management as mm
        from comfy.utils import ProgressBar
        if images.ndim != 4 or images.shape[-1] != 3:
            raise ValueError("BART stabilizer expects IMAGE [N,H,W,3]")
        n,h,w,_ = images.shape
        sw,sh = max(16,round(w*flow_scale)),max(16,round(h*flow_scale))
        xx,yy = np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
        def frame(i):
            a=images[i].detach().cpu().float().numpy()
            g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
            small=cv2.resize(g,(sw,sh),interpolation=cv2.INTER_AREA)
            low=cv2.GaussianBlur(a,(0,0),detail_radius)
            return a,low,a-low,np.uint8(np.clip(small*255,0,255))
        def flow(a,b):
            f=cv2.calcOpticalFlowFarneback(a,b,None,0.5,3,21,3,5,1.2,0)
            f=cv2.resize(f,(w,h)); f[...,0]*=w/sw; f[...,1]*=h/sh
            return f
        def warp(a,x,y):
            return cv2.remap(a,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT101)
        out=torch.empty_like(images,device="cpu")
        out[0]=images[0].detach().cpu(); out[-1]=images[-1].detach().cpu()
        prev,cur,nxt=frame(0),frame(1),frame(2)
        bar=ProgressBar(n-2)
        for i in range(1,n-1):
            mm.throw_exception_if_processing_interrupted()
            a,low,detail,g=cur
            ds=[]; ws=[]
            for other in (prev,nxt):
                f=flow(g,other[3]); back=flow(other[3],g)
                x,y=xx+f[...,0],yy+f[...,1]
                err=np.linalg.norm(f+warp(back,x,y),axis=2)
                photo=np.mean(np.abs(low-warp(other[1],x,y)),axis=2)
                conf=np.exp(-((photo/motion_guard)**2)-((err/1.5)**2))
                conf*=((x>=0)&(x<=w-1)&(y>=0)&(y<=h-1))
                ds.append(warp(other[2],x,y)); ws.append(conf)
            # Require agreement of both neighbors; avoid one-sided ghosting and cuts.
            agreement=np.exp(-np.mean(np.abs(ds[0]-ds[1]),axis=2)/max(motion_guard,0.001))
            weight=(strength*np.minimum(ws[0],ws[1])*agreement)[...,None]
            target=(ds[0]+ds[1])*0.5
            delta=np.clip(target-detail,-0.06,0.06)
            out[i]=torch.from_numpy(np.clip(a+weight*delta,0,1)).to(out.dtype)
            bar.update(1)
            if i+2<n: prev,cur,nxt=cur,nxt,frame(i+2)
        return (out,)

NODE_CLASS_MAPPINGS={"BartH3TemporalDetailStabilizer": BartH3TemporalDetailStabilizer}
NODE_DISPLAY_NAME_MAPPINGS={"BartH3TemporalDetailStabilizer": "H3 Temporal Detail Stabilizer 𝘽𝘼𝙍𝙏"}
