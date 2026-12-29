"""Opt-in BART R37 reference audit. No correction of generated pixels."""
import hashlib
import json
import math
import uuid
from datetime import datetime
from pathlib import Path

CAP_AREA = 1536 * 864
MODES = ("A_MATCH", "B_MAX_CAPPED")

def capped_size(width, height):
    if width * height <= CAP_AREA:
        return width, height
    scale = math.sqrt(CAP_AREA / (width * height))
    return max(32, int(width * scale // 32) * 32), max(32, int(height * scale // 32) * 32)

def isolate_graph_settings(settings, preview, spiral_config):
    """Operate only on a fresh graph-local copy, not project/workflow state."""
    clean = dict(settings)
    bypassed = []
    for key in ("loras","optimization","studio_engine","refiner","latent_continuity_enabled"):
        if clean.pop(key, None):
            bypassed.append(key)
    if preview is not None:
        bypassed.append("preview")
    if spiral_config and spiral_config.get("enabled"):
        bypassed.append("spiral")
    return clean, bypassed

def active_config(project, ctx, layout, mode, characters, settings, forbidden):
    config = Path(__file__).resolve().parents[1] / "BART_R37_REF_TEST.json"
    if not config.is_file():
        return None
    opts = json.loads(config.read_text(encoding="utf-8-sig"))
    case = opts.get("case")
    if case not in MODES:
        raise ValueError("R37: invalid test case")
    if ctx["index"] != 1 or ctx.get("previous") or mode != "REFERENCE" or set(layout) != {"reference_image"} or characters:
        raise ValueError("R37: use a NEW project, clip 1, REFERENCE, Picture 1 only.")
    if forbidden:
        raise ValueError("R37: turn OFF motor, correction, refiner, LoRA, extra diagnostics and optimizers.")
    if settings.get("attempt", 0) != 0:
        raise ValueError("R37: use first attempt (0), fixed seed.")
    audit = {k: settings.get(k) for k in ("model","clip","video_vae","audio_vae","width","height","frames","steps","seed","sampler","scheduler","attempt")}
    audit.update(project=project, case=case, prompt=ctx.get("prompt"), ref_image_size="match" if case == "A_MATCH" else "max")
    if opts.get("phase_probe") is True:
        if case != "B_MAX_CAPPED":
            raise ValueError("R38: phase probe requires B_MAX_CAPPED.")
        audit["phase_probe"]=True
    audit["run_id"] = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + case + "_" + uuid.uuid4().hex[:8]
    return audit

def output_dir(run_id):
    import folder_paths
    if not run_id.replace("_","").isalnum():
        raise ValueError("R37: invalid run ID")
    p = Path(folder_paths.get_output_directory()) / "BART_R37_REFERENCE" / run_id
    p.mkdir(parents=True, exist_ok=True)
    return p

def array(x):
    return x.detach().float().cpu().contiguous().numpy()

def save_images(tensor, folder, prefix, limit):
    import numpy as np
    from PIL import Image
    if tensor.ndim < 3 or tensor.shape[-1] != 3:
        raise ValueError("R37: expected RGB tensor, got " + str(tuple(tensor.shape)))
    # Flatten optional leading batch/time axes, retain HWC.
    frames = tensor.reshape(-1, *tensor.shape[-3:])
    for index in range(min(limit, len(frames))):
        x = array(frames[index])
        png = np.round(np.clip(x, 0, 1)*255).astype(np.uint8)
        Image.fromarray(png, "RGB").save(folder / f"{prefix}_{index:03d}.png")
    return len(frames)

def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

class VaeAuditProxy:
    def __init__(self, base, folder, audit):
        self.base, self.folder, self.audit = base, folder, audit
        self.calls = 0

    def __getattr__(self, key):
        return getattr(self.base, key)

    def encode(self, pixels, *args, **kwargs):
        self.calls += 1
        tag = f"REF_{self.calls:02d}"
        self.audit.setdefault("vae_encodes", []).append(record := {"input_shape": list(pixels.shape), "prefix": tag})
        save_images(pixels, self.folder, tag + "_BEFORE_VAE", 1)
        z = self.base.encode(pixels, *args, **kwargs)
        record["latent_shape"] = list(z.shape) if hasattr(z, "shape") else None
        # Diagnostic only, uses the exact latent returned to H3. A failed
        # round-trip is recorded as incomplete, never counted as a valid test.
        try:
            restored = self.base.decode(z.clone())
            record["decoded_shape"] = list(restored.shape)
            save_images(restored, self.folder, tag + "_AFTER_VAE", 1)
            record["roundtrip"] = "OK"
            del restored
        except Exception as exc:
            record["roundtrip"] = "FAILED"
            record["error"] = str(exc)
            print("[BART R37] reference roundtrip FAILED: " + str(exc), flush=True)
        write_json(self.folder / "REFERENCE.json", self.audit)
        return z

class BartR37RefAudit:
    CATEGORY = "BART/internal"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "VAE")
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "vae": ("VAE",), "manifest": ("STRING",)}}
    def run(self, image, vae, manifest):
        audit = json.loads(manifest)
        folder = output_dir(audit["run_id"])
        if image.ndim != 4 or len(image) != 1 or image.shape[-1] != 3:
            raise ValueError("R37: expected exactly one RGB reference")
        h,w = image.shape[1:3]
        audit["source_shape"] = list(image.shape)
        audit["source_sha256_float32"] = hashlib.sha256(array(image).tobytes()).hexdigest()
        if audit["case"] == "B_MAX_CAPPED":
            tw,th = capped_size(w,h)
            if (tw, th) != (w,h):
                from comfy.utils import common_upscale
                image = common_upscale(image.movedim(-1,1), tw, th, "lanczos", "disabled").movedim(1,-1)
        audit["conditioning_image_shape"] = list(image.shape)
        audit["status"] = "WAITING_FOR_NATIVE_VAE"
        write_json(folder / "REFERENCE.json", audit)
        return (image, VaeAuditProxy(vae, folder, audit))

class BartR37FirstSecond:
    CATEGORY = "BART/internal"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE",)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "manifest": ("STRING",)}}
    def run(self, images, manifest):
        import numpy as np
        audit = json.loads(manifest)
        folder = output_dir(audit["run_id"])
        num = save_images(images, folder, "FRAME", 24)
        ref = json.loads((folder / "REFERENCE.json").read_text(encoding="utf-8"))
        encodes = ref.get("vae_encodes", [])
        stats = []
        prev = None
        for frame in images[:24]:
            rgb = array(frame)
            y = rgb @ np.array([.2126,.7152,.0722], dtype=np.float32)
            grad = float(np.mean(np.diff(y,axis=0)**2) + np.mean(np.diff(y,axis=1)**2))
            stats.append({"gradient_energy":grad,"frame_delta_rms":None if prev is None else float(np.sqrt(np.mean((y-prev)**2)))})
            prev = y
        ok = num >= 24 and len(encodes)==1 and encodes[0].get("roundtrip")=="OK"
        report = {"status":"CAPTURE_COMPLETE" if ok else "CAPTURE_INCOMPLETE", "reference":ref, "decoded_shape":list(images.shape), "fps":24, "captured_frames":min(24,num), "frame_statistics":stats, "note":"Gradient and frame differences are descriptive, not artifact or sharpness proof. No generated pixels modified."}
        write_json(folder/"R37_REPORT.json", report)
        print("[BART R37] " + report["status"] + ": " + str(folder), flush=True)
        return (images,)

NODE_CLASS_MAPPINGS = {c.__name__: c for c in (BartR37RefAudit, BartR37FirstSecond)}

# R38: opt-in diagnosis; full RGB phase statistics plus controlled decoder replay.
# No change to native LATENT, audio, generation or delivered image tensor.
def video_part(latent):
    import torch
    if not isinstance(latent,dict) or 'samples' not in latent:
        raise ValueError('R38: expected public LATENT dict')
    x=latent['samples']
    if getattr(x,'is_nested',False):
        parts=getattr(x,'tensors',None)
        if parts is None or len(parts)!=2:
            raise ValueError('R38: expected two native AV parts')
        x=parts[0]
    if not isinstance(x,torch.Tensor) or getattr(x,'is_nested',False) or x.ndim!=5 or x.shape[0]!=1 or x.shape[1]!=24:
        raise ValueError('R38: unsupported video latent layout; no guessing')
    if x.shape[2]<6:
        raise ValueError('R38: insufficient temporal latent cells')
    return x

def latent_controls(z,n=5):
    """Same first five latent cells, frozen interior cell, and linear interpolated latent.
    These are artificial controls, not replacement clips."""
    import numpy as np
    if z.ndim!=5 or z.shape[2]<=n or n<2 or not np.isfinite(z).all():
        raise ValueError('invalid control source')
    prefix=z[:,:,:n].copy()
    const=np.repeat(z[:,:,1:2],n,axis=2)
    a=np.linspace(0,1,n,dtype=np.float32)[None,None,:,None,None]
    ramp=(1-a)*z[:,:,1:2]+a*z[:,:,n:n+1]
    return (('NATIVE_PREFIX',prefix),('CONSTANT',const),('LINEAR_RAMP',ramp))

def phase_metrics(frames):
    """Compute full frame statistics on uncompressed float data and phase summaries."""
    import numpy as np
    if frames.ndim!=4 or frames.shape[-1]!=3 or len(frames)<2:
        raise ValueError('R38: expected THWC RGB')
    regions={'full':(0,0,1,1),'face':(.38,.25,.64,.76),'eyes':(.40,.39,.61,.535),'mouth':(.43,.58,.59,.72),'hair':(.34,.04,.68,.30)}
    h,w=frames.shape[1:3]
    acc={}
    for name,(x0,y0,x1,y1) in regions.items():
        prev=None;dd=[];grad=[]
        for frame in frames:
            y=array(frame)[round(y0*h):round(y1*h),round(x0*w):round(x1*w)]@np.array([.2126,.7152,.0722],np.float32)
            if not np.isfinite(y).all():raise ValueError('R38: nonfinite RGB')
            grad.append(float(np.mean(np.diff(y,axis=0)**2)+np.mean(np.diff(y,axis=1)**2)))
            if prev is not None:dd.append(float(np.sqrt(np.mean((y-prev)**2))))
            prev=y
        dd=np.asarray(dd);t=np.arange(1,len(frames));spans={}
        for span,sel in [('first17',t<=16),('all',t>0)]:
            if np.sum(sel)<4:continue
            groups=[dd[sel&(t%4==j)] for j in (1,2,3,0)]
            other=dd[sel&(t%4!=1)]
            ratio=float(np.median(groups[0])/np.median(other)) if len(other) and len(groups[0]) and np.median(other)>1e-8 else None
            spans[span]={'phase_median_rms':[float(np.median(g)) if len(g) else None for g in groups],
                         'phase1_to_other':ratio}
        acc[name]={'delta_rms':dd.tolist(),'gradient_energy':grad,'spans':spans}
    return acc

class BartR38LatentCapture:
    CATEGORY='BART/internal'
    FUNCTION='run'
    RETURN_TYPES=('LATENT',)
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'latent':('LATENT',),'manifest':('STRING',)}}
    def run(self,latent,manifest):
        import numpy as np
        audit=json.loads(manifest);folder=output_dir(audit['run_id']);report=folder/'R38_LATENT.json'
        try:
            if audit.get('phase_probe') is not True:raise ValueError('R38 marker not active')
            v=video_part(latent);z=array(v)
            if z.nbytes>128*1024**2 or not np.isfinite(z).all():raise ValueError('invalid or oversized latent')
            # FP32 is lossless for expected FP16/BF16/FP32 inputs. Fail closed otherwise.
            dtype=str(v.dtype)
            if dtype not in ('torch.float32','torch.float16','torch.bfloat16'):raise ValueError('unsupported dtype '+dtype)
            path=folder/'R38_FINAL_LATENT.npy'
            np.save(path,z,allow_pickle=False)
            write_json(report,{'status':'CAPTURED','shape':list(z.shape),'source_dtype':dtype,
                              'float32_sha256':hashlib.sha256(z.tobytes()).hexdigest()})
            print('[BART R38] Final native video latent captured; no correction.',flush=True)
        except Exception as exc:
            write_json(report,{'status':'FAILED','error':f'{type(exc).__name__}: {exc}'})
            print('[BART R38] capture failed: '+str(exc),flush=True)
        return (latent,)

class BartR38PhaseProbe:
    CATEGORY='BART/internal'
    FUNCTION='run'
    RETURN_TYPES=('IMAGE',)
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'images':('IMAGE',),'latent':('LATENT',),'vae':('VAE',),'manifest':('STRING',)}}
    def run(self,images,latent,vae,manifest):
        import numpy as np
        import torch
        import nodes
        audit=json.loads(manifest);folder=output_dir(audit['run_id'])
        result={'status':'PARTIAL','run_id':audit['run_id'],'method':'No changes to native image or latent. Control decodes use 5 temporal cells; not production output.',
                'controls':{}}
        try:
            if audit.get('phase_probe') is not True:raise ValueError('R38 marker not active')
            result['native_shape']=list(images.shape)
            result['native']=phase_metrics(images)
            write_json(folder/'R38_REPORT.json',result)
            cap=json.loads((folder/'R38_LATENT.json').read_text(encoding='utf-8'))
            if cap.get('status')!='CAPTURED':raise ValueError('native latent capture incomplete')
            z=np.load(folder/'R38_FINAL_LATENT.npy',allow_pickle=False)
            if hashlib.sha256(z.tobytes()).hexdigest()!=cap['float32_sha256']:raise ValueError('latent checksum mismatch')
            v=video_part(latent)
            if cap['source_dtype']!=str(v.dtype):raise ValueError('latent dtype mismatch')
            if list(z.shape)!=list(v.shape):raise ValueError('latent shape mismatch')
            result['native_latent_hash_verified']=True
            # Reuse actual VAEDecode interface, with only video tensor (no audio or nested mutation).
            klass=nodes.NODE_CLASS_MAPPINGS['VAEDecode']
            for name,control in latent_controls(z):
                try:
                    t=torch.from_numpy(np.ascontiguousarray(control)).to(dtype=v.dtype)
                    with torch.no_grad():
                        dec=getattr(klass(),klass.FUNCTION)(vae=vae,samples={'samples':t})[0]
                    if dec.ndim!=4 or dec.shape[-1]!=3 or dec.shape[0]<5 or tuple(dec.shape[1:3])!=tuple(images.shape[1:3]):raise ValueError('unexpected control shape')
                    info={'status':'OK','shape':list(dec.shape),'stats':phase_metrics(dec)}
                    if name=='NATIVE_PREFIX':
                        info['prefix_vs_full_rgb_rms']=[float(np.sqrt(np.mean((array(dec[k])-array(images[k]))**2))) for k in range(min(len(dec),len(images)))]
                    save_images(dec,folder,'R38_'+name,17)
                    result['controls'][name]=info
                    del dec,t
                except Exception as exc:
                    result['controls'][name]={'status':'FAILED','error':f'{type(exc).__name__}: {exc}'}
                    write_json(folder/'R38_REPORT.json',result)
                    # On OOM or unknown decoder failure avoid more allocations.
                    break
                write_json(folder/'R38_REPORT.json',result)
            if len(result['controls'])==3 and all(c['status']=='OK' for c in result['controls'].values()):result['status']='COMPLETE'
        except Exception as exc:
            result['error']=f'{type(exc).__name__}: {exc}'
        write_json(folder/'R38_REPORT.json',result)
        print('[BART R38] '+result['status']+'; original generated frames returned unchanged.',flush=True)
        return (images,)

NODE_CLASS_MAPPINGS.update({c.__name__:c for c in (BartR38LatentCapture,BartR38PhaseProbe)})
