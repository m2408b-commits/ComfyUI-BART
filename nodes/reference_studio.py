"""Optional H3 references. Only enabled file paths are resolved or decoded."""
import json, os, re, hashlib, subprocess
from pathlib import Path

SLOTS = ('picture2','picture3','picture4','video1','video2','video3','audio1','audio2','audio3')
def defaults():
    return {'targets':{'image':True,'video':True},
            'pictures': {str(i):{'enabled':False,'file':''} for i in range(2,5)},
            'video':{'enabled':False,'selected':1,'slots':{str(i):{'file':'','start':0,'duration':15,'sound':True} for i in range(1,4)}},
            'audio':{'enabled':False,'selected':1,'slots':{str(i):{'file':'','start':0,'duration':15} for i in range(1,4)}}}

def parse(raw):
    d=json.loads(raw)
    if not isinstance(d,dict): raise ValueError('BART: neplatné nastavení referencí')
    base=defaults()
    t=d.get('targets',{})
    if isinstance(t,dict):
        for tk in ('image','video'):
            if tk in t: base['targets'][tk]=bool(t[tk])
    for i in range(2,5):
        x=d.get('pictures',{}).get(str(i),{}); base['pictures'][str(i)].update({k:x[k] for k in ('enabled','file') if k in x})
    for kind in ('video','audio'):
        x=d.get(kind,{}); b=base[kind]; b.update({k:x[k] for k in ('enabled','selected') if k in x})
        if b['selected'] not in (1,2,3): raise ValueError('BART: neplatný slot '+kind)
        for i in range(1,4):
            item=x.get('slots',{}).get(str(i),{}); b['slots'][str(i)].update({k:item[k] for k in b['slots'][str(i)] if k in item})
    return base

def active(d):
    for i,x in d['pictures'].items():
        if x['enabled']: yield 'picture',int(i),x
    for k in ('video','audio'):
        x=d[k]
        if x['enabled']: yield k,x['selected'],x['slots'][str(x['selected'])]

def resolve(name):
    import folder_paths
    if not isinstance(name,str) or not name.strip(): raise ValueError('aktivní slot je prázdný')
    root=Path(folder_paths.get_input_directory()).resolve()
    p=(root/name).resolve()
    if not p.is_relative_to(root) or not p.is_file(): raise ValueError('soubor není v ComfyUI/input: '+name)
    return p

def read_picture(path):
    from PIL import Image,ImageOps
    import numpy as np,torch
    with Image.open(path) as img:
        a=np.array(ImageOps.exif_transpose(img).convert('RGB'),dtype=np.float32)/255
    return torch.from_numpy(a).unsqueeze(0)

def timing(slot):
    start=float(slot.get('start',0)); duration=float(slot.get('duration',15))
    if not 0<=start<=86400 or not 0.25<=duration<=15: raise ValueError('čas musí být 0–86400 s, délka 0,25–15 s')
    return start,duration

def ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()

def read_audio(path,start,duration,optional=False):
    import numpy as np,torch
    args=[ffmpeg(),'-hide_banner','-loglevel','error','-nostdin','-ss',str(start),'-i',str(path),'-t',str(duration),'-map','0:a:0?','-vn','-ac','2','-ar','48000','-f','f32le','pipe:1']
    p=subprocess.run(args,capture_output=True,timeout=90)
    if p.returncode:
        err=p.stderr.decode(errors='replace')
        if optional and ('does not contain any stream' in err or 'matches no streams' in err): return None
        raise ValueError('dekódování zvuku: '+err[-500:])
    if not p.stdout:
        if optional:return None
        raise ValueError('soubor neobsahuje zvuk ve zvoleném úseku')
    a=np.frombuffer(p.stdout,dtype='<f4').copy().reshape(-1,2).T.copy()
    return {'waveform':torch.from_numpy(a).unsqueeze(0),'sample_rate':48000}

def read_video(path,slot):
    import imageio_ffmpeg,numpy as np,torch
    start,duration=timing(slot)
    # Fixed 24 fps and bounded preview/reference decoding; original file is untouched.
    gen=imageio_ffmpeg.read_frames(str(path),input_params=['-ss',str(start)],output_params=['-vf',"fps=24,scale='min(1280,iw)':'min(1280,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",'-t',str(duration),'-threads','2'])
    try:
        meta=next(gen); w,h=meta['size']; frames=[]
        for data in gen:
            frames.append(np.frombuffer(data,dtype=np.uint8).reshape(h,w,3))
            if len(frames)>=round(duration*24):break
    finally:gen.close()
    if len(frames)<5:raise ValueError('video musí mít nejméně 5 snímků při 24 FPS')
    video=torch.from_numpy(np.stack(frames)).float().div_(255)
    audio=read_audio(path,start,len(frames)/24,True) if slot.get('sound',True) else None
    return video,audio

def load(raw):
    d=parse(raw); out=[None]*12; mapping={'picture':{'1':1},'video':{},'audio':{},'video audio':{}}; pic=1; aud=0
    if not d.get('targets',{}).get('video',True):
        print('[BART REFERENCE STUDIO] Video routing OFF -> returning empty references to Video Director', flush=True)
        return (*out,json.dumps(mapping,ensure_ascii=False))
    for kind,i,slot in active(d):
        try:
            path=resolve(slot['file'])
            if kind=='picture':
                out[i-2]=read_picture(path);pic+=1;mapping['picture'][str(i)]=pic
            elif kind=='video':
                out[3+i-1],out[6+i-1]=read_video(path,slot);mapping['video'][str(i)]=1
                if out[6+i-1] is not None:aud+=1;mapping['video audio'][str(i)]=aud
            else:
                start,duration=timing(slot);out[9+i-1]=read_audio(path,start,duration);aud+=1;mapping['audio'][str(i)]=aud
        except Exception as e:raise ValueError(f'BART Reference Studio — {kind.title()} {i}: {e}') from e
    # Existing scripts may address a video soundtrack as Audio 1 if there is no standalone audio.
    if not mapping['audio'] and mapping['video audio']:mapping['audio']['1']=1
    return (*out,json.dumps(mapping,ensure_ascii=False))

TAG=re.compile(r'<\s*(Picture|Pic|Video\s+Audio|Video|Audio)\s+(\d+)\s*>',re.I)
def remap(prompt,raw):
    m=json.loads(raw)
    def replace(match):
        key=' '.join(match[1].lower().split());key='picture' if key=='pic' else key;n=match[2]
        if n not in m.get(key,{}):raise ValueError(f'BART Reference Studio: {match[0]} odkazuje na neaktivní nebo chybějící referenci.')
        name='Audio' if key=='video audio' else key.title()
        return f'<{name} {m[key][n]}>'
    return TAG.sub(replace,prompt)

class BartH3ReferenceStudio:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'settings':('STRING',{'default':json.dumps(defaults()),'multiline':False})}}
    RETURN_TYPES=('IMAGE',)*6+('AUDIO',)*6+('STRING',)
    RETURN_NAMES=('Picture 2','Picture 3','Picture 4','Video 1','Video 2','Video 3','Zvuk videa 1','Zvuk videa 2','Zvuk videa 3','Audio 1','Audio 2','Audio 3','Mapa referencí')
    FUNCTION='run';CATEGORY='BART/H3'
    def run(self,settings):return load(settings)
    @classmethod
    def IS_CHANGED(cls,settings):
        # Inactive filenames are never inspected. Changes on disk invalidate the active cache.
        try:
            parsed=parse(settings)
            if not parsed.get('targets',{}).get('video',True):
                return hashlib.sha256(repr((settings,'video_off')).encode()).hexdigest()
            entries=[]
            for k,i,s in active(parsed):
                p=resolve(s['file']);st=p.stat();entries.append((k,i,str(p),st.st_size,st.st_mtime_ns))
            return hashlib.sha256(repr((settings,entries)).encode()).hexdigest()
        except Exception:return float('nan')

class BartH3ReferencePromptMap:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'prompt':('STRING',{'forceInput':True}),'reference_map':('STRING',{'forceInput':True})}}
    RETURN_TYPES=('STRING',);RETURN_NAMES=('Prompt pro H3',);FUNCTION='run';CATEGORY='BART/H3'
    def run(self,prompt,reference_map):return (remap(prompt,reference_map),)

NODE_CLASS_MAPPINGS={'BartH3ReferenceStudio':BartH3ReferenceStudio,'BartH3ReferencePromptMap':BartH3ReferencePromptMap}
NODE_DISPLAY_NAME_MAPPINGS={'BartH3ReferenceStudio':'H3 Reference Studio 𝘽𝘼𝙍𝙏','BartH3ReferencePromptMap':'H3 Reference Prompt Map 𝘽𝘼𝙍𝙏'}

# A lightweight read-only listing of supported inputs for the UI, not an external file browser.
try:
    from server import PromptServer
    from aiohttp import web
    @PromptServer.instance.routes.get('/bart/reference-files')
    async def files(request):
        import folder_paths
        root=Path(folder_paths.get_input_directory()).resolve()
        groups={'picture':[], 'video':[], 'audio':[]}
        exts={'picture':{'.png','.jpg','.jpeg','.webp','.bmp','.tif','.tiff'},'video':{'.mp4','.mkv','.webm','.mov','.avi','.m4v'},'audio':{'.wav','.mp3','.flac','.ogg','.m4a','.aac','.opus'}}
        for p in root.rglob('*'):
            if not p.is_file() or not p.resolve().is_relative_to(root):continue
            for k,ext in exts.items():
                if p.suffix.lower() in ext:groups[k].append(p.relative_to(root).as_posix())
        return web.json_response({k:sorted(v,key=str.casefold) for k,v in groups.items()})
except (ImportError,AttributeError):pass
