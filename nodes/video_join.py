"""Standalone file-based clip joining. No H3 or GPU dependencies."""
import json, os, re, shutil, subprocess, tempfile, uuid
from pathlib import Path
from fractions import Fraction
from . import upscale_studio as source, video_export as export

ROOT='BART_Long_Movie_30'
def defaults():return dict(files=[],excluded=[],mode='smart',format='mkv',name=ROOT+'_Final',quality=18,execute=False)
def parse(raw):
    d=defaults();x=json.loads(raw)
    if not isinstance(x,dict):raise ValueError('Invalid join settings')
    d.update({k:v for k,v in x.items() if k in d})
    if d['mode'] not in ('smart','copy','encode') or d['format'] not in ('mkv','mp4','mov'):raise ValueError('Invalid join mode/container')
    if not isinstance(d['files'],list) or len(d['files'])>300 or not all(isinstance(v,str) for v in d['files']):raise ValueError('Invalid clip list (max 300)')
    return d

def probe(path):
    exe=shutil.which('ffprobe')
    if not exe:raise RuntimeError('FFprobe must be available in PATH.')
    r=subprocess.run([exe,'-v','error','-show_streams','-show_format','-show_data_hash','sha256','-of','json',str(path)],capture_output=True,text=True,check=True,timeout=30)
    d=json.loads(r.stdout); streams=d['streams'];v=next((s for s in streams if s['codec_type']=='video' and not s.get('disposition',{}).get('attached_pic')),None);a=next((s for s in streams if s['codec_type']=='audio'),None)
    if not v:raise ValueError('No video: '+path.name)
    duration=float(d['format'].get('duration',v.get('duration',0)))
    fps=Fraction(v.get('avg_frame_rate','0/1'))
    if duration<=0 or fps<=0:raise ValueError('Invalid duration or FPS: '+path.name)
    hdr=v.get('color_transfer') in ('smpte2084','arib-std-b67') or v.get('color_primaries')=='bt2020'
    side=[]
    if hdr:
        q=subprocess.run([exe,'-v','error','-select_streams','v:0','-read_intervals','%+#1','-show_frames','-of','json',str(path)],capture_output=True,text=True,check=True,timeout=30)
        side=[s for f in json.loads(q.stdout).get('frames',[]) for s in f.get('side_data_list',[]) if s.get('side_data_type') in ('Mastering display metadata','Content light level metadata')]
    return dict(v=v,a=a,streams=streams,duration=duration,fps=str(fps),hdr=hdr,side=side)

def summary(p):
    v=p['v'];return dict(width=v['width'],height=v['height'],fps=p['fps'],duration=p['duration'],codec=v.get('codec_name'),hdr=p['hdr'],audio=bool(p['a']))

VKEY='codec_name profile level width height pix_fmt sample_aspect_ratio field_order color_range color_space color_transfer color_primaries chroma_location r_frame_rate avg_frame_rate time_base extradata_hash'.split()
AKEY='codec_name profile sample_fmt sample_rate channels channel_layout time_base extradata_hash'.split()
def signature(p):
    return (tuple(p['v'].get(k) for k in VKEY),tuple(p['a'].get(k) for k in AKEY) if p['a'] else None,tuple(s['codec_type'] for s in p['streams']),json.dumps(p['side'],sort_keys=True))
def compatible(ps,fmt):
    p=ps[0];v=p['v']['codec_name'];a=p['a']['codec_name'] if p['a'] else None
    if any(signature(q)!=signature(p) for q in ps):return False
    if any(len(q['streams'])!=1+bool(q['a']) for q in ps):return False
    if not p['v'].get('extradata_hash') and v in ('h264','hevc','av1'):return False
    if p['hdr'] and not (v=='hevc' and p['v'].get('pix_fmt')=='yuv420p10le' and p['v'].get('color_transfer')=='smpte2084' and p['v'].get('color_primaries')=='bt2020' and p['v'].get('color_space')=='bt2020nc' and {s.get('side_data_type') for s in p['side']}=={'Mastering display metadata','Content light level metadata'}):return False
    if fmt=='mkv':return True
    if fmt=='mp4':return v in ('h264','hevc','av1') and a in (None,'aac','mp3','alac')
    return v in ('h264','hevc','prores') and a in (None,'aac','alac','pcm_s16le','pcm_s24le')

def run_ff(args):
    import comfy.model_management as mm
    mm.throw_exception_if_processing_interrupted()
    # Poll the process; stderr goes to a file to avoid pipe deadlock.
    with tempfile.TemporaryFile() as err:
        p=subprocess.Popen(args,stdout=subprocess.DEVNULL,stderr=err)
        try:
            while p.poll() is None:
                mm.throw_exception_if_processing_interrupted()
                try:p.wait(timeout=.25)
                except subprocess.TimeoutExpired:pass
            if p.returncode:
                err.seek(0,2);err.seek(max(0,err.tell()-5000));raise RuntimeError(err.read().decode(errors='replace'))
        finally:
            if p.poll() is None:p.kill();p.wait()

def concat(exe,paths,dest):
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/'clips.ffconcat'
        # FFmpeg concat escaping; no shell invocation. Reject control characters.
        lines=['ffconcat version 1.0']
        for p in paths:
            s=p.resolve().as_posix()
            if any(c in s for c in '\r\n\x00'):raise ValueError('Invalid filename')
            lines.append("file '"+s.replace("'","'\\''")+"'")
        f.write_text('\n'.join(lines)+'\n',encoding='utf-8')
        run_ff([exe,'-nostdin','-v','error','-y','-f','concat','-safe','0','-i',str(f),'-map','0:v:0','-map','0:a:0?','-c','copy',*(['-movflags','+faststart'] if dest.suffix in ('.mp4','.mov') else []),str(dest)])

def encode(exe,paths,ps,dest,quality,owner):
    # SDR normalization only. Preserve aspect ratio, pad, resample to common fps and stereo audio.
    base=ps[0];w=base['v']['width']//2*2;h=base['v']['height']//2*2;fps=base['fps']
    audio=any(p['a'] for p in ps);fmt=dest.suffix[1:];ac=export.AUDIO[fmt]
    with tempfile.TemporaryDirectory() as tmp:
        prepared=[]
        for i,(p,m) in enumerate(zip(paths,ps)):
            source.emit('bart_join_status',owner,stage=1,state='active',message=f'{i+1}/{len(paths)}')
            t=Path(tmp)/f'{i:04d}.{fmt}';args=[exe,'-nostdin','-v','error','-y','-i',str(p)]
            if audio and not m['a']:args+=['-f','lavfi','-i','anullsrc=r=48000:cl=stereo']
            args+=['-map','0:v:0','-vf',f'scale={w}:{h}:force_original_aspect_ratio=decrease:force_divisible_by=2,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps}', '-c:v','libx264','-preset','medium','-crf',str(quality),'-pix_fmt','yuv420p','-threads','4']
            if audio:args+=['-map','0:a:0' if m['a'] else '1:a:0','-af','apad','-ar','48000','-ac','2','-c:a',ac,'-shortest']
            else:args+=['-an']
            run_ff(args+[str(t)]);prepared.append(t)
        source.emit('bart_join_status',owner,stage=1,state='done');source.emit('bart_join_status',owner,stage=2,state='active')
        concat(exe,prepared,dest)

class BartVideoJoin:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'settings':('STRING',{'default':json.dumps(defaults()),'multiline':False})},'hidden':{'unique_id':'UNIQUE_ID'}}
    RETURN_TYPES=('STRING',);RETURN_NAMES=('Soubor',);FUNCTION='run';CATEGORY='BART/Video';OUTPUT_NODE=True
    @classmethod
    def IS_CHANGED(cls,**kw):return float('nan')
    def run(self,settings,unique_id=None):
        # Empty settings are harmless in a normal workflow; standalone action sends selected clips.
        d=parse(settings);owner=str(unique_id)
        if not d['execute'] or not d['files']:return ('',)
        import folder_paths
        def state(i,s,msg=''):source.emit('bart_join_status',owner,stage=i,state=s,message=msg)
        stage=0;dest=None
        try:
            state(0,'active');paths=[source.resolve(p) for p in d['files']]
            if any('BART_JOINED' in p.parts for p in paths):raise ValueError('Joined movies cannot be used as source clips.')
            ps=[probe(p) for p in paths];can=compatible(ps,d['format']);copy=d['mode']!='encode' and can
            if d['mode']=='copy' and not can:raise ValueError('Clips are not compatible for lossless joining.')
            if not copy and any(p['hdr'] for p in ps):raise ValueError('HDR clips require compatible streams for lossless joining. Mixed or incompatible HDR clips are not re-encoded automatically.')
            state(0,'done');state(1,'skipped' if copy else 'active');stage=2 if copy else 1
            root=Path(folder_paths.get_output_directory()).resolve();out=root/ROOT/'BART_JOINED';out.mkdir(parents=True,exist_ok=True)
            if not out.resolve().is_relative_to(root):raise ValueError('Invalid output directory')
            name=re.sub(r'[^\w .-]','_',d['name']).strip(' .')[:100] or ROOT+'_Final';dest=out/(name+'_'+uuid.uuid4().hex[:8]+'.'+d['format'])
            exe=export.executable(d['format'],'h264',True) if not copy else (shutil.which('ffmpeg') or export.executable('mkv','h264',False))
            if copy:state(2,'active');concat(exe,paths,dest)
            else:encode(exe,paths,ps,dest,max(0,min(51,int(d['quality']))),owner)
            stage=2;state(2,'done');state(3,'done' if any(p['a'] for p in ps) else 'skipped');stage=4;state(4,'active')
            p=probe(dest);expected=sum(q['duration'] for q in ps)
            if abs(p['duration']-expected)>max(.25,len(ps)*.12):raise RuntimeError('Joined duration differs from source durations.')
            if ps[0]['hdr'] and (not p['hdr'] or p['side']!=ps[0]['side']):raise RuntimeError('HDR metadata not preserved.')
            if any(q['a'] for q in ps) and not p['a']:raise RuntimeError('Audio track missing.')
            descriptor=dict(filename=dest.name,subfolder=dest.parent.relative_to(root).as_posix(),type='output',**summary(p),mode='copy' if copy else 'encode')
            from ..native_cinema.output_cleanup import record_generated
            record_generated(dest)
            state(4,'done');source.emit('bart_join_result',owner,video=descriptor)
            return {'ui':{'videos':[descriptor]},'result':(str(dest),)}
        except BaseException:
            if dest:dest.unlink(missing_ok=True)
            state(stage,'error');raise

NODE_CLASS_MAPPINGS={'BartVideoJoin':BartVideoJoin}
NODE_DISPLAY_NAME_MAPPINGS={'BartVideoJoin':'Video Join Studio 𝘽𝘼𝙍𝙏'}
try:
    from server import PromptServer
    from aiohttp import web
    import asyncio
    @PromptServer.instance.routes.get('/bart/join/info')
    async def info_route(request):
        try:return web.json_response(await asyncio.to_thread(lambda:summary(probe(source.resolve(request.query.get('file',''))))))
        except Exception as e:return web.json_response({'error':str(e)},status=400)
except (ImportError,AttributeError):pass
