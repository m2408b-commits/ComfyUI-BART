"""BART export for SDR H3 VIDEO objects. No changes to native latent/audio paths."""
import functools
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import wave
from fractions import Fraction
from pathlib import Path

FORMATS = {'mp4': ('h264','h265','av1'), 'mkv': ('h264','h265','av1','vp9','ffv1'),
           'webm': ('vp9','av1'), 'mov': ('h264','h265','prores')}
ENCODERS = {'h264':'libx264','h265':'libx265','av1':'libaom-av1','vp9':'libvpx-vp9','ffv1':'ffv1','prores':'prores_ks'}
AUDIO = {'mp4':'aac','mkv':'flac','webm':'libopus','mov':'pcm_s16le'}
MUXERS = {'mp4':'mp4','mkv':'matroska','webm':'webm','mov':'mov'}

@functools.lru_cache(maxsize=1)
def binaries():
    paths = [shutil.which('ffmpeg')]
    try:
        import imageio_ffmpeg
        paths.append(imageio_ffmpeg.get_ffmpeg_exe())
    except (ImportError, RuntimeError, OSError):
        pass
    result = []
    for exe in dict.fromkeys(p for p in paths if p):
        try:
            options = subprocess.run([exe,'-hide_banner','-encoders'], capture_output=True, text=True, timeout=10, check=True).stdout
            enc = set(re.findall(r'^\s*[VAS][A-Z.]{5}\s+(\S+)', options, re.M))
            result.append((exe, enc))
        except (OSError, subprocess.SubprocessError):
            continue
    return tuple(result)

def executable(fmt, codec, with_audio=True):
    if fmt not in FORMATS or codec not in FORMATS[fmt]:
        raise ValueError(f'BART: incompatible container/codec: {fmt}/{codec}')
    required = {ENCODERS[codec]} | ({AUDIO[fmt]} if with_audio else set())
    for exe, available in binaries():
        if required <= available:
            return exe
    raise RuntimeError(f'BART: FFmpeg encoder missing: {", ".join(sorted(required))}. Install full FFmpeg or imageio-ffmpeg in the ComfyUI environment, restart, and retry.')

def available_pairs():
    return {f:[c for c in codecs if any({ENCODERS[c],AUDIO[f]} <= enc for _,enc in binaries())] for f,codecs in FORMATS.items()}

def video_options(codec, quality):
    # CRF is meaningful only on lossy rate-control encoders. ProRes uses fixed profile 3.
    if codec=='h264': return ['-pix_fmt','yuv420p','-preset','medium','-crf',str(quality)]
    if codec=='h265': return ['-pix_fmt','yuv420p','-preset','medium','-crf',str(quality),'-x265-params','pools=4:frame-threads=2:log-level=error']
    if codec=='av1': return ['-pix_fmt','yuv420p','-crf',str(quality),'-b:v','0','-cpu-used','6','-row-mt','1']
    if codec=='vp9': return ['-pix_fmt','yuv420p','-crf',str(quality),'-b:v','0','-deadline','good','-cpu-used','4','-row-mt','1']
    if codec=='ffv1': return ['-pix_fmt','bgr0','-level','3']
    if codec=='prores': return ['-pix_fmt','yuv422p10le','-profile:v','3']
    raise ValueError(codec)

def write_audio(audio, path, count, fps):
    import torch
    waveform=audio['waveform']; rate=int(audio['sample_rate'])
    if waveform.ndim!=3 or waveform.shape[0]!=1 or waveform.shape[1] not in (1,2) or rate<=0:
        raise ValueError('BART: expected mono/stereo AUDIO with batch size 1')
    # Match the video duration by trimming/padding only the end, never resampling time.
    samples=round(Fraction(count*rate,1)/fps)
    x=waveform[0,:,:samples].detach().float().cpu()
    if x.shape[1]<samples: x=torch.nn.functional.pad(x,(0,samples-x.shape[1]))
    pcm=(x.clamp(-1,1)*32767).round().to(torch.int16).T.contiguous().numpy().astype('<i2',copy=False)
    with wave.open(str(path),'wb') as out:
        out.setnchannels(x.shape[0]);out.setsampwidth(2);out.setframerate(rate);out.writeframes(pcm.tobytes())

def hdr_light_levels(frames, check=lambda:None):
    # PQ EOTF on max(R,G,B) per pixel; estimate content-light metadata in nits.
    maximum=average=0.
    for frame in frames:
        check(); x=frame.detach().float().clamp(0,1).amax(dim=-1).pow(1/78.84375)
        nits=( (x-.8359375).clamp(min=0)/(18.8515625-18.6875*x).clamp(min=1e-6) ).pow(1/.1593017578125)*10000
        maximum=max(maximum,float(nits.max()));average=max(average,float(nits.mean()))
    return max(1,min(10000,math.ceil(maximum))),max(1,min(10000,math.ceil(average)))

def verify_hdr(path,cll,fall):
    probe=shutil.which('ffprobe')
    if not probe:raise RuntimeError('BART HDR10: FFprobe není v PATH.')
    r=subprocess.run([probe,'-v','error','-select_streams','v:0','-read_intervals','%+#1','-show_streams','-show_frames','-of','json',str(path)],capture_output=True,text=True,timeout=60,check=True)
    d=json.loads(r.stdout);v=d['streams'][0];side=[x for f in d.get('frames',[]) for x in f.get('side_data_list',[])]+v.get('side_data_list',[])
    if not (v.get('codec_name')=='hevc' and v.get('pix_fmt')=='yuv420p10le' and v.get('color_primaries')=='bt2020' and v.get('color_transfer')=='smpte2084' and v.get('color_space')=='bt2020nc'):
        raise RuntimeError('BART HDR10: výstup nemá správný 10bit PQ/BT.2020 profil.')
    if not any(x.get('side_data_type')=='Mastering display metadata' for x in side) or not any(x.get('side_data_type')=='Content light level metadata' and int(x.get('max_content',-1))==cll and int(x.get('max_average',-1))==fall for x in side):
        raise RuntimeError('BART HDR10: chybí nebo nesouhlasí HDR metadata.')

def encode(components, dest, fmt, codec, quality, check=lambda:None, hdr_peak=0):
    import torch
    if not 0<=int(quality)<=51: raise ValueError('BART: CRF must be 0–51')
    frames=components.images; fps=Fraction(components.frame_rate).limit_denominator(100000)
    if frames.ndim!=4 or frames.shape[-1]!=3 or len(frames)<1 or fps<=0: raise ValueError('BART: invalid RGB video')
    count,h,w,_=frames.shape
    if codec!='ffv1' and (w%2 or h%2): raise ValueError('BART: codec requires even frame dimensions')
    exe=executable(fmt,codec,components.audio is not None)
    if hdr_peak:
        if fmt not in ('mkv','mp4') or codec!='h265' or not 400<=hdr_peak<=2000:raise ValueError('BART HDR10: H.265 Main10 v MKV/MP4, 400–2000 nitů')
        if not shutil.which('ffprobe'):raise RuntimeError('BART HDR10: FFprobe není v PATH.')
        cll,fall=hdr_light_levels(frames,check)
    with tempfile.TemporaryDirectory(prefix='bart-export-',dir=str(Path(dest).parent)) as tmp:
        tmp=Path(tmp); audio=tmp/'audio.wav'; output=tmp/('video.'+fmt); log=tmp/'ffmpeg.log'
        args=[exe,'-hide_banner','-loglevel','error','-nostdin','-y','-f','rawvideo','-pix_fmt','rgb48le' if hdr_peak else 'rgb24','-s',f'{w}x{h}','-r',f'{fps.numerator}/{fps.denominator}','-i','pipe:0']
        if components.audio is not None:
            write_audio(components.audio,audio,count,fps);args+=['-i',str(audio),'-map','0:v:0','-map','1:a:0','-c:a',AUDIO[fmt]]
            if AUDIO[fmt] in ('aac','libopus'):args+=['-b:a','192k']
        else:args+=['-map','0:v:0','-an']
        args+=['-c:v',ENCODERS[codec],'-threads','4']
        if hdr_peak:
            # Input is already BT.2020/PQ (RTXTrueHDR). Matrix/range conversion only.
            # Virtual mastering target: BT.2020 D65, selected peak, 0.005 nit minimum.
            params=f'pools=4:frame-threads=2:log-level=error:hdr10=1:repeat-headers=1:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:master-display=G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L({int(hdr_peak)*10000},50):max-cll={cll},{fall}'
            args+=['-pix_fmt','yuv420p10le','-profile:v','main10','-preset','medium','-crf',str(quality),'-x265-params',params,'-vf','scale=out_color_matrix=bt2020:out_range=tv','-colorspace','bt2020nc','-color_primaries','bt2020','-color_trc','smpte2084','-color_range','tv']
        else:args+=video_options(codec,int(quality))
        if not hdr_peak and codec!='ffv1':args+=['-vf','scale=out_color_matrix=bt709:out_range=tv','-colorspace','bt709','-color_primaries','bt709','-color_trc','iec61966-2-1','-color_range','tv']
        if fmt in ('mp4','mov'):args+=['-movflags','+faststart']
        if codec=='h265' and fmt in ('mp4','mov'):args+=['-tag:v','hvc1']
        args+=['-f',MUXERS[fmt],str(output)]
        with open(log,'wb') as stderr:
            p=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=stderr)
            try:
                for frame in frames:
                    check()
                    f=frame.detach().float().clamp(0,1)
                    if hdr_peak:raw=(f*65535).round().to(torch.int32).cpu().contiguous().numpy().astype('<u2',copy=False).tobytes()
                    else:raw=(f*255).round().to(torch.uint8).cpu().contiguous().numpy().tobytes()
                    p.stdin.write(raw)
                p.stdin.close()
                while p.poll() is None:check();time.sleep(.1)
                if p.returncode:raise RuntimeError('BART: FFmpeg export failed: '+log.read_text(errors='replace')[-3000:])
            except BaseException as e:
                if p.poll() is None:p.kill()
                p.wait()
                if p.stdin and not p.stdin.closed:p.stdin.close()
                if isinstance(e,BrokenPipeError):raise RuntimeError('BART: FFmpeg export failed: '+log.read_text(errors='replace')[-3000:]) from e
                raise
        if not output.is_file() or output.stat().st_size==0:raise RuntimeError('BART: no encoded output')
        if hdr_peak:verify_hdr(output,cll,fall)
        os.replace(output,dest)
    return {'hdr10':bool(hdr_peak),**({'maxcll':cll,'maxfall':fall,'mastering_peak':hdr_peak} if hdr_peak else {}),'width':int(w),'height':int(h),'duration':float(Fraction(count,1)/fps),'fps':float(fps),'codec':codec,'format':fmt}

class BartH3VideoExport:
    @classmethod
    def INPUT_TYPES(cls):
        # Pair selector is encoded in the codec combo so the UI can filter by installed FFmpeg.
        pairs=available_pairs(); choices=[f'{f}/{c}' for f,cs in pairs.items() for c in cs]
        return {'required':{'video':('VIDEO',),'filename_prefix':('STRING',{'default':'BART_Long_Movie_30/clip'}),
                            'encoding':(choices or ['mp4/h264'],{'default':'mp4/h264' if 'mp4/h264' in choices or not choices else choices[0]}),
                            'quality':('INT',{'default':18,'min':0,'max':51,'step':1})}}
    RETURN_TYPES=('VIDEO',);RETURN_NAMES=('video',);FUNCTION='save';CATEGORY='BART/Video';OUTPUT_NODE=True
    DESCRIPTION='SDR 8-bit video export with FFmpeg. Filtered container/codec pairs. Original VIDEO returned unchanged.'
    def save(self,video,filename_prefix,encoding,quality):
        import folder_paths
        from comfy.model_management import throw_exception_if_processing_interrupted
        if video.get_bit_depth()!=8:raise ValueError('BART export currently supports 8-bit SDR only. Use native SaveVideo for HDR or 10-bit sources.')
        fmt,codec=encoding.split('/')
        c=video.get_components(); h,w=c.images.shape[1:3]
        folder,name,counter,subfolder,_=folder_paths.get_save_image_path(filename_prefix,folder_paths.get_output_directory(),w,h)
        os.makedirs(folder,exist_ok=True)
        while True:
            filename=f'{name}_{counter:05d}_.{fmt}'; dest=Path(folder)/filename
            try:
                fd=os.open(dest,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd);break
            except FileExistsError:counter+=1
        try:meta=encode(c,dest,fmt,codec,quality,throw_exception_if_processing_interrupted)
        except BaseException:
            dest.unlink(missing_ok=True);raise
        from ..native_cinema.output_cleanup import record_generated
        record_generated(dest)
        return {'ui':{'videos':[{'filename':filename,'subfolder':subfolder,'type':'output',**meta}]},'result':(video,)}

NODE_CLASS_MAPPINGS={'BartH3VideoExport':BartH3VideoExport}
NODE_DISPLAY_NAME_MAPPINGS={'BartH3VideoExport':'H3 Video Export 𝘽𝘼𝙍𝙏'}
