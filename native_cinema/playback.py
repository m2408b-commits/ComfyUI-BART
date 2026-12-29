"""Independent approved-film playback; never modifies generation state."""
import asyncio, os, shutil, uuid
from .engine import project_at
from .core import StateError

class BartCinemaPlayback:
    @classmethod
    def INPUT_TYPES(cls): return {'required':{}}
    RETURN_TYPES=(); FUNCTION='noop'; CATEGORY='BART/Native Cinema'
    def noop(self): return ()

def selected(state, start, end):
    clips=state['approved']
    if not 1<=start<=end<=len(clips): raise ValueError('Rozsah musí obsahovat pouze schválené klipy.')
    return clips[start-1:end]

def render(name,start,end):
    from ..nodes import video_join as join
    p=project_at(name)
    with p.lock():
        s=p.read(); clips=selected(s,start,end)
        paths=[p.publish(a['objects']['video'],f'approved_{a["index"]:03d}') for a in clips]
        target=p.root/'renders'/f'playback_{s["revision"]:06d}_{start:03d}-{end:03d}.mp4'
        tmp=target.with_name(f'.{uuid.uuid4().hex}.mp4')
        ps=[join.probe(x) for x in paths]; copy=join.compatible(ps,'mp4')
        if not target.is_file():
            exe=shutil.which('ffmpeg') or join.export.executable('mp4','h264',True)
            try:
                if copy: join.concat(exe,paths,tmp)
                else: join.encode(exe,paths,ps,tmp,18,'playback')
                os.replace(tmp,target)
            finally: tmp.unlink(missing_ok=True)
        return {'filename':target.name,'subfolder':f'BART_V3/{name}/renders','type':'output','duration':join.probe(target)['duration'],'copy':copy}

def register():
    from server import PromptServer
    from aiohttp import web
    @PromptServer.instance.routes.post('/bart/v33/playback')
    async def playback(request):
        try:
            d=await request.json(); result=await asyncio.to_thread(render,str(d['project']),int(d['start']),int(d['end']))
            return web.json_response(result)
        except Exception as e: return web.json_response({'error':str(e)},status=400)
