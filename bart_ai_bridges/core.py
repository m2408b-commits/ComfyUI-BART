"""BART AI Bridge Lab v0.1 — deterministic protocol, safety gates and VLM transport.

No latents or original video files are mutated. A learned model must be supplied
through an explicitly selected backend. Simulation is never labeled real inference.
"""
from __future__ import annotations

import base64
import io
import ipaddress
import json
import math
import re
import time
import urllib.parse
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from PIL import Image

ALLOWED_LENGTHS = (5, 22, 39)
VERSION = 'BART-AI-LAB-V01'
MAX_RESPONSE_BYTES = 65536


class ProtocolError(ValueError):
    pass


def _must(ok: bool, message: str):
    if not ok:
        raise ProtocolError(message)


def as_numpy(frames: Any, min_frames: int = 5) -> np.ndarray:
    """Accept ComfyUI's IMAGE [T,H,W,C] torch tensor or numpy, no in-place edits."""
    if hasattr(frames, 'detach'):
        frames = frames.detach().to(device='cpu').numpy()
    v = np.asarray(frames)
    _must(v.ndim == 4 and v.shape[-1] in (3, 4), 'IMAGE musí být [T,H,W,3/4].')
    _must(v.shape[0] >= min_frames and min(v.shape[1:3]) >= 8, f'Potřebuji alespoň {min_frames} snímků a 8×8 pixelů.')
    _must(np.issubdtype(v.dtype, np.number), 'IMAGE není číselný tensor.')
    _must(bool(np.isfinite(v).all()), 'IMAGE obsahuje NaN/Inf.')
    _must(v.dtype == np.uint8 or (np.min(v) >= 0 and np.max(v) <= 1.00001), 'IMAGE má neplatný rozsah.')
    if v.shape[-1] == 4:
        v = v[..., :3]
    return v


def thumb_rgb(frame: np.ndarray, side: int = 128) -> Image.Image:
    """Prepare small RGB thumbnails only; originals remain unchanged."""
    arr = frame
    if arr.dtype != np.uint8:
        arr = np.clip(np.asarray(arr) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, 'RGB').convert('RGB').resize((side, side), Image.Resampling.BILINEAR)


def image_evidence(frames: Any, anchor: Any | None = None) -> dict:
    video = as_numpy(frames)
    indices = sorted(set((0, max(0, len(video) - 39), max(0, len(video) - 22), max(0, len(video) - 5), len(video) - 1)))
    images = [thumb_rgb(video[i]) for i in indices]
    if anchor is not None:
        ref = as_numpy(anchor, min_frames=1)
        images.append(thumb_rgb(ref[-1]))
    def lum(im):
        x = np.asarray(im, dtype=np.float32) / 255.0
        return 0.2126*x[...,0] + 0.7152*x[...,1] + 0.0722*x[...,2]
    last_l = lum(images[len(indices)-1])
    first_l = lum(images[0])
    result = {
        'positions': indices,
        'luma_first': round(float(first_l.mean()), 5),
        'luma_last': round(float(last_l.mean()), 5),
        'contrast_last': round(float(np.percentile(last_l, 90)-np.percentile(last_l,10)),5),
        'available_frames': len(video),
        'candidate_lengths': [x for x in ALLOWED_LENGTHS if x <= len(video)],
        'thumbnail_count': len(images),
    }
    if anchor is not None:
        reference_l = lum(images[-1]); result['anchor_luma'] = round(float(reference_l.mean()),5)
        result['anchor_contrast'] = round(float(np.percentile(reference_l,90)-np.percentile(reference_l,10)),5)
    return result


def make_packet(frames: Any, *, clip_index: int, intent: str, scenario: str = 'none',
                anchor: Any | None = None, allow_simulation: bool = False,
                max_context: int = 39, next_scene: str = "", quality_priorities: str = "face, eyes, skin, lighting") -> dict:
    v = as_numpy(frames)
    _must(isinstance(clip_index, int) and clip_index >= 1, 'Neplatný index klipu.')
    _must(intent in ('continue', 'intentional_darken', 'new_shot'), 'Neznámý záměr scény.')
    _must(max_context in ALLOWED_LENGTHS, 'Limit musí být jeden z 5 / 22 / 39.')
    _must(isinstance(next_scene,str) and len(next_scene)<=2000, 'Scénář je příliš dlouhý.')
    _must(isinstance(quality_priorities,str) and len(quality_priorities)<=500, 'Priority jsou příliš dlouhé.')
    evidence = image_evidence(v, anchor)
    evidence['candidate_lengths'] = [x for x in evidence['candidate_lengths'] if x <= max_context]
    _must(bool(evidence['candidate_lengths']), 'Pro povolený limit není dostupná bezpečná H3 reference.')
    return {'version':VERSION, 'clip_index':clip_index,'intent':intent,
            'next_scene':next_scene,'quality_priorities':quality_priorities,
            'scenario':scenario if allow_simulation else 'none',
            'simulation_authorized':bool(allow_simulation),
            'frames':frames,'anchor':anchor,'evidence':evidence,
            'max_context':max_context}


def public_request(packet: dict, task: str) -> dict:
    _must(packet.get('version') == VERSION, 'Špatná verze packetu.')
    _must(task in ('motion','quality'), 'Neznámá AI úloha.')
    return {'protocol': VERSION, 'task':task, 'clip_index': packet['clip_index'],
            'intent':packet['intent'], 'next_scene':packet['next_scene'],
            'quality_priorities':packet['quality_priorities'], 'measurements':packet['evidence'],
            'constraints': {'contiguous_tail_only':True,
                            'must_include_last_frame': True,
                            'allowed_lengths': packet['evidence']['candidate_lengths'],
                            'no_unintended_brightness_change':True}}


MOTION_SYSTEM = '''Jsi vizuální poradce motoru BART Cinema. Na základě přiložených skutečných snímků a záměru scény zvol nejkratší souvislou koncovou referenci, která podle tebe zachová pohyb, identitu a prostředí. Neplánuj střih, pokud záměr je continue. Neodhaduji kvalitu pouze ze statistik; prohlédni snímky. Vrať POUZE platný JSON objekt ve tvaru {"task":"motion","status":"ok","recommended_frames":5|22|39,"confidence":0.0..1.0,"reason":"stručně","signals":["motion","identity"],"risk":"low"|"medium"|"high"}. Nabídnutá délka musí být v povolených délkách zadání; neslučuj nesouvisející snímky.'''
QUALITY_SYSTEM = '''Jsi obrazový poradce BART Cinema. Prohlédni skutečné snímky, jejich kontext, referenční světlo a záměr scény. Rozliš chtěné stmívání nebo nový záběr od nechtěného úbytku jasu, kontrastu, ostrosti a identity. Neodhaduj ztracené detaily; nemáš právo měnit latent. Vrať POUZE JSON {"task":"quality","status":"ok","assessment":"stable"|"degraded"|"intentional"|"uncertain","confidence":0.0..1.0,"reason":"stručně","brightness_drift":true|false,"contrast_drift":true|false,"detail_loss":true|false}. V případě nejistoty assessment=uncertain.'''


def vision_messages(packet: dict, task: str) -> list[dict]:
    req = public_request(packet, task)
    frames = as_numpy(packet['frames'])
    idx = req['measurements']['positions']
    content = [{'type':'text','text':json.dumps(req,ensure_ascii=False)}]
    for i in idx:
        im = thumb_rgb(frames[i])
        b = io.BytesIO(); im.save(b, format='JPEG',quality=78)
        content.append({'type':'text','text':f'video frame {i}/{len(frames)-1}'})
        content.append({'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(b.getvalue()).decode('ascii')}})
    if packet.get('anchor') is not None:
        ref = as_numpy(packet['anchor'], min_frames=1)
        b = io.BytesIO(); thumb_rgb(ref[-1]).save(b, format='JPEG',quality=78)
        content.append({'type':'text','text':'last approved quality anchor'})
        content.append({'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(b.getvalue()).decode('ascii')}})
    return [{'role':'system','content':MOTION_SYSTEM if task=='motion' else QUALITY_SYSTEM},
            {'role':'user','content':content}]


def _parse_json_response(raw: Any) -> dict:
    _must(isinstance(raw, str) and len(raw.encode('utf-8')) <= MAX_RESPONSE_BYTES, 'Neplatný nebo dlouhý JSON.')
    raw = raw.strip()
    if raw.startswith('```'):
        raw = re.sub(r'^```(?:json)?\s*','',raw,flags=re.I)
        raw = re.sub(r'\s*```$','',raw)
    obj = json.loads(raw)
    _must(isinstance(obj,dict),'Odpověď musí být objekt.')
    return obj


def validate_verdict(packet: dict, task: str, obj: dict) -> dict:
    _must(obj.get('task') == task and obj.get('status') == 'ok', 'Model nevrátil platný typ nebo stav.')
    c = obj.get('confidence')
    _must(type(c) in (float,int) and math.isfinite(float(c)) and 0 <= c <= 1,'Neplatná jistota.')
    _must(isinstance(obj.get('reason'),str) and 3<=len(obj['reason'])<=1200, 'Chybí zdůvodnění.')
    if task == 'motion':
        n = obj.get('recommended_frames')
        _must(type(n) is int and n in packet['evidence']['candidate_lengths'], 'Model vybral nepovolený počet snímků.')
        _must(obj.get('risk') in ('low','medium','high'), 'Chybí risk.')
        signals = obj.get('signals')
        _must(type(signals) is list and all(isinstance(s,str) and len(s)<=60 for s in signals) and len(signals)<=12, 'Neplatné signály.')
        result = {k:obj[k] for k in ('task','status','recommended_frames','confidence','reason','signals','risk')}
    else:
        _must(obj.get('assessment') in ('stable','degraded','intentional','uncertain'), 'Neplatný stav kvality.')
        for k in ('brightness_drift','contrast_drift','detail_loss'):
            _must(type(obj.get(k)) is bool, f'Neplatná hodnota {k}.')
        result = {k:obj[k] for k in ('task','status','assessment','confidence','reason','brightness_drift','contrast_drift','detail_loss')}
    return result


def scripted_model(packet: dict, task: str) -> str:
    """Synthetic model stub. Does NOT analyze actual images or train weights."""
    _must(packet['simulation_authorized'], 'Simulátor nesmí běžet nad produkčním packetem.')
    scenario = packet['scenario']
    allowed = packet['evidence']['candidate_lengths']
    if task == 'motion':
        suggested = {'still':5,'moving':22,'complex':39, 'darkening':22,'intentional_dark':22,
                     'unknown':39, 'blur':39}.get(scenario,39)
        length = min((n for n in allowed if n >= suggested),default=max(allowed))
        return json.dumps({'task':'motion','status':'ok','recommended_frames':length,'confidence':0.98 if scenario!='unknown' else 0.62,
            'reason':f'SIMULACE {scenario}: scénářová testovací odpověď, bez VLM inferencí.',
            'signals':['synthetic_fixture'], 'risk':'low' if scenario in ('still','moving','intentional_dark') else 'medium'})
    degraded = scenario in ('darkening','blur')
    assessment = 'intentional' if packet['intent']=='intentional_darken' or scenario=='intentional_dark' else 'degraded' if degraded else 'stable'
    return json.dumps({'task':'quality','status':'ok','assessment':assessment,'confidence':0.99,
        'reason':f'SIMULACE {scenario}: očekávaný výsledek scénáře, nikoli výsledek neuronového modelu.',
        'brightness_drift':scenario=='darkening', 'contrast_drift':scenario=='darkening', 'detail_loss':scenario=='blur'})


class _DenyRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise ProtocolError('Přesměrování mimo lokální model zakázáno.')


def query_local_openai(packet: dict, task: str, endpoint: str, model_name: str,
                       timeout_s: float = 45.0) -> str:
    """Only loopback local OpenAI-compatible VLM; never sends images to a remote host."""
    url = urllib.parse.urlparse(endpoint)
    _must(url.scheme=='http' and url.hostname is not None and not url.username and not url.password,
          'Povolen pouze lokální HTTP endpoint (127.0.0.1 / ::1).')
    try:
        ip = ipaddress.ip_address(url.hostname)
        _must(ip.is_loopback,'Adresa není loopback.')
    except ValueError:
        raise ProtocolError('Zadej číselnou loopback adresu, ne DNS název.') from None
    _must(url.path.endswith('/v1/chat/completions') and not url.query, 'Endpoint musí končit /v1/chat/completions.')
    _must(isinstance(model_name,str) and 1<=len(model_name)<=128, 'Chybí jméno modelu.')
    body = json.dumps({'model':model_name,'messages':vision_messages(packet,task),
                       'temperature':0,'max_tokens':300},ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(endpoint,body,headers={'Content-Type':'application/json'},method='POST')
    opener = urllib.request.build_opener(_DenyRedirect)
    with opener.open(req, timeout=timeout_s) as r:
        _must(int(getattr(r,'status',200)) == 200, 'Lokální VLM vrátil HTTP chybu.')
        response = r.read(1024*1024+1)
    _must(len(response)<=1024*1024,'VLM odpověď je příliš dlouhá.')
    data = json.loads(response)
    content = data['choices'][0]['message']['content']
    _must(isinstance(content,str),'Model musí vrátit textový JSON.')
    return content


def query_model(packet: dict, task: str, *, backend: str,
                model_response_json: str = '', endpoint: str = '', model_name: str = '') -> dict:
    started=time.perf_counter()
    try:
        if backend == 'simulation':
            raw = scripted_model(packet,task); source='SIMULATOR_NOT_AI'
        elif backend == 'external_json':
            raw = model_response_json; source='EXTERNAL_MODEL_UNVERIFIED'
        elif backend == 'local_vlm':
            raw = query_local_openai(packet, task, endpoint, model_name); source='LOCAL_VLM'
        else:
            raise ProtocolError('Neznámý typ propojení s modelem.')
        result = validate_verdict(packet,task,_parse_json_response(raw))
        result.update({'source':source,'protocol':VERSION,'ok':True,
                       'elapsed_ms':round((time.perf_counter()-started)*1000,3)})
        return result
    except (ProtocolError,ValueError,KeyError,TypeError,IndexError,urllib.error.URLError,TimeoutError,UnicodeError) as e:
        return {'protocol':VERSION,'task':task,'source':backend,'ok':False,
                'reason':f'AI BRIDGE ERROR: {type(e).__name__}: {str(e)[:320]}',
                'elapsed_ms':round((time.perf_counter()-started)*1000,3)}


def decide_motion(packet: dict, verdict: dict) -> dict:
    """Never promote a reference on an invalid/untrusted decision."""
    if not verdict.get('ok') or verdict.get('task')!='motion':
        return {'ready':False,'status':'HOLD','reason':'Neplatná odpověď modelu.','selected_frames':None}
    if verdict.get('source') == 'SIMULATOR_NOT_AI' and not packet['simulation_authorized']:
        return {'ready':False,'status':'HOLD','reason':'Produkční výběr nesmí vycházet ze simulace.','selected_frames':None}
    if verdict.get('confidence',0)<0.70 or verdict.get('risk')=='high':
        return {'ready':False,'status':'HOLD','reason':'Nízká jistota nebo vysoké riziko.','selected_frames':None}
    n=verdict['recommended_frames']; valid=packet['evidence']['candidate_lengths']
    if n not in valid or not (n>=5 and (n-5)%17==0):
        return {'ready':False,'status':'HOLD','reason':'Nesprávné zarovnání H3.','selected_frames':None}
    src=packet['frames']; tail=src[-n:]
    return {'ready':True,'status':'READY','reference_frames':n,'start_index':len(src)-n,
            'end_index':len(src)-1,'reason':verdict['reason'],
            'selected_frames':tail, 'model_source':verdict['source'],
            'clip_index':packet['clip_index']}


def decide_quality(packet: dict, verdict: dict) -> dict:
    """No latent edits. Quality axis is a safe gate / preflight intention."""
    if not verdict.get('ok') or verdict.get('task')!='quality':
        return {'ready':False,'status':'HOLD','axis_action':'NO_LATENT_EDIT','reason':'Neplatná VLM odpověď.'}
    if verdict.get('source') == 'SIMULATOR_NOT_AI' and not packet['simulation_authorized']:
        return {'ready':False,'status':'HOLD','axis_action':'NO_LATENT_EDIT','reason':'Simulace zakázaná pro produkční data.'}
    if verdict.get('confidence',0)<0.70 or verdict['assessment']=='uncertain':
        return {'ready':False,'status':'HOLD','axis_action':'NO_LATENT_EDIT','reason':'Nejistota kvality, nutné ověření.'}
    # Extra objective cross-check: this is a conservative safety guard, not a
    # substitute for VLM semantic scene understanding. Only compare to a
    # dynamically approved anchor on a continuing shot.
    e=packet['evidence']
    if packet['intent']=='continue' and 'anchor_luma' in e and e['anchor_luma']>0.02:
        ratio=e['luma_last']/e['anchor_luma']
        if ratio<0.82 and verdict['assessment']=='stable':
            return {'ready':False,'status':'HOLD','axis_action':'REVIEW_BRIGHTNESS_DRIFT',
                    'reason':f'Rozpor s modelem: jas vůči schválené referenci = {ratio:.3f}. Nesvětlovat automaticky.'}
    if verdict['assessment']=='degraded':
        return {'ready':False,'status':'HOLD','axis_action':'REQUEST_CLEAN_REFERENCE',
                'reason':'Model označil nechtěnou degradaci. Nevkládat zpět do paměti.'}
    if verdict['assessment']=='intentional' and packet['intent']=='continue':
        return {'ready':False,'status':'HOLD','axis_action':'NO_LATENT_EDIT',
                'reason':'Nesoulad plánované scény a modelu.'}
    return {'ready':True,'status':'READY', 'axis_action':'MONITOR_ONLY',
            'reason':'Model vyhodnotil stav jako přijatelný. Žádné zesvětlení ani zásah do latentu.'}


def gate_reference(motion:dict, quality:dict) -> Any:
    _must(motion.get('ready') is True and quality.get('ready') is True,
          'BART AI gate HOLD: pokračování nebylo schváleno oběma větvemi.')
    return motion['selected_frames']


def report_json(data:dict) -> str:
    return json.dumps({k:v for k,v in data.items() if k not in ('selected_frames','frames','anchor')},
                      ensure_ascii=False,indent=2,allow_nan=False)
