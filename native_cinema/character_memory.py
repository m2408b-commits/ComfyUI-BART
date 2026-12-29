"""BART Character Memory V1: conservative, CPU-only character gallery.

Face suggestions are only candidates. A person becomes a persistent generation
reference after explicit approval and naming; no unknown face is silently given
an established character's identity. This module never changes Temporal Memory.
"""
from __future__ import annotations

import asyncio
import io
import json
import re
import time
import uuid
import threading
import concurrent.futures
import unicodedata
from pathlib import Path
from typing import Optional

from . import engine as e
from .core import atomic, canonical

# We inspect every decoded frame, not 18 evenly spaced screenshots.
MAX_FACES_PER_CLIP = 8
_SCAN_MUTEX = threading.RLock()
_SCAN_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix='BART_CPU_Faces')
_SCAN_INFLIGHT = set()
_SCAN_PROGRESS = {}



def _base(project: str) -> Path:
    p = e.project_at(project)
    target = p.root / 'character_memory'
    target.mkdir(parents=True, exist_ok=True)
    (target / 'images').mkdir(exist_ok=True)
    return target


def _default():
    return {'version': 1, 'characters': [], 'candidates': [], 'scanned': [], 'scan_errors': {}, 'scan_stats': {}, 'resolved_samples': []}


def load(project: str):
    location = _base(project) / 'index.json'
    if not location.exists():
        return _default()
    result = json.loads(location.read_text(encoding='utf-8'))
    if result.get('version') != 1:
        raise ValueError('BART Character Memory: neznámý formát databáze.')
    result.setdefault('scan_stats', {})
    result.setdefault('scan_errors', {})
    result.setdefault('resolved_samples', [])
    result.setdefault('characters', [])
    result.setdefault('candidates', [])
    return result


def save(project: str, data):
    atomic(_base(project) / 'index.json', canonical(data))


def scenario_names(fields):
    """Extract explicit @speaker labels; never infer identity from scene content.

    This is only a cast list. It deliberately does not tie any visual candidate
    to a role: user approval is always required for that operation.
    """
    if not isinstance(fields, dict):
        return []
    dialogue = str(fields.get('dialogue_script', ''))
    if len(dialogue) > 200_000:
        raise ValueError('BART Character: dialogový scénář je příliš dlouhý.')
    names = []
    folded = set()
    for match in re.finditer(r'^\s*@([^\r\n:]{1,80})\s*$', dialogue, flags=re.M):
        name = ' '.join(match.group(1).strip().split())
        if not name or not re.fullmatch(r"[^<>\x00-\x1f]{1,80}", name):
            continue
        key = _fold(name)
        if key not in folded:
            folded.add(key)
            names.append(name)
    return names[:60]


def _memory_write_guard(function):
    from functools import wraps
    @wraps(function)
    def guarded(*args, **kwargs):
        with _SCAN_MUTEX:
            return function(*args, **kwargs)
    return guarded


@_memory_write_guard
def ensure_roster(project: str, fields=None):
    """Idempotently create unassigned cast slots, never rewrite known identities."""
    if fields is None:
        p = e.project_at(project)
        if not p.state.is_file():
            return {'created': 0, 'names': []}
        fields = p.read().get('spec', {}).get('settings', {}).get('source', {})
    names = scenario_names(fields)
    if not names:
        return {'created': 0, 'names': []}
    data = load(project)
    existing = {_fold(x.get('name', '')) for x in data['characters']}
    created = 0
    for name in names:
        if _fold(name) in existing:
            continue
        data['characters'].append({'id': _next_character_id(data), 'name': name,
            'aliases': name, 'hair': '', 'clip_rules': '', 'approved': False,
            'first_clip': None, 'image': None, 'images': [], 'source': 'script',
            'identity_status': 'unassigned'})
        existing.add(_fold(name))
        created += 1
    if created:
        save(project, data)
    return {'created': created, 'names': names}


def _next_character_id(data):
    number = 1 + max((int(x['id'].split('_')[1]) for x in data['characters']
        if x.get('id', '').startswith('CHAR_') and x['id'][5:].isdigit()), default=0)
    return f'CHAR_{number:03d}'


def _candidate_key(clip_index, frame_index, rect):
    return f'{int(clip_index)}:{int(frame_index)}:{int(rect[0])//8}:{int(rect[1])//8}'


def assess_quality(image, face_rect=None, video_size=None, face_tile=None):
    """Low-cost CPU quality triage. NOT a certified face/identity validator."""
    cv2 = _cv2()
    import numpy as np
    a = np.asarray(image.convert('RGB'))
    height, width = a.shape[:2]
    if width < 24 or height < 24:
        return {'level': 'low', 'score': 0, 'reasons': ['Příliš malý výřez']}
    gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast = float(gray.std())
    brightness = float(gray.mean())
    reasons = []
    if min(width, height) < 70: reasons.append('Nízké rozlišení')
    if sharpness < 35: reasons.append('Rozmazání / nízká ostrost')
    if contrast < 24 or brightness < 30 or brightness > 227: reasons.append('Slabý kontrast nebo expozice')
    if face_rect is not None and video_size is not None:
        x,y,fw,fh = map(float, face_rect)
        vw,vh = video_size
        if min(x,y,vw-x-fw,vh-y-fh) < min(vw,vh)*.012:
            reasons.append('Tvář u okraje snímku – možný neúplný obličej')
        if min(fw,fh) < 64:
            reasons.append('Malá detekovaná tvář')
        if not .7 <= fw/max(1,fh) <= 1.4:
            reasons.append('Neobvyklé proporce detekce')
    # Secondary eye detector improves triage of mouth-only / partial false
    # positives. An invisible eye is NOT proof that this is another person;
    # it only downgrades the suggestion to require a human review.
    classifier = getattr(cv2, 'CascadeClassifier', None)
    if face_tile is not None and callable(classifier):
        model=Path(__file__).resolve().parent/'data'/'haarcascade_eye.xml'
        if model.is_file():
            eye_detector=classifier(str(model))
            if not eye_detector.empty():
                b=cv2.cvtColor(face_tile,cv2.COLOR_RGB2GRAY)
                eyes=eye_detector.detectMultiScale(b,scaleFactor=1.12,minNeighbors=3,minSize=(12,12))
                if len(eyes)<1:reasons.append('Oči se nepodařilo ověřit – zkontroluj úplnost obličeje')
    score = min(45, min(width,height)*.25) + min(35, sharpness*.09) + min(20,contrast*.28)
    level = 'low' if len(reasons) >= 2 or (min(width,height)<45 or sharpness<18) else 'review' if reasons else 'suitable'
    return {'level': level, 'score': round(score, 1), 'reasons': reasons, 'sharpness': round(sharpness,1), 'pixels': [width,height]}


def similarity_hints(project: str, candidate_image: str, characters, limit=3):
    """Optional visual likeness hints, not biometric recognition or auto-assignment.

    Uses CPU image statistics only. Highly unreliable for identity; UI MUST
    present them as unverified. Missing image/dependencies never block the UI.
    """
    try:
        import numpy as np
        from PIL import Image, ImageOps
        def signature(image_name):
            with Image.open(image_path(project,image_name)) as im:
                sample = ImageOps.fit(im.convert('RGB'), (24,24))
                v = np.asarray(sample, dtype='float32') / 255.0
                means = v.mean(axis=(0,1))
                luma = v.mean(axis=2)
                gray = (luma-luma.mean())/(luma.std()+.1)
                return means, gray
        cm, cg = signature(candidate_image)
        hints=[]
        for p in characters:
            if not p.get('approved') or not p.get('image'): continue
            best = 1e9
            for image_name in p.get('images', [])[-6:]:
                pm, pg = signature(image_name)
                best=min(best,float(((cm-pm)**2).mean())*2+float(((cg-pg)**2).mean())*.1)
            hints.append({'id': p['id'], 'name': p['name'], 'visual_distance': round(best,3)})
        return sorted(hints,key=lambda x:x['visual_distance'])[:limit]
    except (OSError,ValueError,ImportError,FileNotFoundError):
        return []


def image_path(project: str, name: str):
    if not re.fullmatch(r'[0-9a-f]{32}\.jpg', name or ''):
        raise ValueError('BART Character Memory: neplatný identifikátor obrázku.')
    path = _base(project) / 'images' / name
    if not path.is_file():
        raise FileNotFoundError(name)
    return path


def _jpg(project: str, image) -> str:
    name = uuid.uuid4().hex + '.jpg'
    bio = io.BytesIO()
    image.convert('RGB').save(bio, format='JPEG', quality=92, optimize=True)
    atomic(_base(project) / 'images' / name, bio.getvalue())
    return name


def _cv2():
    try:
        import cv2
        # Never activate the OpenCL device from this auxiliary detector.
        try:cv2.ocl.setUseOpenCL(False)
        except Exception:pass
        return cv2
    except ImportError as ex:
        raise RuntimeError('Pro CPU detekci a výřezy z videa je potřeba opencv-python (cv2). Již uložené reference zůstávají dostupné.') from ex


def _cascade(cv2):
    """Use bundled licensed CPU detector first; never depend on cv2.data.

    This is face *detection*, not person identification. Manual gallery
    approval remains mandatory for assigning an identity.
    """
    classifier_type = getattr(cv2, 'CascadeClassifier', None)
    if not callable(classifier_type):
        raise RuntimeError('Tato sestava OpenCV neposkytuje volitelný Haar detektor.')
    filename = 'haarcascade_frontalface_default.xml'
    local = Path(__file__).resolve().parent / 'data' / filename
    candidates = [local]
    haarroot = getattr(getattr(cv2, 'data', None), 'haarcascades', None)
    if haarroot:
        candidates.append(Path(haarroot) / filename)
    failures=[]
    for path in candidates:
        if not path.is_file():
            failures.append(f'{path}: soubor neexistuje')
            continue
        classifier=classifier_type(str(path))
        if classifier.empty():
            failures.append(f'{path}: detektor se nenačetl')
            continue
        return classifier
    raise RuntimeError('BART Character CPU: detekční model Haar není dostupný nebo se nedá načíst; '
                       + ' | '.join(failures))


def _decode_frames(path: Path, every: int = 0):
    """Sequentially decode EVERY frame; full RGB is retained only for current frame."""
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError('Nelze načíst schválené MP4 pro CPU analýzu.')
    try:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield idx, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            idx += 1
    finally:
        cap.release()


def _approved_record(project: str, clip_index: int):
    p = e.project_at(project)
    if not p.state.is_file():raise ValueError('Projekt zatím nemá schválené klipy.')
    state=p.read()
    record=next((x for x in state['approved'] if x['index']==clip_index),None)
    if record is None:raise ValueError('Požadovaný klip není schválený.')
    return p.publish(record['objects']['video'],f'approved_{clip_index:03d}'), p, record


def _get_frame(project: str, clip_index: int, frame_index: int):
    cv2=_cv2()
    path,_,_= _approved_record(project,clip_index)
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened():raise RuntimeError('Nelze načíst schválené MP4.')
    try:
        count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count>0 and not 0<=frame_index<count:raise ValueError('Snímek není v klipu.')
        if not 0<=frame_index<=10000:raise ValueError('Neplatné číslo snímku.')
        cap.set(cv2.CAP_PROP_POS_FRAMES,frame_index)
        okay,frame=cap.read()
        if not okay:raise ValueError('Snímek nelze dekódovat.')
        return cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    finally:cap.release()


def frame_jpeg(project: str, clip_index: int, frame_index: int):
    from PIL import Image
    rgb=_get_frame(project,clip_index,frame_index)
    image=Image.fromarray(rgb)
    image.thumbnail((1280,920))
    bio=io.BytesIO();image.save(bio,format='JPEG',quality=84)
    return bio.getvalue()


@_memory_write_guard
def manual_candidate(project: str, clip_index: int, frame_index: int, rect):
    import PIL.Image
    if not isinstance(rect,list) or len(rect)!=4:raise ValueError('Vyber obdélník postavy.')
    x,y,w,h=[float(v) for v in rect]
    if not all(0<=v<=1 for v in (x,y,w,h)) or w<.04 or h<.04 or x+w>1.001 or y+h>1.001:
        raise ValueError('Vyber platnou oblast obrazu.')
    rgb=_get_frame(project,clip_index,frame_index)
    height,width=rgb.shape[:2]
    box=(max(0,int(x*width)),max(0,int(y*height)),min(width,int((x+w)*width)),min(height,int((y+h)*height)))
    if box[2]-box[0]<20 or box[3]-box[1]<20:raise ValueError('Výřez je příliš malý.')
    image=PIL.Image.fromarray(rgb[box[1]:box[3],box[0]:box[2]])
    data=load(project)
    quality=assess_quality(image)
    data['candidates'].append({'id':uuid.uuid4().hex,'clip':clip_index,'frame':frame_index,
                               'image':_jpg(project,image),'score':quality['score'],'source':'manual',
                               'quality':quality,'sample_key':_candidate_key(clip_index,frame_index,box)})
    save(project,data)
    return {'ok':True}


def _crop(rgb, rect, scale=1.0):
    import PIL.Image
    h, w = rgb.shape[:2]
    x, y, fw, fh = [int(v) for v in rect]
    # Include hair, neck, and outer contours, not just the face patch.
    left = max(0, round(x - .5 * fw * scale))
    top = max(0, round(y - .65 * fh * scale))
    right = min(w, round(x + fw * (1.5 * scale)))
    bottom = min(h, round(y + fh * (1.8 * scale)))
    if right <= left or bottom <= top:
        raise ValueError('Neplatný výřez postavy.')
    return PIL.Image.fromarray(rgb[top:bottom, left:right]).copy()


def _face_quality_score(rgb, rect, det, cv2):
    """Resolution and sharpness measured in SOURCE pixels (never upscaled)."""
    h, w = rgb.shape[:2]
    x, y, fw, fh = map(int, rect)
    tile = rgb[max(y, 0):min(h,y+fh),max(x,0):min(w,x+fw)]
    if tile.size == 0:
        return -1., None
    gray = cv2.cvtColor(tile,cv2.COLOR_RGB2GRAY)
    focus = float(cv2.Laplacian(gray,cv2.CV_64F).var())
    contrast=float(gray.std())
    # Reward real detail, not only big blurry faces. Deemphasize noise spikes.
    sharpness = min(40., 7. * (max(focus,0.) ** .32))
    pixels = min(42., max(0.,min(fw,fh)-28)*.25)
    confidence = 12. * max(0.,min(1.,det.get('confidence', .5)))
    illumination = max(0., min(8., contrast*.19))
    border = min(x,y,w-x-fw,h-y-fh)
    penalty = 12. if border < min(w,h)*.007 else 0.
    return sharpness+pixels+confidence+illumination-penalty, tile


def _simple_descriptor(cv2,tile):
    """Fallback tracking descriptor, never used to bind established identity."""
    import numpy as np
    hist=[]
    small=cv2.resize(tile,(48,48),interpolation=cv2.INTER_AREA)
    for i in range(3):
        hist.append(cv2.calcHist([small],[i],None,[12],[0,256]).ravel())
    hist=np.concatenate(hist).astype('float32')
    hist/=max(1.,float(hist.sum()))
    return hist


def detect_candidates(project: str, clip_index: int, approved_path: Path):
    """CPU search on every frame; choose the sharpest native-res sample per track.

    This is not an identity classifier. Confirmed people are only suppressed on
    an unusually strong SFace match; an uncertain match remains visible to a human.
    """
    import numpy as np
    from .cpu_face_detector import CPUFaceFinder
    cv2 = _cv2()
    finder=CPUFaceFinder(cv2)
    with _SCAN_MUTEX:
        existing_people=list(load(project)['characters'])
    known=finder.known_features(project,existing_people,image_path)
    groups=[]
    start=time.monotonic()
    checked=raw_faces=rejected=known_suppressed=0
    embedding_count=0
    detector_ms=embedding_ms=0.0
    for frame_index,rgb in _decode_frames(approved_path):
        checked+=1
        if checked % 5 == 0:
            _SCAN_PROGRESS[(project,int(clip_index))] = checked
        h,w=rgb.shape[:2]
        _t=time.perf_counter();detections=finder.find(rgb);detector_ms+=(time.perf_counter()-_t)*1000
        raw_faces+=len(detections)
        for det in detections:
            rect=det['rect']
            value,tile=_face_quality_score(rgb,rect,det,cv2)
            if tile is None or min(rect[2:]) < 30:
                rejected+=1;continue
            _t=time.perf_counter();vec=finder.feature(rgb,det);embedding_ms+=(time.perf_counter()-_t)*1000
            if vec is not None:embedding_count+=1
            # A high-confidence, unambiguous previously-confirmed identity
            # is left out of NEW candidate proposals. Never assign automatically.
            likeness=finder.similar(vec,known)
            if likeness is not None and likeness[1]>=0.61 and likeness[1]-likeness[2]>=0.10:
                known_suppressed+=1
                continue
            desc=_simple_descriptor(cv2,tile)
            center=((rect[0]+rect[2]*.5)/max(w,1),(rect[1]+rect[3]*.5)/max(h,1))
            group=None
            best=-1.
            for g in groups:
                # Never merge two different detections in the same frame, even
                # if their descriptors are close. Human approval stays authoritative.
                if g['last_frame']==frame_index:continue
                if vec is not None and g['embedding'] is not None:
                    sim=float(np.dot(vec,g['embedding']))
                    if sim>=.58 and sim>best:
                        best=sim;group=g
                elif g['last_frame'] != frame_index and frame_index-g['last_frame']<=12:
                    # No biometric model: track only nearby temporal detections.
                    dx=abs(center[0]-g['center'][0]);dy=abs(center[1]-g['center'][1])
                    if dx<.22 and dy<.20:
                        dist=float(np.abs(desc-g['descriptor']).sum())
                        value_match=1-dist
                        if dist<.28 and value_match>best:
                            best=value_match;group=g
            if group is None:
                group={'score':-1.,'last_frame':frame_index,'center':center,
                       'descriptor':desc,'embedding':vec,'hits':0}
                groups.append(group)
            group['hits']+=1
            group['last_frame']=frame_index
            group['center']=center
            group['descriptor']=desc
            if vec is not None:
                group['embedding']=vec
            if value>group['score']:
                group.update({'score':float(value),'frame':int(frame_index),'rect':list(map(int,rect)),
                              'frame_size':[int(w),int(h)],'method':det['method'],
                              'confidence':float(det['confidence']),
                              'face_tile':tile.copy(),
                              'image':_crop(rgb,rect)})
    groups.sort(key=lambda g:(g['hits']>=2,g['score']+min(20.,g['hits']*2.)),reverse=True)
    # Rescan must not overwrite character approval or manual actions which
    # occurred while analysis was running. Save only after loading fresh state.
    created=0
    with _SCAN_MUTEX:
        data=load(project)
        resolved=set(data.get('resolved_samples',[]))
        existing=[c for c in data['candidates'] if c.get('clip')!=clip_index or c.get('source')=='manual']
        for g in groups[:MAX_FACES_PER_CLIP]:
            key=_candidate_key(clip_index,g['frame'],g['rect'])
            if key in resolved:continue
            quality=assess_quality(g['image'],g['rect'],g['frame_size'],
                                   g['face_tile'] if g['method'].startswith('Haar') else None)
            quality['detector']=g['method']
            quality['detection_confidence']=round(g['confidence'],3)
            # Very small/partial false positives never reach active memory.
            if min(g['rect'][2:])<50 and quality['level']=='suitable':
                quality['level']='review'
                quality.setdefault('reasons',[]).append('Malý obličej v původním snímku')
            existing.append({'id':uuid.uuid4().hex,'clip':int(clip_index),
                             'frame':g['frame'],'image':_jpg(project,g['image']),
                             'score':round(g['score'],2),'quality':quality,
                             'source':'cpu_yunet' if g['method']=='YuNet' else 'cpu_haar_multiview',
                             'sample_key':key})
            created+=1
        data['candidates']=existing
        data['scanned']=sorted(set(data['scanned']+[int(clip_index)]))
        data['scan_errors'].pop(str(clip_index),None)
        data.setdefault('scan_stats',{})[str(clip_index)]={
            'frames_checked':checked,'face_detections':int(raw_faces),
            'filtered_detections':rejected,'known_faces_suppressed':known_suppressed,
            'groups_detected':len(groups),'embedded_faces':embedding_count,
            'candidates_created':created,'elapsed_ms':round((time.monotonic()-start)*1000),
            'detector':finder.name,'yunet_variant':getattr(finder,'yunet_variant',None),'detection_ms':round(detector_ms),'embedding_ms':round(embedding_ms),
            'identity_filter':'SFace (vysoká jistota)' if known else 'bez biometrického filtru',
        }
        save(project,data)
    print(f'[BART CHARACTER CPU] klip={clip_index}: všech {checked} snímků, '
          f'detekcí={raw_faces}, známých vynecháno={known_suppressed}, '
          f'nových kandidátů={created}, {finder.name}, '
          f'čas={(time.monotonic()-start)*1000:.0f} ms; identity pouze po schválení',flush=True)
    return created


def _scan_worker(project,index):
    try:
        state=e.project_at(project).read()
        record=next((x for x in state['approved'] if x['index']==index),None)
        if record is None:return
        p=e.project_at(project).publish(record['objects']['video'],f'approved_{index:03d}')
        detect_candidates(project,index,p)
    except Exception as exc:
        try:
            with _SCAN_MUTEX:
                data=load(project)
                data['scan_errors'][str(index)]=str(exc)
                save(project,data)
        except Exception:pass
        print(f'[BART CHARACTER CPU] Klip {index}: sken selhal ({exc}); video zůstalo schválené.',flush=True)
    finally:
        with _SCAN_MUTEX:
            _SCAN_INFLIGHT.discard((project,int(index)))
            _SCAN_PROGRESS.pop((project,int(index)),None)


def on_approved(project: str, index: int):
    """Queue CPU work AFTER approval. Never block generation of the next clip."""
    try:
        from .temporal_r64 import is_character_cpu_enabled
        if not is_character_cpu_enabled():
            print(f'[BART CHARACTER CPU] SKIP (character_cpu_enabled=False) / clip {index}', flush=True)
            return
    except Exception:
        pass
    key=(project,int(index))
    with _SCAN_MUTEX:
        if key in _SCAN_INFLIGHT:return
        _SCAN_INFLIGHT.add(key)
        _SCAN_PROGRESS[key]=0
    try:
        _SCAN_EXECUTOR.submit(_scan_worker,project,int(index))
    except Exception:
        with _SCAN_MUTEX:
            _SCAN_INFLIGHT.discard(key)
            _SCAN_PROGRESS.pop(key,None)
        raise


@_memory_write_guard
def update(project: str, payload):
    data=load(project)
    op=payload.get('action')
    if op=='accept':
        cid=str(payload.get('candidate',''))
        candidate=next((x for x in data['candidates'] if x['id']==cid),None)
        if candidate is None:raise ValueError('Neznámý kandidát, obnov galerii.')
        quality=candidate.get('quality', {})
        if quality.get('level')=='low' and not payload.get('override_low_quality'):
            raise ValueError('Nízká kvalita snímku. Zvol lepší referenci nebo výslovně potvrď výjimku.')
        dest=str(payload.get('character',''))
        if dest:
            person=next((x for x in data['characters'] if x['id']==dest),None)
            if person is None:raise ValueError('Neznámá postava. Obnov galerii.')
            # A user explicitly selecting an ID is the ONLY authorization to link identity.
            if candidate['image'] not in person['images']:
                person['images']=(person['images']+[candidate['image']])[-12:]
            if not person.get('image'):
                person['image']=candidate['image']
            person['approved']=True
            person['identity_status']='confirmed'
            if person.get('first_clip') is None:person['first_clip']=candidate['clip']
        else:
            name=' '.join(str(payload.get('name','')).strip().split())
            if not (1<=len(name)<=80):raise ValueError('Vyplň jméno postavy (max. 80 znaků).')
            if any(_fold(x['name'])==_fold(name) for x in data['characters']):
                raise ValueError('Postava tohoto jména již existuje. Použij „Přiřadit existující postavě“.')
            data['characters'].append({'id':_next_character_id(data),'name':name,'aliases':name,
                'hair':'','clip_rules':'','approved':True,'first_clip':candidate['clip'],
                'image':candidate['image'],'images':[candidate['image']],
                'identity_status':'confirmed'})
        if candidate.get('sample_key'):
            data.setdefault('resolved_samples', []).append(candidate['sample_key'])
        data['candidates']=[x for x in data['candidates'] if x['id']!=cid]
    elif op=='edit':
        pid=str(payload.get('character',''))
        person=next((x for x in data['characters'] if x['id']==pid),None)
        if person is None:raise ValueError('Neznámá postava.')
        for field,limit in [('name',80),('aliases',320),('hair',100),('clip_rules',160)]:
            if field in payload:
                value=str(payload[field]).strip()
                if len(value)>limit:raise ValueError(f'Příliš dlouhé pole {field}.')
                if field=='name' and (not value or any(_fold(c['name'])==_fold(value) and c['id']!=pid for c in data['characters'])):
                    raise ValueError('Jméno je prázdné nebo ho už používá jiná postava.')
                person[field]=value
        _clip_allowed(person,1)  # Validate ranges before committing to disk.
        if 'approved' in payload:
            if payload['approved'] and not person.get('image'):
                raise ValueError('Nejdřív přiřaď postavě fotografii, nelze schválit prázdnou identitu.')
            person['approved']=bool(payload['approved'])
        if 'image' in payload:
            if payload['image'] not in person['images']:raise ValueError('Neznámá reference.')
            person['image']=payload['image']
    elif op=='dismiss':
        cid=str(payload.get('candidate',''))
        candidate=next((x for x in data['candidates'] if x['id']==cid),None)
        if candidate and candidate.get('sample_key'):
            data.setdefault('resolved_samples', []).append(candidate['sample_key'])
        data['candidates']=[x for x in data['candidates'] if x['id']!=cid]
    elif op=='clear_scan':
        index=int(payload.get('clip',0))
        data['scanned']=[x for x in data['scanned'] if x!=index]
        data.setdefault('scan_stats', {}).pop(str(index), None)
        data['scan_errors'].pop(str(index),None)
    else:raise ValueError('Neznámá operace.')
    # Keep resolved samples bounded; all of this is per-project only.
    data['resolved_samples']=list(dict.fromkeys(data.get('resolved_samples',[])))[-4000:]
    save(project,data)
    return {'ok':True,'message':'Změna postavy byla bezpečně uložena.',
            'characters':len(data['characters']),'candidates':len(data['candidates'])}


@_memory_write_guard
def import_master_character(project: str, name: str):
    """Explicitly register the original Picture 1 as a known character.

    This is user-assigned identity, not automatic biometric verification.
    Repeating it is idempotent and never produces a second copy.
    """
    import numpy as np
    from PIL import Image
    name=str(name).strip()
    if not 1 <= len(name) <= 80:
        raise ValueError('Zadej jméno hlavní postavy (max. 80 znaků).')
    p=e.project_at(project)
    if not p.state.is_file():
        raise ValueError('Nejprve založ projekt s hlavní referenční fotografií.')
    state=p.read()
    master_key=state['spec']['master']
    content=e.unpack(p.get(master_key))
    source=content.get('reference_image')
    if source is None or getattr(source,'ndim',0)!=4 or source.shape[-1]!=3:
        raise ValueError('Projekt neobsahuje původní Picture 1; nelze importovat.')
    data=load(project)
    existing=next((x for x in data['characters'] if x.get('master_key')==master_key),None)
    if existing is not None:
        return {'ok':True,'character_id':existing['id'],'already_exists':True}
    image=np.asarray(source[0].detach().cpu().clamp(0,1).mul(255).byte())
    image_id=_jpg(project,Image.fromarray(image,'RGB'))
    placeholder=next((x for x in data['characters'] if _fold(x.get('name',''))==_fold(name)),None)
    if placeholder is not None:
        if placeholder.get('images') and placeholder.get('master_key')!=master_key:
            raise ValueError('Postava má jiné reference. Použij „Přiřadit existující postavě“.')
        placeholder.update({'approved':True,'image':image_id,'images':[image_id],
                            'master_key':master_key,'first_clip':1,'identity_status':'confirmed'})
        pid=placeholder['id']
    else:
        pid=_next_character_id(data)
        data['characters'].append({'id':pid,'name':name,'aliases':name,'hair':'',
            'clip_rules':'','approved':True,'first_clip':1, 'image':image_id,
            'images':[image_id],'master_key':master_key,'identity_status':'confirmed'})
    save(project,data)
    return {'ok':True,'character_id':pid,'already_exists':False}


def _fold(text):
    text=unicodedata.normalize('NFKD',str(text))
    return ''.join(ch for ch in text if not unicodedata.combining(ch)).casefold()


def character_matches(text, person):
    scene=_fold(text)
    options=[person.get('name','')]+re.split(r'[,;|\n]',person.get('aliases',''))
    for option in options:
        name=_fold(option).strip()
        if len(name)<4:continue
        if re.search(r'(?<!\w)'+re.escape(name)+r'(?!\w)',scene):return True
        # Inflected Czech first/last names: Marie / Marii, maminka / maminky.
        for token in name.split():
            if len(token)>=5 and re.search(r'(?<!\w)'+re.escape(token[:max(4,len(token)-2)])+r'\w*',scene):return True
    return False


def _clip_allowed(person, clip_index):
    rules=str(person.get('clip_rules','')).strip()
    if not rules or clip_index is None:return None
    indexes=set()
    for token in re.split(r'[,; ]+',rules):
        if not token:continue
        match=re.fullmatch(r'(\d+)(?:-(\d+))?',token)
        if not match:raise ValueError(f'BART Character: neplatný rozsah klipů {token}. Použij např. 7,9-11,19.')
        a=int(match[1]);b=int(match[2] or a)
        if a<1 or b>30 or b<a:raise ValueError('BART Character: čísla klipů musí být 1–30.')
        indexes.update(range(a,b+1))
    return clip_index in indexes


def select_for_scene(project: str, scene: str, capacity: int, clip_index=None):
    if capacity<=0:return []
    data=load(project)
    return [c for c in data['characters'] if c.get('approved',False) and c.get('image') and (_clip_allowed(c,clip_index) is True or (_clip_allowed(c,clip_index) is None and character_matches(scene,c)))][:capacity]


class BartV3CharacterReference:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'project':('STRING',),'character_id':('STRING',)}}
    RETURN_TYPES=('IMAGE',)
    RETURN_NAMES=('OBRAZ_POSTAVY',)
    FUNCTION='load_image';CATEGORY='BART/Native Cinema/internal'
    @classmethod
    def IS_CHANGED(cls,**kw):return float('nan')
    def load_image(self,project,character_id):
        import numpy as np
        import torch
        from PIL import Image
        data=load(project)
        person=next((x for x in data['characters'] if x['id']==character_id and x['approved']),None)
        if person is None:raise ValueError('BART: postava už není schválená.')
        with Image.open(image_path(project,person['image'])) as img:
            data=np.asarray(img.convert('RGB'),dtype=np.float32)/255.
        return (torch.from_numpy(data).unsqueeze(0),)


class BartCharacterMemoryGallery:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'project':('STRING',{'default':'BART_CINEMA_V3_01'})}}
    RETURN_TYPES=()
    FUNCTION='noop';CATEGORY='BART/Native Cinema'
    def noop(self,project):return ()


def register():
    from server import PromptServer
    from aiohttp import web

    @PromptServer.instance.routes.get('/bart/character/gallery')
    async def gallery(request):
        try:
            name=str(request.query.get('project',''))
            ensure_roster(name)
            state=load(name)
            p=e.project_at(name)
            for candidate in state['candidates']:
                candidate['similarity_hints']=similarity_hints(name,candidate['image'],state['characters'])
            approved=p.read()['approved'] if p.state.is_file() else []
            available=[int(x['index']) for x in approved]
            lengths={}
            for clip in approved:
                try:lengths[str(clip['index'])]=int(json.loads(p.get(clip['objects']['metadata'])).get('frames',0))
                except Exception:lengths[str(clip['index'])]=0
            with _SCAN_MUTEX:
                scanning=[k[1] for k in _SCAN_INFLIGHT if k[0]==name]
                progress={str(k[1]):v for k,v in _SCAN_PROGRESS.items() if k[0]==name}
            return web.json_response({**state,'approved_clips':available,'frame_lengths':lengths,
                'scanning_clips':scanning, 'scan_progress':progress})
        except Exception as ex:return web.json_response({'error':str(ex)},status=400)

    @PromptServer.instance.routes.get('/bart/character/image')
    async def gallery_image(request):
        try:
            name=str(request.query.get('project',''))
            file=image_path(name,str(request.query.get('image','')))
            return web.FileResponse(file,headers={'Cache-Control':'private, max-age=60','X-Content-Type-Options':'nosniff'})
        except Exception as ex:return web.json_response({'error':str(ex)},status=400)

    @PromptServer.instance.routes.post('/bart/character/roster')
    async def character_roster(request):
        try:
            d=await request.json()
            result=await asyncio.to_thread(ensure_roster,str(d.get('project','')),d.get('fields',{}))
            return web.json_response({'ok':True,**result})
        except Exception as ex:return web.json_response({'error':str(ex)},status=400)

    @PromptServer.instance.routes.post('/bart/character/master')
    async def character_master(request):
        try:
            d=await request.json()
            result=await asyncio.to_thread(import_master_character,str(d.get('project','')),str(d.get('name','')))
            return web.json_response(result)
        except Exception as ex:return web.json_response({'error':str(ex)},status=400)

    @PromptServer.instance.routes.post('/bart/character/update')
    async def gallery_update(request):
        try:
            d=await request.json()
            result=await asyncio.to_thread(update,str(d.get('project','')),d)
            return web.json_response(result)
        except Exception as ex:return web.json_response({'error':str(ex)},status=400)

    @PromptServer.instance.routes.get('/bart/character/frame')
    async def character_frame(request):
        try:
            name=str(request.query.get('project',''))
            clip=int(request.query.get('clip',0));frame=int(request.query.get('frame',0))
            jpeg=await asyncio.to_thread(frame_jpeg,name,clip,frame)
            return web.Response(body=jpeg,content_type='image/jpeg',headers={'Cache-Control':'private, max-age=30','X-Content-Type-Options':'nosniff'})
        except Exception as ex:return web.json_response({'error':str(ex)},status=400)

    @PromptServer.instance.routes.post('/bart/character/manual')
    async def character_manual(request):
        try:
            d=await request.json();name=str(d['project']);clip=int(d['clip']);frame=int(d['frame'])
            result=await asyncio.to_thread(manual_candidate,name,clip,frame,d['rect'])
            return web.json_response(result)
        except Exception as ex:return web.json_response({'error':str(ex)},status=400)

    @PromptServer.instance.routes.post('/bart/character/scan')
    async def gallery_scan(request):
        try:
            d=await request.json();name=str(d['project']);index=int(d['clip'])
            p=e.project_at(name);state=p.read()
            record=next((x for x in state['approved'] if x['index']==index),None)
            if record is None:raise ValueError('Tento klip není schválený.')
            path=p.publish(record['objects']['video'],f'approved_{index:03d}')
            key=(name,index)
            with _SCAN_MUTEX:
                if key in _SCAN_INFLIGHT:
                    return web.json_response({'error':'CPU sken tohoto klipu už probíhá na pozadí.'},status=409)
                _SCAN_INFLIGHT.add(key)
                _SCAN_PROGRESS[key]=0
            try:
                count=await asyncio.to_thread(detect_candidates,name,index,path)
            finally:
                with _SCAN_MUTEX:
                    _SCAN_INFLIGHT.discard(key)
                    _SCAN_PROGRESS.pop(key,None)
            return web.json_response({'count':count})
        except Exception as ex:return web.json_response({'error':str(ex)},status=400)
