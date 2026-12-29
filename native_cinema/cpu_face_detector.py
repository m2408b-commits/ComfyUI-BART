"""BART Character CPU face search, independent of the generative video engine.

Every decoded frame is considered. Detection never assigns a person's identity.
OpenCV Zoo models are optional, checksum-verified local CPU assets; classic
OpenCV cascades provide an offline fallback without affecting video approval.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

DATA = Path(__file__).parent / 'data'
MODELS = {
    'yunet_2026': (
        'face_detection_yunet_2026may.onnx',
        'ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0',
        229738,
        ['https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2026may.onnx',
         'https://huggingface.co/opencv/opencv_zoo/resolve/main/models/face_detection_yunet/face_detection_yunet_2026may.onnx']),
    'yunet': (
        'face_detection_yunet_2023mar.onnx',
        '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4',
        232589,
        ['https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx',
         'https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx']),
    'sface': (
        'face_recognition_sface_2021dec.onnx',
        '0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79',
        38696353,
        ['https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx',
         'https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx']),
}
_MODEL_LOCK = threading.RLock()
_FAILED_DOWNLOADS = set()


def model_path(which, download=True):
    """Never accept Git LFS pointer or a tampered/partial model file."""
    filename, digest, length, urls = MODELS[which]
    path = DATA / filename
    def valid():
        return path.is_file() and path.stat().st_size == length and hashlib.sha256(path.read_bytes()).hexdigest() == digest
    with _MODEL_LOCK:
        if valid():
            return path
        if path.exists():
            # Wrong/partial file: preserve for diagnostics, do not load.
            print(f'[BART CHARACTER CPU] Model {filename} má nesprávný checksum nebo velikost.', flush=True)
            return None
        if (not download or os.environ.get('BART_CHARACTER_AUTO_MODELS', '1') == '0'
                or which in _FAILED_DOWNLOADS):
            return None
        DATA.mkdir(parents=True, exist_ok=True)
        for url in urls:
            tmp = None
            try:
                request = urllib.request.Request(url, headers={'User-Agent':'BART-Cinema-Character-CPU/3.4'})
                # Explicit maximum bytes and SHA256; reject HTML, LFS pointers etc.
                with urllib.request.urlopen(request, timeout=7) as source:
                    fd, tmp = tempfile.mkstemp(suffix='.part', dir=str(DATA))
                    check = hashlib.sha256()
                    size = 0
                    with os.fdopen(fd, 'wb') as out:
                        while True:
                            block = source.read(1024 * 256)
                            if not block: break
                            size += len(block)
                            if size > length: raise ValueError('příliš mnoho dat')
                            check.update(block); out.write(block)
                if size != length or check.hexdigest() != digest:
                    raise ValueError('model není oficiální binární soubor nebo nesouhlasí SHA256')
                os.replace(tmp, path)
                print(f'[BART CHARACTER CPU] Stažen ověřený model OpenCV Zoo: {filename}', flush=True)
                return path
            except (OSError, ValueError, TimeoutError) as exc:
                print(f'[BART CHARACTER CPU] Model {filename}: zdroj nedostupný ({type(exc).__name__})', flush=True)
            finally:
                if tmp and os.path.exists(tmp): os.unlink(tmp)
        _FAILED_DOWNLOADS.add(which)
        return None


class CPUFaceFinder:
    """YuNet multi-face CPU, with multiple off-line Haar passes as a fallback."""
    def __init__(self, cv2, *, try_download=True, recognition=True, complementary_haar=True):
        self.cv2 = cv2
        self.complementary_haar = bool(complementary_haar)
        self.yunet = None
        self.sface = None
        self.name = 'CPU Haar multi-angle'
        self.haar = []
        self.profile = None
        self.frame_calls=0
        # Haar moved out of the default OpenCV 5 build. It remains optional.
        classifier = getattr(cv2, 'CascadeClassifier', None)
        if callable(classifier):
            local = DATA
            cv2root = getattr(getattr(cv2, 'data', None), 'haarcascades', '')
            def load_cascade(filename):
                for path in (local / filename, Path(cv2root) / filename if cv2root else None):
                    if path and path.is_file():
                        try:
                            model = classifier(str(path))
                            if not model.empty():
                                return model
                        except cv2.error:
                            pass
                return None

            for filename in ('haarcascade_frontalface_default.xml', 'haarcascade_frontalface_alt2.xml'):
                model = load_cascade(filename)
                if model is not None:
                    self.haar.append(model)
            self.profile = load_cascade('haarcascade_profileface.xml')
        has_haar = bool(self.haar or self.profile is not None)
        if hasattr(cv2, 'FaceDetectorYN'):
            # Prefer verified local assets. OpenCV 4.13 can also run the bundled
            # 2026 graph; test inference rather than guessing by major version.
            import numpy as np
            preferred='yunet_2026' if str(getattr(cv2,'__version__','4')).split('.')[0]=='5' else 'yunet'
            variants=[preferred]+[k for k in ('yunet_2026','yunet') if k!=preferred]
            for download in (False,True):
                if download and not try_download:break
                for kind in variants:
                    path=model_path(kind,download)
                    if path is None:continue
                    try:
                        model=cv2.FaceDetectorYN.create(str(path),'',(320,320),
                            score_threshold=0.52,nms_threshold=0.35,top_k=5000,
                            backend_id=cv2.dnn.DNN_BACKEND_OPENCV,target_id=cv2.dnn.DNN_TARGET_CPU)
                        model.detect(np.zeros((320,320,3),dtype=np.uint8))
                        self.yunet=model;self.yunet_variant=kind
                        self.name='CPU YuNet + Haar fallback' if has_haar else 'CPU YuNet'
                        break
                    except Exception as exc:
                        print(f'[BART CHARACTER CPU] YuNet {kind}: nekompatibilní inference ({exc}).',flush=True)
                if self.yunet is not None:break
        if recognition and hasattr(cv2, 'FaceRecognizerSF') and self.yunet is not None:
            path = model_path('sface', try_download)
            if path:
                try:
                    self.sface = cv2.FaceRecognizerSF.create(str(path), '',
                        backend_id=cv2.dnn.DNN_BACKEND_OPENCV, target_id=cv2.dnn.DNN_TARGET_CPU)
                except Exception as exc:
                    print(f'[BART CHARACTER CPU] SFace nelze spustit ({exc}); bez porovnávání identity.', flush=True)
        if self.yunet is None and not has_haar:
            raise RuntimeError('CPU detekci nelze spustit: načtení YuNetu selhalo a Haar není dostupný. '
                               'Zkontroluj odpovídající model YuNet v native_cinema/data a log ComfyUI.')

    @staticmethod
    def _overlap(a, b):
        x1 = max(a[0], b[0]); y1=max(a[1],b[1]); x2=min(a[0]+a[2],b[0]+b[2]); y2=min(a[1]+a[3],b[1]+b[3])
        intersection = max(0,x2-x1)*max(0,y2-y1)
        return intersection / max(1,a[2]*a[3]+b[2]*b[3]-intersection)

    def find(self, rgb):
        import numpy as np
        cv2 = self.cv2
        self.frame_calls+=1
        h,w=rgb.shape[:2]
        if min(h,w)<40:return []
        ratio=min(1.,(960. if self.yunet else 640.)/max(h,w))
        # Do not enlarge source: all crops always originate from the native frame.
        bgr=cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        small=cv2.resize(bgr,(max(1,round(w*ratio)),max(1,round(h*ratio)))) if ratio<1 else bgr
        sh,sw=small.shape[:2]
        found=[]
        if self.yunet:
            try:
                self.yunet.setInputSize((sw,sh))
                _,detections=self.yunet.detect(small)
                for face in detections if detections is not None else ():
                    a=np.asarray(face,dtype='float32').copy()
                    a[:14]/=ratio
                    x,y,fw,fh=[int(round(v)) for v in a[:4]]
                    if fw<24 or fh<24:continue
                    found.append({'rect':[max(0,x),max(0,y),fw,fh], 'confidence':float(a[14]),
                                  'landmarks':a, 'method':'YuNet'})
            except Exception as exc:
                # Surface inference errors when no CPU fallback is available.
                if not self.haar and self.profile is None:
                    raise RuntimeError(f'YuNet nezpracoval snímek ({type(exc).__name__}); Haar není dostupný.') from exc
                print(f'[BART CHARACTER CPU] YuNet frame fallback: {type(exc).__name__}',flush=True)
        # Haar is a *secondary* detector even if YuNet found one person: important
        # for two faces in a single frame, frontal mother + profile child.
        if (self.haar or self.profile is not None) and len(found)<3 and (self.complementary_haar or not found):
            # In the complementary pass (YuNet already found at least one face),
            # use the smaller search grid. Full pass if YuNet misses.
            full=(os.environ.get('BART_CHARACTER_FULL_HAAR','0')=='1' or not found or self.frame_calls%4==1 or any(min(f['rect'][2:])<50 for f in found))
            haar_ratio=ratio if full else min(ratio,640./max(h,w))
            haar_image=small if haar_ratio==ratio else cv2.resize(bgr,(max(1,round(w*haar_ratio)),max(1,round(h*haar_ratio))))
            haar_width=haar_image.shape[1]
            gray=cv2.cvtColor(haar_image,cv2.COLOR_BGR2GRAY)
            gray=cv2.equalizeHist(gray)
            for cascade in (self.haar if full else self.haar[:1]):
                for x,y,fw,fh in cascade.detectMultiScale(gray,scaleFactor=1.09,minNeighbors=4,minSize=(24,24)):
                    found.append({'rect':[round(x/haar_ratio),round(y/haar_ratio),round(fw/haar_ratio),round(fh/haar_ratio)],
                                  'confidence':0.55,'landmarks':None,'method':'Haar frontal'})
            if self.profile:
                for flipped in (False,True):
                    src=cv2.flip(gray,1) if flipped else gray
                    for x,y,fw,fh in self.profile.detectMultiScale(src,scaleFactor=1.1,minNeighbors=4,minSize=(28,28)):
                        if flipped:x=haar_width-x-fw
                        found.append({'rect':[round(x/haar_ratio),round(y/haar_ratio),round(fw/haar_ratio),round(fh/haar_ratio)],
                                      'confidence':0.53,'landmarks':None,'method':'Haar profile'})
        # Deduplicate cross-detector overlapping rectangles; keep YuNet's landmarks.
        found.sort(key=lambda f:(f['landmarks'] is not None, f['confidence']), reverse=True)
        unique=[]
        for f in found:
            x,y,fw,fh=f['rect'];f['rect']=[max(0,x),max(0,y),min(fw,w-max(0,x)),min(fh,h-max(0,y))]
            if min(f['rect'][2:])<24:continue
            if all(self._overlap(f['rect'],g['rect'])<0.42 for g in unique):unique.append(f)
        return unique

    def feature(self, rgb, detection):
        if self.sface is None or detection.get('landmarks') is None:return None
        import numpy as np
        try:
            bgr=self.cv2.cvtColor(rgb,self.cv2.COLOR_RGB2BGR)
            crop=self.sface.alignCrop(bgr,np.asarray(detection['landmarks'],dtype=np.float32))
            v=self.sface.feature(crop).astype('float32').reshape(-1)
            norm=float(np.linalg.norm(v))
            return v/norm if norm>1e-8 else None
        except Exception:return None

    def known_features(self, project, characters, image_path):
        from PIL import Image
        known=[]
        if self.sface is None:return known
        import numpy as np
        for person in characters:
            if not person.get('approved'):continue
            for image_name in person.get('images',[])[-10:]:
                try:
                    with Image.open(image_path(project,image_name)) as im:
                        rgb=np.asarray(im.convert('RGB'))
                    detections=self.find(rgb)
                    if not detections:continue
                    best=max(detections,key=lambda x:x['rect'][2]*x['rect'][3])
                    vector=self.feature(rgb,best)
                    if vector is not None: known.append((person['id'],vector))
                except (OSError,ValueError):pass
        return known

    @staticmethod
    def similar(v,known):
        """Return best and next-best cosine similarity; these are hints, not IDs."""
        if v is None or not known:return None
        import numpy as np
        by_id={}
        for pid,other in known:
            by_id[pid]=max(by_id.get(pid,-1.),float(np.dot(v,other)))
        ranked=sorted(by_id.items(),key=lambda x:x[1],reverse=True)
        return ranked[0][0],ranked[0][1],ranked[1][1] if len(ranked)>1 else -1.
