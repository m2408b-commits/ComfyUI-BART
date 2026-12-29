"""Local landmark tracking and one bounded luminance estimate for BART LDST.

Instantiated per clip. All inference is local, with no identity embeddings,
model downloads, global OpenCV settings or persistent frames.
"""
from pathlib import Path
from collections import Counter
import hashlib
import time
import numpy as np
import cv2 as cv
import torch

DATA = Path(__file__).resolve().parent / 'anatomy_data'
YUNET = DATA.parent.parent / 'native_cinema' / 'data' / 'face_detection_yunet_2026may.onnx'
ASSETS = {
    'mesh': ('face_mesh_Nx3x192x192.onnx', '3ca77cf59c18e4da0eccb46695bf604683fa564253e3385892981a5c274fb10f'),
    'palm': ('palm_detection_mediapipe_2023feb.onnx', '78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c'),
    'hand': ('handpose_estimation_mediapipe_2023feb.onnx', 'db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c'),
}


def _net(tag):
    name, digest = ASSETS[tag]
    p = DATA / name
    raw = p.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f'Chybná kontrola souboru {name}')
    return cv.dnn.readNetFromONNX(np.frombuffer(raw, np.uint8))


def _infer(net, blob):
    net.setInput(blob)
    names = net.getUnconnectedOutLayersNames()
    return dict(zip(names, net.forward(names)))


def _distance(v):
    return float(np.linalg.norm(v))


def _unit(v):
    return v / max(_distance(v), 1.e-5)


def _crop(rgb, centre, ex, side, n):
    # ex is the horizontal axis of the aligned face/hand in input pixels.
    basis = np.array([ex, [-ex[1], ex[0]]], dtype=np.float32)
    linear = basis * (n / max(side, 1.))
    matrix = np.column_stack((linear, n * .5 - linear @ centre))
    patch = cv.warpAffine(rgb, matrix, (n, n), flags=cv.INTER_LINEAR)
    return patch.astype(np.float32) / 255., cv.invertAffineTransform(matrix)


def _project(xy, matrix):
    return xy @ matrix[:, :2].T + matrix[:, 2]


# MediaPipe vertex indices. The actual outline comes from each decoded frame.
FACE_BASE = [33, 133, 362, 263, 168, 6, 1, 50, 280, 10, 234, 454]
PALM_BASE = [0, 5, 9, 13, 17]
EYES = ([33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
        [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398])
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
BONES = [list(range(i, i + 4)) for i in [1, 5, 9, 13, 17]]


class Region:
    def __init__(self, kind, points, score):
        self.kind = kind
        self.xy = np.ascontiguousarray(points, dtype=np.float32)
        self.score = float(score)
        self.base = self.xy[FACE_BASE if kind == 'face' else PALM_BASE]
        self.center = self.base.mean(0)
        self.size = max(float(np.max(np.ptp(self.base, axis=0))), 1.)
        self.span = float(np.max(np.ptp(self.xy, axis=0)))

    def valid(self, w, h):
        inside = ((self.xy[:, 0] >= 0) & (self.xy[:, 0] < w) &
                  (self.xy[:, 1] >= 0) & (self.xy[:, 1] < h))
        return (np.isfinite(self.xy).all() and np.isfinite(self.score) and
                self.size >= (26 if self.kind == 'face' else 10) and
                self.span < 1.8 * max(w, h) and inside.mean() > .64)


def _anchors():
    chunks = []
    for n, reps in [(24, 2), (12, 6)]:
        xy = np.indices((n, n))[::-1].reshape(2, -1).T
        chunks.append(np.repeat((xy + .5) * (192 / n), reps, axis=0))
    return np.concatenate(chunks).astype(np.float32)


class Detector:
    def __init__(self):
        self.face = self.palm = None
        self.warnings = []
        try:
            self.mesh = _net('mesh')
            self.face = cv.FaceDetectorYN.create(str(YUNET), '', (320, 320), .72, .3, 500)
        except Exception as exc:
            self.warnings.append(('face', str(exc)[:180]))
        try:
            self.anchors = _anchors()
            self.hand = _net('hand')
            self.palm = _net('palm')
        except Exception as exc:
            self.warnings.append(('hand', str(exc)[:180]))

    def _faces(self, rgb):
        h, w = rgb.shape[:2]
        ratio = min(1., 768 / max(h, w))
        small = cv.resize(rgb, (round(w*ratio), round(h*ratio)), interpolation=cv.INTER_AREA) if ratio < 1 else rgb
        self.face.setInputSize((small.shape[1], small.shape[0]))
        _, det = self.face.detect(cv.cvtColor(small, cv.COLOR_RGB2BGR))
        for row in ([] if det is None else det[:4]):
            x, y, a, b = row[:4] / ratio
            if min(a, b) < 28:
                continue
            eyes = row[4:8].reshape(2, 2) / ratio
            ex = _unit(eyes[1] - eyes[0])
            center = np.array([x + a * .5, y + b * .5], dtype=np.float32)
            # A foreshortened eye baseline is unstable in profile. Retry
            # using the mouth-to-eye axis, without lowering confidence.
            dy = row[10:14].reshape(2, 2).mean(0)/ratio - eyes.mean(0)
            ex2 = _unit(np.array([dy[1], -dy[0]]))
            for axis, margin in [(ex, 1.43), (ex2, 1.26), (np.array([1., 0.]), 1.25)]:
                if axis @ ex2 < .3:
                    continue
                patch, inverse = _crop(rgb, center, axis, margin * max(a, b), 192)
                result = _infer(self.mesh, np.ascontiguousarray(patch.transpose(2, 0, 1)[None]))
                prob = 1. / (1. + np.exp(-np.clip(float(result['score'].flat[0]), -40, 40)))
                if prob < .8:
                    continue
                points = _project(result['landmarks'][0, :, :2], inverse)
                expected = np.stack([points[eye].mean(0) for eye in EYES])
                if np.linalg.norm(expected - eyes, axis=1).max() > .23 * max(a, b):
                    continue
                yield Region('face', points, min(prob, row[-1]))
                break

    def _palm_candidates(self, rgb, off):
        h, w = rgb.shape[:2]
        ratio = 192. / max(h, w)
        origin = np.array([192 - round(w * ratio), 192 - round(h * ratio)], np.int32) // 2
        a, b = origin
        patch = np.zeros((192, 192, 3), np.float32)
        thumb = cv.resize(rgb, (max(1, round(w * ratio)), max(1, round(h * ratio))))
        patch[b:b+thumb.shape[0], a:a+thumb.shape[1]] = thumb / 255.
        out = _infer(self.palm, patch[None])
        scores = out['Identity_1'].reshape(-1)
        for i in np.flatnonzero(scores > .12):
            pred = out['Identity'][0, i]
            shift = (self.anchors[i] - origin) / ratio + off
            key = pred[4:].reshape(7, 2) / ratio + shift
            side = float(np.max(pred[2:4]) / ratio)
            if side > 9:
                yield float(1/(1+np.exp(-scores[i]))), key.astype(np.float32), side

    def _hands(self, rgb):
        h, w = rgb.shape[:2]
        boxes = list(self._palm_candidates(rgb, (0, 0)))
        # Overlapping portrait/square tiles give small palms more input pixels.
        if max(h, w) >= 480 and max(h, w) > 1.22 * min(h, w):
            n = max(min(h, w), round(.62 * max(h, w)))
            for x, y in ((0, 0), (max(0, w - n), max(0, h - n))):
                boxes.extend(self._palm_candidates(rgb[y:y+n, x:x+n], (x, y)))
        selected = []
        for prob, key, side in sorted(boxes, key=lambda a: -a[0]):
            if any(_distance(key.mean(0)-q) < .48*max(s,side) for q,s in selected):
                continue
            if len(selected) == 5:
                break
            selected.append((key.mean(0), side))
            up = _unit(key[2] - key[0])
            ex = np.array([-up[1], up[0]])
            basis = np.stack([ex, -up])
            local = key @ basis.T
            dims = np.ptp(local, axis=0)
            center = (.5*(local.max(0)+local.min(0)) + [0., -.4*dims[1]]) @ basis
            patch, inverse = _crop(rgb, center, ex, 3.*max(dims), 224)
            out = _infer(self.hand, patch[None])
            conf = float(out['Identity_1'].flat[0])
            if conf < .73:
                continue
            points = _project(out['Identity'].reshape(21, 3)[:, :2], inverse)
            if _distance(points[0] - key[0]) > side * .65:
                continue
            yield Region('hand', points, min(conf, prob))

    def __call__(self, rgb):
        height, width = rgb.shape[:2]
        if min(height,width) < 32:
            return []
        regions = []
        for kind, attr, find in [('face','face',self._faces), ('hand','palm',self._hands)]:
            if getattr(self, attr) is not None:
                try:
                    regions.extend(r for r in find(rgb) if r.valid(width, height))
                except Exception as exc:
                    setattr(self, attr, None)
                    self.warnings.append((kind, str(exc)[:180]))
        return regions


def _match(r, choices):
    costs = []
    for q in choices:
        if q.kind != r.kind:
            continue
        scale = np.log(q.size/r.size)
        if abs(scale) > .40:
            continue
        shift = _distance(r.center - q.center) / max(30., (r.size+q.size)*.5)
        shape = _distance((r.base-r.center)/r.size - (q.base-q.center)/q.size) / np.sqrt(len(q.base))
        if shift > (.75 if r.kind == 'face' else 1.65) or shape > .31:
            continue
        costs.append((shift + shape + abs(scale)*.5, q))
    costs.sort(key=lambda t: t[0])
    if not costs or (len(costs)>1 and costs[1][0]-costs[0][0]<.16):
        return None
    return costs[0][1]


def _similar(p, q):
    # Least squares rotation, uniform scale and translation from p to q.
    pc, qc = p.mean(0), q.mean(0)
    a, b = p - pc, q - qc
    energy = max(float(np.sum(a*a)), 1.e-6)
    u = float(np.sum(a*b)) / energy
    v = float(np.sum(a[:,0]*b[:,1]-a[:,1]*b[:,0])) / energy
    linear = np.array([[u,-v],[v,u]], np.float32)
    return np.column_stack((linear, qc - linear @ pc))


def _clamp(x):
    return np.clip(x, 0., 1.)


def _fill(a, xy, val):
    cv.fillConvexPoly(a, cv.convexHull(np.rint(xy).astype(np.int32)), val)


def _labels(r, shape):
    # Label 1 is skin/palm. Face 2,3,4 are eye, eye, mouth.
    # Hand labels 2..6 identify the five individual digits.
    xy = r.xy
    label = np.zeros(shape, np.uint8)
    if r.kind == 'face':
        _fill(label, xy, 1)
        pad = max(1, round(r.size*.018))
        label = cv.erode(label, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*pad+1, 2*pad+1)))
        inside = label>0
        for i, ids in enumerate((*EYES, LIPS), 2):
            poly = cv.convexHull(np.rint(xy[ids]).astype(np.int32))
            cv.fillConvexPoly(label, poly, i)
            cv.polylines(label, [poly], True, i, max(2, round(.074*r.size)))
        label[~inside] = 0
    else:
        _fill(label, r.base, 1)
        width = max(2, round(.155 * r.size))
        for i, ids in enumerate(BONES, 2):
            cv.polylines(label, [np.rint(xy[ids]).astype(np.int32)], False, i, width)
    return label


class Frame:
    def __init__(self, y, regions, rgb=None):
        self.y = y
        self.rgb = rgb
        self.gray = np.rint(y*255).clip(0,255).astype(np.uint8)
        self.thumb = self.gray[::4,::4].astype(np.float32)
        self.band = y - cv.GaussianBlur(y,(9,9),1.6)
        self.regions = regions
        # Discard overlaps on all layers. Never choose a hand or face just
        # because that detector happened to run last.
        self.labels = [_labels(r, y.shape) for r in regions]
        if len(regions)>1:
            occupancy = np.zeros_like(self.gray)
            for label in self.labels:
                occupancy += (label>0)
            for label in self.labels:
                label[occupancy>1] = 0


def _initial(pts, part, r, other):
    flow = _project(pts, _similar(r.base, other.base))
    groups = (*EYES, LIPS) if r.kind == 'face' else BONES
    for i, ids in enumerate(groups, 2):
        sel = part == i
        if not sel.any():
            continue
        local = _project(pts[sel], _similar(r.xy[ids], other.xy[ids]))
        # The joints can articulate independently. Landmarks only initialise LK.
        w = .85 if r.kind == 'hand' else .45
        flow[sel] += w*(local-flow[sel])
    return np.ascontiguousarray(flow, dtype=np.float32)


def _align(now, nbr, r, other, label, pts, part, grid, dims):
    predicted = _initial(pts, part, r, other)
    win = 11 if r.kind=='hand' else 17
    options = dict(winSize=(win,win), maxLevel=2, flags=cv.OPTFLOW_USE_INITIAL_FLOW,
                   criteria=(cv.TERM_CRITERIA_EPS|cv.TERM_CRITERIA_COUNT, 14, .02), minEigThreshold=.00002)
    moved, ok, _ = cv.calcOpticalFlowPyrLK(now.gray, nbr.gray, pts, predicted.copy(), **options)
    back, ret, _ = cv.calcOpticalFlowPyrLK(nbr.gray, now.gray, moved, pts.copy(), **options)
    cycle = np.linalg.norm(back-pts, axis=1)
    mismatch = np.linalg.norm(moved-predicted, axis=1)
    bound = max(3., r.size * (.16 if r.kind == 'hand' else .079))
    weight = _clamp((1.45-cycle)/1.07) * _clamp((bound-mismatch)/(.7*bound))
    weight *= (ok.ravel() & ret.ravel()) * (part>0)
    weight[~np.isfinite(weight)] = 0.
    # Interpolate verified vectors, not colour. A rejected vector contributes
    # zero to the numerator and denominator of the local estimate.
    shift = np.where(weight[:,None]>0, moved-pts, 0)
    packed = np.column_stack([shift*weight[:,None], weight]).reshape((*dims,3))
    h, w = label.shape
    field = cv.resize(packed, (w,h), interpolation=cv.INTER_LINEAR)
    score = field[:,:,2]
    coords = grid + field[:,:,:2] / np.maximum(score[:,:,None],.01)
    dest = nbr.labels[nbr.regions.index(other)]
    compatible = cv.remap(dest, coords, None, cv.INTER_NEAREST) == label
    trust = _clamp((score-.24)/.54) * compatible * (label>0)
    low = cv.remap(nbr.y, coords, None, cv.INTER_LINEAR)
    band = cv.remap(nbr.band, coords, None, cv.INTER_CUBIC)
    return trust, low, band, coords


def _expression(r, a, b, label):
    # Normalised aperture, relative to each local width. Closed eyelids,
    # speech and changes in opening do not inherit detail from another pose.
    guard = np.ones(label.shape, np.float32)
    if r.kind == 'face':
        for k, (lo, hi, left, right) in enumerate(((145,159,33,133),(374,386,362,263),(13,14,61,291)), 2):
            def ratio(obj):
                p = obj.xy
                return _distance(p[hi]-p[lo])/max(_distance(p[left]-p[right]), 1.)
            z = ratio(r)
            gap = max(abs(z-ratio(a)),abs(z-ratio(b)))
            gain = float(_clamp((.105-gap)/.065))
            if k<4:
                gain *= float(_clamp((z-.065)/.07))
            guard[label==k] = gain
    else:
        for i,ids in enumerate(BONES,2):
            def direction(obj):
                return _unit(obj.xy[ids[-1]]-obj.xy[ids[0]])
            v = direction(r)
            cosine = min(v @ direction(a), v @ direction(b))
            guard[label==i] = _clamp((cosine-.79)/.16)
    return guard


def _bend(prev2, prev, now, nxt, nxt2, a, r, b, grid, u, v, label, ref, score, strength, pts, part, dims):
    """Distinguish a repeating subpixel ripple from translation and a turn.

    Use opposite-time hand paths to predict where the same digit would be
    at constant velocity. Check all four projected samples on that digit.
    """
    if prev2 is None or nxt2 is None:
        return None
    left = _match(a,prev2.regions)
    right = _match(b,nxt2.regions)
    if left is None or right is None or _match(left,prev.regions) is not a or _match(right,nxt.regions) is not b:
        return None
    if max(float(np.mean(np.abs(c.thumb-d.thumb))) for c,d in ((prev2,prev),(nxt,nxt2))) >= 255*.11:
        return None
    # Fourth central difference cancels constant velocity AND smooth
    # acceleration. For a period-two displacement e, bend = -2 e.
    ca, first, _, u2 = _align(now,prev2,r,left,label,pts,part,grid,dims)
    cb, last, _, v2 = _align(now,nxt2,r,right,label,pts,part,grid,dims)
    near = (u+v)*.5-grid
    far = (u2+v2)*.5-grid
    bend = near - .25*far
    mag = cv.magnitude(bend[:,:,0],bend[:,:,1])
    weight = score * _clamp((mag-.093)/.225) * _clamp((1.85-mag)/.65)
    weight *= np.minimum(ca,cb)
    def along(frame, obj, coords):
        tag = frame.labels[frame.regions.index(obj)]
        same = cv.remap(tag,coords,None,cv.INTER_NEAREST) == label
        weight[:] *= same
        return cv.remap(frame.y,coords,None,cv.INTER_CUBIC) - ref
    p, q = along(prev,a,u-bend), along(nxt,b,v-bend)
    first, last = first-ref, last-ref
    peak = np.minimum(np.abs(p),np.abs(q))
    outside = np.maximum(np.abs(first),np.abs(last))
    weight *= _clamp((peak - .4*outside - .0025)/.009)
    weight *= _clamp((.078-np.abs(p-q))/.055) * (p*q>0)
    # The midpoint displacement is twice the amplitude of an alternating
    # position error. Use the current frame to preserve the edge's contrast.
    step = np.minimum(.5, .47/np.maximum(mag,1.e-4))
    aligned = cv.remap(now.y,grid-step[:,:,None]*bend,None,cv.INTER_CUBIC)
    goal = (aligned-ref)*min(1.,strength/.54)
    weight *= (goal*p>0) * _clamp((.17-peak)/.07)
    return weight, np.clip(goal,-.055,.055)


def estimate(prev, now, nxt, index, strength, prev2=None, nxt2=None):
    r = now.regions[index]
    a, b = _match(r,prev.regions), _match(r,nxt.regions)
    if a is None or b is None or _match(a,now.regions) is not r or _match(b,now.regions) is not r:
        return None
    x,y,w,h = cv.boundingRect(now.labels[index])
    if min(w,h)<8:
        return None
    crop = (slice(y,y+h), slice(x,x+w))
    label = now.labels[index][crop]
    step = 3 if r.kind == 'hand' else 5
    nx,ny = max(3,round(w/step)), max(3,round(h/step))
    gx = np.arange(nx,dtype=np.float32)
    gy = np.arange(ny,dtype=np.float32)
    pts = np.stack(np.meshgrid(x+(gx+.5)*(w/nx)-.5, y+(gy+.5)*(h/ny)-.5),-1).reshape(-1,2)
    ix,iy = np.rint(pts).astype(int).T
    part = now.labels[index][iy,ix]
    grid = np.stack(np.meshgrid(np.arange(x,x+w,dtype=np.float32),
                                np.arange(y,y+h,dtype=np.float32)),-1)
    aa, ya, da, u = _align(now,prev,r,a,label,pts,part,grid,(ny,nx))
    bb, yb, db, v = _align(now,nxt,r,b,label,pts,part,grid,(ny,nx))
    ref, detail = now.y[crop], now.band[crop]
    # Two independent vetoes for occlusion and changing expression.
    confidence = np.minimum(aa,bb) * _expression(r,a,b,label)
    confidence *= _clamp((.064-np.maximum(np.abs(ya-ref), np.abs(yb-ref)))/.045)
    confidence *= _clamp((.061-np.abs(ya-yb))/.042)
    confidence *= float(_clamp((min(r.score,a.score,b.score)-.53)/.30))
    border = cv.distanceTransform(np.pad((label>0).astype(np.uint8),1),cv.DIST_L2,3)[1:-1,1:-1]
    confidence *= _clamp((border-.7)/(1.5 if r.kind=='hand' else 3.))
    confidence *= np.where(label>1, 1., .68 if r.kind=='face' else .82)
    # Local temporal residual. One estimate replaces the corresponding
    # part of the previous filter's dose; it does not stack a second pass.
    left, right = da-detail, db-detail
    pulse = np.where(left*right>0, np.minimum(np.abs(left),np.abs(right)),0.)
    stable = confidence
    confidence = stable * _clamp((pulse-.00038)/.0038)
    target = np.clip((left+right)*(.5*min(float(strength),.58)), -.046,.046)
    if r.kind=='hand':
        correction = _bend(prev2,prev,now,nxt,nxt2,a,r,b,grid,u,v,label,ref,stable,strength,pts,part,(ny,nx))
        if correction is not None:
            weight, goal = correction
            old = confidence*(1.-weight)
            confidence = old+weight
            target = (old*target + weight*goal)/np.maximum(confidence,1.e-6)
    return crop,label,confidence,target




def _sg_landmark_delta(prev2, prev, now, nxt, nxt2, r, a, b, label):
    """Compute subpixel landmark trajectory smoothing delta (Savitzky-Golay 5pt / 3pt)
    per anatomical sub-part (eyes, lips, individual fingers). Returns (dx, dy) map.
    """
    h, w = label.shape
    dx = np.zeros((h, w), np.float32)
    dy = np.zeros((h, w), np.float32)
    p0 = r.xy
    p1 = a.xy
    n1 = b.xy
    left2 = _match(a, prev2.regions) if prev2 is not None else None
    right2 = _match(b, nxt2.regions) if nxt2 is not None else None
    if (
        left2 is not None and right2 is not None
        and _match(left2, prev.regions) is a and _match(right2, nxt.regions) is b
        and left2.xy.shape == p0.shape and right2.xy.shape == p0.shape
    ):
        smooth = (-3.0 * left2.xy + 12.0 * p1 + 17.0 * p0 + 12.0 * n1 - 3.0 * right2.xy) / 35.0
    else:
        smooth = 0.25 * p1 + 0.50 * p0 + 0.25 * n1
    delta_xy = smooth - p0
    groups = (*EYES, LIPS) if r.kind == 'face' else BONES
    for part_id, ids in enumerate(groups, 2):
        sel = (label == part_id)
        if not sel.any():
            continue
        vec = np.median(delta_xy[ids], axis=0)
        mag = float(np.hypot(vec[0], vec[1]))
        if mag < 0.12 or mag > 2.2:
            continue
        scale = min(1.0, 1.35 / max(mag, 1e-4))
        ramp = float(_clamp((mag - 0.12) / 0.23))
        dx[sel] = float(vec[0]) * scale * ramp
        dy[sel] = float(vec[1]) * scale * ramp
    if np.any(dx) or np.any(dy):
        dx = cv.GaussianBlur(dx, (5, 5), 1.0)
        dy = cv.GaussianBlur(dy, (5, 5), 1.0)
    return dx, dy


def estimate_rgb(prev, now, nxt, index, strength, prev2=None, nxt2=None):
    """Dual-stage pixel anatomy stabilizer:
    1) Subpixel RGB micro-warp on eyes/lips/fingers using 5-frame SG landmark trajectory + LK bend.
    2) Full-RGB 5-frame motion-compensated temporal median with per-part ceilings (±0.058 eyes/fingers).
    """
    if now.rgb is None or prev.rgb is None or nxt.rgb is None:
        return None
    r = now.regions[index]
    a, b = _match(r, prev.regions), _match(r, nxt.regions)
    if a is None or b is None or _match(a, now.regions) is not r or _match(b, now.regions) is not r:
        return None
    x, y, w, h = cv.boundingRect(now.labels[index])
    if min(w, h) < 8:
        return None
    crop = (slice(y, y + h), slice(x, x + w))
    label = now.labels[index][crop]
    step = 3 if r.kind == 'hand' else 5
    nx, ny = max(3, round(w / step)), max(3, round(h / step))
    gx = np.arange(nx, dtype=np.float32)
    gy = np.arange(ny, dtype=np.float32)
    pts = np.stack(np.meshgrid(x + (gx + 0.5) * (w / nx) - 0.5, y + (gy + 0.5) * (h / ny) - 0.5), -1).reshape(-1, 2)
    ix, iy = np.rint(pts).astype(int).T
    part = now.labels[index][iy, ix]
    grid = np.stack(np.meshgrid(np.arange(x, x + w, dtype=np.float32), np.arange(y, y + h, dtype=np.float32)), -1)

    aa, ya, _, u = _align(now, prev, r, a, label, pts, part, grid, (ny, nx))
    bb, yb, _, v = _align(now, nxt, r, b, label, pts, part, grid, (ny, nx))
    ref_y = now.y[crop]
    expr_guard = _expression(r, a, b, label)
    conf = np.minimum(aa, bb) * expr_guard
    conf *= _clamp((0.085 - np.maximum(np.abs(ya - ref_y), np.abs(yb - ref_y))) / 0.055)
    conf *= _clamp((0.080 - np.abs(ya - yb)) / 0.052)
    conf *= float(_clamp((min(r.score, a.score, b.score) - 0.50) / 0.30))
    border = cv.distanceTransform(np.pad((label > 0).astype(np.uint8), 1), cv.DIST_L2, 3)[1:-1, 1:-1]
    conf *= _clamp((border - 0.6) / (1.4 if r.kind == 'hand' else 2.6))
    part_w = np.where(label > 1, 1.0, 0.55 if r.kind == 'face' else 0.75).astype(np.float32)
    conf *= part_w

    dx_lm, dy_lm = _sg_landmark_delta(prev2, prev, now, nxt, nxt2, r, a, b, label)
    has_outer = (
        prev2 is not None and nxt2 is not None
        and prev2.rgb is not None and nxt2.rgb is not None
        and max(float(np.mean(np.abs(c.thumb - d.thumb))) for c, d in ((prev2, prev), (nxt, nxt2))) < 255 * 0.11
    )
    a2 = _match(a, prev2.regions) if has_outer else None
    b2 = _match(b, nxt2.regions) if has_outer else None
    valid5 = (
        a2 is not None and b2 is not None
        and _match(a2, prev.regions) is a and _match(b2, nxt.regions) is b
    )
    u2 = v2 = None
    if valid5:
        ca2, _, _, u2 = _align(now, prev2, r, a2, label, pts, part, grid, (ny, nx))
        cb2, _, _, v2 = _align(now, nxt2, r, b2, label, pts, part, grid, (ny, nx))
        near = (u + v) * 0.5 - grid
        far = (u2 + v2) * 0.5 - grid
        bend = near - 0.25 * far
        bmag = cv.magnitude(bend[:, :, 0], bend[:, :, 1])
        bweight = _clamp((bmag - 0.10) / 0.22) * _clamp((1.80 - bmag) / 0.60) * np.minimum(ca2, cb2)
        bstep = np.minimum(0.5, 0.55 / np.maximum(bmag, 1e-4))
        shift_x = np.where(label >= 2, 0.55 * dx_lm - 0.45 * bweight * bstep * bend[:, :, 0], 0.0)
        shift_y = np.where(label >= 2, 0.55 * dy_lm - 0.45 * bweight * bstep * bend[:, :, 1], 0.0)
    else:
        shift_x = np.where(label >= 2, 0.70 * dx_lm, 0.0)
        shift_y = np.where(label >= 2, 0.70 * dy_lm, 0.0)

    smag = np.hypot(shift_x, shift_y)
    sclamp = np.minimum(1.0, 1.40 / np.maximum(smag, 1e-4))
    shift_x = (shift_x * sclamp * conf).astype(np.float32)
    shift_y = (shift_y * sclamp * conf).astype(np.float32)
    warp_coords = grid.copy()
    warp_coords[:, :, 0] -= shift_x
    warp_coords[:, :, 1] -= shift_y
    now_warped = cv.remap(now.rgb, warp_coords, None, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
    warp_mask = (np.hypot(shift_x, shift_y) > 0.08) & (label >= 2)

    rgb_prev = cv.remap(prev.rgb, u, None, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
    rgb_next = cv.remap(nxt.rgb, v, None, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
    if valid5 and u2 is not None and v2 is not None:
        rgb_p2 = cv.remap(prev2.rgb, u2, None, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
        rgb_n2 = cv.remap(nxt2.rgb, v2, None, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
        med_rgb = np.median(np.stack((rgb_p2, rgb_prev, now_warped, rgb_next, rgb_n2), axis=0), axis=0)
    else:
        med_rgb = np.median(np.stack((rgb_prev, now_warped, rgb_next), axis=0), axis=0)

    raw_rgb = now.rgb[crop]
    mix_s = min(1.0, float(strength) / 0.54)
    med_delta = med_rgb - now_warped
    flick = np.sqrt(np.mean(med_delta * med_delta, axis=2))
    flick_gate = _clamp((flick - 0.0025) / 0.012)
    total_delta = (now_warped - raw_rgb) + (0.78 * mix_s) * flick_gate[:, :, None] * med_delta

    if r.kind == 'face':
        try:
            from ..native_cinema.v5_settings import read_v5_settings as _read_v5_anat
            _c_hi = float(_read_v5_anat().get('anat_cap', 0.058))
        except Exception:
            _c_hi = 0.058
        cap = np.where((label == 2) | (label == 3), _c_hi, np.where(label == 4, _c_hi * 0.793, _c_hi * 0.552)).astype(np.float32)
    else:
        try:
            from ..native_cinema.v5_settings import read_v5_settings as _read_v5_anat
            _c_hi = float(_read_v5_anat().get('anat_cap', 0.058))
        except Exception:
            _c_hi = 0.058
        cap = np.where(label >= 2, _c_hi, _c_hi * 0.586).astype(np.float32)
    total_delta = np.clip(total_delta, -cap[:, :, None], cap[:, :, None])
    alpha = (conf * np.maximum(flick_gate, warp_mask.astype(np.float32))).astype(np.float32)
    return crop, label, alpha, total_delta, warp_mask


def build_latent_anatomy_mask(frames_uint8, detector=None):
    """Build soft anatomical weight mask (T_sel, H, W) float32 from TAEH3 preview frames
    for Layer-1 latent R64 targeting (eyes/fingers=1.0, lips=0.85, face/palm=0.45, silhouette/bg=0.0).
    """
    if not frames_uint8:
        return None, {'frames': 0, 'faces': 0, 'hands': 0}
    det = detector if detector is not None else Detector()
    n = len(frames_uint8)
    if n > 5:
        idxs = [round(k * (n - 1) / 4.0) for k in range(5)]
    else:
        idxs = list(range(n))
    masks = []
    faces = 0
    hands = 0
    for idx in idxs:
        img = frames_uint8[idx]
        if img is None or img.ndim != 3:
            continue
        h, w = img.shape[:2]
        regions = det(img)
        m = np.zeros((h, w), np.float32)
        for reg in regions:
            lbl = _labels(reg, (h, w))
            if reg.kind == 'face':
                faces += 1
                m = np.maximum(m, np.where((lbl == 2) | (lbl == 3), 1.0, np.where(lbl == 4, 0.85, np.where(lbl == 1, 0.45, 0.0))).astype(np.float32))
            else:
                hands += 1
                m = np.maximum(m, np.where(lbl >= 2, 1.0, np.where(lbl == 1, 0.45, 0.0)).astype(np.float32))
        masks.append(m)
    if not masks or (faces == 0 and hands == 0):
        return None, {'frames': len(masks), 'faces': faces, 'hands': hands}
    return np.stack(masks, axis=0), {'frames': len(masks), 'faces': faces, 'hands': hands}


class Anatomy:
    def __init__(self):
        self.start = time.perf_counter()
        self.detector = Detector()
        self.cache = {}
        self.disabled = False
        self.stats = Counter()
        self.seconds = time.perf_counter()-self.start

    def _frame(self, images, t):
        if t not in self.cache:
            rgb = images[t].detach().to(device='cpu',dtype=torch.float32).contiguous().numpy()
            small = np.rint(rgb*255).clip(0,255).astype(np.uint8)
            regions = self.detector(small)
            y = rgb[:,:,0]*.2126 + rgb[:,:,1]*.7152 + rgb[:,:,2]*.0722
            self.cache[t] = Frame(y,regions,rgb=rgb)
            self.stats['frames'] += 1
            for kind in ('face','hand'):
                self.stats[kind] += int(any(q.kind==kind for q in regions))
        return self.cache[t]

    def _step(self, prev, now, nxt, delta, strength, prev2=None, nxt2=None):
        if max(float(np.mean(np.abs(k.thumb-now.thumb))) for k in (prev,nxt)) >= 255*.11:
            self.stats['cut'] += 1
            return
        for index,r in enumerate(now.regions):
            result = estimate(prev,now,nxt,index,strength,prev2,nxt2)
            if result is None:
                continue
            crop,label,alpha,target = result
            good = alpha>.01
            if not good.any():
                continue
            sub = delta[crop]
            a = torch.from_numpy(alpha).to(sub.device)
            goal = torch.from_numpy(target).to(sub.device)
            sub.add_(a * (goal-sub).clamp(-.036, .036))
            self.stats[r.kind+'_regions'] += 1
            if r.kind == 'face':
                self.stats['eye_px'] += int(np.sum(good & ((label==2)|(label==3))))
                self.stats['mouth_px'] += int(np.sum(good & (label==4)))
            else:
                self.stats['finger_px'] += int(np.sum(good & (label>=2)))

    def apply(self, images, delta_y, start, strength):
        if self.disabled:
            return
        begin = time.perf_counter()
        # Keep the current chunk [start-2 .. end+1] warm in cache for apply_rgb()
        for key in list(self.cache):
            if key < start - 2:
                del self.cache[key]
        for t in range(max(start,1), min(start+len(delta_y),len(images)-1)):
            try:
                triple = [self._frame(images,k) for k in (t-1,t,t+1)]
                around = (None,None)
                if 2 <= t < len(images)-2 and len(triple[1].regions) > 0:
                    around = (self._frame(images,t-2),self._frame(images,t+2))
                self._step(*triple,delta_y[t-start,0],strength,*around)
            except cv.error as exc:
                self.detector.warnings.append(('tracking', str(exc)[:180]))
                self.cache.clear()
                self.disabled = True
                break
        self.seconds += time.perf_counter()-begin

    def _step_rgb(self, prev, now, nxt, rgb_frame, strength, prev2=None, nxt2=None):
        if max(float(np.mean(np.abs(k.thumb - now.thumb))) for k in (prev, nxt)) >= 255 * 0.11:
            return
        for index, r in enumerate(now.regions):
            res = estimate_rgb(prev, now, nxt, index, strength, prev2, nxt2)
            if res is None:
                continue
            crop, label, alpha, delta_rgb, warp_mask = res
            good = alpha > 0.01
            if not good.any():
                continue
            a_t = torch.from_numpy(alpha).to(device=rgb_frame.device, dtype=rgb_frame.dtype).unsqueeze(0)
            d_t = torch.from_numpy(delta_rgb).permute(2, 0, 1).to(device=rgb_frame.device, dtype=rgb_frame.dtype)
            sub = rgb_frame[:, crop[0], crop[1]]
            sub.add_(a_t * d_t).clamp_(0.0, 1.0)
            self.stats['rgb_px'] += int(np.sum(good))
            self.stats['warp_px'] += int(np.sum(good & warp_mask))

    def apply_rgb(self, images, rgb_batch, start, strength):
        if self.disabled:
            return
        begin = time.perf_counter()
        for t in range(max(start, 1), min(start + len(rgb_batch), len(images) - 1)):
            for key in list(self.cache):
                if key < t - 2:
                    del self.cache[key]
            try:
                triple = [self._frame(images, k) for k in (t - 1, t, t + 1)]
                around = (None, None)
                if 2 <= t < len(images) - 2 and len(triple[1].regions) > 0:
                    around = (self._frame(images, t - 2), self._frame(images, t + 2))
                self._step_rgb(*triple, rgb_batch[t - start], strength, *around)
            except cv.error as exc:
                self.detector.warnings.append(('tracking_rgb', str(exc)[:180]))
                self.cache.clear()
                self.disabled = True
                break
        self.seconds += time.perf_counter() - begin

    def report(self):
        for kind, reason in self.detector.warnings:
            print(f'[BART ANATOMY] {kind} unavailable, fallback to LDST: {reason}', flush=True)
        keys = ('frames','face','hand','face_regions','hand_regions','eye_px','mouth_px','finger_px','warp_px','rgb_px','cut')
        print('[BART ANATOMY v2] ' + ' '.join(f'{k}={self.stats[k]}' for k in keys)
              + f' time={self.seconds:.3f}s',flush=True)
