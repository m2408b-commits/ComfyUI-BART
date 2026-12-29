"""BART V3 integration with the existing BART studios; native ComfyUI API only."""
import json, re, math, time, hashlib
import torch
from pathlib import Path
from . import engine as e
from .core import StateError
from . import studio31 as ui

FIELDS=('header_mode','subject_cz','start_definition','continuation_definition','custom_definition','scene_script','dialogue_script')
PICTURES=('reference_image','picture2','picture3','picture4')
VIDEOS=tuple(f'video{i}' for i in range(1,4))
SOUNDS=tuple(f'video_audio{i}' for i in range(1,4))
AUDIOS=tuple(f'audio{i}' for i in range(1,4))
SLOTS=PICTURES+VIDEOS+SOUNDS+AUDIOS
TAG=re.compile(r'<\s*(Picture|Pic|Video\s+Audio|Video|Audio)\s+(\d+)\s*>',re.I)

def snapshot(refs):
    import torch
    tensors={}
    for key in SLOTS:
        value=refs.get(key)
        if value is None:continue
        if key in PICTURES or key in VIDEOS:
            if value.ndim!=4 or value.shape[-1]!=3 or value.shape[0]<1 or not all(torch.isfinite(c).all() for c in value.split(8)):
                raise ValueError(f'BART: neplatný obraz {key}')
            if key in VIDEOS:
                if len(value)<5:raise ValueError(f'BART: {key} vyžaduje minimálně 5 snímků.')
                value=value[:min(362,len(value))].detach().cpu().clamp(0,1).mul(255).round().to(torch.uint8)
            else:value=value[:1].float()
            tensors[key]=value
        else:
            wave=value['waveform'];sr=int(value['sample_rate'])
            if wave.ndim!=3 or wave.shape[0]!=1 or wave.shape[1] not in (1,2) or not wave.shape[-1] or not torch.isfinite(wave).all() or sr<=0:
                raise ValueError(f'BART: neplatný zvuk {key}')
            tensors[key]=wave.float();tensors[key+'_sr']=torch.tensor([sr],dtype=torch.int64)
    if 'reference_image' not in tensors:raise ValueError('BART: chybí hlavní Picture 1 z Krea Studia.')
    for v,a in zip(VIDEOS,SOUNDS):
        if a in tensors and v not in tensors:raise ValueError(f'BART: {a} nemá video.')
    return e.pack(tensors),[k for k in SLOTS if k in tensors]

def picture_one(image):
    """Normalize only dtype/layout, never image orientation or pixel order."""
    import torch
    if image.ndim != 4 or image.shape[-1] != 3 or image.shape[0] < 1:
        raise ValueError('BART: neplatný obraz Picture 1 (očekávám BHWC RGB).')
    value=image[:1].detach().cpu().float().contiguous()
    if not torch.isfinite(value).all():
        raise ValueError('BART: neplatné hodnoty Picture 1.')
    return value


def reference_digest(image):
    value=picture_one(image)
    return hashlib.sha256(str(tuple(value.shape)).encode('ascii')+value.numpy().tobytes()).hexdigest()


def refresh_picture_one(p,state,image):
    """Called under project lock. Never change reference of a pending/approved clip."""
    if image is None or state['approved'] or state['pending']:
        return False
    data=e.unpack(p.get(state['spec']['master']))
    incoming=picture_one(image)
    import torch
    if torch.equal(data['reference_image'],incoming):
        return False
    data['reference_image']=incoming
    state['spec']['master']=p.put(e.pack(data))
    return True


def mapping(layout):
    m={'picture':{},'video':{},'video audio':{},'audio':{}}
    for j,k in enumerate([k for k in PICTURES if k in layout],1):m['picture'][str(PICTURES.index(k)+1)]=j
    aud=0
    for j,k in enumerate([k for k in VIDEOS if k in layout],1):
        i=VIDEOS.index(k)+1;m['video'][str(i)]=j
        if SOUNDS[i-1] in layout:aud+=1;m['video audio'][str(i)]=aud
    for k in AUDIOS:
        if k in layout:aud+=1;m['audio'][str(AUDIOS.index(k)+1)]=aud
    if not m['audio'] and aud==1:m['audio']['1']=1
    return m

def remap(text,layout):
    m=mapping(layout)
    def replace(x):
        kind=' '.join(x[1].lower().split());kind='picture' if kind=='pic' else kind
        try:n=m[kind][x[2]]
        except KeyError:raise ValueError(f'BART: neaktivní reference {x[0]}') from None
        return f'<{"Audio" if kind=="video audio" else kind.title()} {n}>'
    return TAG.sub(replace,text)

def script_fields(packet):
    data=json.loads(packet);fields=data.get('fields',{})
    if set(fields)!=set(FIELDS) or not all(isinstance(v,str) for v in fields.values()):raise ValueError('BART: neplatný paket scénáře.')
    return fields,data.get('node_id')

def compiler():
    import nodes
    c=nodes.NODE_CLASS_MAPPINGS.get('BartNativeScriptStudioV3')
    if c is None:raise RuntimeError('BART: chybí BartNativeScriptStudioV3; zkontroluj sjednocenou složku ComfyUI-BART.')
    return c()

def film_cut_header(start_definition):
    """Adapt the header for a new shot without mutating saved Prompt Studio fields.

    A hard cut is between clips. The new clip may itself be continuous, but
    must not be instructed to continue the previous shot without a cut.
    """
    text = start_definition
    # The stock header appears in existing V13.11 saved projects.
    text = re.sub(r'ONE\s+SINGLE\s+CONTINUOUS\s+TAKE\s*,\s*NO\s+CUTS(?:\s*,\s*seamless\s+continuation)?\s*\.',
                  'A NEW CAMERA SHOT AFTER A FILM EDIT. Continuous action within this shot.',
                  text, flags=re.I)
    # Also handle edited headers that retained the old hard prohibition.
    text = re.sub(r'\bNO\s+CUTS\s*,?\s*seamless\s+continuation\b',
                  'NEW CAMERA SHOT', text, flags=re.I)
    text = re.sub(r'\bNO\s+CUTS\b', 'NO FURTHER CUTS WITHIN THIS SHOT', text, flags=re.I)
    # Never carry a seamless shot-to-shot instruction across an editorial cut.
    text = re.sub(r'\bseamless\s+continuation\b', 'a new shot', text, flags=re.I)
    text = re.sub(r'\bcontinue\s+(?:the\s+)?previous\s+(?:shot|take)\b',
                  'start a new camera shot', text, flags=re.I)
    # The scene itself may have no internal cut, while the transition into it
    # is explicitly a cut. This is decided solely by the timeline.
    if 'A NEW CAMERA SHOT AFTER A FILM EDIT' not in text.upper():
        text += '\nFilm transition: A NEW CAMERA SHOT AFTER A FILM EDIT. Preserve established character identities and references; do not inherit motion from the previous shot.'
    return text

def split_numbered(script):
    # Prompt Studio always serializes 30 numbered slots, including unused ones.
    # Only the filled contiguous prefix is the film; a gap before a filled
    # scene remains an error rather than renumbering or losing that scene.
    blocks=e.split_scenes(script)
    if len(blocks)>30:raise ValueError('BART Studio podporuje 30 scén.')
    scenes=[]
    for i,block in enumerate(blocks,1):
        match=re.match(r'^\s*(?:(?:prompt|klip|scéna|scena)\s+)?(\d{1,2})\s*[.:)]\s*(.*)$',block,re.I|re.S)
        if not match or int(match[1])!=i:
            raise ValueError(f'BART: očekávám souvislé číslování scénáře, klip {i}.')
        scenes.append(match[2])
    while scenes and not scenes[-1].strip():
        scenes.pop()
    if not scenes:
        raise ValueError('BART: klip 1 nemá vyplněný popis scény.')
    for i,scene in enumerate(scenes,1):
        if not scene.strip():
            raise ValueError(f'BART: chybí popis klipu {i} před další vyplněnou scénou.')
    return scenes

# BART Motion Context Fix V2: bounded 17k+5 frames (default 22) + timestep-gated video ref detach.
# Full approved motion memory remains untouched on disk.
def _read_motion_context_config():
    from pathlib import Path
    cfg_path = Path(__file__).resolve().parents[1] / 'bart_motion_context_config.json'
    config = {
        'enabled': True,
        'max_reference_frames': 22,
        'detach_mode': 'auto',
        'detach_sigma_threshold': 0.955,
        'detach_min_percent': 0.30,
        'detach_max_percent': 0.50,
    }
    if cfg_path.is_file():
        try:
            raw = json.loads(cfg_path.read_text(encoding='utf-8'))
            if not isinstance(raw, dict):
                raise ValueError('not a JSON object')
            config.update(raw)
        except (OSError, UnicodeError, ValueError) as exc:
            raise ValueError('BART Motion Context: neplatný konfigurační soubor: ' + str(exc)) from exc
    if not isinstance(config['enabled'], bool):
        raise ValueError('BART Motion Context: enabled musí být true/false')
    limit = config['max_reference_frames']
    if type(limit) is not int or limit not in (22, 39, 56, 73, 90):
        raise ValueError('BART Motion Context: max_reference_frames musí být 22, 39, 56, 73 nebo 90')
    mode = str(config.get('detach_mode', 'auto')).lower()
    if mode not in ('auto', 'off'):
        mode = 'auto'
    config['detach_mode'] = mode
    config['detach_sigma_threshold'] = max(0.50, min(0.99, float(config.get('detach_sigma_threshold', 0.955))))
    lo = max(0.15, min(0.80, float(config.get('detach_min_percent', 0.30))))
    hi = max(lo, min(0.85, float(config.get('detach_max_percent', 0.50))))
    config['detach_min_percent'] = lo
    config['detach_max_percent'] = hi
    return config


def _bart_motion_input_tail(frames):
    config = _read_motion_context_config()
    limit = config['max_reference_frames']
    if frames.ndim != 4 or frames.shape[-1] != 3 or len(frames) < 22:
        raise ValueError('BART Motion Context: neplatné uložené video snímky')
    full = len(frames)
    selected = frames[-limit:] if config['enabled'] else frames
    # The last actual frame, ordering, and native 17k+5 temporal grid are preserved.
    if (len(selected)-5) % 17 != 0:
        raise ValueError('BART Motion Context: neplatná časová mřížka')
    print(f'[BART MOTION FIX V2] stored={full}, H3_reference={len(selected)}, '
          f'cap={limit}, detach_mode={config["detach_mode"]}, enabled={config["enabled"]}; '
          'last frame preserved; full approved memory UNCHANGED', flush=True)
    return selected


def _is_multiframe_video_tensor(t):
    import torch
    return isinstance(t, torch.Tensor) and t.ndim == 5 and int(t.shape[2]) > 1


def _strip_recursive(obj, path, stripped, depth=0):
    """Recursively removes ONLY 5D multi-frame video tensors (T > 1) or ref-dicts
    carrying a multi-frame video tensor, while preserving single-frame image refs (T == 1).
    """
    if depth > 5:
        return obj, False
    if _is_multiframe_video_tensor(obj):
        stripped.append(f'{path}:{tuple(obj.shape)}')
        return None, True
    if isinstance(obj, dict):
        # If this dict itself represents a single video-ref item (e.g. {'type':'video', 'latent': 5D(T>1)}), drop the item
        has_direct_vid = any(_is_multiframe_video_tensor(v) for v in obj.values())
        if depth > 0 and has_direct_vid and len(obj) <= 6 and not any(isinstance(v, (list, tuple)) for v in obj.values()):
            for k, v in obj.items():
                if _is_multiframe_video_tensor(v):
                    stripped.append(f'{path}.{k}:{tuple(v.shape)}')
            return None, True
        new_d = {}
        changed = False
        for k, v in obj.items():
            nv, ch = _strip_recursive(v, f'{path}.{k}' if path else str(k), stripped, depth + 1)
            if ch:
                changed = True
                if nv is not None:
                    new_d[k] = nv
            else:
                new_d[k] = v
        return (new_d if changed else obj), changed
    if isinstance(obj, (list, tuple)):
        kept = []
        changed = False
        for idx, item in enumerate(obj):
            ni, ch = _strip_recursive(item, f'{path}[{idx}]', stripped, depth + 1)
            if ch:
                changed = True
                if ni is not None:
                    kept.append(ni)
            else:
                kept.append(item)
        if not changed:
            return obj, False
        return type(obj)(kept), True
    return obj, False


def _strip_multiframe_video_refs(meta):
    stripped = []
    out, _ = _strip_recursive(meta, '', stripped, depth=0)
    return (out if isinstance(out, dict) else dict(meta)), stripped


def _describe_schema(obj, depth=0):
    import torch
    if depth > 3:
        return type(obj).__name__
    if isinstance(obj, torch.Tensor):
        return f'Tensor{tuple(obj.shape)}'
    if isinstance(obj, dict):
        return '{' + ', '.join(f'{k}:{_describe_schema(v, depth + 1)}' for k, v in list(obj.items())[:8]) + '}'
    if isinstance(obj, (list, tuple)):
        return '[' + ', '.join(_describe_schema(x, depth + 1) for x in obj[:4]) + (f', ...({len(obj)})' if len(obj) > 4 else '') + ']'
    return type(obj).__name__


def _compute_auto_motion_split(sigmas, steps, sigma_thresh=0.955, min_pct=0.30, max_pct=0.50):
    import torch
    n = max(int(steps), 1)
    if sigmas is None or not isinstance(sigmas, torch.Tensor) or sigmas.numel() < 3:
        pct = max(min_pct, min(max_pct, 0.375))
        return pct, max(1, min(n - 1, int(round(pct * n)))), 'fallback_pct'
    s = sigmas.detach().float().flatten()
    n_steps = max(int(s.numel()) - 1, 1)
    k_hit = None
    for k in range(1, n_steps):
        if float(s[k].item()) <= sigma_thresh:
            k_hit = k
            break
    if k_hit is None:
        k_hit = max(1, int(round(n_steps * 0.375)))
    raw_pct = float(k_hit) / float(n_steps)
    pct = max(min_pct, min(max_pct, raw_pct))
    eff_k = max(1, min(n_steps - 1, int(round(pct * n_steps))))
    return pct, eff_k, f'sigma<={sigma_thresh:.3f}(s[{eff_k}]={float(s[eff_k].item()):.3f})'


class BartH3MotionTimestepGate:
    """Pairs two 100% native MiniMax H3 conditionings (early full video-ref + late image-only ref)
    at the automatic sigma-derived split point so minimax_token_tags and minimax_refs always match.
    """
    @classmethod
    def INPUT_TYPES(cls):
        return {
            'required': {
                'conditioning': ('CONDITIONING',),
                'steps': ('INT', {'default': 8, 'min': 1, 'max': 100}),
            },
            'optional': {
                'conditioning_late': ('CONDITIONING',),
                'sigmas': ('SIGMAS',),
                'sigma_threshold': ('FLOAT', {'default': 0.955, 'min': 0.50, 'max': 0.99}),
                'min_percent': ('FLOAT', {'default': 0.30, 'min': 0.15, 'max': 0.80}),
                'max_percent': ('FLOAT', {'default': 0.50, 'min': 0.20, 'max': 0.85}),
            },
        }
    RETURN_TYPES = ('CONDITIONING',)
    FUNCTION = 'run'
    CATEGORY = 'BART/Native Cinema/internal'

    def run(self, conditioning, steps, conditioning_late=None, sigmas=None, sigma_threshold=0.955, min_percent=0.30, max_percent=0.50):
        if steps <= 2 or conditioning_late is None or not isinstance(conditioning, (list, tuple)) or not isinstance(conditioning_late, (list, tuple)):
            return (conditioning,)
        split, eff_k, reason = _compute_auto_motion_split(sigmas, steps, sigma_threshold, min_percent, max_percent)
        gated = []
        gap = min(0.02, 0.25 / float(max(int(steps), 1)))
        early_end = max(0.0, split - gap)
        for entry in conditioning:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2 and isinstance(entry[1], dict):
                m = dict(entry[1])
                m['start_percent'] = 0.0
                m['end_percent'] = early_end
                gated.append([entry[0], m])
        for entry in conditioning_late:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2 and isinstance(entry[1], dict):
                m = dict(entry[1])
                m['start_percent'] = split
                m['end_percent'] = 1.0
                gated.append([entry[0], m])
        if not gated:
            return (conditioning,)
        print(
            f'[BART MOTION GATE] NATIVE AUTO ACTIVE split={split:.3f} ({reason}; '
            f'steps 1..{eff_k} full video ref -> steps {eff_k + 1}..{steps} native image-only ref)',
            flush=True,
        )
        return (gated,)



def _srgb_to_oklab(rgb: torch.Tensor) -> torch.Tensor:
    """Convert sRGB [0, 1] (..., 3) float32 tensor to perceptual OKLab."""
    x = rgb.clamp(0.0, 1.0)
    lin = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055).clamp_min(0.0).pow(2.4))
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).clamp_min(0.0).pow(1.0 / 3.0)
    m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).clamp_min(0.0).pow(1.0 / 3.0)
    s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).clamp_min(0.0).pow(1.0 / 3.0)
    L = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s
    a = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s
    b_ch = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s
    return torch.stack((L, a, b_ch), dim=-1)


def _oklab_to_srgb(lab: torch.Tensor) -> torch.Tensor:
    """Convert OKLab (..., 3) float32 tensor back to sRGB [0, 1]."""
    L, a, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]
    l = (L + 0.3963377774 * a + 0.2158037573 * b_ch).clamp_min(0.0).pow(3.0)
    m = (L - 0.1055613458 * a - 0.0638541728 * b_ch).clamp_min(0.0).pow(3.0)
    s = (L - 0.0894841775 * a - 1.2914855480 * b_ch).clamp_min(0.0).pow(3.0)
    r = 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    lin = torch.stack((r, g, b), dim=-1).clamp(0.0, 1.0)
    srgb = torch.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin.clamp_min(1e-8).pow(1.0 / 2.4) - 0.055)
    return srgb.clamp(0.0, 1.0)


def _oklab_clip_stats(frames_nhwc: torch.Tensor):
    """Compute global OKLab (mean, std) on spatially & temporally subsampled clip frames."""
    t, h, w = int(frames_nhwc.shape[0]), int(frames_nhwc.shape[1]), int(frames_nhwc.shape[2])
    t_step = max(1, t // 12)
    h_step = max(1, h // 64)
    w_step = max(1, w // 64)
    sub = frames_nhwc[::t_step, ::h_step, ::w_step, :3].detach().to(device='cpu', dtype=torch.float32)
    lab = _srgb_to_oklab(sub).reshape(-1, 3)
    mu = lab.mean(dim=0)
    sd = lab.std(dim=0, unbiased=False).clamp_min(1e-4)
    return mu, sd


def apply_oklab_color_anchor(images: torch.Tensor, ref_frames: torch.Tensor, luma_strength: float = 0.65, chroma_strength: float = 0.75):
    """Anchor clip lightness, contrast and saturation to Clip 1 in OKLab space.
    Uses clip-global statistics (zero temporal flicker) with bounded std scaling and scene-guard.
    """
    if images is None or ref_frames is None or images.ndim != 4 or ref_frames.ndim != 4:
        return images, {'applied': False, 'reason': 'invalid_shape'}
    mu_ref, sd_ref = _oklab_clip_stats(ref_frames)
    mu_cur, sd_cur = _oklab_clip_stats(images)
    if not (torch.isfinite(mu_ref).all() and torch.isfinite(mu_cur).all()):
        return images, {'applied': False, 'reason': 'non_finite'}

    # Continuous VIDEO_REF shot (FILM_CUT already bypasses BartColorAnchor): keep full lock even on large hybrid lighting drift
    dL = float((mu_ref[0] - mu_cur[0]).abs().item())
    dC = float(torch.hypot(mu_ref[1] - mu_cur[1], mu_ref[2] - mu_cur[2]).item())
    guard = 1.0
    s_l = max(0.0, min(0.95, float(luma_strength) * guard))
    s_c = max(0.0, min(0.95, float(chroma_strength) * guard))

    # Bounded std ratio prevents plastic/oversaturated blow-up while restoring natural contrast
    ratio = (sd_ref / sd_cur).clamp(0.72, 1.30)
    eff_scale = torch.tensor([
        1.0 + s_l * (float(ratio[0].item()) - 1.0),
        1.0 + s_c * (float(ratio[1].item()) - 1.0),
        1.0 + s_c * (float(ratio[2].item()) - 1.0),
    ], dtype=torch.float32)
    eff_shift = torch.tensor([
        s_l * float((mu_ref[0] - mu_cur[0]).item()),
        s_c * float((mu_ref[1] - mu_cur[1]).item()),
        s_c * float((mu_ref[2] - mu_cur[2]).item()),
    ], dtype=torch.float32)

    orig_device = images.device
    orig_dtype = images.dtype
    work_dev = torch.device('cuda') if torch.cuda.is_available() else orig_device
    mu_cur_d = mu_cur.to(work_dev).view(1, 1, 1, 3)
    scale_d = eff_scale.to(work_dev).view(1, 1, 1, 3)
    shift_d = eff_shift.to(work_dev).view(1, 1, 1, 3)

    t_total = int(images.shape[0])
    out = torch.empty_like(images)
    chunk = 16
    with torch.no_grad():
        for i in range(0, t_total, chunk):
            j = min(t_total, i + chunk)
            blk = images[i:j, :, :, :3].to(device=work_dev, dtype=torch.float32)
            lab = _srgb_to_oklab(blk)
            lab_adj = (lab - mu_cur_d) * scale_d + mu_cur_d + shift_d
            rgb_adj = _oklab_to_srgb(lab_adj)
            if images.shape[-1] > 3:
                out[i:j, :, :, :3] = rgb_adj.to(device=orig_device, dtype=orig_dtype)
                out[i:j, :, :, 3:] = images[i:j, :, :, 3:]
            else:
                out[i:j] = rgb_adj.to(device=orig_device, dtype=orig_dtype)

    info = {
        'applied': True,
        'dL': round(dL, 4),
        'dC': round(dC, 4),
        'guard': round(guard, 3),
        'scale_L': round(float(eff_scale[0].item()), 3),
        'scale_C': round(0.5 * float(eff_scale[1].item() + eff_scale[2].item()), 3),
        'shift_L': round(float(eff_shift[0].item()), 4),
    }
    return out, info



def apply_oklab_boundary_seam_ramp(images: torch.Tensor, prev_tail: torch.Tensor, ramp_frames: int = 14):
    """Eliminates visible brightness/exposure flash at clip-to-clip boundary.
    Matches Frame 0 OKLab luminance (and gentle chroma) to the exact final frames of the
    immediately preceding clip, then smoothly cosine-decays back to the global color anchor
    over `ramp_frames` (~0.6s at 24 fps).
    """
    if images is None or prev_tail is None or images.ndim != 4 or prev_tail.ndim != 4:
        return images, {'applied': False}
    t_total = int(images.shape[0])
    n_ramp = min(int(ramp_frames), max(0, t_total // 2))
    if n_ramp < 2 or len(prev_tail) < 1:
        return images, {'applied': False}
    orig_device = images.device
    orig_dtype = images.dtype
    work_dev = torch.device('cuda') if torch.cuda.is_available() else orig_device
    with torch.no_grad():
        prev_lab = _srgb_to_oklab(prev_tail[-2:, :, :, :3].to(device=work_dev, dtype=torch.float32))
        cur_lab = _srgb_to_oklab(images[:2, :, :, :3].to(device=work_dev, dtype=torch.float32))
        mu_prev = prev_lab.mean(dim=(0, 1, 2))
        mu_cur = cur_lab.mean(dim=(0, 1, 2))
        if not (torch.isfinite(mu_prev).all() and torch.isfinite(mu_cur).all()):
            return images, {'applied': False}
        d_l = float((mu_prev[0] - mu_cur[0]).clamp(-0.14, 0.14).item())
        d_a = float((mu_prev[1] - mu_cur[1]).clamp(-0.06, 0.06).item()) * 0.70
        d_b = float((mu_prev[2] - mu_cur[2]).clamp(-0.06, 0.06).item()) * 0.70
        if abs(d_l) < 0.003 and abs(d_a) < 0.003 and abs(d_b) < 0.003:
            return images, {'applied': False, 'dL_seam': round(d_l, 4)}
        import math as _m_seam
        weights = torch.tensor(
            [0.5 * (1.0 + _m_seam.cos(_m_seam.pi * i / float(n_ramp))) for i in range(n_ramp)],
            device=work_dev,
            dtype=torch.float32,
        ).view(n_ramp, 1, 1, 1)
        shift_vec = torch.tensor([d_l, d_a, d_b], device=work_dev, dtype=torch.float32).view(1, 1, 1, 3)
        head_blk = images[:n_ramp, :, :, :3].to(device=work_dev, dtype=torch.float32)
        head_lab = _srgb_to_oklab(head_blk) + weights * shift_vec
        head_rgb = _oklab_to_srgb(head_lab)
        out = images.clone()
        out[:n_ramp, :, :, :3] = head_rgb.to(device=orig_device, dtype=orig_dtype)
    return out, {'applied': True, 'dL_seam': round(d_l, 4), 'ramp_frames': n_ramp}

class BartColorAnchor:
    """Anchors clip >= 2 lightness, contrast, and saturation to approved Clip 1 in OKLab space
    to stop multi-clip darkening, oversaturation, and plastic degradation.
    """
    @classmethod
    def INPUT_TYPES(cls):
        return {
            'required': {
                'images': ('IMAGE',),
                'project': ('STRING',),
                'revision': ('INT',),
                'clip_index': ('INT', {'default': 2, 'min': 1, 'max': 999}),
            },
            'optional': {
                'luma_strength': ('FLOAT', {'default': 0.65, 'min': 0.0, 'max': 1.0}),
                'chroma_strength': ('FLOAT', {'default': 0.75, 'min': 0.0, 'max': 1.0}),
            },
        }
    RETURN_TYPES = ('IMAGE',)
    FUNCTION = 'run'
    CATEGORY = 'BART/Native Cinema/internal'

    def run(self, images, project, revision, clip_index, luma_strength=0.65, chroma_strength=0.75):
        if int(clip_index) <= 1:
            return (images,)
        t0 = time.perf_counter()
        try:
            from .h3_math_accel import _emit_module_phase as _emit_mod
            _emit_mod('reality_anchor', 'running')
        except Exception:
            _emit_mod = None
        try:
            p = e.project_at(project)
            st = p.read()
            if st['revision'] != revision:
                raise StateError('BART: projekt byl mezitím změněn.')
            ref_frames = None
            master_ref = None
            src_label = 'none'
            if st.get('approved'):
                first_clip = st['approved'][0]
                m_obj = first_clip.get('objects', {}).get('motion')
                if m_obj:
                    raw = e.unpack(p.get(m_obj)).get('frames')
                    if raw is not None and raw.ndim == 4 and len(raw) > 0:
                        ref_frames = raw.float().div_(255.0)
                        src_label = f'clip1_approved({len(ref_frames)}f)'
            if st.get('spec', {}).get('master'):
                try:
                    m_data = e.unpack(p.get(st['spec']['master']))
                    ref_img = m_data.get('reference_image')
                    if ref_img is not None and ref_img.ndim == 4:
                        master_ref = ref_img.float()
                except Exception:
                    master_ref = None
            if ref_frames is not None and master_ref is not None and ref_frames.shape[1:] == master_ref.shape[1:]:
                # Anchor to both Clip 1 and Master Photo so multi-clip chains never drift in exposure or color
                n_m = max(1, len(ref_frames) // 2)
                ref_frames = torch.cat([ref_frames, master_ref[:1].repeat(n_m, 1, 1, 1)], dim=0)
                src_label = src_label + '+master_photo'
            elif ref_frames is None and master_ref is not None:
                ref_frames = master_ref
                src_label = 'master_photo'
            if ref_frames is None:
                print(f'[BART COLOR ANCHOR] clip={clip_index} SKIP (no reference found)', flush=True)
                return (images,)
            eff_l = min(0.92, float(luma_strength) + (0.18 if int(clip_index) >= 3 else 0.0))
            eff_c = min(0.92, float(chroma_strength) + (0.15 if int(clip_index) >= 3 else 0.0))
            out, info = apply_oklab_color_anchor(images, ref_frames, luma_strength=eff_l, chroma_strength=eff_c)
            seam_info = {'applied': False}
            if st.get('approved'):
                try:
                    prev_clip = st['approved'][-1]
                    pm_obj = prev_clip.get('objects', {}).get('motion')
                    if pm_obj:
                        praw = e.unpack(p.get(pm_obj)).get('frames')
                        if praw is not None and praw.ndim == 4 and len(praw) > 0:
                            out, seam_info = apply_oklab_boundary_seam_ramp(out, praw[-3:].float().div_(255.0), ramp_frames=14)
                except Exception:
                    pass
            ms = (time.perf_counter() - t0) * 1000.0
            if info.get('applied') or seam_info.get('applied'):
                _seam_str = f" seam_dL={seam_info.get('dL_seam', 0.0):+.4f}({seam_info.get('ramp_frames', 0)}f)" if seam_info.get('applied') else ""
                print(
                    f"[BART COLOR ANCHOR] APPLIED clip={clip_index} ref={src_label} "
                    f"dL={info.get('dL', 0.0):.4f} dC={info.get('dC', 0.0):.4f} guard={info.get('guard', 1.0):.2f} "
                    f"scale_L={info.get('scale_L', 1.0):.3f} scale_C={info.get('scale_C', 1.0):.3f} shift_L={info.get('shift_L', 0.0):+.4f}{_seam_str} ms={ms:.1f}",
                    flush=True,
                )
            if _emit_mod is not None:
                _emit_mod('reality_anchor', 'done')
            return (out,)
        except Exception as exc:
            if _emit_mod is not None:
                _emit_mod('reality_anchor', 'error')
            print(f'[BART COLOR ANCHOR] clip={clip_index} fallback (original kept): {exc}', flush=True)
            return (images,)


class BartV3IntegratedMemory:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'project':('STRING',),'revision':('INT',)}}
    RETURN_TYPES=('IMAGE',)*7+('AUDIO',)*6+('IMAGE',)
    RETURN_NAMES=SLOTS+('motion_tail',)
    FUNCTION='run';CATEGORY='BART/Native Cinema/internal'
    @classmethod
    def IS_CHANGED(cls,**kw):return float('nan')
    def _load(self,project,revision):
        p=e.project_at(project);s=p.read()
        if s['revision']!=revision:raise StateError('BART: projekt byl mezitím změněn.')
        data=e.unpack(p.get(s['spec']['master']));out=[]
        for k in SLOTS:
            v=data.get(k)
            if v is not None:
                if k in VIDEOS:v=v.float().div_(255)
                elif k in SOUNDS+AUDIOS:v={'waveform':v,'sample_rate':int(data[k+'_sr'].item())}
            out.append(v)
        if out[0] is not None:
            print('[BART REFERENCE SYNC] H3_INPUT master='+s['spec']['master']+' picture_sha256='+reference_digest(out[0]),flush=True)
        tail=_bart_motion_input_tail(e.unpack(p.get(s['approved'][-1]['objects']['motion']))['frames']) if s['approved'] and s['spec']['settings']['motion']=='VIDEO_REF' else None
        if tail is not None:print(f'BART Motion: loaded {len(tail)} actual frames from approved clip {len(s["approved"])}')
        return (*out,tail)

    def run(self,project,revision):
        *out,tail=self._load(project,revision)
        return (*out,tail.float().div_(255) if tail is not None else None)

class BartR55IntegratedMemory(BartV3IntegratedMemory):
    """R61: Split approved motion into bounded motion reference and
    independent sharp boundary so the large full-resolution float tail is not
    retained in Comfy's output cache when compact mode is used."""
    @classmethod
    def INPUT_TYPES(cls):
        d=super().INPUT_TYPES()
        d['required']['scale']=('FLOAT',{'default':1.,'min':.5,'max':1.})
        return d
    RETURN_TYPES=BartV3IntegratedMemory.RETURN_TYPES+('IMAGE',)
    RETURN_NAMES=BartV3IntegratedMemory.RETURN_NAMES+('boundary',)
    def run(self,project,revision,scale):
        from .motion_budget import motion_from_stored_uint8
        all_refs=self._load(project,revision)
        *references,tail=all_refs
        if tail is None:raise StateError('BART R55: missing approved motion context')
        try:compact,boundary=motion_from_stored_uint8(tail,scale)
        except (ValueError,TypeError,RuntimeError) as exc:
            print('[BART MOTION R61] original reference fallback:',exc,flush=True)
            compact=tail.float().div_(255);boundary=compact[-1:].contiguous()
        return (*references,compact,boundary)


def read_loras(raw):
    if not raw:return []
    data=json.loads(raw)
    if not isinstance(data,dict):raise ValueError('BART: neplatná LoRA konfigurace')
    if not data.get('enabled',False):return []
    slots=data.get('slots',[])
    if not isinstance(slots,list) or len(slots)>10:raise ValueError('BART: nejvýše 10 LoRA slotů')
    import folder_paths,nodes
    available=set(folder_paths.get_filename_list('loras'))
    result=[]
    for slot in slots:
        if not slot.get('enabled',False):continue
        name=slot.get('name');m=float(slot.get('model',1));c=float(slot.get('clip',0))
        if name not in available:raise ValueError(f'BART: chybí LoRA {name}')
        if not all(math.isfinite(x) and -4<=x<=4 for x in (m,c)):raise ValueError('BART: neplatná síla LoRA')
        if 'LoraLoader' not in nodes.NODE_CLASS_MAPPINGS:raise ValueError('BART: chybí LoraLoader')
        result.append(dict(name=name,model=m,clip=c))
    return result

# Native Director V13.11: optional model-path H3 optimizers. Off means NO added nodes.
OPT_DEFAULTS={
 'enabled':False,'memory_enabled':False,
 'memory':{'fused_qkv':'auto','mlp_memory':'auto','chunk_rows':4096,'preserve_precision':True,'precision_mode':'Auto','qkv_streaming_mode':'Auto','embedding_memory_mode':'Auto','kitchen_v_memory_mode':'Standard'},
}
def read_optimization(raw):
    if not raw:return None
    x=json.loads(raw)
    if not isinstance(x,dict):raise ValueError('BART: neplatná konfigurace BART Optimalizace')
    # Safely migrate legacy JSONs that carried removed sparse attention keys.
    allowed_extra={'sparse','sparse_enabled'}
    cleaned={k:v for k,v in x.items() if k not in allowed_extra}
    if set(cleaned)=={'enabled','memory'}:
        cleaned={**cleaned,'memory_enabled':cleaned['enabled']}
    if set(cleaned)!=set(OPT_DEFAULTS) or any(type(cleaned[k]) is not bool for k in ('enabled','memory_enabled')):
        raise ValueError('BART: neplatná konfigurace BART Optimalizace')
    cleaned['enabled']=bool(cleaned['memory_enabled'])
    mem=cleaned['memory']
    if not isinstance(mem,dict) or set(mem)!=set(OPT_DEFAULTS['memory']):
        raise ValueError('BART: neplatné položky optimalizace memory')
    for k,default in OPT_DEFAULTS['memory'].items():
        v=mem[k]
        if isinstance(default,bool):good=type(v) is bool
        elif isinstance(default,int):good=type(v) is int and 0<=v<=65536
        elif isinstance(default,float):good=type(v) in (float,int) and math.isfinite(v) and 0<=v<=1
        else:good=isinstance(v,str) and bool(v.strip()) and len(v)<=128
        if not good:raise ValueError('BART: neplatný optimalizační parametr '+k)
    if not cleaned['enabled']:return None
    return cleaned

def optimization_preflight(config):
    if config is None:return
    import nodes
    active=[('H3MemoryOptimization','memory')] if config.get('memory_enabled', config.get('enabled', False)) else []
    missing=[typ for typ,_ in active if typ not in nodes.NODE_CLASS_MAPPINGS]
    if missing:raise RuntimeError('BART: chybí optimalizační uzly: '+', '.join(missing))
    for typ,section in active:
        inputs=nodes.NODE_CLASS_MAPPINGS[typ].INPUT_TYPES()
        allowed={**inputs.get('required',{}),**inputs.get('optional',{})}
        unexpected=set(config[section])-set(allowed)
        if unexpected:raise RuntimeError('BART: nekompatibilní rozhraní '+typ+': '+', '.join(sorted(unexpected)))

IMAGE_MODES=('REFERENCE','EXACT_START','COMPOSITION_LOCK')

def opening_mode(settings,index):
    return settings.get('image_input_mode','REFERENCE') if index==1 or settings.get('clip_mode_explicit',False) else 'REFERENCE'

_HYBRID_H3_RE=re.compile(r'hybrid|fl[_ -]?ref2va|fl2va[_ -]?ref2va|ref2va[_ -]?fl2va|ref[_ -]?gate',re.I)
_FL2VA_H3_RE=re.compile(r'fl2va|(?<![a-z0-9])i2v(?![a-z0-9])',re.I)

def is_hybrid_h3_name(name):
    return bool(_HYBRID_H3_RE.search(str(name or '')))

def is_pure_fl2va_name(name):
    s=str(name or '')
    return bool(_FL2VA_H3_RE.search(s)) and not is_hybrid_h3_name(s)

def is_fl2va_capable_name(name):
    s=str(name or '')
    return s.lower().endswith(('.safetensors','.sft')) and (is_pure_fl2va_name(s) or is_hybrid_h3_name(s))

def exact_preflight(settings,layout,index=1):
    import nodes
    import folder_paths
    model=str(settings.get('start_frame_model') or '').strip()
    if not model:
        candidates=set()
        for folder in ('diffusion_models','unet','checkpoints'):
            try:
                candidates.update(('checkpoints|' if folder=='checkpoints' else '')+n for n in folder_paths.get_filename_list(folder) if is_fl2va_capable_name(n))
            except (KeyError,ValueError):pass
        if len(candidates)==1:
            model=next(iter(candidates))
        elif len(candidates)>1:
            raise ValueError('BART: Nalezeno více FL2VA/Hybrid modelů. Vyber jeden v panelu Přesný Start Frame: '+', '.join(sorted(candidates)))
        else:
            raise ValueError('BART: Nenalezen FL2VA/Hybrid model ve složkách diffusion_models / unet / checkpoints. Ověř název a umístění.')
    if not is_fl2va_capable_name(model):
        raise ValueError('BART: Vybraný startovací model nemá označení FL2VA ani Hybrid: '+model)
    if 'MiniMaxH3ImageToVideo' not in nodes.NODE_CLASS_MAPPINGS:
        raise RuntimeError('BART: ComfyUI nemá MiniMaxH3ImageToVideo.')
    if index==1 and set(layout)-{'reference_image'}:
        raise ValueError('BART: Přesný start prvního klipu podporuje pouze Picture 1. Další reference použij v režimu Reference.')
    ui.check_model_alias(dict(settings,model=model),True)
    e.model_preflight(dict(settings,model=model))
    settings['start_frame_model']=model
    print('[BART IMAGE INPUT] FL2VA model='+model,flush=True)

class BartLastOpeningFrame:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'images':('IMAGE',)}}
    RETURN_TYPES=('IMAGE',);FUNCTION='run';CATEGORY='BART/Native Cinema/internal'
    def run(self,images):
        if images is None or images.ndim!=4 or images.shape[-1]!=3 or not len(images):raise ValueError('BART: chybí poslední snímek schváleného klipu.')
        return (images[-1:].contiguous(),)

class BartExactOpeningFrame:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'images':('IMAGE',),'reference':('IMAGE',)}}
    RETURN_TYPES=('IMAGE',);FUNCTION='run';CATEGORY='BART/Native Cinema/internal'
    def run(self,images,reference):
        import torch
        import torch.nn.functional as F
        if images.ndim!=4 or images.shape[-1]!=3 or not len(images):raise ValueError('BART: neplatný dekódovaný obraz.')
        frame=picture_one(reference).to(device=images.device,dtype=images.dtype)
        if frame.shape[1:3]!=images.shape[1:3]:
            frame=F.interpolate(frame.movedim(-1,1),size=images.shape[1:3],mode='bilinear',align_corners=False).movedim(1,-1)
        result=images.clone();result[:1]=frame.clamp(0,1)
        print('[BART IMAGE INPUT] first decoded frame replaced by source; remaining frames unchanged',flush=True)
        return (result,)

def build_integrated(g,project,ctx,layout,preview=None,refiner_owner=None,spiral_config=None,director_owner=None):
    s=dict(ctx['settings']);add=g.node
    from .performance import log as perf_log
    perf_log('video_graph_start',clip_index=ctx['index'],width=s.get('width'),height=s.get('height'),frames=s.get('frames'),steps=s.get('steps'),model=s.get('model'),clip=s.get('clip'),motor=bool(s.get('studio_engine')),preview=bool(preview),refiner=bool((s.get('refiner') or {}).get('enabled')))
    # R37.1: only test runs use a graph-local native-only path.
    _r43_root=Path(__file__).resolve().parents[1]
    _r43_armed=(_r43_root/'BART_R43_GPU_TEST.json').is_file()
    _r43_cfg=None
    if _r43_armed:
        from .r43_gpu.adapter import read_marker
        _r43_cfg=read_marker(_r43_root)
        if not s.get('studio_engine'):
            raise RuntimeError('BART R43: zapni BART ENGINE UNIFIED v H3 Directoru, nebo vypni R43 marker.')
        if ctx['index']!=1 or ctx.get('previous') or s.get('attempt',0)!=0 or (s['width'],s['height'],s['steps'])!=(960,576,8):
            raise ValueError('BART R43: nový projekt, klip 1, první pokus, 960x576, 8 kroků.')
        if not 107<=s['frames']<=208:
            raise ValueError('BART R43: doporučeno 107 snímků z posledního testu; povoleno 107–208.')
        from .r37_reference_audit import isolate_graph_settings
        s,_r43_bypassed=isolate_graph_settings(s,preview,spiral_config)
        preview=None;spiral_config=None
        print('[BART R43 GPU] isolated native path, bypassed='+str(_r43_bypassed),flush=True)
    _r37_armed=(Path(__file__).resolve().parents[1]/'BART_R37_REF_TEST.json').is_file()
    _r37_bypassed=[]
    if _r37_armed:
        from .r37_reference_audit import isolate_graph_settings
        s,_r37_bypassed=isolate_graph_settings(s,preview,spiral_config)
        preview=None
        spiral_config=None
        print('[BART R37.1] NATIVE ONLY; bypassed settings='+str(_r37_bypassed)+'; legacy diagnostic reservations skipped',flush=True)
    mode=opening_mode(s,ctx['index']);exact=mode=='EXACT_START'
    if _r43_cfg is not None and (mode!='REFERENCE' or set(layout)!={'reference_image'}):
        raise ValueError('BART R43: REFERENCE, pouze Picture 1.')

    if exact:
        exact_preflight(s,layout,ctx['index']);s['model']=s['start_frame_model']
    print('[BART IMAGE INPUT] clip='+str(ctx['index'])+' mode='+mode,flush=True)
    model=(add('BartH3DirectorConsole','model',model_key='checkpoints||'+s['model'].split('|',1)[1],weight_dtype='default',allow_unverified=False) if s['model'].startswith('checkpoints|') else add('UNETLoader','model',unet_name=s['model'],weight_dtype='default')).out(0)
    clip=add('CLIPLoader','text',clip_name=s['clip'],type='minimax',device='default').out(0)
    for i,slot in enumerate(s.get('loras',[])):
        loader=add('LoraLoader',f'lora_{i}',model=model,clip=clip,lora_name=slot['name'],strength_model=slot['model'],strength_clip=slot['clip'])
        model,clip=loader.out(0),loader.out(1)
    raw_model=model
    if s.get('optimization'):
        op=s['optimization']
        memory=bool(op.get('memory_enabled',op.get('enabled',False)))
        print(f'[BART OPT] BART Optimalizace memory={memory} preserve_precision={op["memory"]["preserve_precision"]}',flush=True)
        if memory:
            model=add('H3MemoryOptimization','native_h3_memory_optimization',model=model,**op['memory']).out(0)
            try:
                import nodes as _comfy_nodes
                _has_fc = 'ForecastCache' in getattr(_comfy_nodes, 'NODE_CLASS_MAPPINGS', {})
            except Exception:
                _has_fc = False
            _steps_i = int(s.get('steps', 8))
            if _has_fc and _steps_i > 12:
                model=add('ForecastCache','native_forecast_cache',model=model,reuse_threshold=0.20,start_percent=0.15,end_percent=0.90,max_skip=2).out(0)
                print(f'[BART OPT] ComfyUI v0.50 ForecastCache ACTIVE (video: steps={_steps_i}, thr=0.20, start=0.15, end=0.90, max_skip=2)',flush=True)
            model=add('BartH3MathAccelerator','bart_h3_math_accel',model=model,steps=int(s.get('steps',8)),clip_index=int(ctx['index'])).out(0)
    else:print('[BART OPT] BART Optimalizace memory=False',flush=True)
    # V37 is passive and bypasses only the older passive Probe A during capture.
    from .blackbox_v37 import reserve
    bb_token=None if (_r37_armed or _r43_armed) else reserve(project,ctx,spiral_config)
    # BART GPU Test A: opt-in PASSIVE probe, independent of the four-piston motor.
    from ..bart_passive_probe_a import config_for_clip
    _probe_a_cfg = None if (_r37_armed or _r43_armed or bb_token) else config_for_clip(project, ctx['index'], s['steps'])
    if _probe_a_cfg is not None:
        if spiral_config and spiral_config.get('enabled', False):
            raise RuntimeError('BART Test A: disable legacy Spiral R4 (no mixed diagnostic/correction)')
        if 'piston_config' in locals() and piston_config and piston_config.get('enabled', False):
            raise RuntimeError('BART Test A: disable active Fifth Piston V0.2')
        model=add('BartH3PassiveProbeA','test_a_passive_probe',
                  model=model,project=project,clip_index=ctx['index'],
                  max_calls=_probe_a_cfg['max_calls'],
                  sample_every=_probe_a_cfg['sample_every'],
                  max_samples=_probe_a_cfg['max_samples']).out(0)
    # BART SPIRAL V34: opt-in MODEL intervention, no change when disabled.
    if spiral_config:
        print(f"[BART SPIRAL] R4 DIRECTOR config enabled={bool(spiral_config.get('enabled'))} "
              f"memory={bool(spiral_config.get('intra_clip_memory',False))} "
              f"preview_attached={preview is not None}",flush=True)
    if spiral_config and spiral_config.get('enabled',False):
        cfg=spiral_config
        reference=add('BartSpiralReferenceLoader','spiral_ref',path_in_output=cfg['reference_path'],project=project).out(0)
        model=add('BartSpiralModelHook','spiral_hook',
                  model=model,reference=reference,enabled=True,
                  alpha=cfg['alpha'],start_call=cfg['start_call'],end_call=cfg['end_call'],
                  every_n_calls=cfg['every_n_calls'],threshold=cfg['threshold'],
                  temporal_alignment=cfg['temporal_alignment'],
                  intra_clip_memory=cfg.get('intra_clip_memory',False),
                  memory_alpha=cfg.get('memory_alpha',0.015),
                  memory_threshold=cfg.get('memory_threshold',0.75)).out(0)
    if bb_token:model=add('BartV37BlackBoxAttach','bb_main_attach',model=model,token=bb_token,stage='main').out(0)
    studio=bool(s.get('studio_engine',False))
    r=s.get('refiner') or {}
    if studio and (bb_token or _probe_a_cfg is not None or (spiral_config and spiral_config.get('enabled'))):
        raise RuntimeError('BART: disable other experimental hooks')
    if studio:
        engine=add('BartUnifiedAttach','unified_attach',model=model,director_owner=str(director_owner or ''),refiner_owner=str(refiner_owner or ''),clip_index=int(ctx['index']),cap=float(r.get('latent_strength',0.12)),threshold=float(r.get('latent_threshold',2.5)),steps=int(s['steps']),live=bool(r.get('l05_live',False)),width=int(s['width']),height=int(s['height']),microlaser=bool(r.get('microlaser_r22',False)),sampler_name=str(s.get('sampler','')))
        model=engine.out(0); unified_witness=engine.out(1)
    if _r43_cfg is not None:
        _manifest={k:s.get(k) for k in ('model','width','height','frames','steps','seed','sampler','scheduler','video_vae','audio_vae')}
        _manifest.update(bypassed=_r43_bypassed,clip_index=ctx['index'])
        _r43_engine=add('BartR43Attach','r43_attach',model=model,mode=_r43_cfg['mode'],manifest=json.dumps(_manifest))
        model=_r43_engine.out(0)
        _r43_witness=_r43_engine.out(1)
    if preview is not None:model=add('BartV31PreviewAttach','live_preview',model=model,settings=json.dumps(preview)).out(0)
    vae=add('VAELoader','video_vae',vae_name=s['video_vae']).out(0)
    avae=add('VAELoader','audio_vae',vae_name=s['audio_vae']).out(0)
    # Keep the sharp boundary at original resolution and every actual motion
    # frame; only the motor's continuation reference is budgeted.
    from .motion_budget import normal_scale
    _r61_blocked=bool(_r43_armed or _r37_armed or bb_token or _probe_a_cfg or (spiral_config and spiral_config.get('enabled')) or any((_r43_root/k).is_file() for k in ('BART_R32_TRIAL.json','BART_R33_BRIDGE.json','BART_CAPTURE_R21_ONCE.txt','BART_R51_FEEDBACK.json')))
    _r61_scale=normal_scale(ctx,s,exact,blocked=_r61_blocked)
    if _r61_scale is None:refs=add('BartV3IntegratedMemory','memory',project=project,revision=ctx['revision'])
    else:refs=add('BartR55IntegratedMemory','memory',project=project,revision=ctx['revision'],scale=_r61_scale)
    prompt=remap(ctx['prompt'],layout)
    kw={'clip':clip,'vae':vae,'audio_vae':avae,'width':s['width'],'height':s['height'],'length':s['frames'],'ref_image_size':'match'}
    picture_count=sum(k in layout for k in PICTURES)
    for j,k in enumerate(k for k in PICTURES if k in layout):kw[f'ref_images.ref_image_{j}']=refs.out(SLOTS.index(k))
    nv=0
    for k in VIDEOS:
        if k not in layout:continue
        kw[f'ref_videos.ref_video_{nv}']=refs.out(SLOTS.index(k))
        audio=SOUNDS[VIDEOS.index(k)]
        if audio in layout:kw[f'ref_video_audios.ref_video_audio_{nv}']=refs.out(SLOTS.index(audio))
        nv+=1
    for j,k in enumerate(k for k in AUDIOS if k in layout):kw[f'ref_audios.ref_audio_{j}']=refs.out(SLOTS.index(k))
    _motion_vid_key=None; _motion_vid_idx=None; _motion_boundary_slot=None
    if ctx['previous'] and s['motion']=='VIDEO_REF' and not exact and not ctx.get('film_cut'):
        # Reality Anchor: keep Picture 1 as the original master photograph whenever a free slot exists,
        # and place the previous clip's last frame into the next Picture slot (typically Picture 2).
        try:
            from .v5_settings import read_v5_settings as _read_v5_int
            _v5_cfg = _read_v5_int()
        except Exception:
            _v5_cfg = {'reality_anchor_enabled': True, 'p1_anchor': True, 'oklab_anchor': True, 'luma_strength': 0.65, 'chroma_strength': 0.75}
        _keep_master=('reference_image' in layout and picture_count<4 and bool(_v5_cfg.get('reality_anchor_enabled', True)) and bool(_v5_cfg.get('p1_anchor', True)))
        _boundary_img=refs.out(len(SLOTS)+1) if _r61_scale is not None else add('BartLastOpeningFrame','ref2va_last_opening_frame',images=refs.out(len(SLOTS))).out(0)
        if _keep_master:
            # Continuity-first order: Picture 1 = BOUNDARY_FRAME (locks pose/camera even after Motion Gate drops Video 1),
            # Picture {master_slot+1} = MASTER_PHOTO (clean texture/detail/color reference only).
            master_slot=picture_count
            kw[f'ref_images.ref_image_{master_slot}']=kw['ref_images.ref_image_0']
            kw['ref_images.ref_image_0']=_boundary_img
            boundary_slot=0
            picture_count+=1
        else:
            boundary_slot=0 if 'reference_image' in layout else picture_count
            kw[f'ref_images.ref_image_{boundary_slot}']=_boundary_img
            if 'reference_image' not in layout:picture_count+=1
        if nv>=3:raise ValueError('BART: chybí volný slot videa pro pohybovou paměť.')
        _motion_vid_key=f'ref_videos.ref_video_{nv}'; _motion_vid_idx=nv+1; _motion_boundary_slot=boundary_slot+1
        kw[_motion_vid_key]=refs.out(len(SLOTS))
        if _keep_master:
            prompt=(
                f'Continue immediately from the final frame of <Video {nv+1}>. Preserve camera angle, framing, screen direction, subject pose, lighting and ongoing motion at the boundary. '
                f'No cut, no reset, no mirrored composition. <Picture 1> is the exact approved boundary frame from <Video {nv+1}> — start directly from <Picture 1>. '
                f'<Picture {master_slot+1}> is the original photographic master reference ONLY for photorealistic skin texture, fine pores, natural lighting, white balance, and color fidelity — do NOT reset pose, framing, or camera to <Picture {master_slot+1}>. '
                + ('Strictly preserve natural film grain, realistic skin pores, and exact lighting/exposure from <Picture ' + str(master_slot+1) + '> with zero waxy/plastic smoothing or color shift.\n' if int(ctx['index'])>=3 else '\n')
                +prompt+f'\nContinue from the ending motion and camera position of <Video {nv+1}> and <Picture 1>. Generate the next moment without replaying the reference.'
            )
            print(f'[BART REALITY ANCHOR] clip={ctx["index"]} Picture 1=BOUNDARY_FRAME (primary) | Picture {master_slot+1}=MASTER_PHOTO (texture/detail)',flush=True)
        else:
            prompt=f'Continue immediately from the final frame of <Video {nv+1}>. Preserve camera angle, framing, screen direction, subject pose, lighting and ongoing motion at the boundary. No cut, no reset, no mirrored composition. <Picture {boundary_slot+1}> is the approved boundary frame; other pictures are identity references, not a reset.\n'+prompt+f'\nContinue from the ending motion and camera position of <Video {nv+1}>. Generate the next moment without replaying the reference.'
        print(f'BART Motion: clip {ctx["index"]} <- approved {ctx["index"]-1}, Video {nv+1}, object {ctx["previous"]["motion"]}')
    else:
        print(f'BART Motion: clip {ctx["index"]}, '+('FL2VA previous decoded last frame' if exact and ctx['previous'] and s['motion']=='VIDEO_REF' else 'FILM CUT (no motion tail)' if ctx.get('film_cut') else 'new shot'))
    # Approved character references are additional still pictures, never a
    # replacement for motion video or manually configured Picture slots.
    from .character_memory import select_for_scene
    characters=[] if exact else select_for_scene(project,ctx.get('scene_source',ctx['prompt']),max(0,4-picture_count),ctx['index'])
    first_slot=picture_count
    for j,person in enumerate(characters):
        index=first_slot+j
        kw[f'ref_images.ref_image_{index}']=add('BartV3CharacterReference',f'character_{index}',project=project,character_id=person['id']).out(0)
        label=index+1
        hair=f" Maintain original hair: {person['hair']}." if person.get('hair') else ''
        prompt=(f"Identity reference: <Picture {label}> is {person['name']}. Preserve this character's established face and hair appearance.{hair} Do not copy the reference framing or pose.\n"+prompt)
        print(f'[BART CHARACTER] klip {ctx["index"]}: {person["id"]} {person["name"]} -> Picture {label}',flush=True)
    if ctx.get('film_cut'):
        # A shot boundary, not a new project: keep approved cast references and
        # project identity; deliberately DO NOT import previous-shot motion.
        # The reference images are wired above, so the wording remains truthful.
        prompt=("INTENTIONAL FILM EDIT / HARD CUT TO A NEW CAMERA SHOT. "
                "This is the same story, not a new movie. Preserve the identity, "
                "face, hair, wardrobe and established traits of any returning characters "
                "using their supplied Picture references; do not copy the pose or framing "
                "of the shot before the cut. Follow this shot's own action and camera.\n"
                +prompt)
    if ctx['index']==1:
        prompt=('Opening shot: preserve the screen-left and screen-right placement, orientation and spatial relationships in <Picture 1>. Do not mirror or horizontally flip the reference composition. Follow the requested action naturally.\n'+prompt)
    kw['prompt']=prompt
    if mode=='COMPOSITION_LOCK':
        prompt=('Opening composition constraint: match the reference camera position, framing, visible face angle, foreground/background geometry and screen direction. Begin with the reference pose, then perform the requested action.\n'+prompt)
        kw['prompt']=prompt
    # BART R37.1: test is isolated before any optional nodes are constructed.
    from .r37_reference_audit import active_config
    _r37 = None
    if _r37_armed:
        _r37 = active_config(project,ctx,layout,mode,characters,s,False)
        if _r37 is None:
            raise RuntimeError('R37: test marker removed during graph construction; retry.')
        _r37.update(version='R37.1',bypassed_configurations=_r37_bypassed,
                    native_only=True,conditioning_prompt=kw['prompt'])
    if _r37 is not None:
        _r37_manifest=json.dumps(_r37)
        _probe=add('BartR37RefAudit','r37_reference_audit',image=kw['ref_images.ref_image_0'],vae=vae,manifest=_r37_manifest)
        kw['ref_images.ref_image_0']=_probe.out(0)
        kw['vae']=_probe.out(1)
        kw['ref_image_size']=_r37['ref_image_size']
    if exact:
        if any(m[1].lower().replace(' ','') not in ('picture','pic') or m[2]!='1' for m in TAG.finditer(prompt)):
            raise ValueError('BART: Přesný start FL2VA nepodporuje další multimodální tagy; použij REF2VA nebo čistý text.')
        plain=TAG.sub('the opening image',prompt)
        use_previous=bool(ctx['previous']) and s['motion']=='VIDEO_REF' and not ctx.get('film_cut')
        opening=add('BartLastOpeningFrame','last_opening_frame',images=refs.out(len(SLOTS))).out(0) if use_previous else refs.out(0)
        print(f'[BART OPENING RC15] clip={ctx["index"]} source='+('APPROVED_LAST_FRAME' if use_previous else 'PROJECT_PICTURE_1'),flush=True)
        if use_previous:plain='Continue naturally from this exact last frame of the preceding approved clip. No cut or reset.\n'+plain
        c=add('MiniMaxH3ImageToVideo','condition',clip=clip,vae=vae,prompt=plain,width=s['width'],height=s['height'],length=s['frames'],first_frame=opening)
    else:
        c=add('MiniMaxH3ReferenceToVideo','condition',**kw)
    sigmas=add('BasicScheduler','schedule',model=model,scheduler=s['scheduler'],steps=s['steps'],denoise=1.0).out(0)
    cond_out=c.out(0)
    if not exact and _motion_vid_key is not None:
        _mcfg=_read_motion_context_config()
        if _mcfg.get('enabled',True) and _mcfg.get('detach_mode','auto')=='auto' and int(s['steps'])>2:
            kw_late=dict(kw)
            kw_late.pop(_motion_vid_key, None)
            p_late=kw_late['prompt'].replace(f'the final frame of <Video {_motion_vid_idx}>', f'<Picture {_motion_boundary_slot}>').replace(f'of <Video {_motion_vid_idx}>', f'from <Picture {_motion_boundary_slot}>')
            p_late=re.sub(rf'<\s*Video\s+{_motion_vid_idx}\s*>', f'<Picture {_motion_boundary_slot}>', p_late, flags=re.I)
            kw_late['prompt']=p_late
            c_late=add('MiniMaxH3ReferenceToVideo','condition_late',**kw_late)
            cond_out=add(
                'BartH3MotionTimestepGate','motion_timestep_gate',
                conditioning=cond_out,
                conditioning_late=c_late.out(0),
                steps=int(s['steps']),
                sigmas=sigmas,
                sigma_threshold=float(_mcfg.get('detach_sigma_threshold',0.955)),
                min_percent=float(_mcfg.get('detach_min_percent',0.30)),
                max_percent=float(_mcfg.get('detach_max_percent',0.50)),
            ).out(0)
    _cfg_val=float(s.get('cfg',1.0) or 1.0)
    if _cfg_val>1.0+1e-4:
        _neg_cond=add('ConditioningZeroOut','neg_cond',conditioning=cond_out).out(0)
        guide=add('CFGGuider','guide',model=model,positive=cond_out,negative=_neg_cond,cfg=_cfg_val).out(0)
        print(f'[BART CFG] CFGGuider ACTIVE clip={ctx["index"]} cfg={_cfg_val:.2f} (negative=ConditioningZeroOut)',flush=True)
    else:
        guide=add('BasicGuider','guide',model=model,conditioning=cond_out).out(0)
    seed=(s['seed']+(0 if s.get('clip_mode_explicit') else ctx['index']-1)+s.get('attempt',0))%(2**64)
    noise=add('RandomNoise','noise',noise_seed=seed).out(0)
    sampler=add('KSamplerSelect','sampler',sampler_name=s['sampler']).out(0)
    latent=add('SamplerCustomAdvanced','sample',noise=noise,guider=guide,sampler=sampler,sigmas=sigmas,latent_image=c.out(1)).out(0)
    if _r43_cfg is not None:
        latent=add('BartR43Verify','r43_verify',latent=latent,witness=_r43_witness).out(0)
    if studio:
        bridge_armed=(Path(__file__).resolve().parents[1]/'BART_R33_BRIDGE.json').is_file()
        extra={'vae':vae} if bridge_armed else {}
        latent=add('BartUnifiedVerify','unified_verify',latent=latent,witness=unified_witness,**extra).out(0)
    if bb_token:latent=add('BartV37BlackBoxLatent','bb_main_sample',latent=latent,token=bb_token,label='main_sample').out(0)
    if s.get('refiner'):
        r=s['refiner']
        if r.get('latent_mask_enabled') and r.get('latent_mode')=='temporal' and not studio:
            latent=add('BartV31LatentTemporalMask','latent_temporal_mask',latent=latent,strength=float(r['latent_strength']),threshold=float(r['latent_threshold']),owner=refiner_owner).out(0)
        if ui.sam_active(r) and not r['enabled']:
            mask=ui.add_sam_mask(g,r,refiner_owner,vae,latent,bb_token=bb_token)
            latent=add('BartV31MaskWitness','sam_only_witness',latent=latent,mask=mask).out(0)
        if r['enabled']:
            latent=ui.add_refiner(g,s,r,refiner_owner,raw_model,vae,c.out(0),latent,sampler,seed,bb_token=bb_token)
    if s.get('latent_continuity_enabled'):
        if studio and ctx['previous'] and s['motion']=='VIDEO_REF' and not ctx.get('film_cut') and not bb_token:
            latent=add('BartLatentContinuity','latent_continuity',latent=latent,project=project,revision=ctx['revision'],strength=0.12).out(0)
        else:
            print('[BART LATENT CONTINUITY] SKIP first clip, cut, service or diagnostic capture',flush=True)
    if bb_token:latent=add('BartV37BlackBoxLatent','bb_before_decode',latent=latent,token=bb_token,label='before_decode').out(0)
    _r38_active=bool(_r37 and _r37.get('phase_probe'))
    if _r38_active:latent=add('BartR38LatentCapture','r38_latent_capture',latent=latent,manifest=_r37_manifest).out(0)
    from .r51_feedback.adapter import active as _r51_active
    _r51_will_run=bool(studio and ctx['index']==1 and not (_r43_armed or _r37_armed or bb_token or _probe_a_cfg) and _r51_active())
    _cadence_conflict=any((_r43_root/k).is_file() for k in ('BART_R32_TRIAL.json','BART_R33_BRIDGE.json','BART_CAPTURE_R21_ONCE.txt','BART_R51_FEEDBACK.json'))
    _cadence_route=bool(studio and not (_r43_armed or _r37_armed or bb_token or _probe_a_cfg or _cadence_conflict))
    _r63_active=False
    if _cadence_route:
        try:
            from .temporal_r64 import is_r63_enabled as _is_r63_enabled
            _r63_active=bool(_is_r63_enabled())
        except Exception:
            _r63_active=False
    _defer_ldst=bool(_r63_active or _r51_will_run or _r37 is not None or _r38_active)
    # LDST runs once, after cadence correction if active. Keep diagnostic
    # captures and the default graph identical to the v3.7 baseline.
    _detail_kw = {}
    if r.get('detail_stabilization') and not (_r61_blocked or _r51_will_run):
        _detail_kw['detail_stabilization'] = True
        if r.get('anatomy_protection'):
            _detail_kw['anatomy_protection'] = True
    _clip_i_sh=int(ctx['index']); _sh_str=0.14 if _clip_i_sh<=2 else (0.08 if _clip_i_sh==3 else 0.05)
    images=add('BARTFastVAEDecode','decode_video',samples=latent,vae=vae,sharpen_strength=_sh_str,
               ldst_enabled=not _defer_ldst,**({} if _defer_ldst else _detail_kw)).out(0)
    # R51 runs only on explicit one-shot arm, with no other diagnostic path.
    if _r51_will_run:
        _feedback=add('BartR51Feedback','r51_feedback',latent=latent,images=images,vae=vae,project=project,clip_index=int(ctx['index']))
        latent,images=_feedback.out(0),_feedback.out(1)
    # R60: R59 cadence correction is a normal part of the existing motor.
    # No extra visible node, model, diagnostic marker, sampler or JSON port.
    # Existing motor OFF and all older isolated captures retain exact routes.
    if _cadence_route:
        _cadence=add('BartR60CadenceCorrection','cadence_correction',latent=latent,images=images,vae=vae,project=project,clip_index=int(ctx['index']))
        latent,images=_cadence.out(0),_cadence.out(1)
    if _r63_active and not (_r37 is not None or _r38_active or _r51_will_run):
        images=add('BARTLDSTEnhance','post_r63_ldst',images=images,sharpen_strength=_sh_str,**_detail_kw).out(0)
    if _r37 is not None:images=add('BartR37FirstSecond','r37_first_second',images=images,manifest=_r37_manifest).out(0)
    if _r38_active:images=add('BartR38PhaseProbe','r38_phase_probe',images=images,latent=latent,vae=vae,manifest=_r37_manifest).out(0)
    if bb_token:images=add('BartV37BlackBoxImages','bb_final_decoded',images=images,token=bb_token,label='final_decoded').out(0)
    if exact:images=add('BartExactOpeningFrame','exact_opening_frame',images=images,reference=opening).out(0)
    if int(ctx['index'])>=2 and not ctx.get('film_cut') and not (_r37 is not None or _r38_active or bb_token):
        try:
            from .v5_settings import read_v5_settings as _read_v5_ca
            _v5_ca = _read_v5_ca()
        except Exception:
            _v5_ca = {'reality_anchor_enabled': True, 'oklab_anchor': True, 'luma_strength': 0.65, 'chroma_strength': 0.75}
        if bool(_v5_ca.get('reality_anchor_enabled', True)) and bool(_v5_ca.get('oklab_anchor', True)):
            images=add('BartColorAnchor','color_anchor',images=images,project=project,revision=ctx['revision'],clip_index=int(ctx['index']),luma_strength=float(_v5_ca.get('luma_strength',0.65)),chroma_strength=float(_v5_ca.get('chroma_strength',0.75))).out(0)
    audio=add('VAEDecodeAudio','decode_audio',samples=latent,vae=avae).out(0)
    video=add('CreateVideo','mux',images=images,audio=audio,fps=24.0).out(0)
    final=add('BartV3StageClip','stage',project=project,revision=ctx['revision'],index=ctx['index'],seed=str(seed),latent=latent,images=images,video=video)
    return {'result':(final.out(0),final.out(1)), 'expand':g.finalize()}

class BartNativeCinemaIntegratedV3(e.BartNativeCinemaStudioV3):
    OUTPUT_NODE=True  # Director remains executable without a visible Cinema Output node.
    @classmethod
    def INPUT_TYPES(cls):
        d=super().INPUT_TYPES();d['required'].pop('scene_script')
        d['required']['project']=('STRING',{'default':'BART_CINEMA_V3_01'})
        d['required']['motion']=(['VIDEO_REF','OFF'],)
        d['required']['allow_renamed_model']=('BOOLEAN',{'default':False})
        d['optional']={'script_packet':('STRING',{'lazy':True,'forceInput':True}),**{k:('IMAGE' if k in PICTURES+VIDEOS else 'AUDIO',{'lazy':True,'forceInput':True}) for k in SLOTS},'preview_config':('STRING',{'forceInput':True}),'refiner_config':('STRING',{'forceInput':True}),'lora_config':('STRING',{'default':'','multiline':True}),'optimization_config':('STRING',{'default':json.dumps(OPT_DEFAULTS),'multiline':False})}
        d['optional']['spiral_config']=('STRING',{'forceInput':True})
        d['optional']['studio_engine']=('BOOLEAN',{'default':False})
        d['optional']['image_input_mode']=(list(IMAGE_MODES),{'default':'REFERENCE'})
        d['optional']['start_frame_model']=('STRING',{'default':'','multiline':False})
        d['optional']['clip_mode_explicit']=('BOOLEAN',{'default':False})
        d['optional']['clip_plan_index']=('INT',{'default':0,'min':0,'max':30})
        d['optional']['latent_continuity_enabled']=('BOOLEAN',{'default':False})
        d['optional']['cfg']=('FLOAT',{'default':1.0,'min':0.5,'max':20.0,'step':0.1})
        d['hidden']={'unique_id':'UNIQUE_ID'}
        return d
    def check_lazy_status(self,project,action,script_packet=None,**kw):
        if action!='GENERATE':return []
        p=e.project_at(project)
        needed=['script_packet'] if script_packet is None else []
        if not p.state.exists():needed.extend(k for k in SLOTS if kw.get(k) is None)
        else:
            state=p.read()
            if not state['approved'] and not state['pending'] and kw.get('reference_image') is None:
                needed.append('reference_image')
        return needed
    def run(self,project,action,approval_token,invalidate_from,model,clip,video_vae,audio_vae,width,height,frames,steps,seed,sampler,scheduler,motion,attempt,script_packet=None,allow_renamed_model=False,preview_config=None,refiner_config=None,lora_config=None,optimization_config=None,spiral_config=None,studio_engine=False,image_input_mode='REFERENCE',start_frame_model='',clip_mode_explicit=False,clip_plan_index=0,latent_continuity_enabled=False,cfg=1.0,unique_id=None,**refs):
        settings=dict(model=model,clip=clip,video_vae=video_vae,audio_vae=audio_vae,width=width,height=height,frames=frames,steps=steps,seed=seed,sampler=sampler,scheduler=scheduler,motion=motion)
        if action!='GENERATE':return super().run(project,action,approval_token,invalidate_from,'',attempt=attempt,**settings)
        _perf_start=time.perf_counter()
        p=e.project_at(project)
        loras=read_loras(lora_config)
        if loras:settings['loras']=loras
        optimization=read_optimization(optimization_config)
        optimization_preflight(optimization)
        if optimization is not None:settings['optimization']=optimization
        if image_input_mode not in IMAGE_MODES:raise ValueError('BART: neplatný režim obrázku.')
        if image_input_mode!='REFERENCE':settings['image_input_mode']=image_input_mode
        if start_frame_model:settings['start_frame_model']=start_frame_model
        if clip_mode_explicit:settings['clip_mode_explicit']=True
        if studio_engine:settings['studio_engine']=True
        if latent_continuity_enabled:settings['latent_continuity_enabled']=True
        _cfg_f=round(max(0.5,min(20.0,float(cfg if cfg is not None else 1.0))),2)
        if abs(_cfg_f-1.0)>1e-4:settings['cfg']=_cfg_f
        preview=ui.read_preview(preview_config);refiner,refiner_owner=ui.read_director_refiner(refiner_config,studio_engine)
        ui.refiner_preflight(refiner)
        if refiner is not None:settings['refiner']=refiner
        if not script_packet:raise ValueError('BART: propoj České Prompt Studio se vstupem SCRIPT.')
        fields,uid=script_fields(script_packet);scenes=split_numbered(fields['scene_script'])
        timeline={k:v for k,v in (json.loads(script_packet).get("timeline",{}) or {}).items() if not str(k).startswith("_")}
        if not isinstance(timeline,dict) or any(k not in {str(i) for i in range(1,31)} or type(n) is not int or not 39<=n<=719 or (n-5)%17 for k,n in timeline.items()):raise ValueError("BART: neplatná časová osa.")
        motion_plan=json.loads(script_packet).get("motion_timeline",{})
        if not isinstance(motion_plan,dict) or any(k not in {str(i) for i in range(1,31)} or v not in ("VIDEO_REF","OFF","FILM_CUT") for k,v in motion_plan.items()):raise ValueError("BART: neplatný Motion Context.")
        if refs.get('reference_image') is not None:
            print('[BART REFERENCE SYNC] CURRENT_INPUT picture_sha256='+reference_digest(refs['reference_image']),flush=True)
        if p.state.exists():
            with p.lock():
                state=p.read();old=state['spec']['settings'];layout=old.get('reference_layout')
                if clip_plan_index and clip_plan_index!=len(state['approved'])+1:raise StateError('BART: vybraný plán není pro aktuální klip; spusť generování v H3 Directoru.')
                if layout is None:raise StateError('BART: chybí uložené rozložení referencí.')
                if state['pending']:raise StateError('BART: nejdřív schval nebo zamítni čekající klip.')
                count=len(state['approved'])
                if count>=len(scenes):raise StateError('BART: projekt dokončen (všechny scény ve scénáři jsou schválené).')
                settings["frames"]=timeline.get(str(count+1),frames)
                planned_motion=motion_plan.get(str(count+1),motion) if state["approved"] else "OFF"
                settings["motion"]="OFF" if planned_motion=="FILM_CUT" else planned_motion
                proposed=dict(settings,source=fields,reference_layout=layout)
                mutable={'frames','steps','cfg','seed','sampler','scheduler','motion','loras','refiner','model','optimization','studio_engine','image_input_mode','start_frame_model','clip_mode_explicit','latent_continuity_enabled','source'}
                # With no approved or pending clip, resolution is not locked yet.
                # Preserve the fixed resolution of a film once it has approved history.
                if not state['approved']:
                    mutable.update(('width','height'))
                changed={k for k in old.keys()|proposed.keys() if old.get(k)!=proposed.get(k)}
                if 'source' in changed or scenes!=state['spec']['scenes']:
                    for scene in scenes[count:]:remap(scene,layout)
                    state['spec']['scenes']=scenes
                    changed.add('source')
                blocked=changed-mutable
                if blocked:
                    if blocked & {'width','height'}:
                        raise StateError('BART: rozlišení schváleného filmu je uzamčeno. Pro jiné rozlišení založ NOVÝ PROJEKT.')
                    detail=sorted(blocked)
                    if 'source' in blocked:
                        detail.extend('source.'+k for k in FIELDS if old.get('source',{}).get(k)!=fields[k])
                    raise StateError('BART: neměnné parametry projektu: '+', '.join(detail))
                if opening_mode(settings,len(state['approved'])+1)=='EXACT_START':
                    exact_preflight(settings,layout,len(state['approved'])+1)
                    proposed['start_frame_model']=settings['start_frame_model']
                    changed={k for k in old.keys()|proposed.keys() if old.get(k)!=proposed.get(k)}
                else:
                    if is_pure_fl2va_name(settings['model']):raise ValueError('BART: Čistý FL2VA model vyžaduje režim Přesný start.')
                    ui.check_model_alias(settings,allow_renamed_model);e.model_preflight(settings)
                p.get(state['spec']['master'])
                updated=refresh_picture_one(p,state,refs.get('reference_image'))
                if updated:
                    print('[BART REFERENCE SYNC] Picture 1 updated before first approval; master='+state['spec']['master'],flush=True)
                if changed or updated:
                    if changed:print('BART: aktualizace nastavení dalšího klipu: '+', '.join(sorted(changed)))
                    state['spec']['settings']=proposed
                    state['revision']+=1
                    p.save(state)
        else:
            if clip_plan_index not in (0,1):raise StateError('BART: nejdřív musí být vygenerován klip 1.')
            settings["frames"]=timeline.get("1",frames)
            master,layout=snapshot(refs)
            if opening_mode(settings,1)=='EXACT_START':exact_preflight(settings,layout)
            else:
                if is_pure_fl2va_name(settings['model']):raise ValueError('BART: Čistý FL2VA model vyžaduje režim Přesný start.')
                ui.check_model_alias(settings,allow_renamed_model);e.model_preflight(settings)
            # Validate reference tags before saving the specification; no translation/network yet.
            for scene in scenes:remap(scene,layout)
            state=p.initialize(scenes,master,dict(settings,source=fields,reference_layout=layout))
        if state['pending']:raise StateError('BART: nejdřív schval nebo zamítni čekající klip.')
        print('[BART REFERENCE SYNC] master='+state['spec']['master']+' policy='+('LOCKED' if state['approved'] else 'FIRST_CLIP'),flush=True)
        ctx=p.context();ctx['film_cut']=(ctx['index']>1 and ctx['settings']['motion']=='OFF');has_motion=bool(ctx['previous']) and ctx['settings']['motion']=='VIDEO_REF' 
        # Timeline is authoritative. A cut starts a NEW shot, even when the
        # user's saved Prompt Studio header_mode was 'continue' or 'custom'.
        # Do not change their saved fields: adapt only the effective header for
        # this one clip, preserving {POPIS} and other scene/dialogue content.
        effective_fields = dict(fields)
        if ctx['film_cut']:
            effective_fields['header_mode'] = 'start'
            effective_fields['start_definition'] = film_cut_header(fields['start_definition'])
        _perf_translate=time.perf_counter()
        result=compiler().compile_scene(clip_index=ctx['index'],context_present=has_motion,use_actual_context=False,unique_id=uid,**effective_fields)
        print(f'[BART DIRECTOR PERF] clip={ctx["index"]} preparation={_perf_translate-_perf_start:.3f}s translation={time.perf_counter()-_perf_translate:.3f}s',flush=True)
        ctx['prompt']=result['result'][0] if isinstance(result,dict) else result[0]
        ctx['scene_source']=scenes[ctx['index']-1]
        ctx['settings']=dict(ctx['settings'],attempt=attempt)
        from comfy_execution.graph_utils import GraphBuilder
        # Only the BART-owned opt-in bridge can alter the sampling path.
        parsed_spiral=None
        if spiral_config:
            from ..spiral_probe import validate_config
            parsed_spiral=validate_config(json.loads(spiral_config))
        _perf_graph=time.perf_counter()
        result=build_integrated(GraphBuilder(),project,ctx,layout,preview,refiner_owner,parsed_spiral,unique_id)
        _perf_total=time.perf_counter()-_perf_start
        print(f'[BART DIRECTOR PERF] clip={ctx["index"]} graph_build={time.perf_counter()-_perf_graph:.3f}s director_total={_perf_total:.3f}s',flush=True)
        from .progress import announce,register_timing
        register_timing(result["expand"],unique_id,project,ctx['index'],_perf_total)
        announce(result["expand"],unique_id,project,ctx, timeline, frames, len(scenes))
        return result

class BartV3VideoFromPath:
    @classmethod
    def INPUT_TYPES(cls):return {'required':{'video_path':('STRING',{'forceInput':True})}}
    RETURN_TYPES=('VIDEO',);FUNCTION='run';CATEGORY='BART/Native Cinema'
    def run(self,video_path):
        import folder_paths
        from comfy_api.latest import InputImpl
        root=(Path(folder_paths.get_output_directory())/'BART_V3').resolve();p=Path(video_path).resolve()
        if not video_path or not p.is_relative_to(root) or not p.is_file() or p.suffix.lower()!='.mp4':raise ValueError('BART: nejdřív vytvoř nebo exportuj klip.')
        return (InputImpl.VideoFromFile(str(p)),)
