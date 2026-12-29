"""BART v5.3 shared persistent settings and ComfyUI HTTP API (/bart/v5-settings)."""
import json
from pathlib import Path

DEFAULTS = {
    'r64_max_rms': 0.048,
    'anat_cap': 0.058,
    'clarity_boost': 0.28,
    'reality_anchor_enabled': True,
    'p1_anchor': True,
    'oklab_anchor': True,
    'luma_strength': 0.65,
    'chroma_strength': 0.75,
    'taylor_enabled': True,
    'taylor_threshold': 0.22,
}

BOUNDS = {
    'r64_max_rms': (0.020, 0.080),
    'anat_cap': (0.020, 0.090),
    'clarity_boost': (0.05, 0.45),
    'luma_strength': (0.10, 1.00),
    'chroma_strength': (0.10, 1.00),
    'taylor_threshold': (0.05, 0.50),
}


def settings_path() -> Path:
    return Path(__file__).resolve().parents[1] / 'bart_v5_settings.json'


def _sanitize(raw: dict) -> dict:
    out = dict(DEFAULTS)
    if not isinstance(raw, dict):
        return out
    for k in ('reality_anchor_enabled', 'p1_anchor', 'oklab_anchor', 'taylor_enabled'):
        if k in raw:
            out[k] = bool(raw[k])
    for k, (lo, hi) in BOUNDS.items():
        if k in raw:
            try:
                v = float(raw[k])
                if v == v:  # not NaN
                    out[k] = round(max(lo, min(hi, v)), 4)
            except (TypeError, ValueError):
                pass
    return out


def read_v5_settings() -> dict:
    p = settings_path()
    if not p.is_file():
        return dict(DEFAULTS)
    try:
        data = json.loads(p.read_text(encoding='utf-8'))
        return _sanitize(data)
    except Exception:
        return dict(DEFAULTS)


def write_v5_settings(patch: dict) -> dict:
    cur = read_v5_settings()
    if isinstance(patch, dict):
        cur.update(patch)
    clean = _sanitize(cur)
    p = settings_path()
    try:
        p.write_text(json.dumps(clean, indent=2), encoding='utf-8')
    except Exception as exc:
        print(f'[BART v5 SETTINGS] write error: {exc}', flush=True)
    return clean




# --- Per-model sampling profiles (persisted in ComfyUI/user/bart_model_profiles.json) ---

def model_profiles_path() -> Path:
    here = Path(__file__).resolve()
    # ComfyUI/custom_nodes/ComfyUI-BART/native_cinema/v5_settings.py -> parents[3] == ComfyUI
    if len(here.parents) >= 4:
        comfy_user = here.parents[3] / 'user'
        if comfy_user.is_dir():
            return comfy_user / 'bart_model_profiles.json'
    return here.parents[1] / 'bart_model_profiles.json'


def _sanitize_profile(raw: dict) -> dict | None:
    if not isinstance(raw, dict):
        return None
    out = {}
    if raw.get('steps') is not None:
        try:
            st = int(round(float(raw['steps'])))
            if 1 <= st <= 50:
                out['steps'] = st
        except (TypeError, ValueError):
            pass
    if raw.get('cfg') is not None:
        try:
            cv = float(raw['cfg'])
            if cv == cv:
                out['cfg'] = round(max(0.5, min(20.0, cv)), 2)
        except (TypeError, ValueError):
            pass
    if raw.get('seed') is not None:
        try:
            sd = int(raw['seed'])
            if 0 <= sd <= 9007199254740991:
                out['seed'] = sd
        except (TypeError, ValueError):
            pass
    for k in ('sampler', 'scheduler', 'seed_mode', 'saved_at'):
        v = raw.get(k)
        if isinstance(v, str) and v.strip():
            out[k] = v.strip()[:120]
    return out if out else None


def read_model_profiles() -> dict:
    p = model_profiles_path()
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding='utf-8'))
        if not isinstance(data, dict):
            return {}
        clean = {}
        for k, v in data.items():
            if isinstance(k, str) and k.strip():
                sp = _sanitize_profile(v)
                if sp:
                    clean[k.strip()] = sp
        return clean
    except Exception:
        return {}


def write_model_profiles(profiles: dict) -> dict:
    clean = {}
    if isinstance(profiles, dict):
        for k, v in profiles.items():
            if isinstance(k, str) and k.strip():
                sp = _sanitize_profile(v)
                if sp:
                    clean[k.strip()] = sp
    p = model_profiles_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding='utf-8')
        tmp.replace(p)
    except Exception as exc:
        print(f'[BART MODEL PROFILES] write error: {exc}', flush=True)
    return clean


def register_routes():
    try:
        import server
        from aiohttp import web
    except ImportError:
        return
    inst = getattr(server.PromptServer, 'instance', None)
    if inst is None or getattr(inst, '_bart_v5_settings_routes', False):
        return
    inst._bart_v5_settings_routes = True

    @inst.routes.get('/bart/v5-settings')
    async def _bart_v5_get(request):
        return web.json_response(read_v5_settings())

    @inst.routes.post('/bart/v5-settings')
    async def _bart_v5_post(request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        updated = write_v5_settings(body if isinstance(body, dict) else {})
        return web.json_response(updated)

    @inst.routes.get('/bart/v5-model-profiles')
    async def _bart_model_profiles_get(request):
        return web.json_response(read_model_profiles())

    @inst.routes.post('/bart/v5-model-profiles')
    async def _bart_model_profiles_post(request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            return web.json_response(read_model_profiles())
        cur = read_model_profiles()
        action = str(body.get('action', '')).strip().lower()
        key = str(body.get('key', '')).strip()
        if action == 'save' and key:
            sp = _sanitize_profile(body.get('profile'))
            if sp:
                cur[key] = sp
                cur = write_model_profiles(cur)
        elif action == 'delete' and key:
            if key in cur:
                cur.pop(key, None)
                cur = write_model_profiles(cur)
        elif isinstance(body.get('profiles'), dict):
            merged = dict(body['profiles'])
            merged.update(cur)  # disk wins on conflict
            cur = write_model_profiles(merged)
        return web.json_response(cur)
