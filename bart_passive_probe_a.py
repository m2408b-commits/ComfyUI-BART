"""BART GPU Test A3: passive 3-clip temporal and memory diagnostics for MiniMax H3.

Drop-in replacement for the verified Test A probe in ONE ComfyUI-BART folder.
Records diagnostic samples; V29 can return a bounded corrected video prediction in active mode. Audio is unchanged.
Measurements are latent-domain proxies, NOT decoded image quality metrics.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
import uuid
from pathlib import Path

try:
    import torch
except ImportError:  # Comfy will provide torch; config/installer can still import
    torch = None

CONFIG_NAME = 'bart_probe_a_config.json'
BUILD = 'BART_ENGINE_LAB_V29'
DEFAULTS = {'enabled': False, 'clip_index': 1, 'max_calls': 24,
            'sample_every': 2, 'max_samples': 2048, 'clip_count': 3}


def _int(v, name, lo, hi):
    if type(v) is not int or not lo <= v <= hi:
        raise ValueError(f'{name} must be an integer {lo}..{hi}')
    return v


def config_for_clip(project, clip_index, steps, path=None):
    """Called in Director BEFORE creating the graph; OFF by default.

    Capture 3 consecutive clips by default (clip_index, clip_index+1, clip_index+2);
    optional clip_count=1 returns to the single-clip behavior.
    Return None if disabled / not our target clip. Raise on malformed config,
    incompatible steps or unexpected keys. No arbitrary path is accepted from
    the JSON: logs stay within the ComfyUI output directory.
    """
    filename = Path(path) if path is not None else Path(__file__).with_name(CONFIG_NAME)
    if not filename.is_file():
        return None
    obj = json.loads(filename.read_text(encoding='utf-8-sig'))
    if not isinstance(obj, dict) or set(obj) - set(DEFAULTS):
        raise ValueError('BART Probe A: invalid configuration keys')
    values = {**DEFAULTS, **obj}
    if type(values['enabled']) is not bool:
        raise ValueError('BART Probe A: enabled must be boolean')
    _int(values['clip_index'], 'clip_index', 1, 30)
    _int(values['clip_count'], 'clip_count', 1, 3)
    if values['clip_index'] + values['clip_count'] - 1 > 30:
        raise ValueError('BART Probe A3: clip_count exceeds 30-clip project limit')
    _int(values['max_calls'], 'max_calls', 1, 128)
    _int(values['sample_every'], 'sample_every', 1, 32)
    _int(values['max_samples'], 'max_samples', 64, 8192)
    if not isinstance(project, str) or not project:
        raise ValueError('BART Probe A: invalid project')
    _int(clip_index, 'actual clip_index', 1, 30)
    _int(steps, 'steps', 1, 300)
    if not values['enabled'] or not (values['clip_index'] <= clip_index < values['clip_index'] + values['clip_count']):
        return None
    if values['max_calls'] < steps:
        # Avoid misleading partial data in initial Test A.
        raise ValueError('BART Probe A: max_calls must be >= sampler steps')
    return values


def _shapes(args):
    model = args.get('model')
    raw = getattr(model, 'latent_shapes', None)
    if raw is None and isinstance(args.get('model_options'), dict):
        raw = args['model_options'].get('latent_shapes')
    if raw is None:
        return None
    try:
        return [list(map(int, a)) for a in raw]
    except (ValueError, TypeError, OverflowError):
        return None


def _sigma(args):
    for key in ('sigma', 'timestep'):
        v = args.get(key)
        if torch is not None and isinstance(v, torch.Tensor):
            if v.numel() == 0:
                return None, key
            # Reading one scalar can synchronize a CUDA stream. Test A only.
            n = float(v.detach().reshape(-1)[0].float().cpu())
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            n = float(v)
        else:
            continue
        return (n if math.isfinite(n) else None), key
    return None, 'not_present'


def _video_flat(x, shapes):
    if not x.is_contiguous():
        return None, 'non_contiguous_skip'
    if x.ndim == 5:
        if x.shape[1] == 24:
            return x.view(-1), 'video_5d'
        return None, 'unrecognized_5d'
    if x.ndim == 3 and shapes and len(shapes) > 1:
        try:
            v_shape, a_shape = shapes[0], shapes[1]
            if len(v_shape) != 5 or v_shape[1] != 24 or math.prod(v_shape[1:]) <= 0:
                return None, 'invalid_packed_shapes'
            if math.prod(v_shape[1:]) + math.prod(a_shape[1:]) != x.shape[-1] or x.shape[1] != 1 or x.shape[0] != v_shape[0]:
                return None, 'packed_length_mismatch'
            return x[:, :, :math.prod(v_shape[1:])].reshape(-1), 'packed_video_only'
        except (ValueError, TypeError, OverflowError):
            return None, 'invalid_packed_shapes'
    return None, 'unknown_representation'


def _small_stats(x, shapes, max_samples, last):
    flat, mode = _video_flat(x, shapes)
    if flat is None:
        return {'proxy_mode': mode}, None
    stride = max(1, math.ceil(flat.numel() / max_samples))
    # Strided read on GPU; a small, bounded copy to CPU for observability.
    sample = flat[::stride][:max_samples].detach().to(device='cpu', dtype=torch.float32)
    good = torch.isfinite(sample)
    finite = sample[good]
    stats = {'proxy_mode': mode, 'sample_size': int(sample.numel()),
             'sample_stride': stride, 'sample_finite_fraction': float(good.float().mean())}
    if finite.numel():
        vals = finite.double()
        stats.update(sample_mean=float(vals.mean()),sample_std=float(vals.std(unbiased=False)),
                     sample_rms=float(vals.square().mean().sqrt()))
    if last is not None and last.numel() == sample.numel():
        valid = good & torch.isfinite(last)
        if valid.any():
            stats['sample_step_mad'] = float((sample[valid] - last[valid]).abs().mean())
    return stats, sample



def _temporal_stats(x, shapes, max_samples, last):
    """Bounded temporal-position sample, no writes into input.

    Flattened H3 packing is [B,1,L] where video is C-major [B,24,T,H,W]
    and audio follows it. The SAME spatial/channel points are sampled at
    every latent time position. Movement affects these proxies, so they are
    NOT quality or blur ground truth. Never treat T as decoded video frames.
    """
    if torch is None:
        return {'temporal_status': 'torch_missing'}, None
    if not x.is_contiguous():
        return {'temporal_status': 'non_contiguous_skip'}, None
    mode = None
    if x.ndim == 5:
        if x.shape[0] != 1 or x.shape[1] != 24:
            return {'temporal_status': 'unrecognized_5d'}, None
        video = x
        mode = 'video_5d'
    elif x.ndim == 3 and shapes and len(shapes) > 1:
        try:
            vshape, ashape = shapes[0], shapes[1]
            if (len(vshape) != 5 or len(ashape) < 2 or vshape[0] != 1
                    or vshape[1] != 24 or x.shape[0] != 1 or x.shape[1] != 1
                    or math.prod(vshape) + math.prod(ashape) != x.numel()
                    or any(a <= 0 for a in vshape + ashape)):
                return {'temporal_status': 'packed_shape_mismatch'}, None
            length = math.prod(vshape)
            video = x[:, :, :length].reshape(vshape)
            mode = 'packed_video_only'
        except (ValueError, TypeError, OverflowError, RuntimeError):
            return {'temporal_status': 'invalid_packed_shapes'}, None
    else:
        return {'temporal_status': 'unknown_representation'}, None

    b, c, t, h, w = (int(a) for a in video.shape)
    if not (1 <= t <= 256 and 4 <= h <= 8192 and 4 <= w <= 8192):
        return {'temporal_status': 'temporal_dimensions_out_of_bounds'}, None
    budget_t = max_samples // t
    channel_count = min(4, c, budget_t // 4)
    if channel_count < 1:
        return {'temporal_status': 'sample_budget_too_small', 'latent_time_count': t}, None
    side = min(h, w, math.isqrt(budget_t // channel_count))
    if side < 2:
        return {'temporal_status': 'sample_budget_too_small', 'latent_time_count': t}, None
    # Index arrays broadcast to [channel_count,T,side,side]. No large [C,T,H,W]
    # intermediate and no x clone; this reads <=max_samples video values total.
    with torch.no_grad():
        dev = video.device
        cc = torch.linspace(0, c - 1, channel_count, device=dev).round().long()
        tt = torch.arange(t, device=dev, dtype=torch.long)
        yy = torch.linspace(0, h - 1, side, device=dev).round().long()
        xx = torch.linspace(0, w - 1, side, device=dev).round().long()
        probe = video[0,
                      cc[:, None, None, None],
                      tt[None, :, None, None],
                      yy[None, None, :, None],
                      xx[None, None, None, :]]
        tiny = probe.permute(1, 0, 2, 3).detach().to(device='cpu', dtype=torch.float32)
    total = int(tiny.numel())
    if total > max_samples:
        return {'temporal_status': 'internal_budget_exceeded'}, None

    good = torch.isfinite(tiny)
    rows = []
    def finite_mean(z, mask):
        arr = z[mask]
        return float(arr.float().mean()) if arr.numel() else None
    for k in range(t):
        f = tiny[k]; ok = good[k]
        vals = f[ok].double()
        row = {'t': k, 'finite_fraction': float(ok.float().mean())}
        if vals.numel():
            row.update(mean=float(vals.mean()),
                       std=float(vals.std(unbiased=False)),
                       rms=float(vals.square().mean().sqrt()))
        else:
            row.update(mean=None, std=None, rms=None)
        dy = (f[..., 1:, :] - f[..., :-1, :]).abs()
        dx = (f[..., :, 1:] - f[..., :, :-1]).abs()
        yok = ok[..., 1:, :] & ok[..., :-1, :]
        xok = ok[..., :, 1:] & ok[..., :, :-1]
        yval = dy[yok]; xval = dx[xok]
        row['spatial_gradient_proxy'] = (float((xval.sum() + yval.sum()) / (xval.numel() + yval.numel()))
                                         if xval.numel() + yval.numel() else None)
        if k:
            row['prev_time_mad'] = finite_mean((f-tiny[k-1]).abs(), ok & good[k-1])
        else:
            row['prev_time_mad'] = None
        if 0 < k < t-1:
            curv = (tiny[k+1]-2*f+tiny[k-1]).abs()
            row['time_curvature_proxy'] = finite_mean(curv, ok & good[k-1] & good[k+1])
        else:
            row['time_curvature_proxy'] = None
        if last is not None and last.shape == tiny.shape:
            row['prev_sampler_step_mad'] = finite_mean((f-last[k]).abs(), ok & torch.isfinite(last[k]))
        else:
            row['prev_sampler_step_mad'] = None
        rows.append(row)

    diffs = [(q['prev_time_mad'],q['t']) for q in rows if q['prev_time_mad'] is not None]
    peak = max(diffs, default=None)
    report = {'temporal_status':'ok', 'temporal_proxy_mode':mode,
              'latent_time_count':t,'latent_channels':c,'sampled_channels':channel_count,
              'spatial_grid':[side, side], 'temporal_sample_values':total,
              'temporal_index_note':'latent T positions, NOT decoded MP4 frames',
              'temporal_neighbor_max_mad': peak[0] if peak else None,
              'temporal_neighbor_peak_t':peak[1] if peak else None,
              'temporal_positions':rows}
    return report, tiny

class PassiveRecorder:
    def __init__(self, path, *, project, clip_index, max_calls, sample_every, max_samples):
        if torch is None:
            raise RuntimeError('BART Probe A requires PyTorch')
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open('x', encoding='utf-8')
        self.clip_index = clip_index
        self.max_calls, self.sample_every, self.max_samples = max_calls, sample_every, max_samples
        self.calls = 0
        self.last = None
        self.last_temporal = None
        self.failed = False
        self.started = time.perf_counter()
        self.previous_callback_at = None
        from .bart_v29 import Controller, config
        self.v29 = Controller(config())
        self._write({'event': 'ATTACHED', 'build': BUILD, 'clip_index':clip_index,
                     'project_hash': hashlib.sha256(project.encode('utf-8')).hexdigest()[:12],
                     'max_calls':max_calls, 'sample_every':sample_every, 'max_samples':max_samples,
                     'passive': self.v29.settings['mode'] != 'active', 'v29':self.v29.settings, 'warning': 'per-time latent proxies are NOT decoded frame quality, motion or certified x0'})

    def _write(self, record):
        self.handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n')
        self.handle.flush()

    def callback(self, args):
        x = args.get('denoised')
        # V29: shadow or bounded active correction; never modify input in-place.
        result = x
        if not isinstance(x, torch.Tensor):
            return x
        self.calls += 1
        if self.calls > self.max_calls or self.failed:
            return x
        try:
            callback_now = time.perf_counter()
            callback_gap_s = (callback_now - self.previous_callback_at) if self.previous_callback_at is not None else None
            self.previous_callback_at = callback_now
            shapes = _shapes(args)
            sigma, sigma_key = _sigma(args)
            rec = {'event':'STEP','call':self.calls,'seconds_since_attach':round(time.perf_counter()-self.started,4),
                   'sigma':sigma,'sigma_source':sigma_key,'denoised_shape':list(x.shape),
                   'denoised_dtype':str(x.dtype),'denoised_device':str(x.device),
                   'latent_shapes':shapes,'tensor_contiguous':bool(x.is_contiguous()),
                   'callback_gap_wall_s':round(callback_gap_s,5) if callback_gap_s is not None else None,
                   'callback_gap_note':'Wall time between hook invocations; includes other overhead; NOT isolated GPU step time',
                   'denoised_numel':int(x.numel()),
                   'denoised_storage_mib':round(x.numel()*x.element_size()/(1024**2),3)}
            if x.is_cuda and torch.cuda.is_available():
                dev=x.device
                rec.update(vram_allocated_mib=round(torch.cuda.memory_allocated(dev)/(1024**2),1),
                           vram_reserved_mib=round(torch.cuda.memory_reserved(dev)/(1024**2),1),
                           vram_peak_allocated_mib=round(torch.cuda.max_memory_allocated(dev)/(1024**2),1))
                # CUDA free memory reflects the device at hook entry, not peak sampler usage.
                try:
                    free_bytes,total_bytes=torch.cuda.mem_get_info(dev)
                    rec.update(cuda_free_mib=round(free_bytes/(1024**2),1),
                               cuda_total_mib=round(total_bytes/(1024**2),1))
                except (RuntimeError,TypeError,AttributeError):
                    rec['cuda_mem_info_status']='unavailable'
            if (self.calls - 1) % self.sample_every == 0:
                stats, self.last = _small_stats(x, shapes, self.max_samples, self.last)
                rec.update(stats)
                temporal, self.last_temporal = _temporal_stats(x, shapes, self.max_samples, self.last_temporal)
                rec.update(temporal)
            try:
                from .engine_lab import capture
                rec.update(capture(self.path, self.calls, args, shapes))
            except Exception as exc:
                rec['capture_error'] = str(exc)[:240]
            try:
                result, rec['v29'] = self.v29.run(args, shapes, sigma)
            except Exception as exc:
                self.v29.disabled = True
                result = x
                rec['v29'] = {'status':'fail_open','error':str(exc)[:240]}
            self._write(rec)
            if self.calls == self.max_calls:
                self._write({'event':'LIMIT_REACHED','calls':self.calls})
        except Exception as exc:
            result = x
            self.failed=True
            try:
                self._write({'event':'PROBE_ERROR','call':self.calls,'error_type':type(exc).__name__,
                             'error':str(exc)[:240]})
            except Exception:
                pass
        return result

    def close(self):
        if not self.handle.closed:
            self.handle.close()


def attach_passive(model, *, project, clip_index, max_calls=24, sample_every=2, max_samples=2048,
                   output_directory=None):
    """Never edits MODEL itself; cloning guarantees ordinary ComfyUI isolation."""
    if not hasattr(model,'clone') or not hasattr(model,'set_model_sampler_post_cfg_function'):
        raise TypeError('BART Probe A requires a ComfyUI ModelPatcher with post-CFG hooks')
    previous=getattr(model, 'model_options', {}).get('sampler_post_cfg_function', [])
    if previous:
        raise RuntimeError('BART Probe A refuses an existing post-CFG hook; turn off Spiral and any other x0 modifiers')
    if output_directory is None:
        import folder_paths
        output_directory=folder_paths.get_output_directory()
    root = Path(output_directory).resolve() / 'BART_DIAG_TEST_A3'
    root.mkdir(parents=True,exist_ok=True)
    stem = f'testA3_clip{clip_index:02d}_{time.strftime("%Y%m%d_%H%M%S")}_{uuid.uuid4().hex[:8]}'
    recorder=PassiveRecorder(root / f'{stem}.jsonl',project=project,clip_index=clip_index,
                             max_calls=_int(max_calls,'max_calls',1,128),
                             sample_every=_int(sample_every,'sample_every',1,32),
                             max_samples=_int(max_samples,'max_samples',64,8192))
    patched=model.clone()
    patched.set_model_sampler_post_cfg_function(recorder.callback)
    print(f"[BART PROBE A3] V29 mode={recorder.v29.settings['mode']} clip={clip_index} log={recorder.path}",flush=True)
    return patched, recorder


class BartH3PassiveProbeA:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'model':('MODEL',), 'project':('STRING',{'default':'BART_CINEMA'}),
                            'clip_index':('INT',{'default':1,'min':1,'max':30}),
                            'max_calls':('INT',{'default':24,'min':1,'max':128}),
                            'sample_every':('INT',{'default':2,'min':1,'max':32}),
                            'max_samples':('INT',{'default':2048,'min':64,'max':8192})}}
    RETURN_TYPES=('MODEL',)
    FUNCTION='run'
    CATEGORY='BART/Native Cinema/Diagnostics'
    def run(self,model,project,clip_index,max_calls=24,sample_every=2,max_samples=2048):
        patched,_=attach_passive(model,project=project,clip_index=clip_index,
                                 max_calls=max_calls,sample_every=sample_every,max_samples=max_samples)
        return (patched,)


NODE_CLASS_MAPPINGS={'BartH3PassiveProbeA':BartH3PassiveProbeA}
NODE_DISPLAY_NAME_MAPPINGS={'BartH3PassiveProbeA':'H3 Passive Probe A3 𝘽𝘼𝙍𝙏'}
