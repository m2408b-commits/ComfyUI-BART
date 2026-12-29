"""R64 v5: Shared Coarse-to-Fine MC + 5-Frame Latent Anti-Shimmer + GPU Macrolaser + Micro-Spiral + Spectral Anchor.

Operates directly on the 5D H3 video latent [B, 24, T, H, W] on GPU in float32,
preserving packed audio and boundary tokens (t=0, t=T-1) untouched.
Upgrades in v5:
1. Shared 2-stage Coarse-to-Fine alignment: integer block-match returns flow (dx, dy),
   which initializes the sub-voxel Lucas-Kanade Macrolaser -> high macro_conf even during camera pans.
2. 5-frame temporal median stabilization (t-2..t+2) via chained flow (2x step-1 flow) catches
   slower 2-3 frame face breathing/pulsing directly inside the denoising latent.
3. Extended sigma window [0.25, 0.985] + sigma-adaptive dosing + L05 coordinated RMS budget.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
import torch
import torch.nn.functional as F

from .engine_studio import view_video, replace_video

CONFIG_NAME = 'bart_temporal_r64.json'
DEFAULTS = {
    'enabled': True,
    'r63_enabled': False,
    'character_cpu_enabled': False,
    'sigma_min': 0.25,
    'sigma_max': 0.985,
    'shimmer_enabled': True,
    'shimmer_tau': 1.15,
    'shimmer_gamma': 0.52,
    'mc_radius': 2,
    'macro_enabled': True,
    'macro_tau': 0.98,
    'macro_gamma': 0.60,
    'macro_max_shift': 1.5,
    'macro_spiral_enabled': True,
    'macro_spiral_alpha': 0.16,
    'macro_spiral_threshold': 1.40,
    'anchor_enabled': True,
    'anchor_low': 0.92,
    'anchor_high': 1.12,
    'anchor_strength': 0.38,
    'clarity_enabled': True,
    'clarity_gain': 0.22,
    'clarity_sigma_max': 0.88,
    'max_relative_rms': 0.048,
}


def _config_path() -> Path:
    return Path(__file__).resolve().parents[1] / CONFIG_NAME


def read_raw_config() -> dict:
    p = _config_path()
    if not p.is_file():
        return dict(DEFAULTS, enabled=False)
    try:
        raw = json.loads(p.read_text(encoding='utf-8-sig'))
        if isinstance(raw, dict):
            return {**DEFAULTS, **raw}
    except Exception as exc:
        print(f'[BART TEMPORAL R64] config read error: {exc}', flush=True)
    return dict(DEFAULTS, enabled=False)


def load_config() -> dict | None:
    cfg = read_raw_config()
    if not bool(cfg.get('enabled', False)):
        return None
    return cfg


def is_r63_enabled() -> bool:
    return bool(read_raw_config().get('r63_enabled', False))


def is_character_cpu_enabled() -> bool:
    return bool(read_raw_config().get('character_cpu_enabled', False))


def _gaussian_kernel_1d(sigma: float, device, dtype) -> torch.Tensor:
    radius = 2
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (coords / max(sigma, 1e-4)) ** 2)
    return k / k.sum()


def _spatial_lowpass(x: torch.Tensor, sigma: float = 1.2) -> torch.Tensor:
    """Separable 2D 5x5 Gaussian blur over (H, W) for [B, C, T, H, W]."""
    b, c, t, h, w = x.shape
    x2d = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    k1 = _gaussian_kernel_1d(sigma, x.device, x.dtype)
    kh = k1.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    kv = k1.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    if w >= 3:
        x2d = F.pad(x2d, (2, 2, 0, 0), mode='reflect')
        x2d = F.conv2d(x2d, kh, groups=c)
    if h >= 3:
        x2d = F.pad(x2d, (0, 0, 2, 2), mode='reflect')
        x2d = F.conv2d(x2d, kv, groups=c)
    return x2d.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)


def _micro_lowpass_3x3(x: torch.Tensor) -> torch.Tensor:
    """Separable 3x3 binomial [0.25, 0.5, 0.25] blur over (H, W) for [B, C, T, H, W]."""
    b, c, t, h, w = x.shape
    x2d = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    k1 = torch.tensor([0.25, 0.5, 0.25], device=x.device, dtype=x.dtype)
    kh = k1.view(1, 1, 1, 3).expand(c, 1, 1, 3)
    kv = k1.view(1, 1, 3, 1).expand(c, 1, 3, 1)
    if w >= 2:
        x2d = F.pad(x2d, (1, 1, 0, 0), mode='reflect')
        x2d = F.conv2d(x2d, kh, groups=c)
    if h >= 2:
        x2d = F.pad(x2d, (0, 0, 1, 1), mode='reflect')
        x2d = F.conv2d(x2d, kv, groups=c)
    return x2d.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)


def _warp_5d(src: torch.Tensor, flow_x: torch.Tensor, flow_y: torch.Tensor) -> torch.Tensor:
    """Bilinear warp for 5D [B, C, T, H, W] using flow [B, 1, T, H, W] in voxel units."""
    b, c, t, h, w = src.shape
    s2 = src.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    fx = flow_x.permute(0, 2, 1, 3, 4).reshape(b * t, h, w)
    fy = flow_y.permute(0, 2, 1, 3, 4).reshape(b * t, h, w)
    yy = torch.arange(h, device=src.device, dtype=src.dtype).view(1, h, 1).expand(b * t, h, w)
    xx = torch.arange(w, device=src.device, dtype=src.dtype).view(1, 1, w).expand(b * t, h, w)
    gx = ((xx + fx) / max(w - 1, 1)) * 2.0 - 1.0
    gy = ((yy + fy) / max(h - 1, 1)) * 2.0 - 1.0
    grid = torch.stack((gx, gy), dim=-1)
    if s2.dtype == torch.bfloat16:
        gs_dtype = torch.float16 if s2.device.type == 'cuda' else torch.float32
        w2 = F.grid_sample(s2.to(gs_dtype), grid.to(gs_dtype), mode='bilinear', padding_mode='border', align_corners=True).to(src.dtype)
    else:
        w2 = F.grid_sample(s2, grid, mode='bilinear', padding_mode='border', align_corners=True)
    return w2.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)


def _align_neighbor_with_flow(
    low_cur: torch.Tensor,
    low_nbr: torch.Tensor,
    high_nbr: torch.Tensor,
    radius: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Integer block-match low_nbr to low_cur over [-radius, +radius].
    Returns (warped_high, warped_low, err, flow_x, flow_y) so Macrolaser & 5-frame chain reuse the coarse flow.
    """
    b, c, tm, h, w = low_cur.shape
    r = max(0, min(3, int(radius)))
    zero_f = torch.zeros((b, 1, tm, h, w), device=low_cur.device, dtype=low_cur.dtype)
    if r == 0 or h < 4 or w < 4:
        err = (low_cur - low_nbr).square().mean(dim=1, keepdim=True)
        return high_nbr, low_nbr, err, zero_f, zero_f

    lc = low_cur.permute(0, 2, 1, 3, 4).reshape(b * tm, c, h, w)
    ln = low_nbr.permute(0, 2, 1, 3, 4).reshape(b * tm, c, h, w)
    hn = high_nbr.permute(0, 2, 1, 3, 4).reshape(b * tm, c, h, w)

    ln_pad = F.pad(ln, (r, r, r, r), mode='replicate')
    hn_pad = F.pad(hn, (r, r, r, r), mode='replicate')
    ref_scale = lc.square().mean(dim=1, keepdim=True).clamp_min(1e-4)

    best_err = None
    best_h = None
    best_l = None
    best_fx = torch.zeros((b * tm, 1, h, w), device=lc.device, dtype=lc.dtype)
    best_fy = torch.zeros((b * tm, 1, h, w), device=lc.device, dtype=lc.dtype)

    for dy in range(-r, r + 1):
        y0 = r + dy
        y1 = y0 + h
        for dx in range(-r, r + 1):
            x0 = r + dx
            x1 = x0 + w
            cand_l = ln_pad[:, :, y0:y1, x0:x1]
            diff_sq = (lc - cand_l).square().mean(dim=1, keepdim=True)
            err = F.avg_pool2d(diff_sq, kernel_size=3, stride=1, padding=1)
            if dy != 0 or dx != 0:
                err = err + (0.0018 * (dy * dy + dx * dx)) * ref_scale
            cand_h = hn_pad[:, :, y0:y1, x0:x1]
            if best_err is None:
                best_err = err
                best_h = cand_h
                best_l = cand_l
                best_fx.fill_(float(dx))
                best_fy.fill_(float(dy))
            else:
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_h = torch.where(better, cand_h, best_h)
                best_l = torch.where(better, cand_l, best_l)
                best_fx = torch.where(better, torch.full_like(best_fx, float(dx)), best_fx)
                best_fy = torch.where(better, torch.full_like(best_fy, float(dy)), best_fy)

    warped_h = best_h.reshape(b, tm, c, h, w).permute(0, 2, 1, 3, 4)
    warped_l = best_l.reshape(b, tm, c, h, w).permute(0, 2, 1, 3, 4)
    out_err = best_err.reshape(b, tm, 1, h, w).permute(0, 2, 1, 3, 4)
    out_fx = best_fx.reshape(b, tm, 1, h, w).permute(0, 2, 1, 3, 4)
    out_fy = best_fy.reshape(b, tm, 1, h, w).permute(0, 2, 1, 3, 4)
    return warped_h, warped_l, out_err, out_fx, out_fy


def _subpixel_refine(
    low_cur: torch.Tensor,
    low_nbr: torch.Tensor,
    fine_nbr: torch.Tensor,
    init_fx: torch.Tensor | None = None,
    init_fy: torch.Tensor | None = None,
    low_nbr_coarse: torch.Tensor | None = None,
    max_shift: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Coarse-to-Fine sub-voxel Lucas-Kanade refinement + single final bilinear warp of fine_nbr."""
    b, c, tm, h, w = low_cur.shape
    if h < 4 or w < 4:
        err = (low_cur - low_nbr).square().mean(dim=1, keepdim=True)
        z = torch.zeros((b, 1, tm, h, w), device=low_cur.device, dtype=low_cur.dtype)
        return fine_nbr, err, z, z

    lc = low_cur.permute(0, 2, 1, 3, 4).reshape(b * tm, c, h, w)
    ln_init = (low_nbr_coarse if low_nbr_coarse is not None else low_nbr).permute(0, 2, 1, 3, 4).reshape(b * tm, c, h, w)

    lc_pad_x = F.pad(lc, (1, 1, 0, 0), mode='replicate')
    lc_pad_y = F.pad(lc, (0, 0, 1, 1), mode='replicate')
    ix = 0.5 * (lc_pad_x[:, :, :, 2:] - lc_pad_x[:, :, :, :-2])
    iy = 0.5 * (lc_pad_y[:, :, 2:, :] - lc_pad_y[:, :, :-2, :])
    it = ln_init - lc

    def _pool(t2d: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(t2d.mean(dim=1, keepdim=True), kernel_size=3, stride=1, padding=1)

    axx = _pool(ix * ix)
    ayy = _pool(iy * iy)
    axy = _pool(ix * iy)
    bx = -_pool(ix * it)
    by = -_pool(iy * it)

    reg = 0.015 * (axx + ayy) + 1e-5
    axx = axx + reg
    ayy = ayy + reg
    det = (axx * ayy - axy * axy).clamp_min(1e-8)

    ms = max(0.25, min(2.5, float(max_shift)))
    dx = ((ayy * bx - axy * by) / det).clamp(-ms, ms)
    dy = ((axx * by - axy * bx) / det).clamp(-ms, ms)

    dx_5d = dx.reshape(b, tm, 1, h, w).permute(0, 2, 1, 3, 4)
    dy_5d = dy.reshape(b, tm, 1, h, w).permute(0, 2, 1, 3, 4)

    fx_total = dx_5d if init_fx is None else (init_fx + dx_5d)
    fy_total = dy_5d if init_fy is None else (init_fy + dy_5d)

    warped_fine = _warp_5d(fine_nbr, fx_total, fy_total)
    warped_low = _warp_5d(low_nbr, fx_total, fy_total)
    err = (low_cur - warped_low).square().mean(dim=1, keepdim=True)
    return warped_fine, err, fx_total, fy_total



_ANAT_LOCK = threading.Lock()
_ANAT_MASK_NP = None
_ANAT_META = None
_ANAT_DETECTOR = None


def clear_anatomy_mask():
    global _ANAT_MASK_NP, _ANAT_META
    with _ANAT_LOCK:
        _ANAT_MASK_NP = None
        _ANAT_META = None


def publish_preview_anatomy(frames, step: int):
    """Extract soft eye/lip/finger mask from TAEH3 preview frames (step 3) for latent R64."""
    global _ANAT_MASK_NP, _ANAT_META, _ANAT_DETECTOR
    if load_config() is None or frames is None:
        return False
    with _ANAT_LOCK:
        if _ANAT_MASK_NP is not None:
            return True
    try:
        import numpy as np
        t0 = time.perf_counter()
        arr_list = []
        if isinstance(frames, torch.Tensor):
            t_cpu = frames.detach().cpu()
            if t_cpu.ndim == 4:
                if t_cpu.shape[1] in (3, 4) and t_cpu.shape[-1] not in (3, 4):
                    t_cpu = t_cpu[:, :3].permute(0, 2, 3, 1)
                elif t_cpu.shape[-1] in (3, 4):
                    t_cpu = t_cpu[..., :3]
                else:
                    return False
                if t_cpu.dtype == torch.uint8:
                    np_arr = t_cpu.contiguous().numpy()
                else:
                    tf = t_cpu.float()
                    if float(tf.max().item()) <= 1.5:
                        np_arr = (tf.clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
                    else:
                        np_arr = tf.clamp(0.0, 255.0).round().numpy().astype(np.uint8)
                arr_list = [np_arr[k] for k in range(np_arr.shape[0])]
        elif isinstance(frames, (list, tuple)):
            for fr in frames:
                if isinstance(fr, torch.Tensor):
                    f_cpu = fr.detach().cpu()
                    if f_cpu.ndim == 3:
                        if f_cpu.shape[0] in (3, 4) and f_cpu.shape[-1] not in (3, 4):
                            f_cpu = f_cpu[:3].permute(1, 2, 0)
                        else:
                            f_cpu = f_cpu[..., :3]
                        if f_cpu.dtype == torch.uint8:
                            arr_list.append(f_cpu.contiguous().numpy())
                        else:
                            ff = f_cpu.float()
                            arr_list.append((ff.clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8) if float(ff.max().item()) <= 1.5 else ff.clamp(0.0, 255.0).round().numpy().astype(np.uint8))
                elif hasattr(fr, 'ndim') and fr.ndim == 3:
                    arr_list.append(fr[..., :3].astype(np.uint8) if fr.dtype != np.uint8 else fr[..., :3])
                elif hasattr(fr, 'convert'):
                    arr_list.append(np.asarray(fr.convert('RGB'), dtype=np.uint8))
        if not arr_list:
            return False
        try:
            from .h3_math_accel import _emit_module_phase as _emit_mod
            _emit_mod('anatomy_core', 'running')
        except Exception:
            _emit_mod = None
        from ..nodes.bart_anatomy import Detector, build_latent_anatomy_mask
        if _ANAT_DETECTOR is None:
            _ANAT_DETECTOR = Detector()
        mask_np, stats = build_latent_anatomy_mask(arr_list, detector=_ANAT_DETECTOR)
        ms = (time.perf_counter() - t0) * 1000.0
        if mask_np is None:
            print(f"[BART R64 ANATOMY] step={step} no face/hand detected in TAEH3 preview ({ms:.1f}ms)", flush=True)
            return False
        with _ANAT_LOCK:
            _ANAT_MASK_NP = mask_np
            _ANAT_META = dict(stats, step=int(step), ms=round(ms, 1))
        if _emit_mod is not None:
            _emit_mod('anatomy_core', 'done')
        print(
            f"[BART R64 ANATOMY] step={step} mask={tuple(mask_np.shape)} "
            f"faces={stats['faces']} hands={stats['hands']} ms={ms:.1f}",
            flush=True,
        )
        return True
    except Exception as exc:
        print(f"[BART R64 ANATOMY] step={step} skipped: {exc}", flush=True)
        return False


def _get_latent_anatomy_mask(t_len: int, h: int, w: int, device: torch.device):
    with _ANAT_LOCK:
        mask_np = _ANAT_MASK_NP
    if mask_np is None:
        return None
    m = torch.from_numpy(mask_np).to(device=device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    m_lat = F.interpolate(m, size=(t_len, h, w), mode='trilinear', align_corners=False)
    return m_lat.clamp(0.0, 1.0)


class TemporalR64Session:
    def __init__(self, clip_index: int, cfg: dict, steps: int = 12, stochastic: bool = False):
        self.clip_index = int(clip_index)
        self.cfg = dict(cfg)
        self.total_steps = max(1, int(steps or 12))
        self.is_turbo = self.total_steps <= 10
        self.stochastic = bool(stochastic)
        if self.stochastic:
            self.cfg['clarity_enabled'] = False
        self.applied_steps = 0
        self.total_ms = 0.0
        self._prev_fine: torch.Tensor | None = None
        self._last_sigma: float | None = None
        self._anat_cache = None
        self._anat_cache_key = None
        print(
            f"[BART TEMPORAL R64] ACTIVE v5.3-ANATOMY-DUAL+SILHOUETTE-SAFE clip={self.clip_index} "
            f"sigma=[{cfg['sigma_min']:.2f},{cfg['sigma_max']:.3f}] "
            f"shimmer={cfg['shimmer_enabled']}(tau={cfg['shimmer_tau']},gamma={cfg['shimmer_gamma']},r={cfg['mc_radius']}) "
            f"macro={cfg['macro_enabled']}(tau={cfg['macro_tau']},gamma={cfg['macro_gamma']},shift={cfg['macro_max_shift']}) "
            f"spiral={cfg['macro_spiral_enabled']}(a={cfg['macro_spiral_alpha']},th={cfg['macro_spiral_threshold']}) "
            f"anchor={cfg['anchor_enabled']}([{cfg['anchor_low']},{cfg['anchor_high']}],s={cfg['anchor_strength']}) "
            f"max_rms={cfg['max_relative_rms']}",
            flush=True,
        )

    @torch.no_grad()
    def step(self, denoised: torch.Tensor, shapes, call_index: int, sigma, l05_rms: float = 0.0):
        if sigma is None:
            return denoised
        s_val = float(sigma)
        if self._last_sigma is not None and s_val > self._last_sigma + 1e-6:
            self._prev_fine = None
        self._last_sigma = s_val

        cfg = self.cfg
        s_min = float(cfg['sigma_min'])
        s_max = float(cfg['sigma_max'])
        if not (s_min <= s_val <= s_max):
            return denoised
        if (self.is_turbo or self.stochastic) and call_index >= self.total_steps:
            return denoised

        t0 = time.perf_counter()
        try:
            video, n_vid = view_video(denoised, shapes)
        except Exception:
            return denoised

        if video.ndim != 5 or video.shape[2] < 6:
            return denoised

        work_dtype = torch.bfloat16 if (video.device.type == 'cuda' or video.dtype == torch.bfloat16) else torch.float32
        x = video.to(dtype=work_dtype)
        if not bool(torch.isfinite(x).all()):
            self._prev_fine = None
            return denoised

        s_norm = (s_val - s_min) / max(s_max - s_min, 1e-4)
        shimmer_phase = 0.80 + 0.35 * s_norm
        spiral_phase = 1.15 - 0.30 * s_norm

        low = _spatial_lowpass(x, sigma=1.2)
        high = x - low
        delta = torch.zeros_like(x)
        t_len = int(x.shape[2])
        h_lat, w_lat = int(x.shape[3]), int(x.shape[4])
        anat_mask = None
        anat_voxels = 0
        if call_index >= 4:
            ckey = (t_len, h_lat, w_lat, str(x.device))
            if self._anat_cache is None or self._anat_cache_key != ckey:
                m_lat = _get_latent_anatomy_mask(t_len, h_lat, w_lat, x.device)
                if m_lat is not None:
                    self._anat_cache = m_lat
                    self._anat_cache_key = ckey
            anat_mask = self._anat_cache.to(dtype=x.dtype) if self._anat_cache is not None else None
            if anat_mask is not None:
                anat_voxels = int((anat_mask > 0.25).sum().item())

        low_cur = low[:, :, 1:-1]
        r_mc = int(cfg.get('mc_radius', 2))
        high_prev_w, low_prev_w, err_prev, fx_prev, fy_prev = _align_neighbor_with_flow(
            low_cur, low[:, :, :-2], high[:, :, :-2], radius=r_mc
        )
        high_next_w, low_next_w, err_next, fx_next, fy_next = _align_neighbor_with_flow(
            low_cur, low[:, :, 2:], high[:, :, 2:], radius=r_mc
        )

        # 1) Motion-Compensated Nyquist + 5-Frame Median Shimmer Damper
        shimmer_voxels = 0
        mc_conf_mean = 0.0
        if bool(cfg['shimmer_enabled']):
            low_var = low_cur.square().mean(dim=1, keepdim=True).clamp_min(1e-4)
            match_err = 0.5 * (err_prev + err_next)
            match_conf = (1.0 - (match_err / (0.38 * low_var))).clamp(0.0, 1.0)
            mc_conf_mean = float(match_conf.mean().item())

            high_cur = high[:, :, 1:-1]
            d2 = high_prev_w - 2.0 * high_cur + high_next_w
            d1 = high_next_w - high_prev_w
            num = d2.square().mean(dim=1, keepdim=True).sqrt()
            den = d1.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-5)
            ratio_s = num / den
            tau = max(float(cfg['shimmer_tau']), 0.1)
            gamma = max(0.0, min(0.80, float(cfg['shimmer_gamma']) * shimmer_phase))
            if anat_mask is not None:
                am_inner = anat_mask[:, :, 1:-1]
                tau_eff = tau * (1.0 - 0.18 * am_inner)
                gamma_eff = (gamma * (1.0 + 0.42 * am_inner)).clamp(0.0, 0.85)
            else:
                tau_eff = tau
                gamma_eff = gamma
            gate = ((ratio_s - tau_eff) / tau_eff).clamp(0.0, 1.0) * match_conf
            shimmer_voxels = int((gate > 0.05).sum().item())
            if shimmer_voxels > 0 and gamma > 0.0:
                delta[:, :, 1:-1] = delta[:, :, 1:-1] + (gamma_eff * 0.25) * gate * d2

            if t_len >= 7 and gamma > 0.0:
                inner_h = high[:, :, 2:-2]
                hm1 = high_prev_w[:, :, 1:-1]
                hp1 = high_next_w[:, :, 1:-1]
                hm2 = _warp_5d(high[:, :, :-4], fx_prev[:, :, 1:-1] * 2.0, fy_prev[:, :, 1:-1] * 2.0)
                hp2 = _warp_5d(high[:, :, 4:], fx_next[:, :, 1:-1] * 2.0, fy_next[:, :, 1:-1] * 2.0)
                med5 = torch.stack((hm2, hm1, inner_h, hp1, hp2), dim=0).median(dim=0).values
                osc5 = med5 - inner_h
                osc5_mag = osc5.square().mean(dim=1, keepdim=True).sqrt()
                ref_mag = inner_h.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-4)
                gate5 = ((osc5_mag / ref_mag - 0.18) / 0.35).clamp(0.0, 1.0) * match_conf[:, :, 1:-1]
                g5_eff = gamma_eff[:, :, 1:-1] if isinstance(gamma_eff, torch.Tensor) else gamma_eff
                delta[:, :, 2:-2] = delta[:, :, 2:-2] + (g5_eff * 0.35) * gate5 * osc5

        # 2) Coarse-to-Fine GPU Macrolaser + Micro-Spiral + Coherent Latent Clarity
        macro_voxels = 0
        macro_conf_mean = 0.0
        spiral_voxels = 0
        clarity_voxels = 0
        need_fine = bool(cfg.get('macro_enabled', True)) or bool(cfg.get('macro_spiral_enabled', True))
        if need_fine:
            micro_low = _micro_lowpass_3x3(x)
            fine = x - micro_low
            fine_cur = fine[:, :, 1:-1]

            edge_mag = fine_cur.square().mean(dim=1, keepdim=True).sqrt()
            edge_ref = edge_mag.mean(dim=(3, 4), keepdim=True).clamp_min(1e-5)
            rel_edge = edge_mag / edge_ref
            # Silhouette-Safe guard: protect strong outer contours (rel_edge > 2.2) from macro/spiral feedback
            silhouette_guard = torch.exp(-((rel_edge - 2.2).clamp_min(0.0) / 1.8).square())
            if anat_mask is not None:
                am_cur = anat_mask[:, :, 1:-1]
                silhouette_guard = torch.maximum(silhouette_guard, 0.45 * am_cur)
            edge_gate = ((rel_edge - 0.72) / 0.75).clamp(0.0, 1.0) * silhouette_guard

            ratio_f = None
            macro_delta_inner = torch.zeros_like(fine_cur)
            if bool(cfg.get('macro_enabled', True)):
                max_shift = float(cfg.get('macro_max_shift', 1.5))
                fine_prev_w, merr_prev, mfx_prev, mfy_prev = _subpixel_refine(
                    low_cur, low[:, :, :-2], fine[:, :, :-2],
                    init_fx=fx_prev, init_fy=fy_prev, low_nbr_coarse=low_prev_w, max_shift=max_shift,
                )
                fine_next_w, merr_next, mfx_next, mfy_next = _subpixel_refine(
                    low_cur, low[:, :, 2:], fine[:, :, 2:],
                    init_fx=fx_next, init_fy=fy_next, low_nbr_coarse=low_next_w, max_shift=max_shift,
                )

                low_var = low_cur.square().mean(dim=1, keepdim=True).clamp_min(1e-4)
                sub_conf = (1.0 - (0.5 * (merr_prev + merr_next) / (0.30 * low_var))).clamp(0.0, 1.0)
                macro_conf_mean = float(sub_conf.mean().item())

                d2_f = fine_prev_w - 2.0 * fine_cur + fine_next_w
                d1_f = fine_next_w - fine_prev_w
                num_f = d2_f.square().mean(dim=1, keepdim=True).sqrt()
                den_f = d1_f.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-5)
                ratio_f = num_f / den_f

                m_tau = max(float(cfg.get('macro_tau', 0.98)), 0.1)
                m_gamma = max(0.0, min(0.88, float(cfg.get('macro_gamma', 0.60))))
                gate_f = ((ratio_f - m_tau) / m_tau).clamp(0.0, 1.0) * sub_conf * edge_gate
                macro_voxels = int((gate_f > 0.05).sum().item())
                m_gamma_eff = (m_gamma * (1.0 + 0.30 * anat_mask[:, :, 1:-1])).clamp(0.0, 0.90) if anat_mask is not None else m_gamma
                if macro_voxels > 0 and m_gamma > 0.0:
                    macro_delta_inner = (m_gamma_eff * 0.25) * gate_f * d2_f

                if t_len >= 7 and m_gamma > 0.0:
                    fm2 = _warp_5d(fine[:, :, :-4], mfx_prev[:, :, 1:-1] * 2.0, mfy_prev[:, :, 1:-1] * 2.0)
                    fp2 = _warp_5d(fine[:, :, 4:], mfx_next[:, :, 1:-1] * 2.0, mfy_next[:, :, 1:-1] * 2.0)
                    f_inner = fine_cur[:, :, 1:-1]
                    f_med5 = torch.stack((fm2, fine_prev_w[:, :, 1:-1], f_inner, fine_next_w[:, :, 1:-1], fp2), dim=0).median(dim=0).values
                    f_osc5 = f_med5 - f_inner
                    f_osc_mag = f_osc5.square().mean(dim=1, keepdim=True).sqrt()
                    f_gate5 = ((f_osc_mag / edge_ref[:, :, 1:-1] - 0.16) / 0.32).clamp(0.0, 1.0) * sub_conf[:, :, 1:-1] * edge_gate[:, :, 1:-1]
                    macro_delta_inner[:, :, 1:-1] = macro_delta_inner[:, :, 1:-1] + (m_gamma * 0.35) * f_gate5 * f_osc5

                delta[:, :, 1:-1] = delta[:, :, 1:-1] + macro_delta_inner

                # 2b) Coherent Latent Clarity Boost (late steps, strictly calm + motion-matched mid-texture)
                c_sigma_max = float(cfg.get('clarity_sigma_max', 0.88))
                c_gain = max(0.0, min(0.45, float(cfg.get('clarity_gain', 0.22))))
                if bool(cfg.get('clarity_enabled', True)) and c_gain > 0.0 and s_val <= c_sigma_max:
                    calm_gate = ((0.85 - ratio_f) / 0.35).clamp(0.0, 1.0)
                    conf_gate = ((sub_conf - 0.55) / 0.25).clamp(0.0, 1.0)
                    rel_edge = edge_mag / edge_ref
                    mid_tex_gate = ((rel_edge - 0.65) / 0.45).clamp(0.0, 1.0) * torch.exp(-((rel_edge - 2.0).clamp_min(0.0) / 4.5).square())
                    late_ramp = max(0.30, min(1.0, (c_sigma_max - s_val) / max(c_sigma_max - s_min, 0.15)))
                    clarity_gate = calm_gate * conf_gate * mid_tex_gate
                    clarity_voxels = int((clarity_gate > 0.05).sum().item())
                    if clarity_voxels > 0:
                        fine_stable = fine_cur + macro_delta_inner
                        clarity_delta = (c_gain * late_ramp) * clarity_gate * fine_stable
                        delta[:, :, 1:-1] = delta[:, :, 1:-1] + clarity_delta

            if bool(cfg.get('macro_spiral_enabled', True)):
                prev = self._prev_fine
                if prev is not None and prev.shape == fine.shape:
                    prev_cur = prev[:, :, 1:-1].to(device=fine.device, dtype=fine.dtype)
                    diff_step = prev_cur - fine_cur
                    err_step = diff_step.square().mean(dim=1, keepdim=True).sqrt() / edge_ref
                    s_thresh = max(0.2, float(cfg.get('macro_spiral_threshold', 1.40)))
                    s_alpha = max(0.0, min(0.55, float(cfg.get('macro_spiral_alpha', 0.16)) * spiral_phase))
                    agree_gate = (1.0 - err_step / s_thresh).clamp(0.0, 1.0)
                    if ratio_f is not None:
                        osc_weight = 0.35 + 0.65 * ((ratio_f - 0.80) / 0.80).clamp(0.0, 1.0)
                    else:
                        osc_weight = 1.0
                    spiral_gate = agree_gate * edge_gate * osc_weight
                    spiral_voxels = int((spiral_gate > 0.05).sum().item())
                    if spiral_voxels > 0 and s_alpha > 0.0:
                        spiral_delta = s_alpha * spiral_gate * diff_step
                        delta[:, :, 1:-1] = delta[:, :, 1:-1] + spiral_delta
                        macro_delta_inner = macro_delta_inner + spiral_delta

                stabilized_fine = fine.clone()
                stabilized_fine[:, :, 1:-1] = fine_cur + macro_delta_inner
                self._prev_fine = stabilized_fine.detach().to(device='cpu', dtype=torch.float16)

        # 3) Spectral Anchor along time T
        anchor_tokens = 0
        if bool(cfg['anchor_enabled']) and x.shape[2] >= 8:
            e_t = high.square().mean(dim=(3, 4), keepdim=True).sqrt()
            e_ref = e_t[:, :, 1:4].median(dim=2, keepdim=True).values.clamp_min(1e-5)
            r = e_t / e_ref
            lo = float(cfg['anchor_low'])
            hi = float(cfg['anchor_high'])
            strength = max(0.0, min(1.0, float(cfg['anchor_strength'])))
            scale = torch.ones_like(r)
            low_mask = r < lo
            high_mask = r > hi
            boost = (1.0 + strength * (lo / r.clamp_min(0.25) - 1.0)).clamp(1.0, 1.12)
            damp = (1.0 - strength * (1.0 - hi / r.clamp_min(hi))).clamp(0.90, 1.0)
            scale = torch.where(low_mask, boost, scale)
            scale = torch.where(high_mask, damp, scale)
            tail_scale = scale[:, :, 4:-1]
            anchor_tokens = int(((tail_scale - 1.0).abs() > 1e-4).any(dim=1).sum().item())
            if anchor_tokens > 0:
                delta[:, :, 4:-1] = delta[:, :, 4:-1] + (tail_scale - 1.0) * high[:, :, 4:-1]

        x_rms = x.float().square().mean().sqrt().clamp_min(1e-6)
        d_rms = delta.float().square().mean().sqrt()
        rel_rms = float((d_rms / x_rms).item())
        if rel_rms <= 1e-7 or not bool(torch.isfinite(delta).all()):
            return denoised

        try:
            from .v5_settings import read_v5_settings as _read_v5
            _v5_rms = float(_read_v5().get('r64_max_rms', cfg['max_relative_rms']))
        except Exception:
            _v5_rms = float(cfg['max_relative_rms'])
        base_max_rms = max(0.001, min(0.09, _v5_rms))
        l05_used = max(0.0, float(l05_rms or 0.0))
        coord_scale = max(0.55, 1.0 - 2.5 * max(0.0, l05_used - 0.04))
        guard_scale = 0.65 if self.stochastic else (0.85 if self.is_turbo else 1.0)
        if (self.is_turbo or self.stochastic) and call_index == self.total_steps - 1:
            guard_scale *= 0.45
        max_rms = base_max_rms * coord_scale * guard_scale

        if rel_rms > max_rms:
            delta = delta * (max_rms / rel_rms)
            rel_rms = max_rms

        out_video = (x + delta).to(dtype=video.dtype)
        out = replace_video(denoised, out_video, n_vid)
        ms = (time.perf_counter() - t0) * 1000.0
        self.applied_steps += 1
        self.total_ms += ms
        print(
            f"[BART TEMPORAL R64 v5.3] clip={self.clip_index} k={call_index} sigma={s_val:.3f} "
            f"shimmer_vox={shimmer_voxels} mc_conf={mc_conf_mean:.2f} "
            f"macro_vox={macro_voxels} macro_conf={macro_conf_mean:.2f} "
            f"spiral_vox={spiral_voxels} clarity_vox={clarity_voxels} anat_vox={anat_voxels} anchor_t={anchor_tokens} "
            f"l05_rms={l05_used:.4f} rel_rms={rel_rms:.5f} ms={ms:.1f}",
            flush=True,
        )
        return out


def begin(clip_index: int, steps: int = 12, stochastic: bool = False) -> TemporalR64Session | None:
    cfg = load_config()
    if cfg is None:
        return None
    return TemporalR64Session(clip_index, cfg, steps=steps, stochastic=stochastic)


def get_status() -> dict:
    p = _config_path()
    if not p.is_file():
        return {'enabled': False}
    try:
        raw = json.loads(p.read_text(encoding='utf-8-sig'))
        return {'enabled': bool(raw.get('enabled', False))} if isinstance(raw, dict) else {'enabled': False}
    except Exception:
        return {'enabled': False}


def set_enabled(flag: bool) -> dict:
    p = _config_path()
    data = dict(DEFAULTS)
    if p.is_file():
        try:
            raw = json.loads(p.read_text(encoding='utf-8-sig'))
            if isinstance(raw, dict):
                data.update(raw)
        except Exception:
            pass
    data['enabled'] = bool(flag)
    p.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    print(f"[BART TEMPORAL R64] UI toggle -> enabled={data['enabled']}", flush=True)
    return {'enabled': data['enabled']}


def get_character_cpu_status() -> dict:
    return {'enabled': is_character_cpu_enabled()}


def set_character_cpu_enabled(flag: bool) -> dict:
    p = _config_path()
    data = dict(DEFAULTS)
    if p.is_file():
        try:
            raw = json.loads(p.read_text(encoding='utf-8-sig'))
            if isinstance(raw, dict):
                data.update(raw)
        except Exception:
            pass
    data['character_cpu_enabled'] = bool(flag)
    p.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    print(f"[BART CHARACTER CPU] UI toggle -> enabled={data['character_cpu_enabled']}", flush=True)
    return {'enabled': data['character_cpu_enabled']}


try:
    from server import PromptServer
    from aiohttp import web

    @PromptServer.instance.routes.get('/bart/temporal-r64')
    async def _bart_r64_get(request):
        return web.json_response(get_status(), headers={'Cache-Control': 'no-store'})

    @PromptServer.instance.routes.post('/bart/temporal-r64')
    async def _bart_r64_post(request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        flag = bool(body.get('enabled', False)) if isinstance(body, dict) else False
        return web.json_response(set_enabled(flag), headers={'Cache-Control': 'no-store'})

    @PromptServer.instance.routes.get('/bart/character-cpu')
    async def _bart_char_cpu_get(request):
        return web.json_response(get_character_cpu_status(), headers={'Cache-Control': 'no-store'})

    @PromptServer.instance.routes.post('/bart/character-cpu')
    async def _bart_char_cpu_post(request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        flag = bool(body.get('enabled', False)) if isinstance(body, dict) else False
        return web.json_response(set_character_cpu_enabled(flag), headers={'Cache-Control': 'no-store'})
except Exception:
    pass
