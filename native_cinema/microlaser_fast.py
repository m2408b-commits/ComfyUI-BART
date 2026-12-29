"""GPU-accelerated cross-channel coherent microdisplacement estimator (R22/R23 v2).
Uses compact 3x3 spatial pooling (preserves small distant faces in 48x80 H3 latents),
split-channel agreement, temporally demodulated regression, and soft-gated scalpel dosing.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import label


_VRAM_GUARD_LOGGED = False


def _device() -> torch.device:
    global _VRAM_GUARD_LOGGED
    if not torch.cuda.is_available():
        return torch.device('cpu')
    try:
        free_b, _total_b = torch.cuda.mem_get_info()
        try:
            from .h3_math_accel import is_smooth_opt_active
            smooth_on = is_smooth_opt_active()
        except Exception:
            smooth_on = False
        # When H3 Optimization is ON, keep >=2.5 GB VRAM free for Windows DWM + Live Preview;
        # even when OFF, protect against OOM/desktop freeze below 1.8 GB free VRAM.
        min_free_b = 2_500_000_000 if smooth_on else 1_800_000_000
        if free_b < min_free_b:
            if not _VRAM_GUARD_LOGGED:
                _VRAM_GUARD_LOGGED = True
                print(
                    f'[BART VRAM GUARD] Free VRAM={free_b / (1024**2):.0f}MB < {min_free_b / (1024**2):.0f}MB '
                    f'-> routing Microlaser/Harmonic scan to CPU (smooth desktop & Live Preview)',
                    flush=True,
                )
            return torch.device('cpu')
    except Exception:
        pass
    return torch.device('cuda')


def rms(x) -> float:
    if isinstance(x, torch.Tensor):
        return float(torch.sqrt(torch.mean(x.double().square())).item())
    return float(np.sqrt(np.mean(np.square(x), dtype=np.float64)))


def _uniform_filter_3d(x: torch.Tensor, size: tuple[int, int, int]) -> torch.Tensor:
    """Exact GPU equivalent of scipy.ndimage.uniform_filter(..., mode='nearest') for [..., T, H, W]."""
    kt, kh, kw = size
    pt0, pt1 = (kt - 1) // 2, kt // 2
    ph0, ph1 = (kh - 1) // 2, kh // 2
    pw0, pw1 = (kw - 1) // 2, kw // 2
    orig_shape = x.shape
    x5 = x.reshape(-1, 1, orig_shape[-3], orig_shape[-2], orig_shape[-1])
    if pt0 or pt1 or ph0 or ph1 or pw0 or pw1:
        x5 = F.pad(x5, (pw0, pw1, ph0, ph1, pt0, pt1), mode='replicate')
    out = F.avg_pool3d(x5, kernel_size=(kt, kh, kw), stride=1)
    return out.reshape(orig_shape)


def _hp_time(v: torch.Tensor) -> torch.Tensor:
    """v - uniform_filter(v, size=(1, 3, 1, 1), mode='nearest') for [C, T, H, W]."""
    v5 = v.unsqueeze(1)
    v5_pad = F.pad(v5, (0, 0, 0, 0, 1, 1), mode='replicate')
    mean_t = F.avg_pool3d(v5_pad, kernel_size=(3, 1, 1), stride=1).squeeze(1)
    return v - mean_t


def _grad_hw(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact equivalent of np.gradient(x, axis=3) and np.gradient(x, axis=2) for [C, T, H, W]."""
    gx = torch.empty_like(x)
    gx[..., 1:-1] = 0.5 * (x[..., 2:] - x[..., :-2])
    gx[..., 0] = x[..., 1] - x[..., 0]
    gx[..., -1] = x[..., -1] - x[..., -2]

    gy = torch.empty_like(x)
    gy[..., 1:-1, :] = 0.5 * (x[..., 2:, :] - x[..., :-2, :])
    gy[..., 0, :] = x[..., 1, :] - x[..., 0, :]
    gy[..., -1, :] = x[..., -1, :] - x[..., -2, :]
    return gx, gy


def _box_sum_3d(mask_f: torch.Tensor, size: tuple[int, int, int]) -> torch.Tensor:
    """Exact equivalent of scipy.ndimage.convolve(mask, np.ones(size), mode='constant')."""
    kt, kh, kw = size
    pt, ph, pw = kt // 2, kh // 2, kw // 2
    x5 = mask_f.unsqueeze(0).unsqueeze(0)
    out = F.avg_pool3d(x5, kernel_size=(kt, kh, kw), stride=1, padding=(pt, ph, pw), count_include_pad=True)
    return (out[0, 0] * float(kt * kh * kw)).round()


def sparse_template(pred, r, sx, sy, mask, gain, weights=None):
    """Soft-gated sparse bilinear displacement scalpel."""
    t, y, x = np.nonzero(mask)
    if len(t) == 0:
        return np.zeros_like(pred, dtype='f'), np.zeros_like(mask)
    dx = np.where(sx[t, y, x] >= 0, 1, -1)
    dy = np.where(sy[t, y, x] >= 0, 1, -1)
    center = pred[:, t, y, x]
    wx = np.abs(sx[t, y, x])[None]
    wy = np.abs(sy[t, y, x])[None]
    xp = pred[:, t, y, x + dx]
    yp = pred[:, t, y + dy, x]
    xy = pred[:, t, y + dy, x + dx]
    w_eff = gain if weights is None else (gain * weights[t, y, x][None])
    change = -(wx * (1 - wy) * (xp - center) + wy * (1 - wx) * (yp - center) + wx * wy * (xy - center)) * w_eff
    improve = np.sum(np.ascontiguousarray(r[:, t, y, x] * change), axis=0) < 0
    out = np.zeros_like(pred, dtype='f')
    out[:, t[improve], y[improve], x[improve]] = change[:, improve]
    valid = np.zeros_like(mask)
    valid[t[improve], y[improve], x[improve]] = True
    return out, valid


@torch.no_grad()
def inspect(
    a,
    b,
    c,
    roi=None,
    fit_min=.055,
    z_min=2.0,
    amp_min=.008,
    coh_min=.70,
    gain=.92,
    debug=False,
    phase_margin=.005,
    repeat=True,
    local_regression=True,
    min_component=2,
):
    if a.shape != b.shape or b.shape != c.shape or c.ndim != 4 or min(c.shape[1:]) < 5 or c.shape[0] < 4:
        raise ValueError('shape')
    if not all(np.isfinite(v).all() for v in (a, b, c)):
        raise ValueError('nonfinite')

    dev = _device()
    ta = torch.as_tensor(a, dtype=torch.float32, device=dev)
    tb = torch.as_tensor(b, dtype=torch.float32, device=dev)
    tc = torch.as_tensor(c, dtype=torch.float32, device=dev)

    d = tb - ta
    e = tc - tb
    dd_sum = float(torch.sum(d.double() * d.double()).item())
    de_sum = float(torch.sum(d.double() * e.double()).item())
    beta = float(np.clip(de_sum / max(dd_sum, 1e-8), -.75, .75))
    pred = tb + beta * d
    r = tc - pred

    rh = _hp_time(r)
    scale = torch.sqrt(torch.mean(rh.double().square(), dim=(1, 2, 3))).clamp_min(0.005).float().view(-1, 1, 1, 1)
    rn = rh / scale
    sign = (1.0 - 2.0 * (torch.arange(tc.shape[1], device=dev) % 2).float()).view(1, -1, 1, 1)
    gx, gy = _grad_hw(pred)
    qx = _hp_time(gx * sign) / scale
    qy = _hp_time(gy * sign) / scale

    def pool(u_t: torch.Tensor, v_t: torch.Tensor) -> torch.Tensor:
        return _uniform_filter_3d(torch.mean(u_t * v_t, dim=0), (5, 3, 3))

    def solve(x_t, y_t, r_t, nuisance=None, shared=None):
        xx = pool(x_t, x_t)
        yy = pool(y_t, y_t)
        xy = pool(x_t, y_t)
        xr = pool(x_t, r_t)
        yr = pool(y_t, r_t)
        rr = pool(r_t, r_t) if shared is None else shared[0]
        if nuisance is not None and local_regression:
            dd = (pool(nuisance, nuisance) + 1e-6) if shared is None else shared[1]
            xd = pool(x_t, nuisance)
            yd = pool(y_t, nuisance)
            rd = pool(r_t, nuisance) if shared is None else shared[2]
            xx = (xx - xd * xd / dd).clamp_min(0.0)
            yy = (yy - yd * yd / dd).clamp_min(0.0)
            xy = xy - xd * yd / dd
            xr = xr - xd * rd / dd
            yr = yr - yd * rd / dd
            rr = (rr - rd * rd / dd).clamp_min(1e-8)
        reg = 0.020 * (xx + yy) + 1e-6
        det = (xx + reg) * (yy + reg) - xy * xy
        u_s = ((yy + reg) * xr - xy * yr) / det
        v_s = ((xx + reg) * yr - xy * xr) / det
        fit_s = ((2.0 * (u_s * xr + v_s * yr) - (u_s * u_s * xx + 2.0 * u_s * v_s * xy + v_s * v_s * yy)) / rr.clamp_min(1e-8)).clamp(0.0, 1.0)
        return u_s, v_s, fit_s

    dn = _hp_time(d) / scale
    u0, v0, f0 = solve(qx[::2], qy[::2], rn[::2], dn[::2])
    u1, v1, f1 = solve(qx[1::2], qy[1::2], rn[1::2], dn[1::2])
    u = 0.5 * (u0 + u1)
    v = 0.5 * (v0 + v1)
    mag = torch.hypot(u, v)
    m0 = torch.hypot(u0, v0)
    m1 = torch.hypot(u1, v1)
    align = (u0 * u1 + v0 * v1) / (m0 * m1).clamp_min(1e-8)
    agreement = torch.minimum(m0, m1) / torch.maximum(m0, m1).clamp_min(1e-8)
    fit = torch.minimum(f0, f1)

    mag_mid = mag[2:-2].reshape(-1)
    med = float(torch.median(mag_mid).item())
    mad = float(torch.median(torch.abs(mag_mid - med)).item())
    limit = max(amp_min, med + z_min * 1.4826 * mad)

    preliminary = (mag > limit) & (fit >= fit_min) & (align >= coh_min) & (agreement >= 0.38)
    eligible = preliminary.clone()
    eligible[:2] = False
    eligible[-2:] = False
    eligible[:, 0] = False
    eligible[:, -1] = False
    eligible[:, :, 0] = False
    eligible[:, :, -1] = False

    roi_t = None
    if roi is not None:
        roi_np = np.asarray(roi, dtype=bool)
        if roi_np.shape != tuple(eligible.shape):
            raise ValueError('ROI shape')
        roi_t = torch.as_tensor(roi_np, dtype=torch.bool, device=dev)
        eligible &= roi_t

    if not debug and not bool(eligible.any().item()):
        return (
            np.zeros_like(c, dtype='f'),
            np.zeros(c.shape[1:], dtype=bool),
            dict(threshold=limit, fit=fit.cpu().numpy(), mag=mag.cpu().numpy(), beta=beta),
        )

    rawscale = torch.sqrt(torch.mean(r.double().square(), dim=(1, 2, 3))).clamp_min(0.005).float().view(-1, 1, 1, 1)
    rawr = r / rawscale
    rawd = d / rawscale
    shared = (pool(rawr, rawr), pool(rawd, rawd) + 1e-6, pool(rawr, rawd))
    _, _, raw_alternating = solve(gx * sign / rawscale, gy * sign / rawscale, rawr, rawd, shared)
    _, _, raw_steady = solve(gx / rawscale, gy / rawscale, rawr, rawd, shared)
    phase = raw_alternating - raw_steady
    mask = preliminary & (phase >= phase_margin)

    if repeat:
        def spatial(u_t: torch.Tensor, v_t: torch.Tensor) -> torch.Tensor:
            return _uniform_filter_3d(torch.mean(u_t * v_t, dim=0), (1, 3, 3))
        tx = gx * sign / rawscale
        ty = gy * sign / rawscale
        tr = rawr
        px = spatial(tx, tr)
        py = spatial(ty, tr)
        ex = spatial(tx, tx)
        ey = spatial(ty, ty)
        exy = spatial(tx, ty)
        projection = (u * px + v * py) / (u * u * ex + 2.0 * u * v * exy + v * v * ey).clamp_min(1e-8)
        supported = (projection > 0.25).float()
        count = _box_sum_3d(supported, (5, 1, 1))
        mask &= count >= 2.0

    mask &= _box_sum_3d(mask.float(), (1, 3, 3)) >= 2.0
    if roi_t is not None:
        mask &= roi_t
    mask[:2] = False
    mask[-2:] = False
    mask[:, 0] = False
    mask[:, -1] = False
    mask[:, :, 0] = False
    mask[:, :, -1] = False

    if not debug and not bool(mask.any().item()):
        return (
            np.zeros_like(c, dtype='f'),
            np.zeros(c.shape[1:], dtype=bool),
            dict(threshold=limit, fit=fit.cpu().numpy(), mag=mag.cpu().numpy(), beta=beta),
        )

    w_fit = ((fit - fit_min) / max(0.10, fit_min)).clamp(0.35, 1.0)
    w_aln = ((align - coh_min) / max(0.20, 1.0 - coh_min)).clamp(0.35, 1.0)
    w_agr = ((agreement - 0.35) / 0.35).clamp(0.40, 1.0)
    soft_w = (w_fit * w_aln * w_agr).clamp(0.30, 1.0)

    sx = u * sign[0]
    sy = v * sign[0]
    lim = torch.minimum(torch.ones_like(sx), 0.48 / torch.hypot(sx, sy).clamp_min(1e-8))
    sx = sx * lim
    sy = sy * lim

    pred_np = pred.cpu().numpy()
    r_np = r.cpu().numpy()
    sx_np = sx.cpu().numpy()
    sy_np = sy.cpu().numpy()
    mask_np = mask.cpu().numpy()
    soft_w_np = soft_w.cpu().numpy()

    if debug:
        wx = np.abs(sx_np)[None]
        wy = np.abs(sy_np)[None]
        xp = np.where(sx_np[None] >= 0, np.roll(pred_np, -1, axis=3), np.roll(pred_np, 1, axis=3))
        yp = np.where(sy_np[None] >= 0, np.roll(pred_np, -1, axis=2), np.roll(pred_np, 1, axis=2))
        xy = np.where(
            sy_np[None] >= 0,
            np.roll(np.roll(pred_np, -1, axis=2), -1, axis=3),
            np.roll(np.roll(pred_np, 1, axis=2), -1, axis=3),
        )
        xy = np.where(
            sx_np[None] >= 0,
            xy,
            np.where(
                sy_np[None] >= 0,
                np.roll(np.roll(pred_np, -1, axis=2), 1, axis=3),
                np.roll(np.roll(pred_np, 1, axis=2), 1, axis=3),
            ),
        )
        change = -(wx * (1 - wy) * (xp - pred_np) + wy * (1 - wx) * (yp - pred_np) + wx * wy * (xy - pred_np)) * (gain * soft_w_np[None])
        improve = np.sum(r_np * change, axis=0) < 0
        return change.astype('f'), dict(
            mag=mag.cpu().numpy(),
            fit=fit.cpu().numpy(),
            align=align.cpu().numpy(),
            agreement=agreement.cpu().numpy(),
            phase=phase.cpu().numpy(),
            improve=improve,
            beta=beta,
        )

    change, mask_np = sparse_template(pred_np, r_np, sx_np, sy_np, mask_np, gain, weights=soft_w_np)
    labels_arr, n = label(mask_np, structure=np.ones((3, 3, 3), bool))
    sizes = np.bincount(labels_arr.ravel(), minlength=n + 1)
    keep = sizes >= min_component
    keep[0] = False
    for i in np.flatnonzero(keep):
        cnt = np.sum(labels_arr == i, axis=(1, 2))
        if not np.any((cnt[:-1] >= 1) & (cnt[1:] >= 1)):
            keep[i] = False
    mask_np &= keep[labels_arr]
    change = np.where(mask_np[None], change, 0.0).astype('f')
    return change, mask_np, dict(threshold=limit, fit=fit.cpu().numpy(), mag=mag.cpu().numpy(), beta=beta)


def inspect_targeted(a, b, c, roi):
    """Lower thresholds only for a supplied, verified alignment mask."""
    if roi is None:
        raise ValueError('targeted mode requires ROI')
    return inspect(a, b, c, roi, fit_min=.045, z_min=1.8, coh_min=.66)
