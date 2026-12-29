"""GPU-accelerated joint harmonic regression in latent residuals, period 3/4 (v2).
Compact 3x3 spatial pooling for small distant faces + soft-gated scalpel dosing.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from scipy.ndimage import label, binary_dilation

from .microlaser_fast import (
    _device,
    _uniform_filter_3d,
    _hp_time,
    _grad_hw,
    _box_sum_3d,
    sparse_template,
    rms,
)


@torch.no_grad()
def inspect(
    a,
    b,
    c,
    roi=None,
    periods=(3, 4),
    span=7,
    fit_min=.065,
    z_min=2.2,
    amp_min=.011,
    align_min=.72,
    phase_margin=.006,
):
    if a.shape != b.shape or b.shape != c.shape or c.ndim != 4 or c.shape[1] < span or c.shape[0] < 4:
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

    gx, gy = _grad_hw(pred)
    rh = _hp_time(r)
    scale = torch.sqrt(torch.mean(rh.double().square(), dim=(1, 2, 3))).clamp_min(0.005).float().view(-1, 1, 1, 1)
    rn = rh / scale
    dn = _hp_time(d) / scale

    def pool(u_t: torch.Tensor, v_t: torch.Tensor) -> torch.Tensor:
        return _uniform_filter_3d(torch.mean(u_t * v_t, dim=0), (span, 3, 3))

    def target(r_t: torch.Tensor, z_t: torch.Tensor):
        zz = pool(z_t, z_t) + 1e-6
        rz = pool(r_t, z_t)
        rr = (pool(r_t, r_t) - rz * rz / zz).clamp_min(1e-8)
        return zz, rz, rr

    def solve(Q, r_t, z_t, shared, eligible=None):
        n = len(Q)
        zz, rz, rr = shared
        qz = [pool(q, z_t) for q in Q]
        rhs = torch.stack([pool(q, r_t) - qz[i] * rz / zz for i, q in enumerate(Q)], dim=-1)
        if eligible is not None:
            rhs_sel = rhs[eligible]
            m_mat = torch.empty((rhs_sel.shape[0], n, n), dtype=torch.float32, device=dev)
        else:
            rhs_sel = rhs
            m_mat = torch.empty(rr.shape + (n, n), dtype=torch.float32, device=dev)

        for i in range(n):
            for j in range(i, n):
                val = pool(Q[i], Q[j]) - qz[i] * qz[j] / zz
                v_use = val if eligible is None else val[eligible]
                m_mat[..., i, j] = v_use
                m_mat[..., j, i] = v_use

        trace = torch.diagonal(m_mat, dim1=-2, dim2=-1).sum(dim=-1).clamp_min(0.0)
        reg = 0.020 * trace + 1e-6
        diag_idx = torch.arange(n, device=dev)
        m_mat[..., diag_idx, diag_idx] = m_mat[..., diag_idx, diag_idx] + reg.unsqueeze(-1)

        coef = torch.linalg.solve(m_mat, rhs_sel.unsqueeze(-1)).squeeze(-1)
        rr_use = rr if eligible is None else rr[eligible]
        fit_s = (torch.sum(rhs_sel * coef, dim=-1) / rr_use).clamp(0.0, 1.0)
        if eligible is not None:
            full = torch.zeros_like(rr)
            full[eligible] = fit_s
            return None, full
        return coef, fit_s

    roi_t = None
    if roi is not None:
        roi_np = np.asarray(roi, dtype=bool)
        if roi_np.shape != tuple(tc.shape[1:]):
            raise ValueError('ROI shape')
        roi_t = torch.as_tensor(roi_np, dtype=torch.bool, device=dev)

    steady = None
    rawshared = None
    rawscale = None
    rawr = None
    rawd = None

    shared0 = target(rn[::2], dn[::2])
    shared1 = target(rn[1::2], dn[1::2])
    t_idx = torch.arange(tc.shape[1], dtype=torch.float32, device=dev).view(1, -1, 1, 1)

    best = torch.zeros(tc.shape[1:], dtype=torch.float32, device=dev)
    sx = torch.zeros_like(best)
    sy = torch.zeros_like(best)
    soft_w = torch.ones_like(best)
    selected = torch.zeros(tc.shape[1:], dtype=torch.int8, device=dev)
    valid = torch.zeros(tc.shape[1:], dtype=torch.bool, device=dev)
    trim = span // 2

    for p in periods:
        ang = (2.0 * math.pi / float(p)) * t_idx
        cs = torch.cos(ang)
        sn = torch.sin(ang)
        Q = [gx * cs, gx * sn, gy * cs, gy * sn]
        Qh = [_hp_time(q) / scale for q in Q]
        co0, f0 = solve([q[::2] for q in Qh], rn[::2], dn[::2], shared0)
        co1, f1 = solve([q[1::2] for q in Qh], rn[1::2], dn[1::2], shared1)
        del Qh

        co = 0.5 * (co0 + co1)
        m0 = torch.linalg.norm(co0, dim=-1)
        m1 = torch.linalg.norm(co1, dim=-1)
        alignment = torch.sum(co0 * co1, dim=-1) / (m0 * m1).clamp_min(1e-8)
        ratio = torch.minimum(m0, m1) / torch.maximum(m0, m1).clamp_min(1e-8)
        mag = torch.linalg.norm(co, dim=-1)

        mag_mid = mag[trim:-trim].reshape(-1)
        med = float(torch.median(mag_mid).item())
        mad = float(torch.median(torch.abs(mag_mid - med)).item())
        limit = max(amp_min, med + z_min * 1.4826 * mad)
        strength = torch.minimum(f0, f1)

        preliminary = (mag > limit) & (strength >= fit_min) & (alignment >= align_min) & (ratio >= 0.38)
        eligible = preliminary.clone()
        eligible[:trim] = False
        eligible[-trim:] = False
        eligible[:, 0] = False
        eligible[:, -1] = False
        eligible[:, :, 0] = False
        eligible[:, :, -1] = False
        if roi_t is not None:
            eligible &= roi_t
        if not bool(eligible.any().item()):
            continue

        if steady is None:
            rawscale = torch.sqrt(torch.mean(r.double().square(), dim=(1, 2, 3))).clamp_min(0.005).float().view(-1, 1, 1, 1)
            rawr = r / rawscale
            rawd = d / rawscale
            rawshared = target(rawr, rawd)
            _, steady = solve([gx / rawscale, gy / rawscale], rawr, rawd, rawshared)

        _, raw = solve([q / rawscale for q in Q], rawr, rawd, rawshared, preliminary)
        phase = raw - steady
        u = co[..., 0] * cs[0] + co[..., 1] * sn[0]
        v = co[..., 2] * cs[0] + co[..., 3] * sn[0]

        def spatial(u_t: torch.Tensor, v_t: torch.Tensor) -> torch.Tensor:
            return _uniform_filter_3d(torch.mean(u_t * v_t, dim=0), (1, 3, 3))

        q_comb = gx * u.unsqueeze(0) + gy * v.unsqueeze(0)
        proj = spatial(q_comb, r) / spatial(q_comb, q_comb).clamp_min(1e-8)
        supported = (proj > 0.22) & (torch.hypot(u, v) > 0.011)
        count = _box_sum_3d(supported.float(), (span, 1, 1))
        mask = preliminary & (phase >= phase_margin) & (count >= 3.0) & supported
        mask[:trim] = False
        mask[-trim:] = False
        mask &= _box_sum_3d(mask.float(), (1, 3, 3)) >= 2.0

        score = strength * alignment
        w_cur = (((strength - fit_min) / 0.10).clamp(0.40, 1.0) * ((alignment - align_min) / 0.20).clamp(0.40, 1.0)).clamp(0.35, 1.0)
        choose = mask & (score > best)
        best = torch.where(choose, score, best)
        sx = torch.where(choose, u, sx)
        sy = torch.where(choose, v, sy)
        soft_w = torch.where(choose, w_cur, soft_w)
        selected = torch.where(choose, torch.full_like(selected, int(p)), selected)
        valid |= choose

    if roi_t is not None:
        valid &= roi_t
    valid[:, 0] = False
    valid[:, -1] = False
    valid[:, :, 0] = False
    valid[:, :, -1] = False

    if not bool(valid.any().item()):
        return (
            np.zeros_like(c, dtype='f'),
            np.zeros(c.shape[1:], dtype=bool),
            dict(beta=beta, period=selected.cpu().numpy(), fit=best.cpu().numpy()),
        )

    lim = torch.minimum(torch.ones_like(sx), 0.48 / torch.hypot(sx, sy).clamp_min(1e-8))
    sx = sx * lim
    sy = sy * lim

    pred_np = pred.cpu().numpy()
    r_np = r.cpu().numpy()
    sx_np = sx.cpu().numpy()
    sy_np = sy.cpu().numpy()
    valid_np = valid.cpu().numpy()
    soft_w_np = soft_w.cpu().numpy()

    change, valid_np = sparse_template(pred_np, r_np, sx_np, sy_np, valid_np, 0.88, weights=soft_w_np)

    lab, n = label(binary_dilation(valid_np, structure=np.ones((3, 1, 1), bool)), structure=np.ones((3, 3, 3), bool))
    sizes = np.bincount(lab[valid_np], minlength=n + 1)
    keep = sizes >= 3
    keep[0] = False
    for i in np.flatnonzero(keep):
        cnt = np.sum((lab == i) & valid_np, axis=(1, 2))
        if np.count_nonzero(cnt >= 1) < 2:
            keep[i] = False
    valid_np &= keep[lab]
    return (
        np.where(valid_np[None], change, 0.0).astype('f'),
        valid_np,
        dict(beta=beta, period=selected.cpu().numpy(), fit=best.cpu().numpy()),
    )
