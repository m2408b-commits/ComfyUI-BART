"""RC22/v2 experimental trajectory-based X-RAY controller.
Dual-band scanner (trajectory innovation + temporal HF oscillation) with compact 2-hit
support for small distant faces and early k=2 Turbo guard (for steps <= 10).
"""
import numpy as np
import time
import torch
from scipy.ndimage import convolve, label, uniform_filter1d


def rms(x, axis=None):
    return np.sqrt(np.mean(x*x, axis=axis, dtype=np.float64))


def _hp_time_np(x):
    if x.shape[1] < 3:
        return np.zeros_like(x)
    return x - uniform_filter1d(x, size=3, axis=1, mode='nearest')


def scan(a, b, c, threshold=2.5, local_sensitivity=1.0):
    d = b - a
    e = c - b
    beta = float(np.clip(np.sum(d*e, dtype=np.float64) / max(np.sum(d*d, dtype=np.float64), 1e-8), -.75, .75))
    pred = b + beta * d
    r = c - pred
    rrms = rms(r, axis=(1, 2, 3))
    drms = rms(d, axis=(1, 2, 3))
    scale = np.maximum(rrms, .005)
    loc_traj = rms(r / scale[:, None, None, None], axis=0).astype('f')

    r_hf = _hp_time_np(r)
    scale_hf = np.maximum(rms(r_hf, axis=(1, 2, 3)), .005)
    loc_hf = rms(r_hf / scale_hf[:, None, None, None], axis=0).astype('f')
    loc = np.maximum(loc_traj, 0.85 * loc_hf).astype('f')

    ratio = rms(e, axis=(1, 2, 3)) / np.maximum(drms, .005)
    med = max(np.median(ratio), .005)
    cr = ratio / med

    f = threshold / 2.5
    local_f = f / local_sensitivity
    seed = loc > 3.5 * local_f
    hits = convolve(seed.astype(np.int16), np.ones((1, 3, 3), np.int16), mode='constant')
    strong = seed & (hits >= 2)
    lab, _ = label(loc > 2.0 * local_f, structure=np.ones((3, 3, 3)))
    ids = np.unique(lab[strong])
    ids = ids[ids > 0]
    ml = np.isin(lab, ids)

    ch = cr > 1. + .4 * f
    base = drms * np.median(ratio)
    ma = np.broadcast_to(ml[None], c.shape)
    mc = np.broadcast_to(ch[:, None, None, None], c.shape)
    m = ma | mc
    m[:, 0] = False
    m[:, -1] = False

    ac = np.clip(1 - (base / np.maximum(rrms, 1e-6))**2, 0, .9)
    if not m.any():
        alpha = np.broadcast_to(np.array(0., dtype=base.dtype), c.shape)
    elif np.count_nonzero(m) <= m.size // 4:
        alpha = np.zeros(c.shape, dtype=base.dtype)
        local = m & ~mc
        if local.any():
            bv = np.broadcast_to(base[:, None, None, None], c.shape)[local]
            alpha[local] = np.clip(1 - (bv / np.maximum(np.abs(r[local]), 1e-6))**2, 0, .9)
        channel = m & mc
        if channel.any():
            alpha[channel] = np.broadcast_to(ac[:, None, None, None], c.shape)[channel]
    else:
        alpha = np.clip(1 - (base[:, None, None, None] / np.maximum(np.abs(r), 1e-6))**2, 0, .9)
        alpha = np.where(mc, ac[:, None, None, None], alpha)
        alpha = np.where(m, alpha, 0.)
    return pred, r, m, alpha, ml, ch, loc, cr, beta


def _scan_turbo_k2(b, c, threshold=2.5, local_sensitivity=1.0):
    """Early k=2 Turbo scan (steps <= 10): detects temporal HF oscillation in step innovation e = c - b."""
    e = c - b
    r = _hp_time_np(e)
    pred = c - r
    rrms = rms(r, axis=(1, 2, 3))
    scale = np.maximum(rrms, .005)
    loc = rms(r / scale[:, None, None, None], axis=0).astype('f')
    f = threshold / 2.5
    local_f = f / local_sensitivity
    seed = loc > 3.6 * local_f
    hits = convolve(seed.astype(np.int16), np.ones((1, 3, 3), np.int16), mode='constant')
    strong = seed & (hits >= 2)
    lab, _ = label(loc > 2.2 * local_f, structure=np.ones((3, 3, 3)))
    ids = np.unique(lab[strong])
    ids = ids[ids > 0]
    ml = np.isin(lab, ids)
    m = np.broadcast_to(ml[None], c.shape).copy()
    m[:, 0] = False
    m[:, -1] = False
    alpha = np.where(m, np.clip((loc[None] / max(2.2 * local_f, 1e-4) - 1.0) * 0.35, 0.12, 0.50), 0.0).astype(np.float64)
    ch = np.zeros(c.shape[0], dtype=bool)
    cr = np.ones(c.shape[0], dtype=np.float64)
    return pred, r, m, alpha, ml, ch, loc, cr, 0.0


class RealL05:
    def __init__(self, cap=.12, threshold=2.5, steps=12, local_gain=1.0, local_sensitivity=1.0, microlaser=False, micro_coefficient_limit=6_300_000, stochastic=False):
        if micro_coefficient_limit not in (4_500_000, 6_300_000, 8_000_000):
            raise ValueError("invalid scanner budget")
        self.micro_coefficient_limit = micro_coefficient_limit
        self.microlaser = bool(microlaser)
        self.stochastic = bool(stochastic)
        self.micro_history = []
        self.micro_disabled = False
        self.local_gain = float(local_gain)
        self.local_sensitivity = float(local_sensitivity)
        self.cap = float(cap)
        self.threshold = float(threshold)
        self.steps = steps
        self.step_count = 0
        self.history = []
        self.last_sigma = None
        self.anchor = None
        self.pending = None
        self.live = False
        self.last_actual_rms = 0.0

    @torch.no_grad()
    def step(self, x, enabled=True, known_cut=False, sigma=None):
        self.last_actual_rms = 0.0
        rec = dict(kind='monitor', confidence=0., confirmed=False, actual=0., reason='off', mask=None, dose=None, route='none', voxels=0, overlap=0., trust=0., local_temperature=0., requested_rms=0., drift=0., step_drift=0., raw_kind='innovation')
        if not enabled or self.cap <= 0:
            return x, rec
        if x.ndim != 5 or x.shape[0] != 1 or not x.is_floating_point() or x.shape[2] < 3:
            raise ValueError('L05: expected single video [1,C,T,H,W], T>=3')
        transfer_started = time.perf_counter()
        c = x[0].detach().to(device='cpu', dtype=torch.float32).contiguous().numpy().copy()
        print(f'[BART OPT R23] L05 host_copy_ms={(time.perf_counter()-transfer_started)*1000:.1f} coefficients={c.size}', flush=True)
        if not np.isfinite(c).all():
            raise ValueError('L05: nonfinite input')
        if known_cut or (self.history and self.history[-1].shape != c.shape) or (sigma is not None and self.last_sigma is not None and sigma > self.last_sigma + 1e-5):
            self.history.clear()
            self.anchor = None
            self.pending = None
            self.micro_history = []
            self.step_count = 0
        self.last_sigma = sigma
        self.step_count += 1
        old = self.history
        self.history = (old + [c])[-2:]
        micro_old = self.micro_history
        if self.microlaser and not self.micro_disabled:
            from .microlaser_r22 import history_supported
            if c.size <= self.micro_coefficient_limit or history_supported(c, self.micro_coefficient_limit):
                self.micro_history = (micro_old + [c])[-4:]
            else:
                self.micro_history = []
                if not micro_old and len(old) == 0:
                    print(f'[BART MICROLASER R23] SKIP memory/shape limit coefficients={c.size}', flush=True)
            if c.size > self.micro_coefficient_limit and self.micro_history and not old:
                print(f'[BART MICROLASER R23] WINDOWED coefficients={c.size}; bounded temporal cores, no duplicate correction', flush=True)
        if known_cut:
            rec['reason'] = 'known_cut'
            return x, rec

        turbo_k2 = (len(old) == 1 and int(self.steps) <= 10)
        if len(old) < 2 and not turbo_k2:
            rec['reason'] = 'reference_warmup'
            return x, rec
        if self.anchor is None:
            self.anchor = c.copy()

        phase_started = time.perf_counter()
        if turbo_k2:
            b = old[0]
            pred, r, m, alpha, ml, ch, loc, cr, beta = _scan_turbo_k2(b, c, self.threshold, self.local_sensitivity)
        else:
            a, b = old
            pred, r, m, alpha, ml, ch, loc, cr, beta = scan(a, b, c, self.threshold, self.local_sensitivity)
        scan_ms = (time.perf_counter() - phase_started) * 1000
        phase_started = time.perf_counter()

        persistent = False
        if not turbo_k2:
            z = c - self.anchor
            z = z - np.median(z, axis=(1, 2, 3))[:, None, None, None]
            ez = rms(z, axis=0)
            med = np.median(ez)
            mad = np.median(np.abs(ez - med))
            tau = max(med + 5.2 * 1.4826 * mad, .10 * rms(self.anchor), 1e-6)
            cc, num = label(ez > tau)
            sizes = np.bincount(cc.ravel(), minlength=num + 1)
            ids = np.flatnonzero((sizes >= 4) & (sizes <= cc.size * .25))
            ids = ids[ids != 0]
            pm = np.zeros(c.shape[1:], bool)
            pd = None
            if len(ids) <= 96:
                for i in ids:
                    part = cc == i
                    if part.mean(axis=(1, 2)).max() > .65:
                        continue
                    vals = z[:, part]
                    direction = np.median(vals, axis=1)
                    norm = max(np.linalg.norm(direction), 1e-8)
                    proj = (vals * (direction / norm)[:, None]).sum(0)
                    cos = proj / np.maximum(np.linalg.norm(vals, axis=0), 1e-8)
                    if (cos > .75).mean() < .80:
                        continue
                    select = (cos > .75) & (proj > norm * .40) & (proj < norm * 1.85)
                    idx = np.where(part)
                    idx = tuple(j[select] for j in idx)
                    if len(idx[0]) < 4:
                        continue
                    if pd is None:
                        pd = np.zeros_like(c)
                    pm[idx] = True
                    pd[(slice(None),) + idx] = direction[:, None]
            pm[[0, -1]] = False
            if pd is not None:
                pd[:, [0, -1]] = 0
            prev = self.pending
            self.pending = (pm, pd) if pm.any() else None
            if not m.any() and prev is not None and pm.any():
                pp, dd = prev
                both = pm & pp
                co = (pd * dd).sum(0) / np.maximum(np.linalg.norm(pd, axis=0) * np.linalg.norm(dd, axis=0), 1e-8)
                both &= co >= .85
                if both.sum() >= 4 and both.sum() / max(1, (pm | pp).sum()) >= .55:
                    m = np.broadcast_to(both[None], c.shape).copy()
                    r = pd
                    pred = c - r
                    alpha = np.broadcast_to(np.clip((ez / tau - 1) * .48, .15, .68)[None], c.shape) * m
                    persistent = True

        n = int(m.sum())
        nc = int(ch.sum())
        nv = int(m.any(axis=0).sum())
        base = max(float(rms(c)), 1e-8)
        route_label = ('turbo_k2_hf' if turbo_k2 else ('persistent_local' if persistent else 'dynamic_spiral')) if n else 'none'
        rec.update(kind='candidate' if n else 'no_evidence', raw_kind='trajectory_innovation', route=route_label, scan_voxels=nv, voxels=nv, noise_channels=nc, local_temperature=float(loc.max()), noise_ratio=float(cr.max()), step_drift=float(rms(c - b) / base), drift=float(rms(r) / base), beta=beta)
        persistent_ms = (time.perf_counter() - phase_started) * 1000
        phase_started = time.perf_counter()

        micro_delta = None
        micro_mask = None
        micro_route = 'none'
        if not turbo_k2 and self.microlaser and not self.micro_disabled and not nc and len(micro_old) >= 2:
            try:
                from .microlaser_r22 import propose_windowed
                micro_delta, micro_mask, micro_route = propose_windowed(micro_old, c, m.any(axis=0), self.cap, steps=self.steps, step_index=self.step_count, stochastic=self.stochastic, coefficient_limit=self.micro_coefficient_limit)
            except Exception as exc:
                self.micro_disabled = True
                self.micro_history = []
                print(f'[BART MICROLASER R22] ERROR {type(exc).__name__}: {exc}; R16 fallback for remaining clip', flush=True)
        micro_ms = (time.perf_counter() - phase_started) * 1000
        phase_started = time.perf_counter()
        if self.microlaser and not turbo_k2:
            print(f'[BART MICROLASER R22] SCAN route={micro_route} candidates={int(micro_mask.sum()) if micro_mask is not None else 0} channel_skip={bool(nc)}', flush=True)
        if self.live:
            rec['_live'] = {'detect': loc, 'scan': m.any(axis=0)}
        if not n and micro_delta is None:
            print(f'[BART OPT R24] scan_ms={scan_ms:.1f} history_ms={persistent_ms:.1f} micro_ms={micro_ms:.1f} verify_and_maps_ms=0.0', flush=True)
            rec['reason'] = 'scan_empty'
            return x, rec

        cap = (0.5 * self.cap) if turbo_k2 else self.cap
        if self.local_gain > 1.0 and not nc and not turbo_k2:
            cap = min(.25, self.cap * self.local_gain)
            alpha = np.minimum(alpha * self.local_gain, .9)
        if n <= m.size // 4:
            delta = np.zeros_like(c, dtype=np.float32)
            delta[m] = (-alpha[m] * r[m]).astype(np.float32)
        else:
            delta = np.where(m, -alpha * r, 0.).astype(np.float32)
        requested = float(rms(delta) / base)
        if requested <= 1e-9 and micro_delta is None:
            rec['reason'] = 'dose_zero'
            return x, rec
        delta *= min(1., cap / max(requested, 1e-30)) * .99999

        variants = []
        if micro_delta is not None:
            mm = np.broadcast_to(micro_mask[None], c.shape)
            if not np.any(mm & m):
                budget = np.sqrt(max(0., (cap * base * .99999)**2 - float(rms(delta))**2))
                md = np.where(mm, micro_delta, 0.).astype('f')
                md *= min(1., budget / max(float(rms(md)), 1e-30))
                if float(rms(md)) > 1e-9:
                    union = m | mm
                    combined = delta + md
                    ma = np.clip(np.abs(md) / np.maximum(np.abs(r), 1e-8), 0., 1.)
                    variants.append((combined, union, np.where(mm, ma, alpha * min(1., cap / max(requested, 1e-30)) * .99999), True))
        if n and requested > 1e-9:
            variants.append((delta, m, alpha * min(1., cap / requested) * .99999, False))

        def hf(z):
            return float(rms(np.diff(z, axis=-1)))
        h0 = max(hf(c), 1e-8)

        for change, support, dose_alpha, is_micro in variants:
            q0 = float(rms(r[support]))
            rec['quality_before'] = q0
            rec['requested_rms'] = float(rms(change) / base) if is_micro else requested
            for factor in (1., .5, .25):
                yy = np.where(support, c + factor * change, c).astype('f')
                yt = torch.from_numpy(yy).to(dtype=x.dtype)
                yf = yt.float().numpy()
                actual = float(rms(yf - c) / base)
                q1 = float(rms((yf - pred)[support]))
                hr = hf(yf) / h0
                rec.update(quality_after=q1, candidate_rms=actual, hf_ratio=hr)
                if not (np.isfinite(yf).all() and np.all((yf == c) | support) and np.array_equal(yf[:, [0, -1]], c[:, [0, -1]]) and 0 < actual <= cap + 1e-6 and q1 <= q0 * .995 and .80 <= hr <= 1.20):
                    continue
                if is_micro:
                    mr = r[:, micro_mask]
                    mq = (yf - pred)[:, micro_mask]
                    if float(rms(mq)) > float(rms(mr)) * .995:
                        continue
                mt = torch.from_numpy(support[None]).to(x.device)
                y = torch.where(mt, yt[None].to(x.device), x)
                if is_micro:
                    dose_np = (dose_alpha * factor).max(axis=0, keepdims=True)[None].astype('f')
                else:
                    dose_np = (alpha * factor * min(1., cap / requested) * .99999).max(axis=0, keepdims=True)[None].astype('f')
                dose = torch.from_numpy(dose_np).to(x.device)
                self.last_actual_rms = float(actual)
                rec.update(reason='accepted', actual=actual, dose=dose, mask=mt, confirmed=True, kind='channel_and_local' if nc and ml.any() else ('channel' if nc else 'local'))
                if is_micro:
                    rec.update(route='dynamic_spiral+micro_' + micro_route, voxels=int(support.any(axis=0).sum()), scan_voxels=int(support.any(axis=0).sum()))
                    print(f'[BART MICROLASER R22] ACCEPTED route={micro_route} voxels={int(micro_mask.sum())} factor={factor} total_RMS={actual:.6f}', flush=True)
                if self.live:
                    try:
                        from .xray_live import accepted_maps
                        rec['_live'].update(accepted_maps(c, pred, yf, support, dose_alpha if is_micro else alpha, factor if is_micro else factor * min(1., cap / requested) * .99999))
                    except Exception:
                        pass
                print(f'[BART OPT R24] scan_ms={scan_ms:.1f} history_ms={persistent_ms:.1f} micro_ms={micro_ms:.1f} verify_and_maps_ms={(time.perf_counter()-phase_started)*1000:.1f}', flush=True)
                return y, rec

        if micro_delta is not None:
            print('[BART MICROLASER R22] VETO combined dose; baseline retained if valid', flush=True)
        print(f'[BART OPT R24] scan_ms={scan_ms:.1f} history_ms={persistent_ms:.1f} micro_ms={micro_ms:.1f} verify_and_maps_ms={(time.perf_counter()-phase_started)*1000:.1f}', flush=True)
        rec['reason'] = 'verify_veto'
        return x, rec
