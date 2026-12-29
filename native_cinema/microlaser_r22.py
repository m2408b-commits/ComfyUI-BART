"""R22/R23 v3 adaptive mathematics with step-aware Turbo/Standard routing, compact full-latent scan,
best-route selection, and soft-gated scalpel.
- Automatically adapts to step count (e.g. 8-step Turbo vs 20/25-step standard) and stochastic samplers (LCM/SDE).
- Skips final 2 steps so fine facial/texture details resolve cleanly without trajectory-extrapolation blur.
- On Turbo (steps <= 10), skips 'memory' route (coarse noise history) and uses tighter bounded dose.
"""
import numpy as np
from .microlaser_fast import inspect, rms
from .harmonic_fast import inspect as harmonic


def _adaptive_policy(cap, steps=12, step_index=None, stochastic=False):
    steps_i = max(1, int(steps or 12))
    is_turbo = steps_i <= 10
    if step_index is not None:
        si = int(step_index)
        if si < 3 or si > steps_i - 2:
            return 0.0, False, 'step_window_skip'
        if is_turbo:
            key_steps = (4, 6) if steps_i >= 8 else (4,)
            if si not in key_steps:
                return 0.0, False, 'step_cadence_skip'
        else:
            if si % 2 != 0:
                return 0.0, False, 'step_cadence_skip'
    if is_turbo:
        eff_cap = min(0.025 if stochastic else 0.035, float(cap))
        use_memory = False
    else:
        eff_cap = min(0.045 if stochastic else 0.065, float(cap))
        if step_index is not None and int(step_index) == steps_i - 2:
            eff_cap *= 0.5
        use_memory = (step_index is None or int(step_index) >= 5)
    return eff_cap, use_memory, None


def propose(history, current, blocked, cap, *, steps=12, step_index=None, stochastic=False, coefficient_limit=6_300_000):
    blank = np.zeros(current.shape[1:], bool)
    eff_cap, use_memory, skip_reason = _adaptive_policy(cap, steps=steps, step_index=step_index, stochastic=stochastic)
    if skip_reason:
        return None, blank, skip_reason
    if len(history) < 2 or current.shape[1] < 7 or min(current.shape[2:]) < 5 or current.size > coefficient_limit or eff_cap <= 0:
        return None, blank, 'unsupported_shape'
    roi = ~np.asarray(blocked, bool)
    if not roi.any():
        return None, blank, 'already_covered'
    routes = [('recent', history[-2], history[-1], inspect)]
    if use_memory and len(history) >= 4:
        routes.append(('memory', history[-4], history[-3], inspect))
    routes.append(('harmonic', history[-2], history[-1], harmonic))
    bound = None
    hf_base = None
    best_candidate = None
    best_gain_e = 0.0
    for name, a, b, fn in routes:
        delta, mask, rec = fn(a, b, current, roi=roi)
        if not mask.any():
            continue
        if bound is None:
            bound = eff_cap * rms(current)
        delta = delta * min(1., bound / max(rms(delta), 1e-10)) * .99999
        pred = b + rec['beta'] * (b - a)
        q0 = rms((current - pred)[:, mask])
        for factor in (1., .5, .25):
            d = (delta * factor).astype('f')
            out = np.where(mask[None], current + d, current).astype(current.dtype)
            if not np.isfinite(out).all():
                continue
            q1 = rms((out - pred)[:, mask])
            if not q1 < q0 * .995:
                continue
            if hf_base is None:
                hf_base = [max(rms(np.diff(current, axis=ax)), 1e-10) for ax in (2, 3)]
            hf = [rms(np.diff(out, axis=ax)) / base for ax, base in zip((2, 3), hf_base)]
            if all(.92 <= v <= 1.08 for v in hf) and rms(out - current) <= bound + 1e-7 and np.all((out == current) | mask[None]) and np.array_equal(out[:, [0, -1]], current[:, [0, -1]]):
                gain_e = max(0.0, (q0 * q0 - q1 * q1) * float(mask.sum()))
                if gain_e > best_gain_e:
                    best_gain_e = gain_e
                    best_candidate = (d, mask, name)
                break
    if best_candidate is not None:
        return best_candidate
    return None, blank, 'none'


MAX_COEFFICIENTS = 6_300_000
HISTORY_MAX_BYTES = 512 * 1024 * 1024
HALO = 8


def history_supported(current, coefficient_limit=MAX_COEFFICIENTS):
    return current.nbytes * 4 <= HISTORY_MAX_BYTES and current.shape[0] * current.shape[2] * current.shape[3] * (2 * HALO + 7) <= coefficient_limit


def propose_windowed(history, current, blocked, cap, *, steps=12, step_index=None, stochastic=False, coefficient_limit=MAX_COEFFICIENTS):
    blank = np.zeros(current.shape[1:], bool)
    eff_cap, _, skip_reason = _adaptive_policy(cap, steps=steps, step_index=step_index, stochastic=stochastic)
    if skip_reason:
        return None, blank, skip_reason
    if current.size <= coefficient_limit:
        return propose(history, current, blocked, cap, steps=steps, step_index=step_index, stochastic=stochastic, coefficient_limit=coefficient_limit)
    if not history_supported(current, coefficient_limit) or len(history) < 2 or current.ndim != 4:
        return None, blank, 'long_memory_limit'
    C, T, H, W = current.shape
    max_tokens = coefficient_limit // (C * H * W)
    core = max_tokens - 2 * HALO
    if core < 7:
        return None, blank, 'long_spatial_limit'
    blocked = np.asarray(blocked, bool)
    if blocked.shape != blank.shape:
        raise ValueError('blocked shape')
    delta = np.zeros_like(current, dtype='f')
    mask = blank.copy()
    routes = []
    for start in range(0, T, core):
        end = min(T, start + core)
        lo = max(0, start - HALO)
        hi = min(T, end + HALO)
        block = blocked[lo:hi].copy()
        block[:start - lo] = True
        block[end - lo:] = True
        d, m, route = propose([v[:, lo:hi] for v in history], current[:, lo:hi], block, cap, steps=steps, step_index=step_index, stochastic=stochastic, coefficient_limit=coefficient_limit)
        if d is None or not m.any():
            continue
        first = start - lo
        last = end - lo
        assert not m[:first].any() and not m[last:].any()
        assert not np.any(mask[start:end] & m[first:last])
        delta[:, start:end] = d[:, first:last]
        mask[start:end] = m[first:last]
        routes.append(route)
    if not mask.any():
        return None, mask, 'long_none'
    limit = eff_cap * rms(current)
    delta *= min(1., limit / max(rms(delta), 1e-10)) * .99999
    assert not mask[[0, -1]].any() and not np.any(mask & blocked)
    return delta, mask, 'long_' + str(len(routes)) + '_' + ('mixed' if len(set(routes)) > 1 else routes[0])
