"""BART Fast VAE Decode v3.5 — BART-SPCD v3.5 (H3-Native CAPU + 5-Frame Lucas-Kanade Pyramid MC Anti-Shimmer LDST)
Vlastní matematický engine pro rychlé a stabilní dekódování MiniMax H3 (5D video)
i standardních 2D obrazových latentů v ComfyUI-BART.

Klíčové novinky ve v3.5:
1. 5SNÍMKOVÉ ČASOVÉ OKNO (t-2, t-1, t, t+1, t+2) PROTI POMALÉMU DÝCHÁNÍ / MIKROVLNĚNÍ:
   - Rozšiřuje časový kontext z 3 na 5 snímků (pad_l=2, pad_r=2 s ochranou pro okraje i krátké dávky).
   - Pro t-1 a t+1 běží plná pyramida + Lucas-Kanade (`_mc_align_pyramid_lk`).
   - Pro t-2 a t+2 se zřetězí už spočítaný tok (2x odhad + 1 rychlý LK krok) — žádná druhá
     pyramida, minimální dopad na rychlost.
   - 5snimkový časový medián `d_med5 = median(d_{t-2}^{mc}, d_{t-1}^{mc}, d_t, d_{t+1}^{mc}, d_{t+2}^{mc})`
     chytá i pomalejší 2-3snimkové dýchání/pulsování malých obličejů v pozadí, zatímco na
     stabilních a plynule se pohybujících detailech je `d_t - d_med5 == 0` (nulový zásah).
2. ZACHOVÁNO Z v3.4:
   - Nulový posun na dokonale nehybných pixelech (Lucas-Kanade I_t == 0 => dx=dy=0).
   - Přísná kontrola H3 mřížky `17k` / `17k + 5` v CAPU i po fallbacku (odmítá 148 != 124).
   - Parita s R63 a diagnostikou (`BARTLDSTEnhance` pro běh po R63).
"""
from __future__ import annotations

import contextlib
import math
import time
import torch
import torch.nn.functional as F


def _sdpa_context():
    """Bezpečný kontext pro PyTorch 2.x SDPA (Flash + MemEfficient + Math fallback)."""
    if not torch.cuda.is_available():
        return contextlib.nullcontext()
    if hasattr(torch.nn, "attention") and hasattr(torch.nn.attention, "sdpa_kernel"):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
        return sdpa_kernel(backends)
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "sdp_kernel"):
        return torch.backends.cuda.sdp_kernel(
            enable_flash=True,
            enable_math=True,
            enable_mem_efficient=True,
        )
    return contextlib.nullcontext()


def _extract_video_latent(raw_samples):
    """Bezpečně vytáhne 5D video tenzor bez mutace H3 NestedTensoru ani audio stopy."""
    if getattr(raw_samples, "is_nested", False):
        parts = getattr(raw_samples, "tensors", None)
        if parts is None and hasattr(raw_samples, "unbind"):
            parts = raw_samples.unbind()
        if parts and len(parts) >= 1 and isinstance(parts[0], torch.Tensor):
            return parts[0], True
    return raw_samples, False


def _normalize_decoded_nhwc(img: torch.Tensor) -> torch.Tensor:
    """Sjednotí výstup VAE na 4D [T, H, W, C]."""
    if img.ndim == 5 and img.shape[0] == 1:
        img = img[0]
    elif img.ndim == 5:
        img = img.reshape(-1, img.shape[2], img.shape[3], img.shape[4])
    return img


def _raised_cosine_weights(length: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Vyvýšené kosinové (Hannovo) okno s přesným rozkladem jedničky: w(n) + w(L-1-n) == 1."""
    if length <= 1:
        return torch.tensor([0.5], device=device, dtype=dtype).view(-1, 1, 1, 1)
    idx = torch.arange(length, device=device, dtype=torch.float32)
    w = 0.5 * (1.0 - torch.cos(math.pi * (idx + 0.5) / float(length)))
    return w.to(dtype).view(-1, 1, 1, 1)


def _expected_h3_frames(t_lat: int) -> int | None:
    """Přesný počet pixelových snímků pro nativní H3 mřížku (5k -> 17k, 5k+2 -> 17k+5)."""
    k, rem = divmod(int(t_lat), 5)
    if rem == 0:
        return k * 17
    if rem == 2:
        return k * 17 + 5
    return None


def _validate_h3_length(out: torch.Tensor, video_latent: torch.Tensor, context: str) -> torch.Tensor:
    """Přísná kontrola délky výstupu pro 5D H3 video latent (v CAPU i po fallbacku)."""
    if (
        isinstance(video_latent, torch.Tensor)
        and video_latent.ndim == 5
        and int(video_latent.shape[1]) == 24
    ):
        t_lat = int(video_latent.shape[2])
        exp_total = _expected_h3_frames(t_lat)
        if exp_total is not None and int(out.shape[0]) != exp_total:
            raise RuntimeError(
                f"BARTFastVAEDecode ({context}): neplatná délka dekódovaného videa "
                f"{int(out.shape[0])} != očekávaných {exp_total} pro T_lat={t_lat}."
            )
    return out


def _decode_single_pass(vae, latent_tensor: torch.Tensor, validate_h3: bool = False) -> torch.Tensor:
    use_cuda = torch.cuda.is_available()
    target_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16
    amp_ctx = torch.amp.autocast("cuda", dtype=target_dtype) if use_cuda else contextlib.nullcontext()
    with amp_ctx, _sdpa_context():
        out = vae.decode(latent_tensor)
    out = _normalize_decoded_nhwc(out)
    if validate_h3:
        _validate_h3_length(out, latent_tensor, "single_pass")
    return out


def _capu_temporal_decode(
    vae,
    video_latent: torch.Tensor,
    window_latents: int,
    overlap_latents: int,
) -> tuple[torch.Tensor, str]:
    """H3-Native CAPU: časové oknování zarovnané na nativní 5-latent / 17-frame mřížku H3
    s přísnou kontrolou délky každého okna, složeného videa i náhradního průchodu.
    """
    if video_latent.ndim != 5 or video_latent.shape[0] != 1:
        return _decode_single_pass(vae, video_latent), "single_pass_non5d"

    t_lat = int(video_latent.shape[2])
    if window_latents <= 0 or t_lat <= window_latents:
        return _decode_single_pass(vae, video_latent, validate_h3=True), f"single_pass(T_lat={t_lat})"

    is_h3_channels = int(video_latent.shape[1]) == 24
    if is_h3_channels:
        win = max(10, (int(window_latents) // 5) * 5)
        ov = max(5, min((max(5, int(overlap_latents)) // 5) * 5, win // 2))
        if ov % 5 != 0:
            ov = max(5, (ov // 5) * 5)
    else:
        win = max(8, int(window_latents))
        ov = max(2, min(int(overlap_latents), win // 2))

    if t_lat <= win:
        return _decode_single_pass(vae, video_latent, validate_h3=True), f"single_pass_aligned(T_lat={t_lat})"

    step = max(5 if is_h3_channels else 1, win - ov)

    spans = []
    s = 0
    while s < t_lat:
        e = min(t_lat, s + win)
        spans.append((s, e))
        if e >= t_lat:
            break
        s += step

    if len(spans) >= 2 and (spans[-1][1] - spans[-1][0]) <= ov + 2:
        prev_s, _ = spans[-2]
        spans[-2] = (prev_s, t_lat)
        spans.pop()

    if len(spans) <= 1:
        return _decode_single_pass(vae, video_latent, validate_h3=True), f"single_pass_merged(T_lat={t_lat})"

    s0, e0 = spans[0]
    first_chunk = _decode_single_pass(vae, video_latent[:, :, s0:e0, :, :]).detach().cpu()
    n0 = int(first_chunk.shape[0])
    l0 = e0 - s0

    grid_mode = None
    r_num = 0

    if l0 % 5 == 0 and n0 == (l0 // 5) * 17:
        grid_mode = "H3_17_5"
    elif not is_h3_channels and l0 > 1 and (n0 - 1) % (l0 - 1) == 0:
        grid_mode = "CAUSAL_INT"
        r_num = (n0 - 1) // (l0 - 1)
    elif not is_h3_channels and n0 % l0 == 0:
        grid_mode = "LINEAR_INT"
        r_num = n0 // l0
    else:
        return _decode_single_pass(vae, video_latent, validate_h3=True), f"fallback_ratio(n0={n0},l0={l0})"

    assembled = [first_chunk]
    prev_end_lat = e0

    for (sk, ek) in spans[1:]:
        chunk = _decode_single_pass(vae, video_latent[:, :, sk:ek, :, :]).detach().cpu()
        nk = int(chunk.shape[0])
        lk = ek - sk
        ov_lat = prev_end_lat - sk

        if grid_mode == "H3_17_5":
            exp_nk = _expected_h3_frames(lk)
            if exp_nk is not None and nk != exp_nk:
                return _decode_single_pass(vae, video_latent, validate_h3=True), f"fallback_win_len({nk}!={exp_nk})"
            if ov_lat % 5 != 0:
                return _decode_single_pass(vae, video_latent, validate_h3=True), f"fallback_h3_ov(ov_lat={ov_lat})"
            ov_pix = (ov_lat // 5) * 17
            trim_pix = min(ov_pix // 2, 5)
        elif grid_mode == "CAUSAL_INT":
            exp_nk = 1 + r_num * (lk - 1)
            if nk != exp_nk:
                return _decode_single_pass(vae, video_latent, validate_h3=True), f"fallback_win_len({nk}!={exp_nk})"
            ov_pix = 1 + r_num * (ov_lat - 1)
            trim_pix = min(ov_pix // 2, max(1, r_num))
        else:
            exp_nk = r_num * lk
            if nk != exp_nk:
                return _decode_single_pass(vae, video_latent, validate_h3=True), f"fallback_win_len({nk}!={exp_nk})"
            ov_pix = r_num * ov_lat
            trim_pix = min(ov_pix // 2, max(1, r_num // 2))

        if ov_pix <= 0 or ov_pix >= nk:
            return _decode_single_pass(vae, video_latent, validate_h3=True), f"fallback_overlap(ov_pix={ov_pix},nk={nk})"

        blend_len = ov_pix - trim_pix
        if blend_len > 0:
            w = _raised_cosine_weights(blend_len, device=torch.device("cpu"), dtype=torch.float32)
            prev_tail = assembled[-1][-blend_len:].to(torch.float32)
            curr_head = chunk[trim_pix:ov_pix].to(torch.float32)
            blended = (prev_tail * (1.0 - w) + curr_head * w).to(assembled[-1].dtype)
            assembled[-1] = torch.cat([assembled[-1][:-blend_len], blended], dim=0)

        if nk > ov_pix:
            assembled.append(chunk[ov_pix:])
        prev_end_lat = ek

    out = torch.cat(assembled, dim=0)

    if grid_mode == "H3_17_5":
        exp_total = _expected_h3_frames(t_lat)
    elif grid_mode == "CAUSAL_INT":
        exp_total = 1 + r_num * (t_lat - 1)
    else:
        exp_total = r_num * t_lat

    if exp_total is not None and int(out.shape[0]) != exp_total:
        return _decode_single_pass(vae, video_latent, validate_h3=True), f"fallback_total_len({out.shape[0]}!={exp_total})"

    _validate_h3_length(out, video_latent, f"CAPU_{grid_mode}")
    return out, f"CAPU_{grid_mode}(windows={len(spans)},ov_lat={ov},T_pix={out.shape[0]})"


def _warp_with_flow(src: torch.Tensor, flow_x: torch.Tensor, flow_y: torch.Tensor) -> torch.Tensor:
    """Bilineární warp tenzoru [N, C, H, W] podle posunu (flow_x, flow_y) v pixelech."""
    n, _, h, w = src.shape
    device = src.device
    dtype = src.dtype

    yy = torch.arange(h, device=device, dtype=dtype).view(1, h, 1).expand(n, h, w)
    xx = torch.arange(w, device=device, dtype=dtype).view(1, 1, w).expand(n, h, w)

    gx = 2.0 * (xx + flow_x.squeeze(1)) / max(w - 1, 1) - 1.0
    gy = 2.0 * (yy + flow_y.squeeze(1)) / max(h - 1, 1) - 1.0
    grid = torch.stack([gx, gy], dim=-1)
    return F.grid_sample(src, grid, mode="bilinear", padding_mode="border", align_corners=True)


def _patch_sad3(diff_abs: torch.Tensor) -> torch.Tensor:
    """3x3 patch SAD (eliminuje aperturový problém jednotlivých pixelů)."""
    return F.avg_pool2d(F.pad(diff_abs, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)


def _search_flow_level(
    ref: torch.Tensor,
    nbr: torch.Tensor,
    radius: int,
    zero_bias: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vektorizované blokové hledání posunu v okně [-radius, +radius] s 3x3 patch SAD."""
    n, _, h, w = ref.shape
    pad = radius
    nbr_pad = F.pad(nbr, (pad, pad, pad, pad), mode="replicate")

    best_sad = _patch_sad3((ref - nbr).abs())
    best_fx = torch.zeros((n, 1, h, w), device=ref.device, dtype=ref.dtype)
    best_fy = torch.zeros((n, 1, h, w), device=ref.device, dtype=ref.dtype)

    for dy in range(-radius, radius + 1):
        y0 = pad + dy
        y1 = y0 + h
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            x0 = pad + dx
            x1 = x0 + w
            cand = nbr_pad[:, :, y0:y1, x0:x1]
            sad = _patch_sad3((ref - cand).abs()) + zero_bias
            better = sad < best_sad
            best_sad = torch.where(better, sad, best_sad)
            best_fx = torch.where(better, torch.full_like(best_fx, float(dx)), best_fx)
            best_fy = torch.where(better, torch.full_like(best_fy, float(dy)), best_fy)

    return best_fx, best_fy


def _precompute_lk_tensor(ref_g: torch.Tensor, reg: float = 1e-6):
    """Předpočítá prostorové gradienty (I_x, I_y) a 2x2 strukturový tenzor (S_xx, S_yy, S_xy, inv_det)
    jednou pro celou dávku — sdílí se pro všech 4 sousedy (t-2, t-1, t+1, t+2).
    """
    g_pad = F.pad(ref_g, (1, 1, 1, 1), mode="replicate")
    ix = 0.5 * (g_pad[:, :, 1:-1, 2:] - g_pad[:, :, 1:-1, :-2])
    iy = 0.5 * (g_pad[:, :, 2:, 1:-1] - g_pad[:, :, :-2, 1:-1])

    sxx = F.avg_pool2d(F.pad(ix * ix, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1) + reg
    syy = F.avg_pool2d(F.pad(iy * iy, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1) + reg
    sxy = F.avg_pool2d(F.pad(ix * iy, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)
    det = (sxx * syy - sxy * sxy).clamp_min(1e-8)
    inv_det = 1.0 / det
    return ix, iy, sxx, syy, sxy, inv_det


def _lk_step(
    ref_g: torch.Tensor,
    warped_g: torch.Tensor,
    lk_cache,
    max_step: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Jeden rychlý Lucas-Kanade krok v plném rozlišení.
    Pro dokonale nehybný pixel je I_t == 0 => (dx, dy) == (0, 0) přesně!
    """
    ix, iy, sxx, syy, sxy, inv_det = lk_cache
    it = warped_g - ref_g
    bx = -F.avg_pool2d(F.pad(ix * it, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)
    by = -F.avg_pool2d(F.pad(iy * it, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)
    dx = ((syy * bx - sxy * by) * inv_det).clamp(-max_step, max_step)
    dy = ((sxx * by - sxy * bx) * inv_det).clamp(-max_step, max_step)
    return dx, dy


def _mc_align_pyramid_lk(
    ref_g: torch.Tensor,
    nbr_g: torch.Tensor,
    nbr_d: torch.Tensor,
    lk_cache=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pyramidální (coarse-to-fine) kompenzace pohybu s gradientním Lucas-Kanade dotažením.
    Vrací (warped_d, err, fx_final, fy_final) pro další zřetězení na t-2 / t+2.
    """
    _, _, h, w = ref_g.shape
    if lk_cache is None:
        lk_cache = _precompute_lk_tensor(ref_g)

    if h < 16 or w < 16:
        dx, dy = _lk_step(ref_g, nbr_g, lk_cache, max_step=1.5)
        warped_g = _warp_with_flow(nbr_g, dx, dy)
        warped_d = _warp_with_flow(nbr_d, dx, dy)
        err = (ref_g - warped_g).abs()
        return warped_d, err, dx, dy

    h2, w2 = max(4, h // 2), max(4, w // 2)
    h4, w4 = max(4, h // 4), max(4, w // 4)

    ref_2 = F.interpolate(ref_g, size=(h2, w2), mode="area")
    nbr_2 = F.interpolate(nbr_g, size=(h2, w2), mode="area")
    ref_4 = F.interpolate(ref_2, size=(h4, w4), mode="area")
    nbr_4 = F.interpolate(nbr_2, size=(h4, w4), mode="area")

    fx4, fy4 = _search_flow_level(ref_4, nbr_4, radius=3, zero_bias=0.0020)

    fx2 = F.interpolate(fx4, size=(h2, w2), mode="bilinear", align_corners=False) * (float(w2) / float(w4))
    fy2 = F.interpolate(fy4, size=(h2, w2), mode="bilinear", align_corners=False) * (float(h2) / float(h4))

    nbr_2_w = _warp_with_flow(nbr_2, fx2, fy2)
    dfx2, dfy2 = _search_flow_level(ref_2, nbr_2_w, radius=1, zero_bias=0.0015)
    fx2 = fx2 + dfx2
    fy2 = fy2 + dfy2

    fx1 = F.interpolate(fx2, size=(h, w), mode="bilinear", align_corners=False) * (float(w) / float(w2))
    fy1 = F.interpolate(fy2, size=(h, w), mode="bilinear", align_corners=False) * (float(h) / float(h2))

    nbr_g_w = _warp_with_flow(nbr_g, fx1, fy1)
    dx1, dy1 = _lk_step(ref_g, nbr_g_w, lk_cache, max_step=1.5)
    fx1 = fx1 + dx1
    fy1 = fy1 + dy1

    nbr_g_w2 = _warp_with_flow(nbr_g, fx1, fy1)
    dx2, dy2 = _lk_step(ref_g, nbr_g_w2, lk_cache, max_step=0.75)
    fx_final = fx1 + dx2
    fy_final = fy1 + dy2

    warped_d = _warp_with_flow(nbr_d, fx_final, fy_final)
    err = (ref_g - nbr_g_w2).abs()
    return warped_d, err, fx_final, fy_final


def _mc_chain_step2(
    ref_g: torch.Tensor,
    nbr2_g: torch.Tensor,
    nbr2_d: torch.Tensor,
    fx_step1: torch.Tensor,
    fy_step1: torch.Tensor,
    lk_cache,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rychlé zarovnání vzdálenějšího souseda (t-2 nebo t+2) zřetězením toku z t-1/t+1:
    použije 2*flow_1 jako startovní odhad + 1 rychlý LK krok (bez druhé pyramidy).
    """
    fx2_init = fx_step1 * 2.0
    fy2_init = fy_step1 * 2.0
    nbr2_g_w = _warp_with_flow(nbr2_g, fx2_init, fy2_init)
    dx, dy = _lk_step(ref_g, nbr2_g_w, lk_cache, max_step=1.5)
    fx_final = fx2_init + dx
    fy_final = fy2_init + dy
    warped_d = _warp_with_flow(nbr2_d, fx_final, fy_final)
    err = (ref_g - nbr2_g_w).abs()
    return warped_d, err


def _stabilize_moving_details(delta, applied, g, detail, mid, back_x, back_y,
                              next_x, next_y, offset, suppression):
    """Residual correction only for a local extremum on a verified motion path.

    Use opposite flows from the neighbouring time indices for a return test.
    Sample both sides at equal distances about the current frame to distinguish
    alternating displacement from constant translation. Never resample output RGB.
    """
    first = max(1, offset)
    stop = min(g.shape[0] - 1, offset + delta.shape[0])
    h, w = g.shape[-2:]
    if stop <= first or min(h, w) < 16:
        return
    # Keep temporary tensors local to a small subset of the existing LDST batch.
    step = max(1, min(4, 1_600_000 // (h * w)))
    x = torch.arange(w, device=g.device, dtype=g.dtype).view(1, 1, 1, w)
    y = torch.arange(h, device=g.device, dtype=g.dtype).view(1, 1, h, 1)
    # Coarse raw-frame check independent of optical flow. Matching an
    # unrelated texture across a cut can still yield low local residuals.
    thumbnail = g[:, :, ::4, ::4] + detail[:, :, ::4, ::4]
    linked = (thumbnail[1:] - thumbnail[:-1]).abs().mean((2, 3), keepdim=True) < .11
    for begin in range(first, stop, step):
        end = min(begin + step, stop)
        now = slice(begin, end)
        dst = slice(begin - offset, end - offset)
        ax, ay = back_x[now], back_y[now]
        bx, by = next_x[now], next_y[now]
        vx, vy = (bx - ax) * .5, (by - ay) * .5
        # Reject out-of-bound sampling and large scene changes.
        valid = (x >= vx.abs() + 2) & (x <= w - 3 - vx.abs())
        valid &= (y >= vy.abs() + 2) & (y <= h - 3 - vy.abs())
        span = F.max_pool2d(g[now], 5, 1, 2) + F.max_pool2d(-g[now], 5, 1, 2)
        contour = F.max_pool2d(((span - .199) / .041).clamp(0, 1), 3, 1, 1)
        accel2 = (ax + bx).square() + (ay + by).square()
        trust = ((25.0 - accel2) / 18.0).clamp(0, 1) * valid

        def sample(neighbour, rx, ry, dx, dy):
            data = torch.cat((g[neighbour], detail[neighbour], mid[neighbour],
                              rx[neighbour], ry[neighbour]), dim=1)
            aligned = _warp_with_flow(data, dx, dy)
            gl, hi, band, ux, uy = aligned.split(1, dim=1)
            err2 = (dx + ux).square() + (dy + uy).square()
            return gl, hi, band, err2

        left = sample(slice(begin - 1, end - 1), next_x, next_y, -vx, -vy)
        right = sample(slice(begin + 1, end + 1), back_x, back_y, vx, vy)
        cycle2 = torch.maximum(left[3], right[3])
        mismatch = (left[0] - right[0]).abs()
        distance = (.5 * (left[0] + right[0]) - g[now]).abs()
        # Detect a scene boundary without a GPU to host synchronisation.
        scene = (mismatch > .1).to(g.dtype).mean((2, 3), keepdim=True)
        flash = (distance > .13).to(g.dtype).mean((2, 3), keepdim=True)
        continuous = (scene < .32) & (flash < .32)
        continuous &= linked[begin - 1:end - 1] & linked[begin:end]
        trust *= continuous
        trust *= ((12.25 - cycle2) / 10.56).clamp(0, 1)
        trust *= ((.085 - mismatch) / .061).clamp(0, 1)
        trust *= ((.118 - distance) / .060).clamp(0, 1)
        trust *= 1.0 - contour

        def extremum(a, z, b):
            # Zero if z lies between its two observations. A monotone motion
            # or a brightness ramp is not considered temporal oscillation.
            return torch.minimum(a, b).sub(z).clamp_min(0) + torch.maximum(a, b).sub(z).clamp_max(0)

        hi = extremum(left[1], detail[now], right[1])
        band = extremum(left[2], mid[now], right[2])
        # Follow a subpixel edge only if both neighbour samples agree and
        # the correction has local structure. Uniform exposure pulses are excluded.
        shift = extremum(left[0], g[now], right[0])
        evidence = ((span - .008) / .024).clamp(0, 1)
        coherence = ((shift.abs() - .5 * mismatch) / .006).clamp(0, 1)
        correction = band + (shift - band) * (.8 * evidence * coherence)
        demand = (1.07 * hi + correction) * min(.58, float(suppression))
        direction = demand.sign()
        # Deduct the dose already applied by LDST, with a separate veto if
        # the two estimators disagree about the sign.
        # Do not let clarity amplify verified flicker. Limit this offset to
        # the size of the new estimate, including at a low suppression setting.
        sharpen = delta[dst] - applied[dst]
        surplus = torch.minimum((-direction * sharpen).clamp(0, .008), demand.abs())
        extra = (demand.abs() + surplus - (direction * applied[dst]).clamp_min(0) - .00020).clamp(0, .018)
        trust *= (demand * applied[dst] >= -1e-6)
        delta_detail = trust * direction * extra

        # A bright edge moving past a different layer needs a longer check.
        # Only trust a repeating peak if the centre is closer to its second
        # neighbours than its immediate neighbours. Blend the two estimates.
        ids = torch.arange(begin, end, device=g.device)
        interior = ((ids >= 2) & (ids + 2 < g.shape[0])).view(-1, 1, 1, 1)
        interior &= linked.index_select(0, (ids - 2).clamp_min(0))
        interior &= linked.index_select(0, (ids + 1).clamp_max(linked.shape[0] - 1))
        interior = interior & (x >= 2 * vx.abs() + 2) & (x <= w - 3 - 2 * vx.abs())
        interior &= (y >= 2 * vy.abs() + 2) & (y <= h - 3 - 2 * vy.abs())
        early = _warp_with_flow(g.index_select(0, (ids - 2).clamp_min(0)), -2 * vx, -2 * vy)
        late = _warp_with_flow(g.index_select(0, (ids + 2).clamp_max(g.shape[0] - 1)), 2 * vx, 2 * vy)
        repeat = torch.maximum((early - g[now]).abs(), (late - g[now]).abs())
        amplitude = shift.abs()
        # During a smooth turn the outer samples keep moving away from
        # the centre in the same direction. Avoid flattening that acceleration.
        outer = extremum(early, g[now], late)
        turn = ((outer.abs() - amplitude - .003) / .012).clamp(0, 1)
        turn *= (outer * shift > 0) & interior
        # A three-frame match alone is insufficient on a moving edge when
        # the two-frame extrapolation crosses into another motion layer.
        crossing = ((repeat - .043) / .070).clamp(0, 1) * interior
        delta_detail *= 1.0 - torch.maximum(turn, crossing)
        # Require a return, a textured surface, and two consistent samples.
        pulse = ((amplitude - .006 - repeat * .63 - mismatch * .35) / .010).clamp(0, 1)
        pulse *= ((.218 - distance) / .066).clamp(0, 1) * ((.106 - mismatch) / .071).clamp(0, 1)
        pulse *= ((18.49 - cycle2) / 15.6).clamp(0, 1) * ((32 - accel2) / 22).clamp(0, 1)
        pulse *= evidence * interior * continuous * (1.0 - turn)
        predicted = (.5 * (left[0] + right[0]) - g[now]) * min(.46, float(suppression))
        edge = (predicted - applied[dst]).clamp(-.035, .035)
        pulse *= (edge * shift > 0) & (predicted * applied[dst] >= -1e-6)
        delta[dst] = delta[dst] + torch.lerp(delta_detail, edge, pulse)


def ldst_anti_shimmer_enhance(
    images: torch.Tensor,
    strength: float = 0.14,
    shimmer_suppression: float = 0.54,
    micro_contrast: float = 0.18,
    motion_comp: bool = True,
    clarity_boost: float = 0.28,
    detail_stabilization: bool = False,
    anatomy_protection: bool = False,
) -> torch.Tensor:
    """LDST v3.7 with optional local detail and anatomy estimates."""
    if strength <= 0.0 and shimmer_suppression <= 0.0 and clarity_boost <= 0.0:
        return images
    if images.ndim != 4 or images.shape[-1] != 3:
        return images

    t_total = int(images.shape[0])
    anatomy = None
    if anatomy_protection and detail_stabilization and motion_comp and shimmer_suppression > 0 and t_total >= 3:
        try:
            from .bart_anatomy import Anatomy
            anatomy = Anatomy()
        except (ImportError, OSError, ValueError, AttributeError) as exc:
            print(f"[BART ANATOMY] disabled, using detail filter only: {exc}", flush=True)
    orig_device = images.device
    orig_dtype = images.dtype
    work_device = torch.device("cuda") if torch.cuda.is_available() else orig_device

    k3_1d = torch.tensor([1.0, 2.0, 1.0], device=work_device, dtype=torch.float32) / 4.0
    k3 = torch.outer(k3_1d, k3_1d).view(1, 1, 3, 3)

    k5_1d = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=work_device, dtype=torch.float32) / 16.0
    k5 = torch.outer(k5_1d, k5_1d).view(1, 1, 5, 5)

    # Separovatelný 9-tap Gauss (sigma ~ 2.2 px) pro 4-6 px rysy vzdálených obličejů
    coords9 = torch.arange(-4, 5, device=work_device, dtype=torch.float32)
    k9_1d = torch.exp(-0.5 * (coords9 / 2.2) ** 2)
    k9_1d = k9_1d / k9_1d.sum()
    k9_h = k9_1d.view(1, 1, 1, 9)
    k9_v = k9_1d.view(1, 1, 9, 1)

    luma_w = torch.tensor([0.2126, 0.7152, 0.0722], device=work_device, dtype=torch.float32).view(1, 3, 1, 1)

    eps_sq = 0.010 ** 2                  # potlačení drobného kvantizačního šumu VAE
    two_tau_sq = 2.0 * (0.085 ** 2)      # ochrana ostrých hran proti halo
    two_tau_s_sq = 2.0 * (0.115 ** 2)    # strop pro střední lokální kontrast
    two_sig_osc_sq = 2.0 * (0.0095 ** 2)  # citlivost detektoru mikrovlnění (3-frame i 5-frame)
    two_sig_mot_sq = 2.0 * (0.055 ** 2)   # pohybová ochrana (s obousměrnou kontrolou symetrie toku)

    out = torch.empty_like(images, device=orig_device, dtype=orig_dtype)
    batch_size = 8

    for i in range(0, t_total, batch_size):
        end = min(t_total, i + batch_size)
        # 5snimkový kontext: 2 snímky vlevo a 2 snímky vpravo
        pad_l = min(2, i)
        pad_r = min(2, t_total - end)

        # Zaručíme minimálně 5 snímků v okně (pokud celé video má >= 5 snímků), jinak min. 3
        min_win = 5 if t_total >= 5 else (3 if t_total >= 3 else t_total)
        win_len = (end + pad_r) - (i - pad_l)
        if win_len < min_win:
            need = min_win - win_len
            add_l = min(need, i - pad_l)
            pad_l += add_l
            need -= add_l
            if need > 0:
                add_r = min(need, t_total - (end + pad_r))
                pad_r += add_r

        win_s = i - pad_l
        win_e = end + pad_r

        rgb = images[win_s:win_e].to(device=work_device, dtype=torch.float32).permute(0, 3, 1, 2)
        y = (rgb * luma_w).sum(dim=1, keepdim=True)

        g1 = F.conv2d(F.pad(y, (1, 1, 1, 1), mode="reflect"), k3)
        g2 = F.conv2d(F.pad(y, (2, 2, 2, 2), mode="reflect"), k5)
        g3 = F.conv2d(F.pad(g1, (4, 4, 0, 0), mode="reflect"), k9_h)
        g3 = F.conv2d(F.pad(g3, (0, 0, 4, 4), mode="reflect"), k9_v)

        d = y - g1
        s = g1 - g2
        m = g1 - g3

        n_win = int(d.shape[0])
        if n_win >= 3:
            # Sousedé t-1 a t+1 (se zrcadlenými okraji)
            g1_m1 = torch.cat([g1[1:2], g1[:-1]], dim=0)
            g1_p1 = torch.cat([g1[1:], g1[-2:-1]], dim=0)
            d_m1 = torch.cat([d[1:2], d[:-1]], dim=0)
            d_p1 = torch.cat([d[1:], d[-2:-1]], dim=0)

            use_5f = n_win >= 5
            if use_5f:
                g1_m2 = torch.cat([g1[2:3], g1[1:2], g1[:-2]], dim=0)
                g1_p2 = torch.cat([g1[2:], g1[-2:-1], g1[-3:-2]], dim=0)
                d_m2 = torch.cat([d[2:3], d[1:2], d[:-2]], dim=0)
                d_p2 = torch.cat([d[2:], d[-2:-1], d[-3:-2]], dim=0)

            fb_conf = torch.ones_like(d)
            if motion_comp:
                lk_cache = _precompute_lk_tensor(g1)
                d_m1_mc, err_m1, fx_m1, fy_m1 = _mc_align_pyramid_lk(g1, g1_m1, d_m1, lk_cache=lk_cache)
                d_p1_mc, err_p1, fx_p1, fy_p1 = _mc_align_pyramid_lk(g1, g1_p1, d_p1, lk_cache=lk_cache)
                mot_err3 = 0.5 * (err_m1 + err_p1)
                # Obousměrná kontrola symetrie toku (při plynulém pohybu flow_m1 + flow_p1 ~ 0)
                fb_err = torch.hypot(fx_m1 + fx_p1, fy_m1 + fy_p1)
                fb_conf = torch.exp(-(fb_err * fb_err) / (2.0 * (2.6 ** 2)))
                if use_5f:
                    d_m2_mc, err_m2 = _mc_chain_step2(g1, g1_m2, d_m2, fx_m1, fy_m1, lk_cache)
                    d_p2_mc, err_p2 = _mc_chain_step2(g1, g1_p2, d_p2, fx_p1, fy_p1, lk_cache)
                    # Adaptivní ochrana vzdálených sousedů (při mrknutí/rychlém pohybu neotráví 5f medián)
                    w_m2 = torch.exp(-(err_m2 * err_m2) / (2.0 * (0.045 ** 2)))
                    w_p2 = torch.exp(-(err_p2 * err_p2) / (2.0 * (0.045 ** 2)))
                    d_m2_safe = d + w_m2 * (d_m2_mc - d)
                    d_p2_safe = d + w_p2 * (d_p2_mc - d)
                    mot_err5 = 0.5 * mot_err3 + 0.25 * (err_m2 * w_m2 + err_p2 * w_p2)
            else:
                d_m1_mc, d_p1_mc = d_m1, d_p1
                g2_m1 = torch.cat([g2[1:2], g2[:-1]], dim=0)
                g2_p1 = torch.cat([g2[1:], g2[-2:-1]], dim=0)
                mot_err3 = (g2 - 0.5 * (g2_m1 + g2_p1)).abs()
                if use_5f:
                    d_m2_safe, d_p2_safe = d_m2, d_p2
                    g2_m2 = torch.cat([g2[2:3], g2[1:2], g2[:-2]], dim=0)
                    g2_p2 = torch.cat([g2[2:], g2[-2:-1], g2[-3:-2]], dim=0)
                    mot_err5 = (g2 - 0.25 * (g2_m2 + g2_m1 + g2_p1 + g2_p2)).abs()

            # 1) Rychlé 3snimkové střídavé kmitání (sign-flip: +/- každý snímek)
            diff_m1 = d - d_m1_mc
            diff_p1 = d - d_p1_mc
            same_sign = (diff_m1 * diff_p1) > 0.0
            osc3_mag = torch.minimum(diff_m1.abs(), diff_p1.abs())
            osc3 = torch.where(same_sign, torch.sign(diff_m1) * osc3_mag, torch.zeros_like(d))
            g_mot3 = torch.exp(-(mot_err3 * mot_err3) / two_sig_mot_sq) * (0.35 + 0.65 * fb_conf)

            # 2) Pomalejší 5snimkové dýchání/pulsování přes časový medián (t-2..t+2) s ochranou vzdálených sousedů
            if use_5f:
                stack5 = torch.stack([d_m2_safe, d_m1_mc, d, d_p1_mc, d_p2_safe], dim=0)
                d_med5 = stack5.median(dim=0).values
                osc5 = d - d_med5
                g_mot5 = torch.exp(-(mot_err5 * mot_err5) / two_sig_mot_sq) * (0.35 + 0.65 * fb_conf)
                osc_eff3 = osc3 * g_mot3
                osc_eff5 = osc5 * g_mot5
                osc_signed = torch.where(osc_eff5.abs() > osc_eff3.abs(), osc5, osc3)
                g_motion = torch.where(osc_eff5.abs() > osc_eff3.abs(), g_mot5, g_mot3)
            else:
                osc_signed = osc3
                g_motion = g_mot3

            g_osc = torch.exp(-(osc_signed * osc_signed) / two_sig_osc_sq)
        else:
            osc_signed = torch.zeros_like(d)
            g_osc = torch.ones_like(d)
            g_motion = torch.ones_like(d)

        sl = slice(pad_l, rgb.shape[0] - pad_r if pad_r else rgb.shape[0])
        rgb_core = rgb[sl]
        y_core = y[sl]
        d_core = d[sl]
        s_core = s[sl]
        m_core = m[sl]
        osc_core = osc_signed[sl]
        g_osc_core = g_osc[sl]
        g_mot_core = g_motion[sl]

        d2 = d_core * d_core
        g_noise = d2 / (d2 + eps_sq)
        g_halo = torch.exp(-d2 / two_tau_sq)
        d_sharpen = d_core * g_noise * g_halo * g_osc_core

        s2 = s_core * s_core
        s_clean = s_core * (s2 / (s2 + (0.006 ** 2))) * torch.exp(-s2 / two_tau_s_sq) * g_osc_core

        # 9x9 střední pásmo (4-6 px rysy) s přísnou bránou klidu a halo-ochranou
        m2 = m_core * m_core
        two_tau_m_sq = 2.0 * (0.095 ** 2)
        g_calm_strict = ((g_osc_core - 0.82) / 0.18).clamp(0.0, 1.0) * g_mot_core
        m_clarity = m_core * (m2 / (m2 + (0.007 ** 2))) * torch.exp(-m2 / two_tau_m_sq) * g_calm_strict

        anti_shimmer_delta = -float(shimmer_suppression) * osc_core * (1.0 - g_osc_core) * g_mot_core
        tonal_env = 0.35 + 0.65 * torch.clamp(4.0 * y_core * (1.0 - y_core), 0.0, 1.0)

        delta_y = (
            float(strength) * d_sharpen
            + float(strength) * float(micro_contrast) * s_clean
            + float(clarity_boost) * m_clarity
        ) * tonal_env + anti_shimmer_delta

        if detail_stabilization and motion_comp and shimmer_suppression > 0 and n_win >= 3:
            _stabilize_moving_details(delta_y, anti_shimmer_delta, g1, d, m, fx_m1, fy_m1,
                                      fx_p1, fy_p1, pad_l, shimmer_suppression)
            if anatomy is not None:
                anatomy.apply(images, delta_y, i, shimmer_suppression)
        y_new = torch.clamp(y_core + delta_y, 0.0, 1.0)
        applied_dy = y_new - y_core

        rgb_out = torch.clamp(rgb_core + applied_dy, 0.0, 1.0)
        if anatomy is not None:
            anatomy.apply_rgb(images, rgb_out, i, shimmer_suppression)
        out[i:end] = rgb_out.permute(0, 2, 3, 1).to(device=orig_device, dtype=orig_dtype)

    if anatomy is not None:
        anatomy.report()
    return out


class BARTFastVAEDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "vae": ("VAE",),
                "sharpen_strength": ("FLOAT", {"default": 0.14, "min": 0.0, "max": 1.0, "step": 0.02}),
            },
            "optional": {
                "temporal_window": ("INT", {"default": 25, "min": 0, "max": 125, "step": 5}),
                "temporal_overlap": ("INT", {"default": 5, "min": 5, "max": 25, "step": 5}),
                "shimmer_suppression": ("FLOAT", {"default": 0.54, "min": 0.0, "max": 1.0, "step": 0.05}),
                "micro_contrast": ("FLOAT", {"default": 0.18, "min": 0.0, "max": 1.0, "step": 0.05}),
                "clarity_boost": ("FLOAT", {"default": 0.28, "min": 0.0, "max": 1.0, "step": 0.04}),
                "ldst_enabled": ("BOOLEAN", {"default": True}),
                "motion_comp": ("BOOLEAN", {"default": True}),
                "detail_stabilization": ("BOOLEAN", {"default": False}),
                "anatomy_protection": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "BART/VAE"

    def _ldst_anti_shimmer(
        self,
        images: torch.Tensor,
        strength: float,
        shimmer_suppression: float = 0.54,
        micro_contrast: float = 0.18,
        motion_comp: bool = True,
        clarity_boost: float = 0.28,
        detail_stabilization: bool = False,
        anatomy_protection: bool = False,
    ) -> torch.Tensor:
        return ldst_anti_shimmer_enhance(
            images,
            strength=strength,
            shimmer_suppression=shimmer_suppression,
            micro_contrast=micro_contrast,
            motion_comp=motion_comp,
            clarity_boost=clarity_boost,
            detail_stabilization=detail_stabilization,
            anatomy_protection=anatomy_protection,
        )

    def decode(
        self,
        samples,
        vae,
        sharpen_strength=0.14,
        temporal_window=25,
        temporal_overlap=5,
        shimmer_suppression=0.54,
        micro_contrast=0.18,
        ldst_enabled=True,
        motion_comp=True,
        clarity_boost=0.28,
        detail_stabilization=False,
        anatomy_protection=False,
    ):
        t0 = time.perf_counter()
        use_cuda = torch.cuda.is_available()
        if use_cuda:
            torch.cuda.reset_peak_memory_stats()

        raw_latent = samples["samples"]
        video_latent, was_nested = _extract_video_latent(raw_latent)

        with torch.inference_mode():
            t_dec0 = time.perf_counter()
            if isinstance(video_latent, torch.Tensor) and video_latent.ndim == 5:
                images, mode_str = _capu_temporal_decode(
                    vae,
                    video_latent,
                    window_latents=int(temporal_window),
                    overlap_latents=int(temporal_overlap),
                )
            else:
                images = _decode_single_pass(vae, raw_latent)
                mode_str = "single_pass_raw"
            t_dec1 = time.perf_counter()

            try:
                from ..native_cinema.v5_settings import read_v5_settings as _read_v5_vae
                clarity_boost = float(_read_v5_vae().get('clarity_boost', clarity_boost))
            except Exception:
                pass
            if ldst_enabled and (float(sharpen_strength) > 0.0 or float(shimmer_suppression) > 0.0 or float(clarity_boost) > 0.0):
                images = ldst_anti_shimmer_enhance(
                    images,
                    strength=float(sharpen_strength),
                    shimmer_suppression=float(shimmer_suppression),
                    micro_contrast=float(micro_contrast),
                    motion_comp=bool(motion_comp),
                    clarity_boost=float(clarity_boost),
                    detail_stabilization=bool(detail_stabilization),
                    anatomy_protection=bool(anatomy_protection),
                )
            t_end = time.perf_counter()

        vram_peak_mb = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if use_cuda else 0.0
        print(
            f"[BART FastVAE v3.7 SPCD] nested={was_nested} mode={mode_str} clarity={float(clarity_boost):.2f} "
            f"ldst={bool(ldst_enabled)} mc={bool(motion_comp)} win=5f "
            f"detail_stabilization={'ON' if detail_stabilization and ldst_enabled and motion_comp and shimmer_suppression > 0 else 'OFF'} "
            f"out={tuple(images.shape)} decode={t_dec1 - t_dec0:.2f}s "
            f"ldst_t={t_end - t_dec1:.2f}s total={t_end - t0:.2f}s "
            f"vram_peak={vram_peak_mb:.0f}MB",
            flush=True,
        )
        return (images,)


class BARTLDSTEnhance:
    """Samostatný post-processing uzel pro LDST v3.5 (používá se po R63, aby měl R63 čistý VAE vstup)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "sharpen_strength": ("FLOAT", {"default": 0.14, "min": 0.0, "max": 1.0, "step": 0.02}),
            },
            "optional": {
                "shimmer_suppression": ("FLOAT", {"default": 0.54, "min": 0.0, "max": 1.0, "step": 0.05}),
                "micro_contrast": ("FLOAT", {"default": 0.18, "min": 0.0, "max": 1.0, "step": 0.05}),
                "clarity_boost": ("FLOAT", {"default": 0.28, "min": 0.0, "max": 1.0, "step": 0.04}),
                "motion_comp": ("BOOLEAN", {"default": True}),
                "detail_stabilization": ("BOOLEAN", {"default": False}),
                "anatomy_protection": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "enhance"
    CATEGORY = "BART/VAE"

    def enhance(
        self,
        images,
        sharpen_strength=0.14,
        shimmer_suppression=0.54,
        micro_contrast=0.18,
        motion_comp=True,
        clarity_boost=0.28,
        detail_stabilization=False,
        anatomy_protection=False,
    ):
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = ldst_anti_shimmer_enhance(
                images,
                strength=float(sharpen_strength),
                shimmer_suppression=float(shimmer_suppression),
                micro_contrast=float(micro_contrast),
                motion_comp=bool(motion_comp),
                clarity_boost=float(clarity_boost),
                detail_stabilization=bool(detail_stabilization),
                anatomy_protection=bool(anatomy_protection),
            )
        print(
            f"[BART LDST v3.7 Post-R63] out={tuple(out.shape)} mc={bool(motion_comp)} win=5f clarity={float(clarity_boost):.2f} "
            f"detail_stabilization={'ON' if detail_stabilization and motion_comp and shimmer_suppression > 0 else 'OFF'} "
            f"time={time.perf_counter() - t0:.2f}s",
            flush=True,
        )
        return (out,)


NODE_CLASS_MAPPINGS = {
    "BARTFastVAEDecode": BARTFastVAEDecode,
    "BARTLDSTEnhance": BARTLDSTEnhance,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "BARTFastVAEDecode": "BART Fast VAE Decode",
    "BARTLDSTEnhance": "BART LDST Anti-Shimmer Enhance",
}
