"""Experimental whole-clip denoised-x0 trajectory memory for BART Spiral.

This never uses the previous clip as a reference for the middle/end of a new clip.
It only combines adjacent diffusion-step x0 predictions for the *same* frame.
This is not a validated restoration algorithm. CPU-testable without ComfyUI.
"""
import math
import torch


def unpack_video(x, latent_shapes=None):
    """Return (B,C,T,H,W) and a callback to re-pack with original audio bits."""
    if not isinstance(x, torch.Tensor):
        raise ValueError('denoised must be a tensor')
    if x.ndim == 5:
        if x.shape[1] != 24:
            raise ValueError('expected MiniMax H3 24-channel video')
        return x, lambda new_video: new_video
    if x.ndim != 3 or latent_shapes is None or len(latent_shapes) < 2:
        raise ValueError('packed MiniMax H3 requires latent_shapes')
    video_shape = tuple(int(v) for v in latent_shapes[0])
    audio_shape = tuple(int(v) for v in latent_shapes[1])
    if len(video_shape) != 5 or len(audio_shape) < 2 or video_shape[1] != 24 or video_shape[0] != x.shape[0] or x.shape[1] != 1:
        raise ValueError('invalid H3 packed dimensions')
    n = math.prod(video_shape[1:])
    na = math.prod(audio_shape[1:])
    if x.shape[-1] != n + na:
        raise ValueError('packed H3 length differs from video and audio shapes')
    video = x[..., :n].reshape(video_shape)
    audio = x[..., n:]
    def repack(new_video):
        if new_video.shape != video.shape:
            raise ValueError('new video changed shape')
        return torch.cat((new_video.reshape(x.shape[0], 1, n), audio), dim=-1)
    return video, repack


def memory_mix(x, previous_video, latent_shapes=None, alpha=0.015, threshold=0.75, deferred=False):
    """Conservative per-pixel, per-frame confidence-weighted x0 fusion.

    Previous prediction must be from the previous denoiser step of the same
    video, not from a different movie/clip. Do not shift in time: predictions
    correspond to the same target frames.
    """
    if not 0 <= alpha <= 0.05 or not 0.05 <= threshold <= 4.0:
        raise ValueError('memory parameters out of range')
    video, repack = unpack_video(x, latent_shapes)
    if not isinstance(previous_video, torch.Tensor) or previous_video.shape != video.shape:
        raise ValueError('trajectory memory has incompatible shape')
    # No CUDA -> CPU synchronisation here: keep invalid positions unchanged.
    if alpha == 0:
        return x, {'delta_rms': 0.0, 'coverage': 0.0, 'relative_change': 0.0}
    # Normalize per frame; independent gate for each spatial location. A large
    # disagreement is NOT a licence to overwrite the new estimate.
    cur = video.float()
    prev = previous_video.to(device=video.device, dtype=torch.float32)
    scale = cur.detach().std(dim=(1,3,4), keepdim=True).clamp_min(1e-4)
    valid = torch.isfinite(cur) & torch.isfinite(prev)
    difference = torch.where(valid, prev - cur, torch.zeros_like(cur))
    error = difference.square().mean(dim=1, keepdim=True).sqrt() / scale
    gate = (1.0 - error / float(threshold)).clamp(0, 1)
    gate = gate * valid.all(dim=1, keepdim=True).to(dtype=gate.dtype)
    correction = gate * float(alpha) * difference
    new_video = (cur + correction).to(dtype=video.dtype)
    delta = (new_video.float() - cur).square().mean().sqrt()
    change = delta / cur.square().mean().sqrt().clamp_min(1.e-6)
    metrics = {'delta_rms':delta,'coverage':(gate>0).float().mean(),'relative_change':change}
    # The sampler uses GPU metrics asynchronously; CPU/tests retain the older API.
    if not deferred:metrics={k:float(v) for k,v in metrics.items()}
    return repack(new_video),metrics
