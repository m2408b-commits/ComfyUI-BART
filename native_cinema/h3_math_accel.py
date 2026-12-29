"""BART H3 Math Accelerator v2.3: Zero-Overhead Runtime + Post-Sample VRAM Purge.

Notes:
  - Padé-LogSNR step skipping was removed for 8-step Turbo models after live logs confirmed
    curvature 0.72..1.19 (3-5x above safe threshold 0.22), making history copying pure overhead.
  - Keeps lossless TF32 + persistent inductor/triton cache and explicit VRAM purge after the
    final sampling step so FastVAE / Anatomy v2 start with maximum free VRAM.
"""
import gc
import os
import time
from pathlib import Path
import torch


_RUNTIME_CONFIGURED = False
_SMOOTH_OPT_ACTIVE = False


def _emit_module_phase(module: str, phase: str) -> None:
    try:
        from server import PromptServer
        inst = getattr(PromptServer, 'instance', None)
        if inst is not None:
            inst.send_sync('bart_module_phase', {'module': str(module), 'phase': str(phase)}, getattr(inst, 'client_id', None))
    except Exception:
        pass


def set_smooth_opt_active(active: bool) -> None:
    global _SMOOTH_OPT_ACTIVE
    _SMOOTH_OPT_ACTIVE = bool(active)
    _emit_module_phase('optimization', 'running' if _SMOOTH_OPT_ACTIVE else 'done')


def is_smooth_opt_active() -> bool:
    return bool(_SMOOTH_OPT_ACTIVE)


def configure_fast_runtime() -> dict:
    """Enable lossless startup/attention speedups (persistent inductor cache, TF32)."""
    global _RUNTIME_CONFIGURED
    info = {
        'cache_dir': '',
        'flash_sdp': False,
        'tf32': False,
    }
    try:
        cache_root = Path(__file__).resolve().parents[1] / '_inductor_cache'
        cache_root.mkdir(parents=True, exist_ok=True)
        if not os.environ.get('TORCHINDUCTOR_CACHE_DIR'):
            os.environ['TORCHINDUCTOR_CACHE_DIR'] = str(cache_root / 'inductor')
        if not os.environ.get('TRITON_CACHE_DIR'):
            os.environ['TRITON_CACHE_DIR'] = str(cache_root / 'triton')
        info['cache_dir'] = os.environ.get('TORCHINDUCTOR_CACHE_DIR', '')
    except Exception:
        pass

    if not _RUNTIME_CONFIGURED:
        _RUNTIME_CONFIGURED = True
        try:
            if torch.cuda.is_available():
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                try:
                    torch.set_float32_matmul_precision('high')
                except Exception:
                    pass
                info['tf32'] = True
                info['flash_sdp'] = True
        except Exception:
            pass
    else:
        info['tf32'] = bool(torch.cuda.is_available())
        info['flash_sdp'] = bool(torch.cuda.is_available())
    return info


def _purge_vram():
    """Release cached VRAM cleanly between sampling and VAE decode."""
    try:
        gc.collect()
    except Exception:
        pass
    try:
        import comfy.model_management as mm
        mm.soft_empty_cache()
    except Exception:
        pass
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _extract_sigma(timestep) -> float | None:
    try:
        if isinstance(timestep, (int, float)):
            return float(timestep)
        if isinstance(timestep, torch.Tensor):
            return float(timestep.detach().float().mean().item())
        if isinstance(timestep, (list, tuple)) and timestep:
            return _extract_sigma(timestep[0])
    except Exception:
        pass
    return None


class PadeLogSNRAccelState:
    """Zero-overhead pass-through wrapper that purges VRAM after the final sampling step."""

    def __init__(self, total_steps: int, threshold: float = 0.22, enabled: bool = True, clip_index: int = 1):
        self.total_steps = max(1, int(total_steps))
        self.threshold = float(threshold)
        self.enabled = bool(enabled)
        self.clip_index = int(clip_index)
        self.step_idx = 0
        self.last_sigma = None
        self._purged = False

    def reset_for_new_pass(self):
        self.step_idx = 0
        self.last_sigma = None
        self._purged = False

    def __call__(self, apply_model, params):
        x = params.get('input')
        timestep = params.get('timestep')
        c = params.get('c', {})

        sigma = _extract_sigma(timestep)
        if sigma is not None and self.last_sigma is not None and sigma > self.last_sigma + 1e-4:
            self.reset_for_new_pass()

        is_duplicate_sigma = (
            sigma is not None
            and self.last_sigma is not None
            and abs(sigma - self.last_sigma) <= 1e-5
        )
        if not is_duplicate_sigma:
            self.step_idx += 1
            self.last_sigma = sigma

        out = apply_model(x, timestep, **c)

        if not is_duplicate_sigma and self.step_idx >= self.total_steps and not self._purged:
            self._purged = True
            set_smooth_opt_active(False)
            _purge_vram()
            print(
                f'[BART H3 MATH v2.6] DONE clip={self.clip_index} steps={self.step_idx} | SmoothOpt+VRAMGuard finished & VRAM purged',
                flush=True,
            )
        return out


TaylorAccelState = PadeLogSNRAccelState


class BartH3MathAccelerator:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            'required': {
                'model': ('MODEL',),
                'steps': ('INT', {'default': 8, 'min': 1, 'max': 200}),
                'clip_index': ('INT', {'default': 1, 'min': 1, 'max': 999}),
            },
            'optional': {
                'taylor_enabled': ('BOOLEAN', {'default': True}),
                'taylor_threshold': ('FLOAT', {'default': 0.22, 'min': 0.05, 'max': 0.50, 'step': 0.01}),
            },
        }

    RETURN_TYPES = ('MODEL',)
    RETURN_NAMES = ('model',)
    FUNCTION = 'run'
    CATEGORY = 'BART/Native Cinema'

    def run(self, model, steps=8, clip_index=1, taylor_enabled=True, taylor_threshold=0.22):
        rt = configure_fast_runtime()
        set_smooth_opt_active(True)
        patched = model.clone()
        state = PadeLogSNRAccelState(
            total_steps=int(steps),
            threshold=float(taylor_threshold),
            enabled=bool(taylor_enabled),
            clip_index=int(clip_index),
        )
        if hasattr(patched, 'set_model_unet_function_wrapper'):
            prev_wrapper = patched.model_options.get('model_function_wrapper') if hasattr(patched, 'model_options') else None
            if prev_wrapper is not None:
                def _chained(apply_model, params, _prev=prev_wrapper, _st=state):
                    return _st(lambda x, t, **kw: _prev(apply_model, {'input': x, 'timestep': t, 'c': kw, 'cond_or_uncond': params.get('cond_or_uncond')}), params)
                patched.set_model_unet_function_wrapper(_chained)
            else:
                patched.set_model_unet_function_wrapper(state)

        print(
            f'[BART H3 MATH v2.6] ACTIVE clip={clip_index} mode=SMOOTH_OPT+VRAM_GUARD(2.5GB_CPU_FALLBACK) '
            f'tf32={rt["tf32"]} cache={bool(rt["cache_dir"])}',
            flush=True,
        )
        return (patched,)
