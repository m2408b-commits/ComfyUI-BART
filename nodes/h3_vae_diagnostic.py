"""Offline H3 video latent decoding, without sampling or audio."""
import os
import logging
import torch
import folder_paths
import comfy.model_management as mm
from safetensors.torch import load_file
from .live_preview import _find_load_tiny_vae_decoder, _tiny_vae_decode_frames, BART_TAG

class BartH3LatentVAEDiagnostic:
    @classmethod
    def INPUT_TYPES(cls):
        names = folder_paths.get_filename_list('vae_approx')
        return {'required': {'original_vae': ('VAE',), 'latent_file': ('STRING', {'default': 'BART_Long_Movie_30/latents/clip_00001.safetensors'}), 'tiny_vae': (names or ['taeh3.safetensors'], {'default': 'taeh3.safetensors' if 'taeh3.safetensors' in names or not names else names[0]})}}
    RETURN_TYPES = ('IMAGE', 'IMAGE')
    RETURN_NAMES = ('RAW IMAGE', 'TAEH3 IMAGE')
    FUNCTION = 'decode'
    CATEGORY = f'{BART_TAG}/Diagnostics'
    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float('nan')
    @torch.inference_mode()
    def decode(self, original_vae, latent_file, tiny_vae):
        path = os.path.abspath(os.path.join(folder_paths.get_output_directory(), latent_file))
        data = load_file(path, device='cpu')
        z = data.get('video')
        if z is None or z.ndim != 5 or z.shape[0] != 1 or z.shape[1] != 24:
            raise ValueError('BART: expected H3 video tensor [1,24,T,H,W]')
        raw = original_vae.decode(z.clone()).detach().cpu()
        if raw.ndim == 5 and raw.shape[0] == 1:
            raw = raw[0]
        if raw.ndim != 4 or raw.shape[-1] != 3:
            raise RuntimeError(f'BART: unexpected RAW shape {tuple(raw.shape)}')
        raw = raw.float().clamp_(0,1)
        mm.unload_all_models()
        mm.soft_empty_cache()
        loader = _find_load_tiny_vae_decoder()
        if loader is None:
            raise RuntimeError('BART: KJNodes tiny_vae loader unavailable')
        decoder = loader(tiny_vae)
        if decoder is None or getattr(decoder, 'latent_channels', None) != z.shape[1]:
            raise RuntimeError('BART: incompatible tiny VAE or channel count')
        # KJNodes preview interface expects B,C,T,H,W; output T,C,H,W.
        frames, _ = _tiny_vae_decode_frames(decoder, z.to(mm.get_torch_device()), max_frames=None)
        if frames is None or frames.ndim != 4 or frames.shape[1] != 3:
            raise RuntimeError('BART: tiny VAE returned no valid RGB frames')
        tiny = frames.permute(0,2,3,1).contiguous().float()
        if frames.dtype == torch.uint8:
            tiny.div_(255)
        tiny.clamp_(0,1)
        logging.info('[BART VAE diagnostic] RAW %s; TAEH3 %s; no resize or temporal alignment applied', tuple(raw.shape), tuple(tiny.shape))
        return raw, tiny

NODE_CLASS_MAPPINGS = {'BartH3LatentVAEDiagnostic': BartH3LatentVAEDiagnostic}
NODE_DISPLAY_NAME_MAPPINGS = {'BartH3LatentVAEDiagnostic': f'H3 Latent VAE Diagnostic {BART_TAG}'}
