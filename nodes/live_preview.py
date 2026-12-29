import base64
import fractions
import importlib.util
import io as pyio
import logging
import os
import queue
import sys
import threading
import time

import numpy as np
import torch
from PIL import Image, ImageOps

import comfy.model_base
import comfy.model_management
import comfy.patcher_extension
import comfy.utils
import folder_paths
import latent_preview

try:
    import comfy.model_prefetch
except Exception:
    comfy.model_prefetch = None

try:
    from server import PromptServer
except ImportError:
    PromptServer = None

BART_TAG = "𝘽𝘼𝙍𝙏"


def _find_kj_module(module_suffix, attr_names, temp_name):
    """Dynamicky najde pomocný modul z ComfyUI-KJNodes, pokud je nainstalován."""
    for mod_name, mod in list(sys.modules.items()):
        if mod is not None and mod_name.endswith(module_suffix):
            if all(hasattr(mod, a) for a in attr_names):
                return tuple(getattr(mod, a) for a in attr_names)

    custom_nodes_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    fname = f"{module_suffix}.py"
    candidates = [
        os.path.join(custom_nodes_dir, "ComfyUI-KJNodes", "nodes", fname),
        os.path.join(custom_nodes_dir, "ComfyUI-KJNodes", fname),
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                spec = importlib.util.spec_from_file_location(temp_name, path)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                if all(hasattr(mod, a) for a in attr_names):
                    return tuple(getattr(mod, a) for a in attr_names)
            except Exception as e:
                logging.warning(f"[BART LivePreview] Nelze načíst {fname} z {path}: {e}")
    return None


def _find_load_tiny_vae_decoder():
    res = _find_kj_module("tiny_vae", ("load_tiny_vae_decoder",), "bart_kj_tiny_vae")
    return res[0] if res else None


def _find_ltx_helpers():
    return _find_kj_module("ltxv_nodes", ("WrappedPreviewer", "get_ltx_rgb_factors"), "bart_kj_ltxv_nodes")


def _suppressed_preview_image(self_, preview_format, x0):
    return None


class _AsyncPreviewEncoder:
    """Bounded preview worker. Never decode a preview that cannot be queued.
    After a timed-out drain, discard stale pending frames and eventually exit.
    """
    def __init__(self, max_in_flight=2):
        self.q = queue.Queue(maxsize=max_in_flight)
        self.closed = threading.Event()
        self.cancelled = threading.Event()
        self.thread = threading.Thread(target=self._run, name="bart_preview_encoder", daemon=True)
        self.thread.start()

    def can_accept(self):
        return not self.closed.is_set() and not self.q.full()

    def submit(self, fn):
        if self.closed.is_set():
            return False
        try:
            self.q.put_nowait(fn)
            return True
        except queue.Full:
            return False

    def _run(self):
        while not self.cancelled.is_set():
            try:
                item = self.q.get(timeout=.1)
            except queue.Empty:
                if self.closed.is_set():
                    return
                continue
            try:
                if not self.cancelled.is_set():
                    item()
            except Exception:
                logging.exception("[BART LivePreview] async encoder error")
            finally:
                self.q.task_done()

    def shutdown(self, drain_timeout=5.0):
        self.closed.set()
        self.thread.join(timeout=drain_timeout)
        if self.thread.is_alive():
            self.cancelled.set()
            # Release frames/audio owned by pending closures. The currently
            # running codec cannot be interrupted safely; it exits afterwards.
            while True:
                try:
                    self.q.get_nowait()
                    self.q.task_done()
                except queue.Empty:
                    break


def _probe_codec(name):
    try:
        import av  # noqa
        av.Codec(name, "w")
        return True
    except Exception:
        return False


def _csp_blocks_video():
    try:
        from comfy.cli_args import args as _args
        return bool(getattr(_args, "disable_api_nodes", False))
    except Exception:
        return False


_MP4_CANDIDATES = [c for c in (
    ("libx264", {"preset": "ultrafast", "tune": "zerolatency", "crf": "28"}, 2, 2),
    ("h264_nvenc", {"preset": "p1", "rc": "vbr", "cq": "23"}, 145, 49),
) if _probe_codec(c[0])]
_MP4_AVAILABLE = bool(_MP4_CANDIDATES) and not _csp_blocks_video()


def _contain_size(w, h, max_res):
    if not max_res or max_res <= 0 or (w <= max_res and h <= max_res):
        return w, h
    if w >= h:
        tw, th = max_res, round(h / w * max_res)
    else:
        tw, th = round(w / h * max_res), max_res
    return max(2, tw & ~1), max(2, th & ~1)


def _frames_to_arrays(frames, max_res, budget_bytes=256 << 20):
    h, w = frames.shape[-2:]
    tw, th = _contain_size(w, h, max_res)
    resize = (tw, th) != (w, h)
    chunk = max(1, budget_bytes // max(1, (3 * h * w * 4)))
    out = []
    for i in range(0, frames.shape[0], chunk):
        x = frames[i:i + chunk]
        if x.dtype != torch.uint8 or resize:
            x = x.to(torch.float32, copy=True)
            if frames.dtype == torch.uint8:
                x.div_(255)
            if resize:
                x = torch.nn.functional.interpolate(
                    x, size=(th, tw), mode="bilinear", antialias=True, align_corners=False
                )
            x = x.clamp_(0, 1).mul_(255).to(torch.uint8)
        u8 = x.permute(0, 2, 3, 1).contiguous().numpy()
        out.extend(u8[j] for j in range(u8.shape[0]))
    return out


def _as_pil(frame):
    return frame if isinstance(frame, Image.Image) else Image.fromarray(frame)


def _mux_aac(container, av, astream, wave, sample_rate):
    frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(wave, dtype=np.float32), format="fltp", layout="stereo")
    frame.sample_rate = int(sample_rate)
    frame.pts = 0
    container.mux(astream.encode(frame))
    container.mux(astream.encode(None))


def _encode_mp4(frames, fps, max_res, audio=None):
    if not frames:
        return None, 0, 0
    try:
        import av
    except Exception:
        return None, 0, 0

    arr_frames = []
    for f in frames:
        if isinstance(f, np.ndarray):
            arr_frames.append(f)
        else:
            pf = f if f.mode == "RGB" else f.convert("RGB")
            if max_res and max_res > 0 and (pf.width > max_res or pf.height > max_res):
                pf = ImageOps.contain(pf, (max_res, max_res), Image.LANCZOS)
            arr_frames.append(pf)

    f0 = arr_frames[0]
    w0, h0 = (f0.shape[1], f0.shape[0]) if isinstance(f0, np.ndarray) else (f0.width, f0.height)
    out_w, out_h = w0 & ~1, h0 & ~1
    if (out_w, out_h) != (w0, h0):
        arr_frames = [
            pf[:out_h, :out_w] if isinstance(pf, np.ndarray) else pf.resize((out_w, out_h), Image.LANCZOS)
            for pf in arr_frames
        ]

    for codec, opts, min_w, min_h in _MP4_CANDIDATES:
        if out_w < min_w or out_h < min_h:
            continue
        buf = pyio.BytesIO()
        try:
            container = av.open(
                buf, mode="w", format="mp4",
                options={"movflags": "frag_keyframe+empty_moov+default_base_moof"},
            )
            rate = fps if isinstance(fps, fractions.Fraction) else int(max(1, fps))
            stream = container.add_stream(codec, rate=rate)
            stream.width = out_w
            stream.height = out_h
            stream.pix_fmt = "yuv420p"
            stream.options = opts
            astream = container.add_stream("aac", rate=int(audio[1]), layout="stereo") if audio is not None else None
            for pf in arr_frames:
                vf = (
                    av.VideoFrame.from_ndarray(np.ascontiguousarray(pf), format="rgb24")
                    if isinstance(pf, np.ndarray)
                    else av.VideoFrame.from_image(pf)
                )
                for pkt in stream.encode(vf):
                    container.mux(pkt)
            for pkt in stream.encode():
                container.mux(pkt)
            if astream is not None:
                _mux_aac(container, av, astream, audio[0], audio[1])
            container.close()
            return base64.b64encode(buf.getvalue()).decode("ascii"), out_w, out_h
        except Exception:
            continue
    return None, 0, 0


def _encode_animated_webp(frames, fps, quality, max_res):
    if not frames:
        return None, 0, 0
    pil_frames = []
    for f in frames:
        pf = _as_pil(f)
        if pf.mode != "RGB":
            pf = pf.convert("RGB")
        if max_res and max_res > 0 and (pf.width > max_res or pf.height > max_res):
            pf = ImageOps.contain(pf, (max_res, max_res), Image.LANCZOS)
        pil_frames.append(pf)
    duration_ms = max(1, int(round(1000 / max(1, fps))))
    buf = pyio.BytesIO()
    try:
        pil_frames[0].save(
            buf,
            format="WEBP",
            save_all=True,
            append_images=pil_frames[1:],
            duration=duration_ms,
            loop=0,
            quality=quality,
            method=4,
        )
    except Exception:
        return None, 0, 0
    return base64.b64encode(buf.getvalue()).decode("ascii"), pil_frames[0].width, pil_frames[0].height


def _decode_video_frames_l2rgb(x0, latent_format, max_frames):
    if x0.ndim != 5:
        return []
    rgb_factors = getattr(latent_format, "latent_rgb_factors", None)
    if rgb_factors is None:
        return []
    try:
        reshape = getattr(latent_format, "latent_rgb_factors_reshape", None)
        if reshape is not None:
            x0 = reshape(x0)
        bias = getattr(latent_format, "latent_rgb_factors_bias", None)
        factors = torch.tensor(rgb_factors, device=x0.device, dtype=x0.dtype).transpose(0, 1)
        bias_t = torch.tensor(bias, device=x0.device, dtype=x0.dtype) if bias is not None else None
        x = x0[0]
        t_total = x.shape[1]
        if max_frames > 0 and max_frames < t_total:
            indices = np.linspace(0, t_total - 1, max_frames).round().astype(int).tolist()
            x = x[:, indices]
        x = x.movedim(0, -1)
        rgb = torch.nn.functional.linear(x, factors, bias=bias_t)
        rgb.add_(1.0).mul_(127.5).clamp_(0, 255)
        rgb_cpu = rgb.to(torch.uint8).cpu().numpy()
        return [Image.fromarray(rgb_cpu[i]) for i in range(rgb_cpu.shape[0])]
    except Exception:
        return []


def _ltx_decode_to_pil(ltx_previewer, x0_5d, max_frames=None):
    if ltx_previewer is None or x0_5d.ndim != 5:
        return []
    x_moved = x0_5d.movedim(2, 1)
    x_in = x_moved.reshape((-1,) + x_moved.shape[-3:])
    rgb = ltx_previewer.decode_latent_to_preview(x_in)
    if rgb is None:
        return []
    if rgb.ndim == 3:
        rgb = rgb.unsqueeze(0)
    if rgb.ndim != 4:
        return []
    t_total = rgb.shape[0]
    if max_frames is not None and 0 < max_frames < t_total:
        indices = np.linspace(0, t_total - 1, max_frames).round().astype(int).tolist()
        rgb = rgb[indices]
    u8 = (rgb * 255).clamp(0, 255).to(torch.uint8).cpu().numpy()
    return [Image.fromarray(u8[i]) for i in range(u8.shape[0])]


def _full_vae_decode_to_pil(vae, x0, max_frames=None):
    if vae is None or x0.ndim not in (4, 5):
        return []
    try:
        images = vae.decode(x0[:1])
    except Exception as e:
        logging.warning(f"[BART LivePreview] VAE decode selhal: {e}")
        return []
    if images.ndim == 5:
        images = images[0]
    if images.ndim != 4:
        return []
    t_total = images.shape[0]
    if max_frames is not None and 0 < max_frames < t_total:
        indices = np.linspace(0, t_total - 1, max_frames).round().astype(int).tolist()
        images = images[indices]
    u8 = (images.float() * 255).clamp(0, 255).to(torch.uint8).cpu().numpy()
    return [Image.fromarray(u8[i]) for i in range(u8.shape[0])]


def _tiny_vae_decode_frames(decoder, x0, max_frames=None, compile_preview=False):
    if x0.ndim not in (4, 5):
        return None, None
    compiled = (
        compile_preview
        and comfy.model_prefetch is not None
        and comfy.model_prefetch.malloc_graph_enabled(x0.device)
    )
    if compiled:
        comfy.model_prefetch.malloc_graph_begin(x0.device)
    try:
        span = None
        if x0.ndim == 4:
            frames = decoder.decode(x0[:1])
        else:
            indices = list(range(x0.shape[2]))
            if max_frames is not None and 0 < max_frames < len(indices):
                picks = np.linspace(0, len(indices) - 1, max_frames).round().astype(int).tolist()
                indices = [indices[i] for i in picks]
            frames = decoder.decode_video(x0[:1], frame_indices=indices)
            prefix = getattr(decoder, "decodes_prefix", False) and len(indices) < x0.shape[2]
            span = (0, len(indices) - 1) if prefix else (indices[0], indices[-1])
        frames = None if frames is None or frames.shape[0] == 0 else frames.cpu()
    finally:
        if compiled:
            comfy.model_prefetch.malloc_graph_end()
    return frames, span


def _is_ltx_latent_format(latent_format):
    return "LTX" in type(latent_format).__name__


def _is_ltx2_diffusion_model(model_patcher):
    try:
        dm = model_patcher.model.diffusion_model
        return not getattr(dm, "caption_projection_first_linear", True)
    except Exception:
        return False


def _ltx_num_keyframes(guider):
    try:
        positive = guider.conds.get("positive") if hasattr(guider, "conds") else None
        if positive and len(positive) > 0:
            kf = positive[0].get("keyframe_idxs")
            if kf is not None:
                return int(torch.unique(kf[0, 0, :, 0]).numel())
    except Exception:
        pass
    return 0


def _is_av_model(model):
    flow_av = getattr(comfy.model_base.ModelType, "FLOW_AV", None)
    return flow_av is not None and getattr(model, "model_type", None) == flow_av


def _packed_audio_latent(x0, latent_shapes):
    if x0.ndim != 3 or not latent_shapes or len(latent_shapes) < 2:
        return None
    try:
        return comfy.utils.unpack_latents(x0, latent_shapes)[-1]
    except Exception:
        return None


def _frames_per_token(latent_format):
    if type(latent_format).__name__.startswith("MiniMaxH3"):
        return (1, 4, 4, 4, 4)
    return (1, max(1, int(getattr(latent_format, "temporal_downscale_ratio", 1))))


def _token_span_fraction(span, n_tokens, pattern):
    if span is None or n_tokens <= 1:
        return 0.0, 1.0

    def frames(k):
        if len(pattern) == 2:
            return 0 if k <= 0 else 1 + (k - 1) * pattern[1]
        return sum(pattern[i % len(pattern)] for i in range(k))

    first, last = span
    total = frames(n_tokens)
    return frames(first) / total, min(1.0, frames(last + 1) / total)


def _normalize_packed_x0(x0, latent_shapes, num_keyframes=0):
    if latent_shapes and len(latent_shapes) > 0:
        target = latent_shapes[0]
        if x0.ndim == 3 and len(target) >= 3:
            cut = 1
            for d in target[1:]:
                cut *= int(d)
            x0 = x0[:, :, :cut].reshape([x0.shape[0]] + list(target)[1:])
    if num_keyframes > 0 and x0.ndim == 5:
        x0 = x0[:, :, :-num_keyframes]
    return x0


class _BartPreviewWrapper:
    def __init__(self, max_resolution, node_id, jpeg_quality, suppress_default, preview_frames, preview_fps, tiny_vae, vae=None, audio_vae=None):
        self.max_resolution = max_resolution
        self.node_id = str(node_id) if node_id is not None else None
        self.jpeg_quality = jpeg_quality
        self.suppress_default = suppress_default
        self.preview_frames = preview_frames
        self.preview_fps = preview_fps
        self.tiny_vae_name = tiny_vae
        self.vae = vae
        self.audio_vae = audio_vae

    def __call__(self, executor, noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes):
        guider = executor.class_obj
        model_patcher = guider.model_patcher

        is_ltx = _is_ltx_latent_format(model_patcher.model.latent_format)
        is_ltx2 = is_ltx and _is_ltx2_diffusion_model(model_patcher)
        num_keyframes = _ltx_num_keyframes(guider) if is_ltx else 0

        # 1. Tiny VAE (např. taeh3.safetensors)
        tiny_vae = None
        if self.tiny_vae_name and self.tiny_vae_name != "none":
            loader = _find_load_tiny_vae_decoder()
            if loader is not None:
                try:
                    tiny_vae = loader(self.tiny_vae_name)
                    if tiny_vae is not None and latent_shapes and len(latent_shapes[0]) >= 2:
                        channels = int(latent_shapes[0][1])
                        if channels != tiny_vae.latent_channels:
                            tiny_vae = None
                except Exception as e:
                    logging.warning(f"[BART LivePreview] Nelze načíst {self.tiny_vae_name}: {e}")

        # 2. Volitelný VAE vstup (LTX TAEHV nebo plný VAE decode)
        ltx_previewer = None
        full_vae = None
        vae_restore_device = None
        if self.vae is not None and tiny_vae is None:
            if is_ltx:
                ltx_helpers = _find_ltx_helpers()
                if ltx_helpers is not None:
                    WrappedPreviewer, get_ltx_rgb_factors = ltx_helpers
                    try:
                        factors, bias = get_ltx_rgb_factors(is_ltx2)
                        taeltx = None
                        if self.vae.first_stage_model.__class__.__name__ == "TAEHV":
                            target_device = comfy.model_management.get_torch_device()
                            for p in self.vae.first_stage_model.parameters():
                                vae_restore_device = p.device
                                break
                            self.vae.first_stage_model.to(target_device)
                            taeltx = self.vae
                        else:
                            full_vae = self.vae
                        ltx_previewer = WrappedPreviewer(factors, bias, rate=8, taeltx=taeltx)
                    except Exception as e:
                        logging.warning(f"[BART LivePreview] LTX previewer selhal, použiji plný VAE: {e}")
                        full_vae = self.vae
                else:
                    full_vae = self.vae
            else:
                full_vae = self.vae
        elif is_ltx and tiny_vae is None:
            ltx_helpers = _find_ltx_helpers()
            if ltx_helpers is not None:
                WrappedPreviewer, get_ltx_rgb_factors = ltx_helpers
                try:
                    factors, bias = get_ltx_rgb_factors(is_ltx2)
                    ltx_previewer = WrappedPreviewer(factors, bias, rate=8, taeltx=None)
                except Exception:
                    pass

        # 3. Latent2RGB fallback
        fallback_previewer = None
        try:
            lf = model_patcher.model.latent_format
            rgb_factors = getattr(lf, "latent_rgb_factors", None)
            if rgb_factors is not None:
                fallback_previewer = latent_preview.Latent2RGBPreviewer(
                    rgb_factors,
                    getattr(lf, "latent_rgb_factors_bias", None),
                    getattr(lf, "latent_rgb_factors_reshape", None),
                )
        except Exception:
            pass

        # 4. Volitelný audio_vae (MiniMax H3 / FLOW_AV živý zvuk v MP4 náhledu)
        animate_video = self.preview_frames > 1
        has_audio_latent = _is_av_model(model_patcher.model) and _packed_audio_latent(noise, latent_shapes) is not None
        audio_vae = self.audio_vae if (has_audio_latent and animate_video) else None
        audio_rate = 0
        audio_scale = 1.0
        frame_pattern = _frames_per_token(model_patcher.model.latent_format)

        if audio_vae is not None:
            sampling_audio_scale = getattr(model_patcher.get_model_object("model_sampling"), "audio_scale", None)
            if sampling_audio_scale is None:
                audio_vae = None
            else:
                audio_scale = float(sampling_audio_scale)

        if audio_vae is not None:
            audio_rate = int(getattr(audio_vae, "audio_sample_rate_output", None) or getattr(audio_vae, "audio_sample_rate", 0) or 0)
            if audio_rate <= 0:
                audio_vae = None

        if audio_vae is not None:
            try:
                audio_shape = tuple(_packed_audio_latent(noise, latent_shapes).shape)
                comfy.model_management.load_models_gpu(
                    [audio_vae.patcher],
                    memory_required=audio_vae.memory_used_decode(audio_shape, audio_vae.vae_dtype),
                    force_full_load=getattr(audio_vae, "disable_offload", False),
                )
            except Exception as e:
                logging.warning(f"[BART LivePreview] Nelze načíst audio_vae: {e}")
                audio_vae = None

        def decode_audio(audio_latent):
            z = (audio_latent / audio_scale).to(device=audio_vae.device, dtype=audio_vae.vae_dtype)
            wave = audio_vae.process_output(audio_vae.first_stage_model.decode(z))
            wave = wave[:1].float().cpu()
            std = torch.std(wave, dim=[1, 2], keepdim=True) * 5.0
            std[std < 1.0] = 1.0
            return (wave / std)[0].clamp_(-1, 1).numpy()

        compile_preview = getattr(model_patcher.model.latent_format, "compile_preview", False)
        sigmas_list = sigmas.detach().cpu().tolist() if sigmas is not None else []
        total_steps_init = max(1, len(sigmas_list) - 1) if sigmas_list else 1

        start_time = time.perf_counter()
        state = {"last_time": start_time, "step_ms_list": []}
        node_id = self.node_id
        max_res = self.max_resolution
        quality = self.jpeg_quality
        anim_frames = self.preview_frames
        anim_fps = self.preview_fps

        if tiny_vae is not None:
            decoder_label = self.tiny_vae_name
        elif full_vae is not None:
            decoder_label = "VAE Decode"
        elif ltx_previewer is not None:
            decoder_label = "TAEHV-LTX" if self.vae is not None else "LTX-RGB"
        else:
            decoder_label = "Latent2RGB"

        if node_id is not None and PromptServer is not None:
            PromptServer.instance.send_sync(
                "bart_live_preview",
                {
                    "node_id": node_id,
                    "status": "running",
                    "step": 0,
                    "total": total_steps_init,
                    "elapsed_ms": 0,
                    "eta_ms": None,
                    "decoder": decoder_label,
                    "fps": anim_fps,
                    "has_audio": audio_vae is not None,
                },
                PromptServer.instance.client_id,
            )

        encoder = _AsyncPreviewEncoder()
        original_callback = callback

        def produce_frames(x0_view):
            nonlocal tiny_vae
            max_f = anim_frames if animate_video else 1
            if tiny_vae is not None:
                try:
                    frames, span = _tiny_vae_decode_frames(tiny_vae, x0_view, max_frames=max_f, compile_preview=compile_preview)
                    if frames is not None:
                        return frames, span
                except Exception as e:
                    logging.warning(f"[BART LivePreview] Tiny VAE selhal, přepínám na fallback: {e}")
                    tiny_vae = None
            if full_vae is not None:
                pil_frames = _full_vae_decode_to_pil(full_vae, x0_view, max_frames=max_f)
                if pil_frames:
                    return pil_frames, None
            if ltx_previewer is not None and x0_view.ndim == 5:
                try:
                    pil_frames = _ltx_decode_to_pil(ltx_previewer, x0_view, max_frames=max_f)
                    if pil_frames:
                        return pil_frames, None
                except Exception as e:
                    logging.warning(f"[BART LivePreview] LTX decode selhal: {e}")
            if animate_video and x0_view.ndim == 5:
                pil_frames = _decode_video_frames_l2rgb(x0_view, model_patcher.model.latent_format, anim_frames)
                if pil_frames:
                    return pil_frames, None
            if fallback_previewer is not None:
                try:
                    out = fallback_previewer.decode_latent_to_preview(x0_view)
                    if isinstance(out, Image.Image):
                        return [out], None
                except Exception:
                    pass
            return [], None

        def new_callback(step, x0, x, total_steps_):
            now = time.perf_counter()
            step_ms = (now - state["last_time"]) * 1000.0
            state["last_time"] = now
            state["step_ms_list"].append(step_ms)

            if len(state["step_ms_list"]) >= 2:
                recent = state["step_ms_list"][1:][-6:]
            else:
                recent = state["step_ms_list"]
            avg_ms = sum(recent) / max(1, len(recent))
            sent_step = step + 1
            rem_steps = max(0, total_steps_ - sent_step)
            eta_ms = avg_ms * rem_steps
            elapsed_ms = (now - start_time) * 1000.0
            # Send lightweight step telemetry even when a preview frame cannot be decoded.
            if node_id is not None and PromptServer is not None:
                try:
                    PromptServer.instance.send_sync("bart_live_preview", {"node_id":node_id,"status":"running","step":sent_step,"total":total_steps_,"elapsed_ms":round(elapsed_ms,1),"eta_ms":round(eta_ms,1),"decoder":decoder_label,"fps":anim_fps}, PromptServer.instance.client_id)
                except Exception:
                    pass

            # A full encoder queue would discard this frame after GPU VAE work.
            # Keep telemetry and original callback, skip only unusable preview.
            if not encoder.can_accept():
                print(f'[BART PERF R52] preview_backpressure_skip step={sent_step}',flush=True)
                if original_callback is not None:
                    original_callback(step, x0, x, total_steps_)
                return
            try:
                preview_started=time.perf_counter()
                x0_view = _normalize_packed_x0(x0, latent_shapes, num_keyframes)
                frames, span = produce_frames(x0_view)
                print(f'[BART PERF R52] preview_decode step={sent_step} seconds={time.perf_counter()-preview_started:.3f} decoder={decoder_label}',flush=True)
                if frames is not None and len(frames) > 0 and (sent_step == 3 or (sent_step == 2 and total_steps_ <= 4)):
                    try:
                        from ..native_cinema import temporal_r64 as _bart_r64
                        _anat_frames = [f.copy() if hasattr(f, 'copy') else f for f in frames]
                        _anat_step = int(sent_step)
                        def _run_anat_async(_fr=_anat_frames, _st=_anat_step):
                            try:
                                _bart_r64.publish_preview_anatomy(_fr, _st)
                            except Exception as _ae:
                                print(f'[BART R64 ANATOMY] async hook error: {_ae}', flush=True)
                        threading.Thread(target=_run_anat_async, name='bart_r64_anatomy', daemon=True).start()
                    except Exception as _anat_exc:
                        print(f'[BART R64 ANATOMY] preview hook error: {_anat_exc}', flush=True)

                audio_wave = None
                n_tokens = int(x0_view.shape[2]) if x0_view.ndim == 5 else 1
                if audio_vae is not None:
                    audio_latent = _packed_audio_latent(x0, latent_shapes)
                    if audio_latent is not None:
                        try:
                            audio_wave = decode_audio(audio_latent)
                        except Exception as e:
                            logging.warning(f"[BART LivePreview] Audio decode selhal: {e}")

                if frames is not None and len(frames) > 0 and node_id is not None and PromptServer is not None:
                    def _encode_and_send(
                        frames=frames,
                        span=span,
                        audio_wave=audio_wave,
                        n_tokens=n_tokens,
                        sent_step=sent_step,
                        total_steps_=total_steps_,
                        elapsed_ms=elapsed_ms,
                        eta_ms=eta_ms,
                        step_ms=step_ms,
                    ):
                        mat = _frames_to_arrays(frames, max_res) if isinstance(frames, torch.Tensor) else list(frames)
                        frac = _token_span_fraction(span, n_tokens, frame_pattern)
                        audio = None
                        fps_out = anim_fps
                        if audio_wave is not None and len(mat) > 1:
                            total_s = audio_wave.shape[1]
                            s0 = int(frac[0] * total_s)
                            s1 = max(int(frac[1] * total_s), s0 + max(1, audio_rate // 10))
                            clip = audio_wave[:, s0:s1]
                            if clip.shape[1] > 0:
                                audio = (clip, audio_rate)
                                fps_out = fractions.Fraction(len(mat) * audio_rate, clip.shape[1]).limit_denominator(1000)

                        b64, w_, h_, mime = None, 0, 0, None
                        if len(mat) > 1:
                            if _MP4_AVAILABLE:
                                b64, w_, h_ = _encode_mp4(mat, fps_out, max_res, audio=audio)
                                if b64:
                                    mime = "video/mp4"
                            if not b64:
                                audio = None
                                fps_out = anim_fps
                                b64, w_, h_ = _encode_animated_webp(mat, anim_fps, quality, max_res)
                                mime = "image/webp"
                        else:
                            pil_send = _as_pil(mat[0])
                            if max_res and max_res > 0 and (pil_send.width > max_res or pil_send.height > max_res):
                                pil_send = ImageOps.contain(pil_send, (max_res, max_res), Image.LANCZOS)
                            buf = pyio.BytesIO()
                            pil_send.save(buf, format="JPEG", quality=quality)
                            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                            w_, h_ = pil_send.width, pil_send.height
                            mime = "image/jpeg"

                        if not b64 or encoder.cancelled.is_set():
                            return

                        PromptServer.instance.send_sync(
                            "bart_live_preview",
                            {
                                "node_id": node_id,
                                "status": "running",
                                "image": b64,
                                "mime": mime,
                                "w": w_,
                                "h": h_,
                                "step": sent_step,
                                "total": total_steps_,
                                "step_ms": round(step_ms, 1),
                                "elapsed_ms": round(elapsed_ms, 1),
                                "eta_ms": round(eta_ms, 1),
                                "fps": round(float(fps_out), 1),
                                "decoder": decoder_label,
                                "has_audio": audio is not None,
                            },
                            PromptServer.instance.client_id,
                        )

                    encoder.submit(_encode_and_send)
            except Exception as e:
                logging.warning(f"[BART LivePreview] Chyba náhledu: {e}")

            if original_callback is not None:
                original_callback(step, x0, x, total_steps_)

        prev_methods = []
        if self.suppress_default:
            targets = [latent_preview.LatentPreviewer]
            stack = list(latent_preview.LatentPreviewer.__subclasses__())
            while stack:
                cls = stack.pop()
                targets.append(cls)
                stack.extend(cls.__subclasses__())
            for cls in targets:
                if "decode_latent_to_preview_image" in cls.__dict__:
                    prev_methods.append((cls, cls.__dict__["decode_latent_to_preview_image"]))
                    cls.decode_latent_to_preview_image = _suppressed_preview_image

        completed = False
        try:
            state["last_time"] = time.perf_counter()
            result = executor(
                noise, latent_image, sampler, sigmas, denoise_mask,
                new_callback, disable_pbar, seed, latent_shapes=latent_shapes,
            )
            completed = True
            return result
        finally:
            encoder.shutdown(drain_timeout=5.0)
            for cls, prev in prev_methods:
                cls.decode_latent_to_preview_image = prev
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if vae_restore_device is not None and self.vae is not None:
                try:
                    self.vae.first_stage_model.to(vae_restore_device)
                except Exception:
                    pass
            if node_id is not None and PromptServer is not None:
                total_elapsed = (time.perf_counter() - start_time) * 1000.0
                PromptServer.instance.send_sync(
                    "bart_live_preview",
                    {
                        "node_id": node_id,
                        "status": "done" if completed else "error",
                        "elapsed_ms": round(total_elapsed, 1),
                        "eta_ms": 0,
                    },
                    PromptServer.instance.client_id,
                )


class BartLiveVideoPreview:
    @classmethod
    def INPUT_TYPES(cls):
        vae_approx = ["none"] + folder_paths.get_filename_list("vae_approx")
        default_tiny = "taeh3.safetensors" if "taeh3.safetensors" in vae_approx else "none"
        return {
            "required": {
                "model": ("MODEL",),
                "max_resolution": ("INT", {"default": 1280, "min": 0, "max": 4096, "step": 8}),
                "jpeg_quality": ("INT", {"default": 80, "min": 30, "max": 100, "step": 1}),
                "suppress_default_preview": ("BOOLEAN", {"default": True}),
                "preview_frames": ("INT", {"default": 120, "min": 1, "max": 1024, "step": 1}),
                "preview_fps": ("INT", {"default": 24, "min": 1, "max": 60, "step": 1}),
                "tiny_vae": (vae_approx, {"default": default_tiny}),
            },
            "optional": {
                "vae": ("VAE",),
                "audio_vae": ("VAE",),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("MODEL",)
    FUNCTION = "attach"
    CATEGORY = f"{BART_TAG}/Preview"

    def attach(self, model, max_resolution, jpeg_quality, suppress_default_preview, preview_frames, preview_fps, tiny_vae, vae=None, audio_vae=None, unique_id=None):
        m = model.clone()
        m.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.OUTER_SAMPLE,
            "bart_live_preview",
            _BartPreviewWrapper(
                max_resolution,
                unique_id,
                jpeg_quality,
                suppress_default_preview,
                preview_frames,
                preview_fps,
                tiny_vae,
                vae=vae,
                audio_vae=audio_vae,
            ),
        )
        return (m,)


NODE_CLASS_MAPPINGS = {
    "BartLiveVideoPreview": BartLiveVideoPreview,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BartLiveVideoPreview": f"Live Video Preview {BART_TAG}",
}
