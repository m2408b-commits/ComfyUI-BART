"""BART AI Real Video Input V0.3 — read-only, real decoded frames.

The loader does NOT generate, alter or approve images. It keeps only the latest
frames in chronological order and exposes the final real frame as a quality
reference for another clip. It never writes to the production BART memory.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
import json
import numpy as np
import torch

CATEGORY = 'BART / AI Director Lab / Real Qwen'
_EXTENSIONS = {'.mp4', '.mov', '.mkv', '.webm', '.avi'}


def resolve_video_path(root, filename: str) -> Path:
    """Allow only files inside the selected ComfyUI input/output directory."""
    if not isinstance(filename, str) or not filename.strip() or '\x00' in filename:
        raise ValueError('Zadej název MP4 souboru.')
    value = Path(filename.replace('\\', '/'))
    if value.is_absolute() or any(piece in ('..', '.') for piece in value.parts):
        raise ValueError('Soubor musí ležet v ComfyUI input/output, bez absolutní cesty a bez ..')
    if value.suffix.lower() not in _EXTENSIONS:
        raise ValueError('Nepodporovaný typ videa. Povolené: MP4/MOV/MKV/WEBM/AVI.')
    root = Path(root).resolve()
    resolved = (root / value).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError('Odmítnuta cesta mimo určenou složku.')
    if not resolved.is_file():
        raise FileNotFoundError(f'Video neexistuje: {resolved}')
    return resolved


def decode_tail(path: Path, *, max_frames: int=120, max_side: int=448):
    """Decode the last N ACTUAL frames, preserving chronological order and last frame.

    Returns [T,H,W,3] float32 in [0,1] and metadata. No duplication or
    interpolation. Tail buffering keeps RAM bounded even for long inputs.
    """
    if not 5 <= int(max_frames) <= 240:
        raise ValueError('max_frames mimo rozsah 5..240')
    if not 192 <= int(max_side) <= 1024:
        raise ValueError('max_side mimo rozsah 192..1024')
    import cv2  # lazy: missing OpenCV must not break ComfyUI-BART node registration
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f'OpenCV nedokáže otevřít video: {path.name}')
    queue = deque(maxlen=int(max_frames))
    seen = 0
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    width = 0
    height = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
                raise RuntimeError('Neplatný dekódovaný snímek.')
            if seen == 0:
                height,width = frame.shape[:2]
            h,w = frame.shape[:2]
            scale = min(1.0, float(max_side)/max(h,w))
            if scale < 1:
                dstw, dsth = max(8,int(round(w*scale))),max(8,int(round(h*scale)))
                frame = cv2.resize(frame, (dstw,dsth), interpolation=cv2.INTER_AREA)
            queue.append(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            seen += 1
    finally:
        cap.release()
    if len(queue) < 5:
        raise RuntimeError('Video má méně než pět dekódovatelných snímků.')
    tensor = torch.from_numpy(np.stack(queue,axis=0).astype(np.float32)/255.0)
    start = seen - len(queue)
    metadata = {'filename':path.name,'frames_in_file':seen,
                'frames_loaded':len(queue),'first_source_index':start,
                'last_source_index':seen-1,'fps':round(fps,3),
                'source_width':width,'source_height':height,
                'mode':'READ_ONLY_REAL_VIDEO','no_interpolation':True}
    return tensor,metadata

class BartAIRealVideoInputV03:
    CATEGORY=CATEGORY
    FUNCTION='load'
    RETURN_TYPES=('IMAGE','IMAGE','STRING')
    RETURN_NAMES=('real_video_frames','last_real_frame','source_report')
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'source_folder': (['input','output'],),
            'video_filename': ('STRING', {'default':'BART_clip_02.mp4'}),
            'max_frames': ('INT', {'default':120,'min':5,'max':240,'step':1}),
            'max_side': ('INT', {'default':448,'min':192,'max':1024,'step':32}),
        }}
    @classmethod
    def IS_CHANGED(cls, source_folder, video_filename, max_frames, max_side):
        """Avoid stale cached answers when an MP4 is replaced in-place."""
        try:
            import folder_paths
            root = folder_paths.get_input_directory() if source_folder=='input' else folder_paths.get_output_directory()
            p=resolve_video_path(root,video_filename)
            st=p.stat()
            return f'{p}:{st.st_size}:{st.st_mtime_ns}:{max_frames}:{max_side}'
        except Exception:
            return float('nan')
    def load(self,source_folder,video_filename,max_frames=120,max_side=448):
        import folder_paths  # ComfyUI-owned directory selection, lazy import.
        root=folder_paths.get_input_directory() if source_folder=='input' else folder_paths.get_output_directory()
        p=resolve_video_path(root,video_filename)
        images,info=decode_tail(p,max_frames=max_frames,max_side=max_side)
        print(f'[BART REAL VIDEO] {info["filename"]} frames={info["frames_loaded"]}/{info["frames_in_file"]} range={info["first_source_index"]}..{info["last_source_index"]} READ-ONLY')
        return images,images[-1:].clone(),json.dumps(info,ensure_ascii=False)

NODE_CLASS_MAPPINGS={'BartAIRealVideoInputV03':BartAIRealVideoInputV03}
NODE_DISPLAY_NAME_MAPPINGS={'BartAIRealVideoInputV03':'Real Video Frames — BART'}
