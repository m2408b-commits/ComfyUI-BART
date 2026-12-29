"""BART H3 CPU-first conditional real Qwen consultation V0.5 (LAB ONLY).

CPU metrics do not claim VLM reasoning. Skipped inference ALWAYS returns HOLD.
Qwen requests are only made in explicit GPU_ALWAYS or GPU_ON_ALERT on objective
warning; lazy CLIP / tail inputs avoid model loading for CPU-only paths.
"""
from __future__ import annotations

import json
import time
import numpy as np
import torch

from . import core
from .h3_real_bridge_v02 import _get_generator, _hold
from .h3_temporal_bridge_v04 import (
    SOURCE, SYSTEM_EN, _prompt, _parse,
)

CATEGORY = 'BART / AI Director Lab / Real Qwen'
MODES = ('CPU_ONLY', 'GPU_ON_ALERT', 'GPU_ALWAYS')


def _small_gray(frame, side=96):
    rgb = np.asarray(core.thumb_rgb(frame, side=side), dtype=np.float32) / 255.0
    return rgb[..., 0]*0.2126 + rgb[..., 1]*0.7152 + rgb[..., 2]*0.0722


def _stats(frame):
    gray = _small_gray(frame)
    contrast = float(np.percentile(gray, 90) - np.percentile(gray, 10))
    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    # High-frequency energy: not a reliable fine-detail score; only an alert proxy.
    sharpness = float(np.mean(np.abs(gx)) + np.mean(np.abs(gy)))
    return {'luma':float(gray.mean()),'contrast':contrast,'edge_energy':sharpness}


def cpu_preflight(packet):
    """Cheap deterministic read-only screen on video frames. Never grants model approval."""
    frames = core.as_numpy(packet['frames'])
    last = _stats(frames[-1]); n=len(frames)
    earlier = _stats(frames[max(0,n-22)])
    anchor = None
    if packet.get('anchor') is not None:
        anchor_frames = core.as_numpy(packet['anchor'],min_frames=1)
        anchor = _stats(anchor_frames[-1])
    reference = anchor or earlier
    def ratio(a,b):
        if abs(float(a))<0.0001 and abs(float(b))<0.0001:
            return 1.0  # equal near-zero levels are not a measurable loss
        if float(b)<0.0001:
            return 999.0  # from near-zero baseline; do not infer 'loss'
        return round(float(a) / float(b),4)
    ratios={k+'_ratio':ratio(last[k],reference[k]) for k in ('luma','contrast','edge_energy')}
    change = float(np.mean(np.abs(_small_gray(frames[max(0,n-5)]) - _small_gray(frames[-1]))))
    alerts=[]
    # These are warnings, not confident semantic judgements about intended light.
    if packet.get('intent')=='continue':
        if ratios['luma_ratio']<0.82: alerts.append('POSSIBLE_DARKENING')
        if ratios['luma_ratio']>1.40: alerts.append('POSSIBLE_BRIGHTENING')
        if ratios['contrast_ratio']<0.72:alerts.append('POSSIBLE_CONTRAST_LOSS')
        if ratios['edge_energy_ratio']<0.65: alerts.append('POSSIBLE_DETAIL_LOSS')
    if change>0.14:alerts.append('HIGH_LAST_FRAME_CHANGE')
    report={
        'protocol':'BART-H3-AI-FAST-HYBRID-V05',
        'clip_index':packet.get('clip_index'),
        'basis':'CPU_NUMERIC_PRECHECK_NOT_LEARNED_AI',
        'samples':{'reference':'PREVIOUS_APPROVED_LAST' if anchor else 'CURRENT_AT_MINUS22',
                   'current_last_index':n-1,'frame_count':n},
        'last':{k:round(v,5) for k,v in last.items()},
        'reference':{k:round(v,5) for k,v in reference.items()},
        'ratios':ratios,'last_five_change':round(change,5),
        'alerts':alerts,
        'needs_visual_review':bool(alerts),
        'limitations':'CPU metrics cannot determine narrative motion/intent, identity, or verify eyelash/skin detail.'}
    return report


def _three_image_batch(packet,side):
    """3 image preview: prior anchor, current earlier, current last (or 3 current)."""
    video=core.as_numpy(packet['frames']);n=len(video)
    has_anchor=packet.get('anchor') is not None
    current_indices=sorted(set((max(0,n-22),n-1))) if has_anchor else sorted(set((max(0,n-39),max(0,n-5),n-1)))
    if len(current_indices)<2:
        raise core.ProtocolError('Not enough current-frame evidence')
    images=[];mapping=[];curr=[]
    if has_anchor:
        prev=core.as_numpy(packet['anchor'],min_frames=1)
        images.append(core.thumb_rgb(prev[-1],side=side))
        mapping.append({'id':'P1','image_position':1,'kind':'PRIOR_APPROVED_ANCHOR',
                        'clip':'PREVIOUS_CLIP','motion_timeline':False,
                        'role':'QUALITY_REFERENCE_ONLY_NOT_FUTURE_FRAME'})
    for i,src in enumerate(current_indices):
        label=f'P{i+(2 if has_anchor else 1)}'
        curr.append(label)
        images.append(core.thumb_rgb(video[src],side=side))
        mapping.append({'id':label,'image_position':len(images),'kind':'CURRENT_CLIP_FRAME',
                        'clip_index':packet['clip_index'],'source_index':src,'motion_timeline':True,
                        'is_latest':src==n-1})
    t=np.stack([np.asarray(x,dtype=np.float32)/255.0 for x in images],axis=0)
    return torch.from_numpy(np.ascontiguousarray(t)),mapping,curr


class BartAIH3FastHybridV05:
    """CPU alert screen with truly lazy Qwen model inputs on skipped runs."""
    CATEGORY=CATEGORY
    FUNCTION='run'
    RETURN_TYPES=('BART_AI_MOTION_VERDICT','BART_AI_QUALITY_VERDICT','STRING')
    RETURN_NAMES=('model_motion_verdict','model_quality_verdict','audit_report')

    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{
            'request_packet':('BART_AI_PACKET',),
            'mode':(MODES,{'default':'GPU_ON_ALERT'}),
            'model_images':('INT',{'default':3,'min':3,'max':5,'step':2}),
            'max_new_tokens':('INT',{'default':360,'min':240,'max':768}),
            'preview_side':('INT',{'default':128,'min':96,'max':160,'step':32}),
        },'optional':{
            'clip':('CLIP',{'lazy':True}),
            'tail_clip':('MINIMAX_H3_GENERATION_TAIL',{'lazy':True}),
        }}

    def check_lazy_status(self,request_packet,mode,model_images,max_new_tokens,preview_side,clip=None,tail_clip=None):
        # On CPU skip paths these upstream model loaders are NOT evaluated.
        try:
            request_cpu = cpu_preflight(request_packet)
            ask = mode=='GPU_ALWAYS' or (mode=='GPU_ON_ALERT' and request_cpu['needs_visual_review'])
        except Exception:
            return []  # Fail closed in run(), don't load 32B model just to report error.
        if not ask:return []
        return (["clip"] if clip is None else [])+(["tail_clip"] if tail_clip is None else [])

    def run(self,request_packet,mode='GPU_ON_ALERT',model_images=3,max_new_tokens=360,
            preview_side=128,clip=None,tail_clip=None):
        started=time.perf_counter()
        try:
            if request_packet.get('version')!=core.VERSION or request_packet.get('simulation_authorized'):
                raise core.ProtocolError('Invalid or simulated BART packet.')
            if mode not in MODES:raise core.ProtocolError('Unknown consultation mode')
            cpu=cpu_preflight(request_packet)
            cpu_ms=(time.perf_counter()-started)*1000
            print(f'[BART FAST V05 CPU] clip={request_packet.get("clip_index")} alerts={cpu["alerts"]} cpu_ms={cpu_ms:.2f}')
            use_gpu=(mode=='GPU_ALWAYS' or (mode=='GPU_ON_ALERT' and cpu['needs_visual_review']))
            if not use_gpu:
                why='CPU_ONLY' if mode=='CPU_ONLY' else 'CPU_NO_ALERT_GPU_SKIPPED'
                motion,quality,_ = _hold(why,(time.perf_counter()-started)*1000)
                report=core.report_json({'status':'CPU_PROVISIONAL_HOLD','reason':why,
                     'cpu':cpu,'elapsed_ms':round((time.perf_counter()-started)*1000,3),
                     'important':'No model inference. This is NOT a ready motion plan; never treat as AI approval.'})
                print('[BART FAST V05] CPU_ONLY_HOLD (GPU not invoked)')
                return motion,quality,report
            if clip is None or tail_clip is None:
                raise core.ProtocolError('GPU consultation required but CLIP or generation tail is missing.')
            if int(model_images)==3:
                imgs,mapping,current=_three_image_batch(request_packet,int(preview_side))
            elif int(model_images)==5:
                from .h3_temporal_bridge_v04 import _image_map_and_batch
                imgs,mapping,current=_image_map_and_batch(request_packet,side=int(preview_side))
            else:raise core.ProtocolError('Only model_images=3 or 5 supported')
            qwen_start=time.perf_counter()
            result=_get_generator().generate_text(
                clip=clip,tail_clip=tail_clip,system_prompt=SYSTEM_EN,
                prompt=_prompt(request_packet,mapping,current),
                max_new_tokens=int(max_new_tokens),sampling='deterministic',temperature=0.1,
                top_k=1,top_p=1.0,min_p=0.0,repetition_penalty=1.0,
                presence_penalty=0.0,seed=0,thinking=False,
                image_batch_mode='all images from start',max_images=len(imgs),
                clean_output=True,image=imgs)
            gpu_ms=(time.perf_counter()-qwen_start)*1000
            if not isinstance(result,(tuple,list)) or not result or not isinstance(result[0],str):
                raise core.ProtocolError('Qwen returned no valid text.')
            elapsed=(time.perf_counter()-started)*1000
            motion,quality=_parse(request_packet,result[0],mapping,current,elapsed,
                                  str(result[4]) if len(result)>4 else '')
            audit=core.report_json({'status':'VALID_REAL_MODEL_OUTPUT','provenance':SOURCE,
                   'temporal_mapping':'VALIDATED_STRUCTURAL_ROLES','frame_map':mapping,
                   'frame_evidence':motion['frame_evidence'],'elapsed_ms':round(elapsed,3),
                   'cpu':cpu,'cpu_ms':round(cpu_ms,3),'model_call_ms':round(gpu_ms,3),
                   'model_images':len(imgs),'consultation_mode':mode,
                   'important':'LAB ONLY. CPU preflight is not AI and no latent edits performed.'})
            print(f'[BART FAST V05] VALID motion={motion["recommended_frames"]} quality={quality["assessment"]} model_ms={gpu_ms:.1f} full_ms={elapsed:.1f}')
            return motion,quality,audit
        except Exception as exc:
            ms=(time.perf_counter()-started)*1000
            why=f'{type(exc).__name__}: {exc}'
            print('[BART FAST V05] HOLD '+why[:250])
            return _hold(why,ms)

NODE_CLASS_MAPPINGS={'BartAIH3FastHybridV05':BartAIH3FastHybridV05}
NODE_DISPLAY_NAME_MAPPINGS={'BartAIH3FastHybridV05':'H3 Fast Hybrid CPU + Qwen V0.5 — BART'}
