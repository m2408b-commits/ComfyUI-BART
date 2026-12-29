"""BART H3 temporal-grounded Qwen consultation V0.4. LAB ONLY, no sampler edits.

P1 = reference anchor from a PREVIOUS approved clip, when supplied.
P2..P5 = frames of the CURRENT clip in ascending source-index order.

The structural source-role acknowledgement is a safety gate, not evidence that a
learned model has understood the scene correctly. It prevents accepting obvious
anchor-as-future mislabelling, without automatically modifying video/latents.
"""
from __future__ import annotations

import json
import time
import numpy as np
import torch

from . import core
from .h3_real_bridge_v02 import _get_generator, _hold

CATEGORY = 'BART / AI Director Lab / Real Qwen'
SOURCE = 'H3_QWEN_VL_GENERATION_TAIL'

# Explicitly English and strict: model gets image batch in the SAME order as frame map.
SYSTEM_EN = '''You are BART Cinema's temporal visual consultant. Images are NOT all one continuous timeline.
Read the exact image_map in the user's JSON before interpreting any image.
When image_map marks an image as PRIOR_APPROVED_ANCHOR, it belongs to an EARLIER clip and is a separate quality reference only. NEVER describe an anchor as the final frame or future continuation of the current clip. ONLY CURRENT_CLIP_FRAME images are the current clip, in chronological order. Judge current motion from those images only, using the image marked is_latest as the final frame. If NO anchor exists, P1 is a normal current-clip frame.
Use the prior anchor only for cautious quality comparison; distinguish moving camera or intended lighting changes from accidental degradation. Images are 128px previews: do not claim fine skin or eyelash quality is verified.
Recommend the shortest CONTIGUOUS ending reference length (only allowed_lengths, not a selection of sparse sampled pictures). If unable to justify a safe decision, lower confidence, use high risk, or mark quality uncertain.
Return a SINGLE valid JSON object, no Markdown, no commentary, no thinking. Required exact top-level keys: motion, quality, frame_evidence.
motion: {"task":"motion","status":"ok","recommended_frames":5|22|39,"confidence":0.0,"reason":"brief reason","signals":["camera_motion"],"risk":"low"|"medium"|"high"}.
quality: {"task":"quality","status":"ok","assessment":"stable"|"degraded"|"intentional"|"uncertain","confidence":0.0,"reason":"brief reason","brightness_drift":false,"contrast_drift":false,"detail_loss":false}.
frame_evidence: {"anchor_id":"P1" or null,"current_ids":[the exact current-clip IDs in order],"motion_from":[first or other current ID, latest current ID],"quality_from":[anchor ID if any, latest current ID],"anchor_is_prior":true or false}.
Use ONLY exact IDs shown in image_map. motion_from must name at least two current-clip images including its LAST one. quality_from must name the last current-clip image; if an anchor is present it must name the anchor too. Do not copy the anchor into motion_from. Do not invent indices.''' 


def _image_map_and_batch(packet: dict, side: int = 128):
    """Build images + deterministic prompt map from a single source of truth.

    Current images sampled sparsely only FOR MODEL EVIDENCE; returned H3 reference
    is ALWAYS a contiguous slice of the unchanged original current clip.
    """
    if int(side) not in (96,128,160):
        raise core.ProtocolError('preview_side must be 96, 128 or 160')
    frames = core.as_numpy(packet['frames'])
    n = len(frames)
    idx = sorted(set((max(0,n-39),max(0,n-22),max(0,n-5),n-1)))
    has_anchor = packet.get('anchor') is not None
    cur_start = 2 if has_anchor else 1
    frame_map=[]
    imgs=[]
    if has_anchor:
        anchor = core.as_numpy(packet['anchor'],min_frames=1)
        imgs.append(core.thumb_rgb(anchor[-1],side=side))
        frame_map.append({'id':'P1','image_position':1,'kind':'PRIOR_APPROVED_ANCHOR',
                          'clip':'PREVIOUS_CLIP','motion_timeline':False,
                          'role':'QUALITY_REFERENCE_ONLY_NOT_FUTURE_FRAME'})
    current=[]
    for i,source_index in enumerate(idx):
        fid=f'P{i+cur_start}'
        current.append(fid)
        imgs.append(core.thumb_rgb(frames[source_index],side=side))
        frame_map.append({'id':fid,'image_position':len(imgs),'kind':'CURRENT_CLIP_FRAME',
                         'clip_index':packet['clip_index'],'source_index':source_index,
                         'motion_timeline':True,
                         'is_latest':source_index==n-1})
    if not 2 <= len(current) <= 4 or len(imgs)>5:
        raise core.ProtocolError('Insufficient current frame evidence or too many model images.')
    x=np.stack([np.asarray(img,dtype=np.float32)/255.0 for img in imgs],axis=0)
    return torch.from_numpy(np.ascontiguousarray(x)), frame_map, current


def _model_request(packet: dict, task: str, frame_map: list) -> dict:
    """Preserve V0.1 safety constraints without implying every measured frame was shown."""
    req=core.public_request(packet,task)
    measurements=dict(req['measurements'])
    measurements.pop('positions',None)  # V0.1 computes extra stats from frame 0, not sent to Qwen
    measurements['current_images_actually_shown']=[{'id':f['id'],'source_index':f['source_index']}
                                                  for f in frame_map if f['kind']=='CURRENT_CLIP_FRAME']
    req['measurements']=measurements
    return req


def _prompt(packet: dict, frame_map: list, current: list) -> str:
    has_anchor=bool(frame_map and frame_map[0]['kind']=='PRIOR_APPROVED_ANCHOR')
    payload={
        'protocol':'BART-H3-AI-TEMPORAL-V04',
        'image_map':frame_map,
        'absolute_rule':'Images arrive IN IMAGE_POSITION ORDER, P1 first. Do not reorder them. Anchor is NOT a frame of current video.' if has_anchor else 'All images are current clip, in chronological order.',
        'motion_scope':{'only_current_ids':current,'last_current_id':current[-1],
                        'select_contiguous_tail_of_full_video':True},
        'quality_scope':{'prior_anchor_id':'P1' if has_anchor else None,
                         'last_current_id':current[-1],
                         'previews_are_low_resolution':True},
        'motion_request':_model_request(packet,'motion',frame_map),
        'quality_request':_model_request(packet,'quality',frame_map),
        'frame_evidence_instruction':{
            'anchor_id':'P1' if has_anchor else None,
            'current_ids':current,
            'motion_from':'at least 2 current image ids, MUST include latest; DO NOT include anchor',
            'quality_from':'include latest; include P1 when anchor present',
            'anchor_is_prior':has_anchor,
        },
        'response':'Exactly one JSON object with motion, quality, frame_evidence; reasons in concise English.',
    }
    return json.dumps(payload,ensure_ascii=True,separators=(',',':'))


def _validate_evidence(obj: dict, frame_map: list, current: list) -> dict:
    if not isinstance(obj,dict):
        raise core.ProtocolError('frame_evidence must be a JSON object.')
    required={'anchor_id','current_ids','motion_from','quality_from','anchor_is_prior'}
    if set(obj)!=required:
        raise core.ProtocolError('frame_evidence fields missing or extra.')
    anchor='P1' if frame_map[0]['kind']=='PRIOR_APPROVED_ANCHOR' else None
    if obj['anchor_id']!=anchor or type(obj['anchor_is_prior']) is not bool or obj['anchor_is_prior']!=(anchor is not None):
        raise core.ProtocolError('Incorrect prior-anchor acknowledgement.')
    if obj['current_ids']!=current:
        raise core.ProtocolError('Wrong current-frame order or role mapping.')
    last=current[-1]
    motions=obj['motion_from']; qualities=obj['quality_from']
    if not isinstance(motions,list) or len(motions)<2 or len(motions)>len(current) or len(set(map(str,motions)))!=len(motions):
        raise core.ProtocolError('Motion evidence must name 2-4 unique current frames.')
    if any(type(x) is not str or x not in current for x in motions) or last not in motions:
        raise core.ProtocolError('Motion evidence mixes anchor with the current timeline or omits latest frame.')
    if motions!=sorted(motions,key=current.index):
        raise core.ProtocolError('Motion evidence out of chronological order.')
    allowed=([anchor] if anchor else [])+current
    if not isinstance(qualities,list) or not qualities or len(qualities)>len(allowed) or any(type(x) is not str or x not in allowed for x in qualities):
        raise core.ProtocolError('Quality evidence IDs invalid.')
    if len(set(qualities))!=len(qualities) or last not in qualities or (anchor is not None and anchor not in qualities):
        raise core.ProtocolError('Quality evidence must compare anchor and latest current image.')
    return obj


def _parse(packet:dict,raw:str,frame_map:list,current:list,elapsed_ms:float,model_report:str=''):
    obj=core._parse_json_response(raw)
    if set(obj) != {'motion','quality','frame_evidence'}:
        raise core.ProtocolError('Model did not return exactly motion, quality, frame_evidence.')
    fe=_validate_evidence(obj['frame_evidence'],frame_map,current)
    motion=core.validate_verdict(packet,'motion',obj['motion'])
    quality=core.validate_verdict(packet,'quality',obj['quality'])
    for verdict in (motion,quality):
        verdict.update({'ok':True,'source':SOURCE,'protocol':core.VERSION,
                        'elapsed_ms':round(elapsed_ms,3),'model_report':model_report[:500],
                        'temporal_protocol':'BART-H3-AI-TEMPORAL-V04',
                        'frame_evidence':fe})
    return motion,quality


class BartAIH3QwenTemporalV04:
    CATEGORY=CATEGORY
    FUNCTION='run'
    RETURN_TYPES=('BART_AI_MOTION_VERDICT','BART_AI_QUALITY_VERDICT','STRING')
    RETURN_NAMES=('model_motion_verdict','model_quality_verdict','audit_report')
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'request_packet': ('BART_AI_PACKET',),
            'clip': ('CLIP',),
            'tail_clip': ('MINIMAX_H3_GENERATION_TAIL',),
            'max_new_tokens': ('INT',{'default':420,'min':240,'max':768}),
            'preview_side': ('INT', {'default':128,'min':96,'max':160,'step':32}),
        }}

    def run(self,request_packet,clip,tail_clip,max_new_tokens=420,preview_side=128):
        started=time.perf_counter()
        try:
            if request_packet.get('version')!=core.VERSION:
                raise core.ProtocolError('Incompatible packet protocol.')
            if request_packet.get('simulation_authorized'):
                raise core.ProtocolError('Live inference refuses simulation_authorized=true.')
            images,frame_map,current=_image_map_and_batch(request_packet,side=int(preview_side))
            prompt=_prompt(request_packet,frame_map,current)
            # Fail closed; do not invoke simulation backend under any circumstances.
            result=_get_generator().generate_text(
                clip=clip,tail_clip=tail_clip,system_prompt=SYSTEM_EN,prompt=prompt,
                max_new_tokens=int(max_new_tokens),sampling='deterministic',temperature=0.1,
                top_k=1,top_p=1.0,min_p=0.0,repetition_penalty=1.0,
                presence_penalty=0.0,seed=0,thinking=False,
                image_batch_mode='all images from start',max_images=len(images),
                clean_output=True,image=images)
            if not isinstance(result,(tuple,list)) or not result or not isinstance(result[0],str):
                raise core.ProtocolError('Model returned no JSON text.')
            elapsed=(time.perf_counter()-started)*1000
            report=str(result[4]) if len(result)>4 else ''
            motion,quality=_parse(request_packet,result[0],frame_map,current,elapsed,report)
            audit=core.report_json({'status':'VALID_REAL_MODEL_OUTPUT','provenance':SOURCE,
                                    'temporal_mapping':'VALIDATED_STRUCTURAL_ROLES',
                                    'frame_map':frame_map,'frame_evidence':motion['frame_evidence'],
                                    'elapsed_ms':round(elapsed,3),'motion':motion,'quality':quality,
                                    'important':'Structural mapping validated; image semantics not independently proven.'})
            print(f'[BART REAL H3 AI V04] FRAME_MAP '+json.dumps(frame_map,ensure_ascii=True,separators=(',',':')))
            print(f'[BART REAL H3 AI V04] VALID motion={motion["recommended_frames"]} quality={quality["assessment"]} ms={elapsed:.1f}')
            return motion,quality,audit
        except Exception as exc:
            elapsed=(time.perf_counter()-started)*1000
            reason=f'{type(exc).__name__}: {exc}'
            print('[BART REAL H3 AI V04] HOLD '+reason[:250])
            return _hold(reason,elapsed)


NODE_CLASS_MAPPINGS={'BartAIH3QwenTemporalV04':BartAIH3QwenTemporalV04}
NODE_DISPLAY_NAME_MAPPINGS={'BartAIH3QwenTemporalV04':'H3 Qwen Temporal AI V0.4 — BART'}

class BartAIH3TemporalAuditV04:
    """Final lab output; embeds MODEL's temporal role map, never edits H3 latents."""
    CATEGORY=CATEGORY
    FUNCTION='run'
    OUTPUT_NODE=True
    RETURN_TYPES=('STRING',)
    RETURN_NAMES=('audit_json',)
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'request_packet': ('BART_AI_PACKET',),
            'motion_plan': ('BART_AI_MOTION_PLAN',),
            'quality_policy': ('BART_AI_QUALITY_POLICY',),
            'model_audit': ('STRING',),
        }}

    def run(self,request_packet,motion_plan,quality_policy,model_audit):
        try:
            evidence=json.loads(model_audit)
            if not isinstance(evidence,dict):raise ValueError('model_audit not object')
            model_valid=(evidence.get('status')=='VALID_REAL_MODEL_OUTPUT' and
                         evidence.get('temporal_mapping')=='VALIDATED_STRUCTURAL_ROLES' and
                         evidence.get('provenance')==SOURCE)
        except (ValueError,TypeError,json.JSONDecodeError):
            evidence={'status':'MALFORMED_MODEL_AUDIT'};model_valid=False
        ready=bool(model_valid and motion_plan.get('ready') and quality_policy.get('ready'))
        report={
            'status':'READY_FOR_REVIEW' if ready else 'HOLD',
            'clip_index':request_packet.get('clip_index'),
            'reference_frames':motion_plan.get('reference_frames') if ready else 0,
            'motion':{k:v for k,v in motion_plan.items() if k!='selected_frames'},
            'quality':quality_policy,
            'model_temporal_audit':{
                'status':evidence.get('status'),
                'frame_map':evidence.get('frame_map'),
                'frame_evidence':evidence.get('frame_evidence'),
                'elapsed_ms':evidence.get('elapsed_ms'),
                'reason':evidence.get('reason') if not model_valid else None,
            },
            'important':'LAB ONLY; READY_FOR_REVIEW is not production approval. NO LATENT EDITS.',
        }
        output=core.report_json(report)
        print('[BART H3 TEMPORAL AUDIT V04] '+output.replace('\n',' ')[:2800])
        return {'ui':{'text':[output]},'result':(output,)}

NODE_CLASS_MAPPINGS['BartAIH3TemporalAuditV04']=BartAIH3TemporalAuditV04
NODE_DISPLAY_NAME_MAPPINGS['BartAIH3TemporalAuditV04']='H3 Temporal Decision Audit V0.4 — BART'
