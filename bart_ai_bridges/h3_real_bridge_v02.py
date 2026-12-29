"""BART H3 Real AI Bridge V0.2 -- ONE learned Qwen3-VL consultation, TWO audited verdicts.

This module intentionally does not implement a Qwen inference engine.  It calls an
explicitly installed H3 Qwen VL TextGen ComfyUI node, which combines the user's
existing 50-layer H3 CLIP with an independently installed compatible generation tail.
No simulation fallback, no latent edits, no production engine connections.
"""
from __future__ import annotations

import json
import time
from typing import Any
import numpy as np
import torch

from . import core

CATEGORY = 'BART / AI Director Lab / Real Qwen'

SYSTEM = '''Jsi vizuální poradce BART Cinema. Dostáváš časově seřazené obrázky z konce dokončeného klipu (a případně schválenou kvalitativní referenci) a přísné JSON zadání. Zvaž nezbytnou délku SOUVISLÉHO koncového videa pro návaznost pohybu, identity, kamery a scény. Zároveň posuď nechtěnou degradaci jasu, kontrastu, detailů a identity, rozliš ji od plánovaného stmívání. Pokud nevíš, přiznej nejistotu. Nevymýšlej kvalitu detailů, kterou z obrázků nevidíš. Odpověz jediným platným JSON objektem bez Markdownu, se dvěma klíči "motion" a "quality". motion: {"task":"motion","status":"ok","recommended_frames":5|22|39,"confidence":0.0,"reason":"důvod","signals":["camera_motion"],"risk":"low"|"medium"|"high"}. quality: {"task":"quality","status":"ok","assessment":"stable"|"degraded"|"intentional"|"uncertain","confidence":0.0,"reason":"důvod","brightness_drift":false,"contrast_drift":false,"detail_loss":false}. Vybírej pouze čísla z allowed_lengths v zadání. Nezvyšuj confidence bez důkazu. Při pochybnosti zvol assessment uncertain, nebo risk high. Do not output chain of thought.'''


def _get_generator():
    """Resolve ComfyUI's registered third-party generator at runtime, never on import."""
    import nodes  # ComfyUI runtime; intentionally lazy for CPU tests
    cls = getattr(nodes, 'NODE_CLASS_MAPPINGS', {}).get('H3QwenVLGenerateText')
    if cls is None:
        raise RuntimeError('Chybí H3QwenVLGenerateText. Nainstaluj kompatibilní H3-Qwen3VL-TextGen; bez něj nepoužívej modelový režim.')
    return cls()


def _image_batch(packet: dict, max_images: int = 5) -> torch.Tensor:
    """CPU-only small previews; chronologically ordered, optional anchor is last.

    Never mutate the original IMAGE tensor.  The model's text prompt names the
    last image as an anchor if present so it is not misread as the next video frame.
    """
    v = core.as_numpy(packet['frames'])
    e = packet['evidence']
    idx = sorted(set((max(0, len(v) - 39), max(0, len(v) - 22), max(0, len(v) - 5), len(v) - 1)))
    # Keep terminal frame even when number of unique positions is smaller.
    selected = [core.thumb_rgb(v[i], side=128) for i in idx]
    if packet.get('anchor') is not None:
        anchor = core.as_numpy(packet['anchor'], min_frames=1)
        selected.append(core.thumb_rgb(anchor[-1], side=128))
    if not 1 <= len(selected) <= max_images:
        raise core.ProtocolError('Příliš mnoho referenčních obrázků.')
    x = np.stack([np.asarray(img, dtype=np.float32) / 255.0 for img in selected], axis=0)
    return torch.from_numpy(np.ascontiguousarray(x))


def _prompt(packet: dict) -> str:
    payload = {
        'protocol': 'BART-H3-AI-V02',
        'motion': core.public_request(packet, 'motion'),
        'quality': core.public_request(packet, 'quality'),
        'image_order': 'ordered last-clip frames (oldest to newest)' + ('; final image = separate approved anchor' if packet.get('anchor') is not None else ''),
        'requested_output': 'one JSON object with motion and quality keys only',
    }
    return json.dumps(payload, ensure_ascii=False, separators=(',',':'))


def _parse_combined(packet: dict, raw: str, *, elapsed_ms: float, model_report: str='') -> tuple[dict,dict]:
    obj = core._parse_json_response(raw)
    if set(obj) != {'motion','quality'}:
        raise core.ProtocolError('Model nevrátil přesně motion a quality.')
    motion = core.validate_verdict(packet, 'motion', obj['motion'])
    quality = core.validate_verdict(packet, 'quality', obj['quality'])
    for result in (motion,quality):
        result.update({'ok': True,'source':'H3_QWEN_VL_GENERATION_TAIL','protocol':core.VERSION,
                       'elapsed_ms': round(elapsed_ms,3),'model_report':model_report[:500]})
    return motion,quality


def _hold(reason: str, elapsed_ms:float=0) -> tuple[dict,dict,str]:
    info = {'ok':False,'source':'H3_QWEN_VL_GENERATION_TAIL','protocol':core.VERSION,
            'elapsed_ms':round(elapsed_ms,3),'reason':reason[:400]}
    motion={**info,'task':'motion'}
    quality={**info,'task':'quality'}
    return motion,quality,core.report_json({'status':'HOLD','reason':reason,'elapsed_ms':round(elapsed_ms,3)})


class BartAIH3QwenConsultV02:
    """One actual model inference, two strictly validated results for existing V0.1 selectors."""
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
            'max_new_tokens': ('INT',{'default':360,'min':120,'max':768}),
        }}

    def run(self, request_packet, clip, tail_clip, max_new_tokens=360):
        started=time.perf_counter()
        try:
            if request_packet.get('version') != core.VERSION:
                raise core.ProtocolError('Nesouhlasí verze BART packetu.')
            if request_packet.get('simulation_authorized'):
                raise core.ProtocolError('Produkční modelový Bridge odmítá simulation_authorized=true. Změň na false.')
            gen=_get_generator()
            imgs=_image_batch(request_packet)
            result=gen.generate_text(
                clip=clip, tail_clip=tail_clip,
                system_prompt=SYSTEM,prompt=_prompt(request_packet),
                max_new_tokens=int(max_new_tokens),sampling='deterministic',temperature=0.1,
                top_k=1,top_p=1.0,min_p=0.0,repetition_penalty=1.0,
                presence_penalty=0.0,seed=0,thinking=False,
                image_batch_mode='all images from start',max_images=len(imgs),
                clean_output=True,image=imgs)
            if not isinstance(result,(tuple,list)) or not isinstance(result[0],str):
                raise core.ProtocolError('H3 generátor nevrátil textovou odpověď.')
            report=result[4] if len(result)>4 else ''
            elapsed=(time.perf_counter()-started)*1000
            motion,quality=_parse_combined(request_packet,result[0],elapsed_ms=elapsed,model_report=str(report))
            print(f'[BART REAL H3 AI] source=H3_QWEN_VL_GENERATION_TAIL motion={motion["recommended_frames"]} quality={quality["assessment"]} ms={elapsed:.1f}')
            audit=core.report_json({'status':'VALID_REAL_MODEL_OUTPUT','provenance':'H3_QWEN_VL_GENERATION_TAIL',
                                    'elapsed_ms':round(elapsed,3),'motion':motion,'quality':quality})
            return motion,quality,audit
        except Exception as exc:
            # fail-closed. Never substitute canned/scenario values for learned inference.
            elapsed=(time.perf_counter()-started)*1000
            reason=f'{type(exc).__name__}: {exc}'
            print(f'[BART REAL H3 AI] HOLD {reason[:250]}')
            return _hold(reason,elapsed)

NODE_CLASS_MAPPINGS={'BartAIH3QwenConsultV02':BartAIH3QwenConsultV02}
NODE_DISPLAY_NAME_MAPPINGS={'BartAIH3QwenConsultV02':'H3 Qwen AI Consultation — BART'}

class BartAIH3AuditOutputV02:
    """An output node so the complete real-model lab graph executes without H3 rendering."""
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
        }}
    def run(self,request_packet,motion_plan,quality_policy):
        ready=bool(motion_plan.get('ready') and quality_policy.get('ready'))
        report={
          'status':'READY_FOR_REVIEW' if ready else 'HOLD',
          'clip_index':request_packet['clip_index'],
          'reference_frames':motion_plan.get('reference_frames') if ready else 0,
          'motion':{k:v for k,v in motion_plan.items() if k != 'selected_frames'},
          'quality':quality_policy,
          'important':'LAB ONLY — the decision is NOT wired into H3 production motor; no latent edits',
        }
        output=core.report_json(report)
        print('[BART H3 REAL AI AUDIT] '+output.replace('\n',' ')[:1800])
        return {'ui':{'text':[output]},'result':(output,)}

NODE_CLASS_MAPPINGS['BartAIH3AuditOutputV02']=BartAIH3AuditOutputV02
NODE_DISPLAY_NAME_MAPPINGS['BartAIH3AuditOutputV02']='H3 AI Decision Audit — BART'
