"""BART H3 CPU-first proposal + optional real Qwen decision V0.6.

LAB ONLY. CPU paths NEVER return model-ok verdicts or trusted production references.
Master anchor is optional; when absent cumulative quality drift across many clips
cannot be measured. No video or latent edits; no global/process-persistent state.
"""
from __future__ import annotations

import json
import time
import numpy as np
import torch

from . import core
from .fast_hybrid_v05 import BartAIH3FastHybridV05, cpu_preflight
from .h3_temporal_bridge_v04 import SOURCE
from .h3_real_bridge_v02 import _hold

CATEGORY = 'BART / AI Director Lab / Real Qwen'
MODES = ('CPU_PREPARE', 'GPU_ON_ALERT', 'GPU_ALWAYS')
LENGTHS = (5,22,39)


def _sample_stats(frames, tail=3):
    arr=core.as_numpy(frames,min_frames=1)
    from .fast_hybrid_v05 import _stats
    window=arr[-min(tail,len(arr)):]
    points=[_stats(img) for img in window]
    return {k:float(np.median([p[k] for p in points])) for k in ('luma','contrast','edge_energy')}


def _ratio(current,ref):
    return round(current/max(ref,0.0001),4) if ref>=0.0001 else (1.0 if current<0.0001 else 999.0)


def cpu_proposal(packet, master_anchor=None):
    """Deterministic, cheap measurement. Proposed length is NEVER auto approval."""
    if packet.get('version') != core.VERSION or packet.get('simulation_authorized'):
        raise core.ProtocolError('Only genuine BART request packets are allowed')
    frames=core.as_numpy(packet['frames'])
    n=len(frames)
    current=_sample_stats(frames)
    prior=None
    if packet.get('anchor') is not None:
        prior=_sample_stats(packet['anchor'])
    master=_sample_stats(master_anchor) if master_anchor is not None else None
    # Preserve the existing V0.5 numerical warning policy as a second check.
    legacy=cpu_preflight(packet)
    alerts=list(legacy['alerts'])
    if prior is None:
        alerts.append('NO_PRIOR_APPROVED_ANCHOR')
    if packet.get('intent')!='continue':
        alerts.append('NON_CONTINUATION_INTENT')

    def compare(ref,name):
        r={k+'_ratio':_ratio(current[k],ref[k]) for k in current}
        if r['luma_ratio']<0.82:alerts.append(name+'_DARKENING')
        if r['luma_ratio']>1.40:alerts.append(name+'_BRIGHTENING')
        if r['contrast_ratio']<0.72:alerts.append(name+'_CONTRAST_LOSS')
        if r['edge_energy_ratio']<0.65:alerts.append(name+'_EDGE_LOSS')
        return r
    ratios_to_prior=compare(prior,'PRIOR') if prior is not None and packet.get('intent')=='continue' else None
    ratios_to_master=compare(master,'MASTER') if master is not None and packet.get('intent')=='continue' else None

    from .fast_hybrid_v05 import _small_gray
    # Quantify relative motion in the most recent 17 frames with 5 sparse samples.
    indices=sorted(set(np.linspace(max(0,n-17),n-1,num=5,dtype=int).tolist()))
    grays=[_small_gray(frames[i]) for i in indices]
    motion_changes=[float(np.mean(np.abs(b-a))) for a,b in zip(grays,grays[1:])]
    mean_motion=float(np.median(motion_changes)) if motion_changes else 0.0
    peak_motion=max(motion_changes,default=0.0)
    if peak_motion>0.14:alerts.append('POSSIBLE_SCENE_CHANGE_OR_FAST_MOTION')
    # Conservative default. Numeric heuristics cannot prove 5 frames sufficient.
    allowed=[x for x in packet['evidence']['candidate_lengths'] if x<=n and x in LENGTHS]
    if not allowed:raise core.ProtocolError('No valid H3 reference length')
    if not alerts and mean_motion<0.04 and 22 in allowed:
        proposed=22
    else:
        proposed=max(allowed)
    # If only 5 is allowed, it is still merely a proposal, never a model decision.
    summary='CPU_CANDIDATE_FOR_REVIEW' if not alerts else 'CPU_NEEDS_REVIEW'
    return {
        'protocol':'BART-H3-FAST-DECISION-V06',
        'status':summary,
        'provenance':'CPU_NUMERIC_ONLY_NOT_LEARNED_AI',
        'clip_index':packet['clip_index'],
        'reference_frames_proposed':proposed,
        'start_index':n-proposed,
        'end_index':n-1,
        'contiguous':True,
        'production_approved':False,
        'quality_action':'NO_LATENT_EDIT',
        'alerts':sorted(set(alerts)),
        'measurements':{
            'current':{k:round(v,5) for k,v in current.items()},
            'prior':{k:round(v,5) for k,v in prior.items()} if prior else None,
            'master':{k:round(v,5) for k,v in master.items()} if master else None,
            'ratios_to_prior':ratios_to_prior,
            'ratios_to_master':ratios_to_master,
            'motion_median':round(mean_motion,5),
            'motion_peak':round(peak_motion,5),
            'motion_sample_indices':indices,
            'legacy_v05_alerts':legacy['alerts'],
            'master_anchor_supplied':master is not None,
        },
        'limitations':'Candidate only; cannot verify identity, camera intent, small textures or latent quality.'
    }


class BartAIH3FastDecisionV06:
    CATEGORY=CATEGORY
    FUNCTION='run'
    RETURN_TYPES=('BART_AI_CPU_PROPOSAL_V06','BART_AI_MOTION_VERDICT','BART_AI_QUALITY_VERDICT','STRING')
    RETURN_NAMES=('cpu_proposal','model_motion_verdict','model_quality_verdict','consultation_audit')
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{
            'request_packet':('BART_AI_PACKET',),
            'mode':(MODES,{'default':'CPU_PREPARE'}),
            'model_images':('INT',{'default':3,'min':3,'max':5,'step':2}),
            'max_new_tokens':('INT',{'default':360,'min':240,'max':768}),
            'preview_side':('INT',{'default':128,'min':96,'max':160,'step':32}),
            'review_every_n_clips':('INT',{'default':10,'min':0,'max':30,'step':1}),
        },'optional':{
            'master_anchor':('IMAGE',),
            'clip':('CLIP',{'lazy':True}),
            'tail_clip':('MINIMAX_H3_GENERATION_TAIL',{'lazy':True}),
        }}

    def check_lazy_status(self,request_packet,mode,model_images,max_new_tokens,preview_side,
                          review_every_n_clips=10,master_anchor=None,clip=None,tail_clip=None):
        try:
            proposal=cpu_proposal(request_packet,master_anchor)
            periodic = (int(review_every_n_clips)>0 and
                        int(request_packet.get('clip_index',0))%int(review_every_n_clips)==0)
            ask=mode=='GPU_ALWAYS' or (mode=='GPU_ON_ALERT' and (bool(proposal['alerts']) or periodic))
        except Exception:
            return []
        if not ask:return []
        return (['clip'] if clip is None else [])+(['tail_clip'] if tail_clip is None else [])

    def run(self,request_packet,mode='CPU_PREPARE',model_images=3,max_new_tokens=360,
            preview_side=128,review_every_n_clips=10,master_anchor=None,clip=None,tail_clip=None):
        started=time.perf_counter()
        try:
            if mode not in MODES:raise core.ProtocolError('Invalid mode')
            proposal=cpu_proposal(request_packet,master_anchor)
            cpu_ms=(time.perf_counter()-started)*1000
            proposal['cpu_ms']=round(cpu_ms,3)
            periodic=(int(review_every_n_clips)>0 and int(request_packet['clip_index'])%int(review_every_n_clips)==0)
            ask=mode=='GPU_ALWAYS' or (mode=='GPU_ON_ALERT' and (bool(proposal['alerts']) or periodic))
            print(f'[BART FAST V06 CPU] clip={proposal["clip_index"]} '
                  f'proposal={proposal["reference_frames_proposed"]} '
                  f'status={proposal["status"]} alerts={proposal["alerts"]} cpu_ms={cpu_ms:.2f}')
            if not ask:
                why='CPU_PREPARE_ONLY' if mode=='CPU_PREPARE' else 'CPU_NO_ALERT_GPU_SKIPPED'
                motion,quality,_=_hold(why,cpu_ms)
                report=core.report_json({'status':'MODEL_NOT_INVOKED','reason':why,
                     'cpu':proposal,'cpu_ms':round(cpu_ms,3),
                     'review_every_n_clips':int(review_every_n_clips),
                     'important':'CPU reference is unapproved. No model or latent inference.'})
                return proposal,motion,quality,report

            if clip is None or tail_clip is None:
                raise core.ProtocolError('Qwen required but CLIP or generation tail is missing')
            # Delegate exactly the existing V0.5 validated real-model transport.
            # Its CPU audit is separate; V0.6 attaches its independent measurements.
            v05=BartAIH3FastHybridV05()
            motion,quality,raw_audit=v05.run(request_packet,mode='GPU_ALWAYS',model_images=model_images,
                                             max_new_tokens=max_new_tokens,preview_side=preview_side,
                                             clip=clip,tail_clip=tail_clip)
            try:audit=json.loads(raw_audit)
            except (TypeError,ValueError):audit={'status':'BAD_V05_AUDIT'}
            audit['cpu_v06']=proposal
            audit['cpu_v06_ms']=round(cpu_ms,3)
            audit['consultation_mode_v06']=mode
            audit['periodic_gpu_requested_v06']=bool(periodic and not proposal['alerts'])
            audit['elapsed_total_ms_v06']=round((time.perf_counter()-started)*1000,3)
            return proposal,motion,quality,core.report_json(audit)
        except Exception as exc:
            ms=(time.perf_counter()-started)*1000
            why=f'{type(exc).__name__}: {exc}'
            print('[BART FAST V06] HOLD '+why[:250])
            motion,quality,_=_hold(why,ms)
            fail_proposal={'status':'CPU_FAILED','production_approved':False,
                           'reference_frames_proposed':0,'alerts':['CPU_ERROR'],
                           'reason':why[:350],'provenance':'CPU_NUMERIC_ONLY_NOT_LEARNED_AI'}
            return fail_proposal,motion,quality,core.report_json({'status':'HOLD','reason':why[:350]})


class BartAIH3UnifiedDecisionAuditV06:
    """One clear output: CPU candidate != learned-model ready != error HOLD."""
    CATEGORY=CATEGORY
    FUNCTION='run'
    OUTPUT_NODE=True
    RETURN_TYPES=('STRING',)
    RETURN_NAMES=('decision_json',)

    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{
            'request_packet':('BART_AI_PACKET',),
            'cpu_proposal':('BART_AI_CPU_PROPOSAL_V06',),
            'model_motion_verdict':('BART_AI_MOTION_VERDICT',),
            'model_quality_verdict':('BART_AI_QUALITY_VERDICT',),
            'consultation_audit':('STRING',),
        }}

    def run(self,request_packet,cpu_proposal,model_motion_verdict,model_quality_verdict,consultation_audit):
        try:audit=json.loads(consultation_audit)
        except (ValueError,TypeError):audit={'status':'INVALID_AUDIT'}
        trusted=(audit.get('status')=='VALID_REAL_MODEL_OUTPUT' and
                 audit.get('provenance')==SOURCE and
                 audit.get('temporal_mapping')=='VALIDATED_STRUCTURAL_ROLES')
        if trusted:
            motion=core.decide_motion(request_packet,model_motion_verdict)
            quality=core.decide_quality(request_packet,model_quality_verdict)
            ready=bool(motion.get('ready') and quality.get('ready'))
            # Even a valid real Qwen answer cannot negate an objective CPU warning
            # without a separate human review. Important for cumulative darkening.
            cpu_warnings=cpu_proposal.get('alerts',[])
            status=('MODEL_REVIEW_REQUIRED_CPU_ALERT' if ready and cpu_warnings else
                    'MODEL_READY_FOR_REVIEW' if ready else 'MODEL_HOLD')
            proposed=motion.get('reference_frames') if ready else 0
            decision_origin='REAL_QWEN_VLM'
            risk_reasons=(cpu_warnings if ready else
                          [motion.get('reason'),quality.get('reason')]+cpu_warnings)
        else:
            motion=None;quality=None;proposed=cpu_proposal.get('reference_frames_proposed',0)
            decision_origin='CPU_PRECHECK_ONLY'
            if audit.get('status')=='MODEL_NOT_INVOKED':
                status=cpu_proposal.get('status','CPU_FAILED')
                risk_reasons=cpu_proposal.get('alerts',[])
            else:
                status='HOLD_MODEL_FAILED_OR_INVALID'
                risk_reasons=[str(audit.get('reason','Invalid/missing learned model output'))[:300]]
        report={
            'protocol':'BART-H3-FAST-DECISION-V06',
            'status':status,
            'clip_index':request_packet.get('clip_index'),
            'origin':decision_origin,
            'reference_frames_for_review':proposed,
            'reference_start_index':(len(request_packet['frames'])-proposed) if proposed else None,
            'reference_end_index':(len(request_packet['frames'])-1) if proposed else None,
            'production_approved':False,
            'model_answer_validated':bool(trusted),
            'model_consulted':bool(trusted),
            'warnings':risk_reasons,
            'cpu_plan':cpu_proposal,
            'model_motion_plan':{k:v for k,v in motion.items() if k!='selected_frames'} if motion else None,
            'model_quality_policy':quality,
            'consultation_audit_status':audit.get('status'),
            'important':'LAB ONLY. CPU candidate is never promoted to model approval; no latent edits or production reference injection.'
        }
        output=core.report_json(report)
        print(f'[BART V06 AUDIT] status={status} origin={decision_origin} '
              f'proposal={proposed} warnings={risk_reasons}')
        return {'ui':{'text':[output]},'result':(output,)}


NODE_CLASS_MAPPINGS={
    'BartAIH3FastDecisionV06':BartAIH3FastDecisionV06,
    'BartAIH3UnifiedDecisionAuditV06':BartAIH3UnifiedDecisionAuditV06,
}
NODE_DISPLAY_NAME_MAPPINGS={
    'BartAIH3FastDecisionV06':'H3 Fast Decision CPU + Qwen V0.6 — BART',
    'BartAIH3UnifiedDecisionAuditV06':'H3 CPU / Real AI Decision Audit V0.6 — BART',
}
