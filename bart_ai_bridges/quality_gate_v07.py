"""BART H3 Quality Gate V0.7 — original-image quality anchor, CPU-first gate.

LAB ONLY. Metrics are weak image proxies, not semantic diagnoses. There is NO
production approval, no correction, no image mutation and no latent injection.
GPU calls use the V0.6 validated Qwen3-VL bridge only if specifically requested.
"""
from __future__ import annotations

import json
import time
import numpy as np

from . import core
from .fast_decision_v06 import BartAIH3FastDecisionV06, BartAIH3UnifiedDecisionAuditV06, cpu_proposal
from .fast_hybrid_v05 import _small_gray, _stats

CATEGORY='BART / AI Director Lab / Real Qwen'
MODES=('CPU_PREPARE','GPU_ON_ALERT','GPU_ALWAYS')


def _mstats(frames):
    arr=core.as_numpy(frames,min_frames=1)
    indices=sorted(set([max(0,len(arr)-3),max(0,len(arr)-2),len(arr)-1]))
    samples=[]
    for i in indices:
        x=_small_gray(arr[i])
        lo=float(np.percentile(x,10));hi=float(np.percentile(x,90))
        dx=np.diff(x,axis=1);dy=np.diff(x,axis=0)
        energy=float(np.mean(np.abs(dx))+np.mean(np.abs(dy)))
        samples.append((float(x.mean()),hi-lo,energy,energy/max(hi-lo,.055)))
    vals=np.median(np.asarray(samples,dtype=np.float64),axis=0)
    return dict(zip(('luma','contrast','edge_energy','texture_normalized'),map(float,vals)))


def _ratio(a,b):
    if b<0.0001:return 1. if a<0.0001 else 999.
    return float(a/b)


def _gray_corr(a,b):
    """Image-content ambiguity only; not a pose/scene classifier."""
    x=_small_gray(a).ravel().astype(np.float64);y=_small_gray(b).ravel().astype(np.float64)
    x-=x.mean();y-=y.mean()
    v=np.sqrt(float(np.dot(x,x))*float(np.dot(y,y)))
    return float(np.clip(np.dot(x,y)/v,-1,1)) if v>1e-8 else None


def quality_scan(packet,master_anchor=None,early_drift_ratio=.90,
                 dark_ratio=.82,texture_ratio=.78):
    """Preflight: early warning about drift, across-clip and within-clip trends.

    Never labels intentional lighting as accidental degradation. When semantic
    causation is unknown, the gate requests review rather than editing latent.
    """
    if packet.get('version') != core.VERSION or packet.get('simulation_authorized'):
        raise core.ProtocolError('Only real non-simulation BART packets are permitted')
    if not (.7<=float(dark_ratio)<float(early_drift_ratio)<=.98):
        raise core.ProtocolError('Invalid darkening thresholds')
    if not .40<=float(texture_ratio)<=.95:
        raise core.ProtocolError('Invalid normalized texture threshold')
    frames=core.as_numpy(packet['frames'])
    n=len(frames)
    curr=_mstats(frames)
    previous=_mstats(packet['anchor']) if packet.get('anchor') is not None else None
    master=_mstats(master_anchor) if master_anchor is not None else None
    # Always separately inspect start-to-end trend in the same clip. This is a
    # warning proxy; changes in pose, scene, camera and lighting also affect it.
    keyidx=sorted(set(np.linspace(0,n-1,num=5,dtype=int).tolist()))
    trend=[_stats(frames[i])['luma'] for i in keyidx]
    relative=[round(_ratio(v,trend[0]),4) for v in trend]
    within_ratio=_ratio(float(np.median(trend[-2:])),float(np.median(trend[:2])))
    alerts=[];cautions=[]
    ratios={}
    for name,ref in (('PRIOR',previous),('MASTER',master)):
        if ref is None:continue
        r={k+'_ratio':round(_ratio(curr[k],ref[k]),4) for k in curr}
        ratios[name]=r
        lum=r['luma_ratio']
        if lum<float(dark_ratio):alerts.append(name+'_STRONG_DARKENING')
        elif lum<float(early_drift_ratio):alerts.append(name+'_EARLY_DARKENING')
        if lum>1.45:alerts.append(name+'_STRONG_BRIGHTENING')
        if r['contrast_ratio']<.76:alerts.append(name+'_CONTRAST_DROP')
        if r['texture_normalized_ratio']<float(texture_ratio):alerts.append(name+'_NORMALIZED_TEXTURE_DROP')
        # Raw edge energy varies with exposure: report, but do not alone declare texture lost.
        if r['edge_energy_ratio']<.68 and r['texture_normalized_ratio']>=float(texture_ratio):
            cautions.append(name+'_RAW_EDGES_FOLLOW_LIGHT')
    if within_ratio<.82:alerts.append('INTRA_CLIP_STRONG_DARKENING')
    elif within_ratio<.90:alerts.append('INTRA_CLIP_EARLY_DARKENING')
    if previous is None:cautions.append('NO_PRIOR_APPROVED_REFERENCE')
    if master is None:cautions.append('NO_ORIGINAL_QUALITY_ANCHOR_CUMULATIVE_UNKNOWN')

    composition_corr=None
    if master_anchor is not None:
        orig=core.as_numpy(master_anchor,min_frames=1)
        composition_corr=_gray_corr(orig[-1],frames[-1])
        if composition_corr is None or composition_corr<.55:
            cautions.append('MASTER_COMPOSITION_OR_POSE_DIFFERENCE_METRICS_AMBIGUOUS')

    intent=packet.get('intent')
    if intent!='continue':
        cautions.append('NON_CONTINUATION_INTENT_LUMINANCE_CHANGE_MAY_BE_PLANNED')
    # Quality alerts mean REVIEW / ask Qwen, NOT automatic color correction.
    # Low similarity with master makes causal conclusion uncertain, not safe.
    status='CPU_REVIEW_REQUIRED' if alerts else ('CPU_UNCERTAIN' if cautions else 'CPU_MONITOR')
    return {
        'protocol':'BART-H3-QUALITY-GATE-V07',
        'clip_index':packet.get('clip_index'),
        'status':status,
        'origin':'CPU_NUMERIC_ONLY_NOT_LEARNED_AI',
        'quality_approved':False,
        'production_approved':False,
        'latent_action':'NO_LATENT_EDIT',
        'has_original_anchor':master is not None,
        'has_prior_anchor':previous is not None,
        'alerts':sorted(set(alerts)),
        'cautions':sorted(set(cautions)),
        'measurements':{
            'current':{k:round(v,5) for k,v in curr.items()},
            'previous':{k:round(v,5) for k,v in previous.items()} if previous else None,
            'original':{k:round(v,5) for k,v in master.items()} if master else None,
            'ratios':ratios,
            'within_clip_luma_ratios':relative,
            'within_clip_sample_indices':keyidx,
            'within_clip_end_start_ratio':round(within_ratio,4),
            'original_content_correlation':round(composition_corr,4) if composition_corr is not None else None,
            'thresholds':{'early_drift_ratio':float(early_drift_ratio),
                          'strong_darken_ratio':float(dark_ratio),
                          'normalized_texture_ratio':float(texture_ratio)},
        },
        'limitations':'Lighting and visual composition are confounded. These metrics flag risk; cannot prove semantic degradation or lost skin/eye detail.'
    }


class BartAIH3QualityGateV07:
    CATEGORY=CATEGORY
    FUNCTION='run'
    RETURN_TYPES=('BART_AI_QUALITY_SCAN_V07','BART_AI_CPU_PROPOSAL_V06',
                  'BART_AI_MOTION_VERDICT','BART_AI_QUALITY_VERDICT','STRING')
    RETURN_NAMES=('quality_scan','cpu_proposal','model_motion_verdict','model_quality_verdict','consultation_audit')

    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{
            'request_packet':('BART_AI_PACKET',),
            'mode':(MODES,{'default':'CPU_PREPARE'}),
            'model_images':('INT',{'default':3,'min':3,'max':5,'step':2}),
            'max_new_tokens':('INT',{'default':360,'min':240,'max':768}),
            'preview_side':('INT',{'default':128,'min':96,'max':160,'step':32}),
            'review_every_n_clips':('INT',{'default':10,'min':0,'max':30}),
            'early_drift_ratio':('FLOAT',{'default':.90,'min':.75,'max':.98,'step':.01}),
            'dark_ratio':('FLOAT',{'default':.82,'min':.7,'max':.94,'step':.01}),
            'texture_ratio':('FLOAT',{'default':.78,'min':.4,'max':.95,'step':.01}),
        },'optional':{
            'master_anchor':('IMAGE',),
            'clip':('CLIP',{'lazy':True}),
            'tail_clip':('MINIMAX_H3_GENERATION_TAIL',{'lazy':True}),
        }}

    @staticmethod
    def _need_model(packet,scan,proposal,mode,period):
        periodic=bool(period and period>0 and int(packet['clip_index'])%int(period)==0)
        ask=mode=='GPU_ALWAYS' or (mode=='GPU_ON_ALERT' and
             (bool(scan['alerts']) or bool(proposal['alerts']) or periodic))
        return ask,periodic

    def check_lazy_status(self,request_packet,mode,model_images,max_new_tokens,preview_side,
                          review_every_n_clips,early_drift_ratio,dark_ratio,texture_ratio,
                          master_anchor=None,clip=None,tail_clip=None):
        try:
            scan=quality_scan(request_packet,master_anchor,early_drift_ratio,dark_ratio,texture_ratio)
            proposal=cpu_proposal(request_packet,master_anchor)
            ask,_=self._need_model(request_packet,scan,proposal,mode,review_every_n_clips)
        except Exception:
            return [] # Invalid requests fail closed in run(), without Qwen.
        if not ask:return []
        return (['clip'] if clip is None else [])+(['tail_clip'] if tail_clip is None else [])

    def run(self,request_packet,mode='CPU_PREPARE',model_images=3,max_new_tokens=360,
            preview_side=128,review_every_n_clips=10,early_drift_ratio=.90,dark_ratio=.82,
            texture_ratio=.78,master_anchor=None,clip=None,tail_clip=None):
        t=time.perf_counter()
        try:
            if mode not in MODES:raise core.ProtocolError('Unsupported V0.7 mode')
            scan=quality_scan(request_packet,master_anchor,early_drift_ratio,dark_ratio,texture_ratio)
            cp=cpu_proposal(request_packet,master_anchor)
            check_ms=(time.perf_counter()-t)*1000
            ask,periodic=self._need_model(request_packet,scan,cp,mode,review_every_n_clips)
            print(f'[BART QUALITY V07 CPU] clip={scan["clip_index"]} status={scan["status"]} '
                  f'alerts={scan["alerts"]} cautions={scan["cautions"]} '
                  f'candidate={cp["reference_frames_proposed"]} cpu_ms={check_ms:.2f}')
            # Delegate only to previous validated bridge. The CPU branch never evaluates
            # Qwen, thanks to native ComfyUI lazy dependencies above.
            delegate_mode='GPU_ALWAYS' if ask else 'CPU_PREPARE'
            _,motion,quality,raw=BartAIH3FastDecisionV06().run(
                request_packet,delegate_mode,model_images,max_new_tokens,preview_side,
                review_every_n_clips,master_anchor,clip,tail_clip)
            try:audit=json.loads(raw)
            except (TypeError,ValueError):audit={'status':'BAD_UPSTREAM_AUDIT'}
            audit['v07_scan']=scan
            audit['v07_cpu_ms']=round(check_ms,3)
            audit['v07_gpu_requested']=bool(ask)
            audit['v07_periodic_due']=bool(periodic)
            audit['v07_request_mode']=mode
            audit['v07_total_ms']=round((time.perf_counter()-t)*1000,3)
            return scan,cp,motion,quality,core.report_json(audit)
        except Exception as e:
            from .h3_real_bridge_v02 import _hold
            why=f'{type(e).__name__}: {e}'
            elapsed=(time.perf_counter()-t)*1000
            print('[BART QUALITY V07] HOLD '+why[:240])
            m,q,_=_hold(why,elapsed)
            scan={'protocol':'BART-H3-QUALITY-GATE-V07','status':'CPU_ERROR',
                  'alerts':['CPU_ERROR'],'cautions':[],'reason':why[:350],
                  'quality_approved':False,'production_approved':False}
            cp={'status':'CPU_FAILED','production_approved':False,'reference_frames_proposed':0,
                'alerts':['CPU_ERROR'],'reason':why[:350]}
            return scan,cp,m,q,core.report_json({'status':'HOLD','reason':why[:350]})


class BartAIH3QualityGateAuditV07:
    CATEGORY=CATEGORY
    FUNCTION='run'
    OUTPUT_NODE=True
    RETURN_TYPES=('STRING',)
    RETURN_NAMES=('decision_json',)

    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{
            'request_packet':('BART_AI_PACKET',),
            'quality_scan':('BART_AI_QUALITY_SCAN_V07',),
            'cpu_proposal':('BART_AI_CPU_PROPOSAL_V06',),
            'model_motion_verdict':('BART_AI_MOTION_VERDICT',),
            'model_quality_verdict':('BART_AI_QUALITY_VERDICT',),
            'consultation_audit':('STRING',),
        }}

    def run(self,request_packet,quality_scan,cpu_proposal,model_motion_verdict,
            model_quality_verdict,consultation_audit):
        # Preserve V0.6's strict model provenance and structural evidence checks.
        old=BartAIH3UnifiedDecisionAuditV06().run(request_packet,cpu_proposal,
                  model_motion_verdict,model_quality_verdict,consultation_audit)
        upstream=json.loads(old['result'][0])
        alerts=sorted(set(quality_scan.get('alerts',[])+cpu_proposal.get('alerts',[])))
        cautions=quality_scan.get('cautions',[])
        real=bool(upstream.get('model_answer_validated'))
        if quality_scan['status']=='CPU_ERROR':status='HOLD_CPU_ERROR'
        elif upstream['status']=='HOLD_MODEL_FAILED_OR_INVALID':status='HOLD_MODEL_INVALID'
        elif real and alerts:status='MODEL_REVIEW_REQUIRED_OBJECTIVE_DRIFT'
        elif real and cautions:status='MODEL_REVIEW_REQUIRED_UNCERTAINTY'
        elif real:status='MODEL_READY_FOR_REVIEW'
        elif alerts:status='CPU_REVIEW_REQUIRED'
        elif cautions:status='CPU_UNCERTAIN_NOT_APPROVED'
        else:status='CPU_MONITOR_NOT_APPROVED'
        out={
            'protocol':'BART-H3-QUALITY-GATE-V07',
            'status':status,'clip_index':request_packet.get('clip_index'),
            'production_approved':False,'latent_action':'NO_LATENT_EDIT',
            'model_consulted_validated':real,
            'model_consultation_attempted':bool(json.loads(consultation_audit).get('v07_gpu_requested',False)) if consultation_audit else False,
            'model_audit_status':upstream.get('consultation_audit_status'),
            'alerts':alerts,'cautions':cautions,
            'objective_quality_scan':quality_scan,
            'cpu_reference_proposal':cpu_proposal.get('reference_frames_proposed'),
            'reference_proposal_origin':upstream.get('origin'),
            'model_reference_for_review':upstream.get('reference_frames_for_review') if real else None,
            'detail':'Quality alerts require investigation; no automatic brightness or texture restoration is performed.',
        }
        result=core.report_json(out)
        print(f'[BART QUALITY V07 AUDIT] status={status} gpu_valid={real} '
              f'alerts={alerts} candidate={out["cpu_reference_proposal"]}')
        return {'ui':{'text':[result]},'result':(result,)}


NODE_CLASS_MAPPINGS={
    'BartAIH3QualityGateV07':BartAIH3QualityGateV07,
    'BartAIH3QualityGateAuditV07':BartAIH3QualityGateAuditV07,
}
NODE_DISPLAY_NAME_MAPPINGS={
    'BartAIH3QualityGateV07':'H3 Original Quality Gate CPU + Qwen V0.7 — BART',
    'BartAIH3QualityGateAuditV07':'H3 Quality Drift Audit V0.7 — BART',
}
