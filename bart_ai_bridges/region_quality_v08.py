"""BART H3 Region Quality V0.8 — aligned CPU evidence, optional existing Qwen.

LAB ONLY. Compares locally matched image structures and keeps a fixed master.
Metrics are *risk indicators*, not semantic proof of intended lighting or detail.
Never writes video/latent, never returns production approval.
"""
from __future__ import annotations

import json
import time
import numpy as np

from . import core
from .fast_hybrid_v05 import _small_gray, BartAIH3FastHybridV05
from .fast_decision_v06 import cpu_proposal, BartAIH3UnifiedDecisionAuditV06
from .h3_real_bridge_v02 import _hold

CATEGORY = 'BART / AI Director Lab / Real Qwen'
MODES = ('CPU_PREPARE', 'GPU_ON_ALERT', 'GPU_ALWAYS')


def _reference_frame(images):
    arr=core.as_numpy(images,min_frames=1)
    return arr[-1]


def _gray(image):
    return np.asarray(_small_gray(image),dtype=np.float32)


def _edge_energy(patch):
    # First differences are fast, exposure-relative and require no extra dependency.
    return float((np.abs(np.diff(patch,axis=0)).mean() +
                  np.abs(np.diff(patch,axis=1)).mean())*.5)


def _block_metrics(patch):
    contrast=float(np.percentile(patch,90)-np.percentile(patch,10))
    edge=_edge_energy(patch)
    return float(patch.mean()),contrast,edge,edge/max(contrast,.025)


def _patch_compare(reference,current,blocks=4,shift=5,min_corr=.55):
    """Evidence from local structure matches; uses light-normalized correlation.

    Search only small local translations to avoid matching unrelated regions.
    Unmatched content is *uncertainty*, never an assertion of detail degradation.
    """
    a=_gray(reference);b=_gray(current)
    if a.shape!=b.shape:
        raise core.ProtocolError('Frame thumbnail shapes mismatch')
    h,w=a.shape
    bh,bw=h//blocks,w//blocks
    matched=[]
    candidates=0
    for yi in range(blocks):
        for xi in range(blocks):
            y=yi*bh;x=xi*bw
            aa=a[y:y+bh,x:x+bw]
            ast=float(aa.std())
            am=_block_metrics(aa)
            if ast<.018 or am[1]<.058 or am[2]<.007:
                continue
            candidates+=1
            an=(aa-aa.mean()).ravel().astype(np.float64)
            dena=float(np.linalg.norm(an))
            best=None
            # No large translations: when the composition changes, be cautious.
            for dy in (-shift,0,shift):
                for dx in (-shift,0,shift):
                    yy=y+dy;xx=x+dx
                    if yy<0 or xx<0 or yy+bh>h or xx+bw>w:continue
                    bb=b[yy:yy+bh,xx:xx+bw]
                    bn=(bb-bb.mean()).ravel().astype(np.float64)
                    denb=float(np.linalg.norm(bn))
                    corr=float(np.dot(an,bn)/max(dena*denb,1e-10))
                    if best is None or corr>best[0]:best=(corr,bb)
            if best is None or best[0]<min_corr:continue
            bm=_block_metrics(best[1])
            if am[0]<.06 or am[0]>.94:continue
            matched.append({
                'r':(yi,xi),'corr':best[0],
                'luma_ratio':bm[0]/max(am[0],.02),
                'contrast_ratio':bm[1]/max(am[1],.035),
                'detail_ratio':bm[3]/max(am[3],.0001),
                'edge_ratio':bm[2]/max(am[2],.0001),
            })
    count=len(matched)
    # More than a fraction of all possible textured areas must corroborate.
    required=max(4,int(np.ceil(.40*candidates))) if candidates else 4
    usable=bool(count>=required and candidates>=4)
    result={'comparison':'LOCAL_ALIGNED_STRUCTURES','usable':usable,
            'matched_regions':count,'eligible_regions':candidates,
            'required_regions':required,'coverage':round(count/max(candidates,1),3),
            'median_correlation':round(float(np.median([v['corr'] for v in matched])),4) if count else None,
            'luma_ratio':None,'contrast_ratio':None,'detail_ratio':None,'edge_ratio':None}
    if usable:
        # Robust median, not a global metric distorted by the moving subject.
        for k in ('luma_ratio','contrast_ratio','detail_ratio','edge_ratio'):
            result[k]=round(float(np.median([v[k] for v in matched])),4)
    return result


def _evidence_scan(packet,master_anchor=None,early_drift_ratio=.90,
                   dark_ratio=.82,detail_ratio=.77):
    if packet.get('version')!=core.VERSION or packet.get('simulation_authorized'):
        raise core.ProtocolError('Invalid real BART packet')
    if not (.70<=float(dark_ratio)<float(early_drift_ratio)<=.98):
        raise core.ProtocolError('Invalid luminance thresholds')
    if not (.45<=float(detail_ratio)<=.95):
        raise core.ProtocolError('Invalid detail threshold')
    frames=core.as_numpy(packet['frames'])
    n=len(frames)
    tail=frames[-1]
    prior=_reference_frame(packet['anchor']) if packet.get('anchor') is not None else None
    master=_reference_frame(master_anchor) if master_anchor is not None else None
    comparisons={}
    if prior is not None:comparisons['PRIOR']=_patch_compare(prior,tail)
    if master is not None:comparisons['MASTER']=_patch_compare(master,tail)
    # Cross-time comparison controls for pose shifts and within-clip fade.
    i0=max(0,n-22)
    comparisons['INTRA']=_patch_compare(frames[i0],tail) if i0<n-1 else None
    alerts=[];cautions=[];observations=[]
    adequate=[]
    for key,ev in comparisons.items():
        if ev is None:continue
        if not ev['usable']:
            cautions.append(key+'_STRUCTURE_UNMATCHED')
            continue
        adequate.append(key)
        l=ev['luma_ratio'];d=ev['detail_ratio'];c=ev['contrast_ratio']
        if l<float(dark_ratio):
            alerts.append(key+'_ALIGNED_LUMA_STRONG_DROP_RISK')
        elif l<float(early_drift_ratio):
            alerts.append(key+'_ALIGNED_LUMA_EARLY_DROP_RISK')
        elif l>1.45:
            alerts.append(key+'_ALIGNED_LUMA_STRONG_RISE_REVIEW')
        # Detail relative to *local contrast* => uniform exposure alone is not blur.
        if d<float(detail_ratio):
            alerts.append(key+'_ALIGNED_NORMALIZED_DETAIL_DROP_RISK')
        if c<.72 and d>=float(detail_ratio):
            observations.append(key+'_CONTRAST_TRACKS_LIGHT_OR_TONE_CHANGE')
        if l<float(early_drift_ratio) and d>=float(detail_ratio):
            cautions.append(key+'_LUMA_SHIFT_WITH_DETAIL_PRESERVED_POSSIBLY_INTENTIONAL')
    # Fail-safe for an entire newly darkened clip when reference content no
    # longer matches: global luminance cannot prove degradation, but ignoring
    # a large fall would silently miss the exact multi-clip drift we're testing.
    # Explicitly label the fallback as unaligned and uncertain.
    for key,ref in (('PRIOR',prior),('MASTER',master)):
        if ref is None or key in adequate:continue
        base=float(_gray(ref).mean());now=float(_gray(tail).mean())
        broad_ratio=now/max(base,.02)
        comparisons[key]['unaligned_global_luma_ratio']=round(broad_ratio,4)
        if broad_ratio<float(dark_ratio):
            alerts.append(key+'_UNALIGNED_GLOBAL_DARKENING_UNCERTAIN_REVIEW')
            cautions.append(key+'_GLOBAL_CHANGE_CAN_BE_POSE_OR_LIGHTING')
        elif broad_ratio>1.55:
            cautions.append(key+'_UNALIGNED_GLOBAL_BRIGHTENING_UNCERTAIN')
    if prior is None:cautions.append('NO_PREVIOUS_APPROVED_FRAME')
    if master is None:cautions.append('NO_FIXED_MASTER_CUMULATIVE_UNKNOWN')
    if packet.get('intent')!='continue':cautions.append('NON_CONTINUATION_INTENT')
    # A missing fixed-master match does not invalidate local continuity, but it
    # means lifetime drift cannot be established against that master.
    enough_short_term=('PRIOR' in adequate or 'INTRA' in adequate)
    if not enough_short_term:
        status='CPU_INSUFFICIENT_MATCH'
    elif alerts:
        status='CPU_VISUAL_REVIEW_REQUIRED'
    elif master is not None and 'MASTER' not in adequate:
        status='CPU_MONITOR_MASTER_UNMATCHED'
    elif master is None:
        status='CPU_MONITOR_NO_MASTER'
    else:
        status='CPU_MONITOR_PROVISIONAL'
    # Crucial: pose difference alone with good short-term evidence doesn't force
    # a costly model. No matched evidence or a real numeric risk does.
    model_review_needed=bool(alerts or not enough_short_term or packet.get('intent')!='continue')
    return {
        'protocol':'BART-H3-REGION-QUALITY-V08','clip_index':packet.get('clip_index'),
        'status':status,'origin':'CPU_MATCHED_REGION_HEURISTIC_NOT_VLM',
        'production_approved':False,'quality_approved':False,'latent_action':'NO_LATENT_EDIT',
        'alerts':sorted(set(alerts)),'cautions':sorted(set(cautions)),
        'observations':sorted(set(observations)),
        'model_review_needed':model_review_needed,
        'short_term_matching_ok':bool(enough_short_term),
        'fixed_master_matched':('MASTER' in adequate),
        'measurements':{'comparisons':comparisons,'within_clip_reference_index':i0,
                        'current_last_index':n-1,
                        'thresholds':{'early_drift_ratio':float(early_drift_ratio),
                                      'strong_darken_ratio':float(dark_ratio),
                                      'normalized_detail_ratio':float(detail_ratio)}},
        'limitations':'Region matching can fail under pose, zoom or lighting changes; a matched luminance shift can be intentional. CPU cannot establish cause, image identity, semantic quality or latent reconstruction.'
    }


class BartAIH3RegionQualityGateV08:
    CATEGORY=CATEGORY
    FUNCTION='run'
    RETURN_TYPES=('BART_AI_QUALITY_SCAN_V08','BART_AI_CPU_PROPOSAL_V06',
                  'BART_AI_MOTION_VERDICT','BART_AI_QUALITY_VERDICT','STRING')
    RETURN_NAMES=('region_scan','cpu_proposal','model_motion_verdict','model_quality_verdict','consultation_audit')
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
            'dark_ratio':('FLOAT',{'default':.82,'min':.70,'max':.94,'step':.01}),
            'detail_ratio':('FLOAT',{'default':.77,'min':.45,'max':.95,'step':.01}),
        },'optional':{
            'master_anchor':('IMAGE',),
            'clip':('CLIP',{'lazy':True}),
            'tail_clip':('MINIMAX_H3_GENERATION_TAIL',{'lazy':True}),
        }}

    @staticmethod
    def _need_model(packet,scan,mode,period):
        periodic=bool(period>0 and int(packet['clip_index'])%int(period)==0)
        ask=mode=='GPU_ALWAYS' or (mode=='GPU_ON_ALERT' and (scan['model_review_needed'] or periodic))
        return ask,periodic

    def check_lazy_status(self,request_packet,mode,model_images,max_new_tokens,preview_side,
                          review_every_n_clips,early_drift_ratio,dark_ratio,detail_ratio,
                          master_anchor=None,clip=None,tail_clip=None):
        try:
            scan=_evidence_scan(request_packet,master_anchor,early_drift_ratio,dark_ratio,detail_ratio)
            ask,_=self._need_model(request_packet,scan,mode,review_every_n_clips)
        except Exception:return []
        return (['clip'] if clip is None else [])+(['tail_clip'] if tail_clip is None else []) if ask else []

    def run(self,request_packet,mode='CPU_PREPARE',model_images=3,max_new_tokens=360,
            preview_side=128,review_every_n_clips=10,early_drift_ratio=.90,
            dark_ratio=.82,detail_ratio=.77,master_anchor=None,clip=None,tail_clip=None):
        t=time.perf_counter()
        try:
            if mode not in MODES:raise core.ProtocolError('Invalid V08 mode')
            scan=_evidence_scan(request_packet,master_anchor,early_drift_ratio,dark_ratio,detail_ratio)
            cp=cpu_proposal(request_packet,master_anchor)
            cpu_ms=(time.perf_counter()-t)*1000
            ask,periodic=self._need_model(request_packet,scan,mode,review_every_n_clips)
            print(f'[BART REGION V08 CPU] clip={scan["clip_index"]} status={scan["status"]} '
                  f'alerts={scan["alerts"]} master_matched={scan["fixed_master_matched"]} '
                  f'candidate={cp["reference_frames_proposed"]} cpu_ms={cpu_ms:.2f}')
            if not ask:
                motion,quality,_=_hold('MODEL_NOT_INVOKED_CPU_V08',cpu_ms)
                report={'status':'MODEL_NOT_INVOKED','origin':'CPU_REGION_V08',
                        'v08_gpu_requested':False,'v08_periodic_due':False,
                        'v08_scan_status':scan['status'],'v08_cpu_ms':round(cpu_ms,3)}
                return scan,cp,motion,quality,core.report_json(report)
            if clip is None or tail_clip is None:
                raise core.ProtocolError('Qwen consultation needed; missing CLIP or generation tail')
            # Call the existing validated Qwen3-VL transporter; do not modify it.
            motion,quality,raw=BartAIH3FastHybridV05().run(request_packet,
                mode='GPU_ALWAYS',model_images=model_images,max_new_tokens=max_new_tokens,
                preview_side=preview_side,clip=clip,tail_clip=tail_clip)
            try:audit=json.loads(raw)
            except (TypeError,ValueError):audit={'status':'INVALID_MODEL_AUDIT'}
            audit['v08_gpu_requested']=True
            audit['v08_periodic_due']=bool(periodic)
            audit['v08_scan_status']=scan['status']
            audit['v08_cpu_ms']=round(cpu_ms,3)
            audit['v08_elapsed_ms']=round((time.perf_counter()-t)*1000,3)
            return scan,cp,motion,quality,core.report_json(audit)
        except Exception as exc:
            ms=(time.perf_counter()-t)*1000
            why=f'{type(exc).__name__}: {exc}'
            print('[BART REGION V08] HOLD '+why[:250])
            motion,quality,_=_hold(why,ms)
            scan_fail={'protocol':'BART-H3-REGION-QUALITY-V08','status':'CPU_ERROR',
                       'alerts':['CPU_ERROR'],'cautions':[],'reason':why[:350],
                       'production_approved':False}
            proposal_fail={'status':'CPU_FAILED','production_approved':False,
                           'reference_frames_proposed':0,'alerts':['CPU_ERROR']}
            return scan_fail,proposal_fail,motion,quality,core.report_json({'status':'HOLD','reason':why[:350]})


class BartAIH3RegionQualityAuditV08:
    CATEGORY=CATEGORY
    FUNCTION='run'
    OUTPUT_NODE=True
    RETURN_TYPES=('STRING',)
    RETURN_NAMES=('decision_json',)
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{
            'request_packet':('BART_AI_PACKET',),
            'region_scan':('BART_AI_QUALITY_SCAN_V08',),
            'cpu_proposal':('BART_AI_CPU_PROPOSAL_V06',),
            'model_motion_verdict':('BART_AI_MOTION_VERDICT',),
            'model_quality_verdict':('BART_AI_QUALITY_VERDICT',),
            'consultation_audit':('STRING',),
        }}
    def run(self,request_packet,region_scan,cpu_proposal,model_motion_verdict,
            model_quality_verdict,consultation_audit):
        upstream=BartAIH3UnifiedDecisionAuditV06().run(request_packet,cpu_proposal,
                  model_motion_verdict,model_quality_verdict,consultation_audit)
        report=json.loads(upstream['result'][0]);valid=bool(report.get('model_answer_validated'))
        if region_scan['status']=='CPU_ERROR':status='HOLD_CPU_ERROR'
        elif report['status']=='HOLD_MODEL_FAILED_OR_INVALID':status='HOLD_MODEL_INVALID'
        elif valid and region_scan['alerts']:status='MODEL_VALID_REVIEW_OBJECTIVE_RISK'
        elif valid and region_scan['status']=='CPU_INSUFFICIENT_MATCH':status='MODEL_VALID_REVIEW_MATCH_UNCERTAINTY'
        elif valid:status='MODEL_READY_FOR_REVIEW'
        elif region_scan['alerts']:status='CPU_VISUAL_REVIEW_REQUIRED'
        elif region_scan['status']=='CPU_INSUFFICIENT_MATCH':status='CPU_INSUFFICIENT_MATCH'
        else:status=region_scan['status']
        out={'protocol':'BART-H3-REGION-QUALITY-V08','status':status,
            'clip_index':request_packet.get('clip_index'),
            'production_approved':False,'latent_action':'NO_LATENT_EDIT',
            'model_answer_validated':valid,
            'model_consultation_attempted':bool(json.loads(consultation_audit).get('v08_gpu_requested')),
            'model_plan_for_review':report.get('reference_frames_for_review') if valid else None,
            'cpu_reference_candidate':cpu_proposal.get('reference_frames_proposed'),
            'region_scan':region_scan,
            'notes':'LAB ONLY. Region evidence is uncertain under changes of content; no correction, no auto approval.'}
        result=core.report_json(out)
        print(f'[BART REGION V08 AUDIT] status={status} model_valid={valid} '
              f'alerts={region_scan.get("alerts")} candidate={out["cpu_reference_candidate"]}')
        return {'ui':{'text':[result]},'result':(result,)}


NODE_CLASS_MAPPINGS={
    'BartAIH3RegionQualityGateV08':BartAIH3RegionQualityGateV08,
    'BartAIH3RegionQualityAuditV08':BartAIH3RegionQualityAuditV08,
}
NODE_DISPLAY_NAME_MAPPINGS={
    'BartAIH3RegionQualityGateV08':'H3 Region Quality CPU + Qwen V0.8 — BART',
    'BartAIH3RegionQualityAuditV08':'H3 Region / Model Audit V0.8 — BART',
}
