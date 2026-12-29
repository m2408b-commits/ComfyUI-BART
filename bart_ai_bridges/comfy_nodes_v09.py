"""ComfyUI read-only audit nodes, BART V09 CPU temporal-trend experiment."""
from __future__ import annotations
import json
from . import core
from .quality_trend_v09 import scan

CATEGORY='BART / AI Director Lab / Real Qwen'

class BartAIH3TemporalTrendV09:
    CATEGORY=CATEGORY
    FUNCTION='run'
    RETURN_TYPES=('BART_H3_TREND_SCAN_V09','STRING','STRING')
    RETURN_NAMES=('trend_scan','quality_memory_out','scan_report_json')
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{
            'previous_video':('IMAGE',),
            'current_video':('IMAGE',),
            'clip_index':('INT',{'default':2,'min':2,'max':30}),
            'early_drift_ratio':('FLOAT',{'default':.90,'min':.75,'max':.98,'step':.01}),
            'strong_darken_ratio':('FLOAT',{'default':.82,'min':.7,'max':.94,'step':.01}),
            'detail_ratio':('FLOAT',{'default':.77,'min':.5,'max':.95,'step':.01})
        },'optional':{
            'master_anchor':('IMAGE',),
            'quality_memory_in':('STRING',)
        }}
    def run(self,previous_video,current_video,clip_index=2,early_drift_ratio=.90,
            strong_darken_ratio=.82,detail_ratio=.77,master_anchor=None,quality_memory_in=None):
        try:
            if not (.7<=strong_darken_ratio<early_drift_ratio<=.98):
                raise ValueError('brightness thresholds must be ordered')
            old=core.as_numpy(previous_video,min_frames=1)
            cur=core.as_numpy(current_video,min_frames=2)
            master=core.as_numpy(master_anchor,min_frames=1) if master_anchor is not None else None
            mem=json.loads(quality_memory_in) if quality_memory_in else None
            out=scan(old,cur,clip_index=clip_index,memory=mem,master=master,
                     early=early_drift_ratio,strong=strong_darken_ratio,detail=detail_ratio)
        except Exception as e:
            out={'protocol':'BART-V09-TEMPORAL-EVIDENCE-LAB','status':'CPU_ERROR_HOLD',
                 'clip_index':clip_index,'alerts':['CPU_ERROR'],'cautions':[],
                 'reason':f'{type(e).__name__}: {e}'[:300],
                 'origin':'CPU_MATCHED_REGION_HEURISTIC_NOT_QWEN',
                 'production_approved':False,'quality_approved':False,'latent_action':'NO_LATENT_EDIT',
                 'memory_out':None}
        report=json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)
        memtext=json.dumps(out.get('memory_out'),ensure_ascii=False,allow_nan=False) if out.get('memory_out') else ''
        print(f'[BART TREND V09 CPU] clip={clip_index} status={out["status"]} '
              f'alerts={out.get("alerts")} cum={out.get("cumulative_ratio")} cpu_ms={out.get("cpu_ms")}')
        return out,memtext,report

class BartAIH3TemporalTrendAuditV09:
    CATEGORY=CATEGORY
    OUTPUT_NODE=True
    FUNCTION='run'
    RETURN_TYPES=('STRING',)
    RETURN_NAMES=('audit_json',)
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'trend_scan':('BART_H3_TREND_SCAN_V09',)}}
    def run(self,trend_scan):
        # Lab only: audit never authorizes inference or modifies pixels/latents.
        status=trend_scan.get('status')
        d={'protocol':'BART-V09-TREND-AUDIT','status':status,
           'clip_index':trend_scan.get('clip_index'),
           'alerts':trend_scan.get('alerts',[]),
           'cautions':trend_scan.get('cautions',[]),
           'cumulative_ratio':trend_scan.get('cumulative_ratio'),
           'production_approved':False,'latent_action':'NO_LATENT_EDIT',
           'source':'CPU_HEURISTIC_NOT_QWEN',
           'notice':'LAB ONLY; CPU risk evidence does not establish semantic quality or permit automatic corrections.'}
        txt=json.dumps(d,ensure_ascii=False,indent=2)
        print(f'[BART TREND V09 AUDIT] status={status} alerts={d["alerts"]} '
              f'quality_approved=False')
        return {'ui':{'text':[txt]},'result':(txt,)}

NODE_CLASS_MAPPINGS={
    'BartAIH3TemporalTrendV09':BartAIH3TemporalTrendV09,
    'BartAIH3TemporalTrendAuditV09':BartAIH3TemporalTrendAuditV09
}
NODE_DISPLAY_NAME_MAPPINGS={
    'BartAIH3TemporalTrendV09':'H3 Temporal Quality Trend CPU V0.9 — BART',
    'BartAIH3TemporalTrendAuditV09':'H3 Temporal Quality Audit V0.9 — BART'
}
