"""BART Lab 06 – read-only telemetry attached to the EXISTING post-CFG Probe A3.

This is not the original Intent Bridge V0.2. It observes metadata only, never
edits an H3 tensor, never triggers Qwen and never claims AI inference occurred.
ComfyUI A3 remains the sole post-CFG hook. Disabled by default.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time
import uuid

PROTOCOL = 'BART-AI-H3-LIVE-HOOK-LAB-06'
CONFIG_NAME = 'bart_lab06_config.json'
DEFAULTS = {'enabled': False, 'clip_index': 1, 'expected_steps': 8,
            'evidence_filename': ''}
MAX_EVIDENCE_BYTES = 192_000


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def _plain_int(v, lo, hi):
    return type(v) is int and lo <= v <= hi


def read_config(project, clip_index, path=None):
    """Strict opt-in; zero activity by default; never change A3 config."""
    filename = Path(path) if path is not None else Path(__file__).with_name(CONFIG_NAME)
    if not filename.is_file():
        return None
    cfg = json.loads(filename.read_text(encoding='utf-8-sig'))
    if not isinstance(cfg, dict) or set(cfg) - set(DEFAULTS):
        raise ValueError('Lab06: invalid config keys')
    cfg = {**DEFAULTS, **cfg}
    if type(cfg['enabled']) is not bool or not _plain_int(cfg['clip_index'], 1, 30) \
       or not _plain_int(cfg['expected_steps'], 1, 128):
        raise ValueError('Lab06: invalid config types/ranges')
    if not isinstance(cfg['evidence_filename'], str) or (
        cfg['evidence_filename'] and (cfg['evidence_filename'] != Path(cfg['evidence_filename']).name
        or not cfg['evidence_filename'].endswith('.json')
        or len(cfg['evidence_filename']) > 80)):
        raise ValueError('Lab06: evidence filename must be a safe local JSON basename')
    if not isinstance(project, str) or not project or not _plain_int(clip_index,1,30):
        raise ValueError('Lab06: invalid active project or clip')
    if not cfg['enabled'] or clip_index != cfg['clip_index']:
        return None
    return cfg


def check_evidence(evidence, *, project, clip_index, path=None):
    """Validate precomputed Lab05-format CPU/V09/V10 evidence – no online AI claims."""
    if not isinstance(evidence, dict):
        return 'NO_EVIDENCE'
    expected = hashlib.sha256(project.encode('utf-8')).hexdigest()
    if evidence.get('protocol') != 'BART-LAB06-OFFLINE-EVIDENCE-V1':
        return 'INVALID_EVIDENCE_PROTOCOL'
    if evidence.get('project_sha256') != expected or type(evidence.get('clip_index')) is not int \
       or evidence.get('clip_index') != clip_index:
        return 'WRONG_PROJECT_OR_CLIP'
    ai, quality, v09, v10 = (evidence.get(k) for k in ('ai_v06','quality_v07','v09','v10'))
    if not all(isinstance(v,dict) for v in (ai,quality,v09,v10)):
        return 'MISSING_REPORTS'
    if not (ai.get('protocol') == 'BART-H3-FAST-DECISION-V06'
            and ai.get('provenance') == 'CPU_NUMERIC_ONLY_NOT_LEARNED_AI'
            and ai.get('clip_index') == clip_index
            and ai.get('quality_action') == 'NO_LATENT_EDIT'
            and ai.get('production_approved') is False):
        return 'INVALID_AI_V06'
    if not (quality.get('clip_index') == clip_index
            and quality.get('latent_action') == 'NO_LATENT_EDIT'
            and quality.get('quality_approved') is False
            and quality.get('production_approved') is False):
        return 'INVALID_QUALITY_V07'
    if not (v09.get('protocol') == 'BART-V09-TEMPORAL-EVIDENCE-LAB'
            and v09.get('clip_index') == clip_index
            and v09.get('latent_action') == 'NO_LATENT_EDIT'
            and v09.get('quality_approved') is False
            and v09.get('production_approved') is False):
        return 'INVALID_V09'
    if not (v10.get('protocol') == 'BART-V09-V10-HANDOFF-LAB-01'
            and v10.get('clip_index') == clip_index
            and v10.get('latent_action') == 'NO_LATENT_EDIT'
            and v10.get('decision') in ('HOLD_NO_EDIT','HUMAN_REVIEW_ONLY')
            and v10.get('tensor_modified') is False
            and v10.get('v09_sha256') == canonical_hash(v09)):
        return 'INVALID_V10_BINDING'
    return 'VALID_OFFLINE_CPU_EVIDENCE_NOT_LIVE_QWEN'


def load_evidence(cfg, *, project, clip_index, directory=None):
    name = cfg['evidence_filename']
    if not name:
        return 'NO_EVIDENCE', None
    root = Path(directory) if directory is not None else Path(__file__).parent
    path = root / name
    if not path.is_file() or path.stat().st_size > MAX_EVIDENCE_BYTES:
        return 'EVIDENCE_MISSING_OR_OVERSIZED', None
    try:
        evidence=json.loads(path.read_text(encoding='utf-8-sig'))
        status = check_evidence(evidence,project=project,clip_index=clip_index)
        return status, canonical_hash(evidence) if status.startswith('VALID_') else None
    except (ValueError,TypeError,OverflowError,UnicodeError):
        return 'EVIDENCE_DECODE_ERROR', None


class Lab06Observer:
    def __init__(self, path, *, project, clip_index, expected_steps, evidence_status, evidence_hash=None):
        if not _plain_int(expected_steps,1,128):
            raise ValueError('Lab06: expected_steps invalid')
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.handle=self.path.open('x',encoding='utf-8')
        self.run_id=uuid.uuid4().hex
        self.project_hash=hashlib.sha256(project.encode('utf-8')).hexdigest()[:16]
        self.clip_index=clip_index
        self.expected_steps=expected_steps
        self.evidence_status=evidence_status
        self.evidence_hash=evidence_hash
        self.calls=0
        self.last_sigma=None
        self.rejections=0
        self.started=time.perf_counter()
        self._write({'event':'ATTACHED','protocol':PROTOCOL,'run_id':self.run_id,
                     'clip_index':clip_index,'project_hash_prefix':self.project_hash,
                     'expected_steps':expected_steps,'evidence_status':evidence_status,
                     'offline_evidence_sha256':evidence_hash,
                     'mode':'OBSERVE_NO_EDIT', 'live_qwen_inference_this_run':False,
                     'original_intent_bridge_v02_used':False,
                     'source':'EXISTING_BART_A3_POST_CFG_HOOK',
                     'source_note':'Runtime hook provenance is not a cryptographic AI attestation.'})

    def _write(self,row):
        self.handle.write(json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
        self.handle.flush()

    def observe(self, record):
        """record: A3's already-captured metadata; do not touch the actual tensor."""
        self.calls+=1
        reasons=[]
        if not isinstance(record,dict) or record.get('event')!='STEP' or record.get('call')!=self.calls:
            reasons.append('MISSING_OR_MISALIGNED_A3_RECORD')
            record=record if isinstance(record,dict) else {}
        sigma=record.get('sigma')
        if type(sigma) not in (int,float) or not math.isfinite(sigma) or sigma < 0:
            reasons.append('NO_VALID_SIGMA')
        elif self.last_sigma is not None and sigma>self.last_sigma+1e-6:
            reasons.append('NONMONOTONIC_SIGMA')
        if self.calls>self.expected_steps:
            reasons.append('TOO_MANY_CALLBACKS')
        shape=record.get('denoised_shape')
        if not isinstance(shape,list) or not shape or not all(_plain_int(v,1,1_000_000_000) for v in shape):
            reasons.append('INVALID_DENOISED_SHAPE')
        if reasons:
            self.rejections+=1
        else:
            self.last_sigma=sigma
        self._write({'event':'POST_CFG_STEP','protocol':PROTOCOL,'run_id':self.run_id,
            'clip_index':self.clip_index,'step':self.calls,'sigma':sigma if type(sigma) in (int,float) and math.isfinite(sigma) else None,
            'sigma_source':record.get('sigma_source'),'denoised_shape':shape,'denoised_dtype':record.get('denoised_dtype'),
            'evidence_status':self.evidence_status,'offline_evidence_matches_project_clip':self.evidence_status.startswith('VALID_'),
            'live_ai_evidence_attested':False,
            'status':'OBSERVED_NO_EDIT' if not reasons else 'REJECT_METADATA_NO_EDIT',
            'reasons':reasons,'latent_action':'NO_LATENT_EDIT',
            'torch_tensor_modified':False,'original_intent_bridge_v02_used':False})
        if self.calls==self.expected_steps:
            self._write({'event':'EXPECTED_STEPS_REACHED','steps':self.calls,'rejected':self.rejections,
                'no_latent_edit':True,'elapsed_s':round(time.perf_counter()-self.started,3)})

    def failed(self, exc):
        try: self._write({'event':'OBSERVABILITY_ERROR','error_type':type(exc).__name__,
                          'error':str(exc)[:240], 'latent_action':'NO_LATENT_EDIT'})
        except Exception: pass

    def close(self):
        if not self.handle.closed:
            self.handle.close()

    def __del__(self):
        try: self.close()
        except Exception: pass


def make_observer_if_enabled(*, recorder_path, project, clip_index):
    cfg=read_config(project,clip_index)
    if cfg is None: return None
    evidence_status, evidence_hash=load_evidence(cfg,project=project,clip_index=clip_index)
    path=Path(recorder_path)
    return Lab06Observer(path.with_name('lab06_'+path.name),project=project,clip_index=clip_index,
                         expected_steps=cfg['expected_steps'],
                         evidence_status=evidence_status,evidence_hash=evidence_hash)


def combine_callbacks(original_callback, observer, recorder):
    """A3 is first; observer sees metadata only and can't affect sampler result."""
    def callback(args):
        result=original_callback(args)
        try:
            observer.observe(getattr(recorder,'last_hook_record',None))
        except Exception as exc:
            observer.failed(exc)
        return result
    return callback
