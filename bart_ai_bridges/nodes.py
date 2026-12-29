"""ComfyUI nodes for BART AI Bridge Lab; simulated and opt-in learned model backends.

This is a graph laboratory, NOT a hook into the production H3 sampler.
"""
from __future__ import annotations

import numpy as np
import torch

from . import core

CATEGORY='BART / AI Director Lab'


class BartAISimScene:
    CATEGORY=CATEGORY
    FUNCTION='run'
    RETURN_TYPES=('IMAGE','IMAGE')
    RETURN_NAMES=('synthetic_clip','approved_anchor')
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'scenario':(['still','moving','complex','darkening','intentional_dark','blur'],),
                            'clip_index':('INT',{'default':1,'min':1,'max':30}),
                            'frame_count':('INT',{'default':56,'min':39,'max':107}),
                            'dim_factor':('FLOAT',{'default':0.75,'min':0.25,'max':1.0,'step':0.01})}}
    def run(self,scenario,clip_index,frame_count,dim_factor):
        # Original deterministic synthetic scene fixture; no real inference.
        t=np.linspace(0,1,frame_count,dtype=np.float32)
        yy,xx=np.mgrid[0:64,0:64].astype(np.float32)
        x=xx[None,:,:]; y=yy[None,:,:]
        frames=np.zeros((frame_count,64,64,3),np.float32)
        bg=np.stack([0.38+0.07*(xx/64),0.45+0.05*(yy/64),0.56+0.04*(xx/64)],-1)
        frames[:]=bg
        shift=np.zeros(frame_count,np.float32)
        if scenario in ('moving','complex'):
            shift=8*t if scenario=='moving' else 6*np.sin(t*np.pi*1.5)
        cx=32+shift[:,None,None]
        blob=((x-cx)/13)**2+((y-30)/18)**2<1
        frames[:]=np.where(blob[...,None],np.array([.78,.52,.45],np.float32),frames)
        # High-frequency light pattern in a fixed region for blur tests.
        frames[:,5:16,5:25,:]=0.28+0.36*(((np.arange(11)[:,None]+np.arange(20)[None,:])%2)[None,:,:,None])
        anchor=frames.copy()
        if scenario in ('darkening','intentional_dark'):
            frames=frames*(1-(1-dim_factor)*t)[:,None,None,None]
        if scenario=='blur':
            v=frames.copy();frames[frame_count//2:] = (v[frame_count//2:] +
                    np.roll(v[frame_count//2:],1,axis=1)+np.roll(v[frame_count//2:],-1,axis=2))/3
        return (torch.from_numpy(np.ascontiguousarray(frames)),torch.from_numpy(np.ascontiguousarray(anchor)))


class BartAISceneRequest:
    CATEGORY=CATEGORY; FUNCTION='run'
    RETURN_TYPES=('BART_AI_PACKET','STRING')
    RETURN_NAMES=('request_packet','request_preview_json')
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'video_frames':('IMAGE',),
                            'clip_index':('INT',{'default':1,'min':1,'max':30}),
                            'scene_intent':(['continue','intentional_darken','new_shot'],),
                            'max_reference_frames':(['5','22','39'],),
                            'simulation_authorized':('BOOLEAN',{'default':False}),
                            'synthetic_scenario':(['none','still','moving','complex','darkening','intentional_dark','blur','unknown'],),
                            'next_scene':('STRING',{'default':'Pokračuj plynule bez střihu.','multiline':True}),
                            'quality_priorities':('STRING',{'default':'face,eyes,skin,lighting,motion'})},
                'optional':{'quality_anchor':('IMAGE',)}}
    def run(self,video_frames,clip_index,scene_intent,max_reference_frames,simulation_authorized,synthetic_scenario,quality_anchor=None, next_scene='Pokračuj plynule bez střihu.', quality_priorities='face,eyes,skin,lighting,motion'):
        packet=core.make_packet(video_frames,clip_index=clip_index,intent=scene_intent,
                  scenario=synthetic_scenario,anchor=quality_anchor,
                  allow_simulation=simulation_authorized,max_context=int(max_reference_frames),
                  next_scene=next_scene,quality_priorities=quality_priorities)
        return (packet,core.report_json(core.public_request(packet,'motion')))


class _BaseModelBridge:
    CATEGORY=CATEGORY; FUNCTION='run'
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'request_packet':('BART_AI_PACKET',),
                            'backend':(['simulation','external_json','local_vlm'],),
                            'local_endpoint':('STRING',{'default':'http://127.0.0.1:8000/v1/chat/completions'}),
                            'model_name':('STRING',{'default':'local-vision-model'}),
                            'model_response_json':('STRING',{'default':'','multiline':True})}}
    def run(self,request_packet,backend,local_endpoint,model_name,model_response_json):
        verdict=core.query_model(request_packet,self.TASK,backend=backend,
                endpoint=local_endpoint,model_name=model_name,model_response_json=model_response_json)
        print(f'[BART AI {self.TASK.upper()}] source={verdict.get("source")} valid={verdict.get("ok")} elapsed_ms={verdict.get("elapsed_ms")}')
        return (verdict,core.report_json(verdict))


class BartAIModelBridge(_BaseModelBridge):
    TASK='motion'; RETURN_TYPES=('BART_AI_MOTION_VERDICT','STRING')
    RETURN_NAMES=('model_motion_verdict','model_json')

class BartAIQualityBridge(_BaseModelBridge):
    TASK='quality'; RETURN_TYPES=('BART_AI_QUALITY_VERDICT','STRING')
    RETURN_NAMES=('model_quality_verdict','model_json')


class BartAIMotionSelector:
    CATEGORY=CATEGORY; FUNCTION='run'
    RETURN_TYPES=('BART_AI_MOTION_PLAN','STRING','BOOLEAN')
    RETURN_NAMES=('motion_plan','decision_report','approved')
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'request_packet':('BART_AI_PACKET',),
                            'model_motion_verdict':('BART_AI_MOTION_VERDICT',)}}
    def run(self,request_packet,model_motion_verdict):
        choice=core.decide_motion(request_packet,model_motion_verdict)
        print(f'[BART AI SELECTOR] status={choice["status"]} length={choice.get("reference_frames",0)}')
        return choice,core.report_json(choice),bool(choice['ready'])


class BartAIQualityAxisController:
    CATEGORY=CATEGORY; FUNCTION='run'
    RETURN_TYPES=('BART_AI_QUALITY_POLICY','STRING','BOOLEAN')
    RETURN_NAMES=('quality_policy','axis_report','approved')
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'request_packet':('BART_AI_PACKET',),
                            'model_quality_verdict':('BART_AI_QUALITY_VERDICT',)}}
    def run(self,request_packet,model_quality_verdict):
        policy=core.decide_quality(request_packet,model_quality_verdict)
        print(f'[BART AI QUALITY AXIS] status={policy["status"]} action={policy["axis_action"]}')
        return policy,core.report_json(policy),bool(policy['ready'])


class BartAIReferenceGate:
    CATEGORY=CATEGORY; FUNCTION='run'
    RETURN_TYPES=('IMAGE','STRING')
    RETURN_NAMES=('approved_video_reference','commit_report')
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'motion_plan':('BART_AI_MOTION_PLAN',),
                            'quality_policy':('BART_AI_QUALITY_POLICY',)}}
    def run(self,motion_plan,quality_policy):
        tail=core.gate_reference(motion_plan,quality_policy)
        return tail,core.report_json({'status':'COMMIT','frames':len(tail),
                           'model_source':motion_plan.get('model_source'),'axis_action':quality_policy['axis_action']})


NODE_CLASS_MAPPINGS={
 'BartAISimSceneV01':BartAISimScene,
 'BartAISceneRequestV01':BartAISceneRequest,
 'BartAIModelBridgeV01':BartAIModelBridge,
 'BartAIQualityBridgeV01':BartAIQualityBridge,
 'BartAIMotionSelectorV01':BartAIMotionSelector,
 'BartAIQualityAxisControllerV01':BartAIQualityAxisController,
 'BartAIReferenceGateV01':BartAIReferenceGate,
}
NODE_DISPLAY_NAME_MAPPINGS={
 'BartAISimSceneV01':'Simulation Frame Source — BART',
 'BartAISceneRequestV01':'AI Scene Request — BART',
 'BartAIModelBridgeV01':'AI Model Bridge — BART',
 'BartAIQualityBridgeV01':'AI Quality Bridge — BART',
 'BartAIMotionSelectorV01':'AI Motion Selector — BART',
 'BartAIQualityAxisControllerV01':'Quality Axis Controller — BART',
 'BartAIReferenceGateV01':'AI Reference Gate — BART',
}
