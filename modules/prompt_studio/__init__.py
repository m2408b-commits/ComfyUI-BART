import json
from .studio import DEFAULT_SCRIPT, START, CONTINUE, compile_prompt

class BartCzechPromptStudio:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'clip_index': ('INT', {'default':1,'min':1,'max':30}),
            'header_mode': (['auto','start','continue','custom','off'], {'default':'auto'}),
            'subject_cz': ('STRING', {'default':''}),
            'start_definition': ('STRING', {'multiline':True,'default':START}),
            'continuation_definition': ('STRING', {'multiline':True,'default':CONTINUE}),
            'custom_definition': ('STRING', {'multiline':True,'default':''}),
            'scene_script': ('STRING', {'multiline':True,'default':DEFAULT_SCRIPT}),
            'dialogue_script': ('STRING', {'multiline':True,'default':DEFAULT_SCRIPT}),
        },'optional':{'context_present':('BOOLEAN',{'forceInput':True}), 'context_latent':('LATENT',{'forceInput':True}), 'use_actual_context':('BOOLEAN',{'default':False}), 'native_packet':('BOOLEAN',{'default':False})},'hidden':{'unique_id':'UNIQUE_ID'}}
    RETURN_TYPES = ('STRING','STRING','STRING','STRING','STRING')
    RETURN_NAMES = ('PROMPT_EN','SCENE_CZ','SCENE_EN','DIALOG_CZ','SCRIPT_PACKET')
    FUNCTION = 'run'
    CATEGORY = '𝘽𝘼𝙍𝙏/Cinema'
    OUTPUT_NODE = True
    def run(self,clip_index,header_mode,subject_cz,start_definition,continuation_definition,custom_definition,scene_script,dialogue_script,context_present=None,context_latent=None,use_actual_context=False,unique_id=None,native_packet=False):
        packet=json.dumps({'fields':dict(header_mode=header_mode,subject_cz=subject_cz,start_definition=start_definition,continuation_definition=continuation_definition,custom_definition=custom_definition,scene_script=scene_script,dialogue_script=dialogue_script),'node_id':unique_id},ensure_ascii=False)
        if native_packet:
            return {'result':('','','','',packet)}
        if use_actual_context:
            context_present = context_latent is not None
        prompt,cz,en,dialog,mode = compile_prompt(clip_index,scene_script,dialogue_script,subject_cz,header_mode,start_definition,continuation_definition,custom_definition,context_present)
        if unique_id is not None:
            try:
                from server import PromptServer
                PromptServer.instance.send_sync('bart_czech_prompt_result',{'node_id':str(unique_id),'clip':clip_index,'prompt':prompt,'header':mode})
            except Exception as exc:
                print('[Czech Prompt Studio] UI status unavailable:',exc)
        return {'ui':{'text':[prompt]},'result':(prompt,cz,en,dialog,packet)}

class BartNativeScriptStudioV3(BartCzechPromptStudio):
    """Dedicated V3 packet producer; never relies on a legacy fifth socket."""
    RETURN_TYPES = ('STRING',)
    RETURN_NAMES = ('SCRIPT_PACKET',)
    OUTPUT_NODE = False
    @classmethod
    def INPUT_TYPES(cls):
        d=super().INPUT_TYPES();d["optional"]["timeline_config"]=("STRING",{"default":"{}"});return d
    def run(self, clip_index, header_mode, subject_cz, start_definition, continuation_definition, custom_definition, scene_script, dialogue_script, context_present=None, context_latent=None, use_actual_context=False, unique_id=None, native_packet=True, timeline_config="{}"):
        packet = json.dumps({'fields':dict(header_mode=header_mode,subject_cz=subject_cz,start_definition=start_definition,continuation_definition=continuation_definition,custom_definition=custom_definition,scene_script=scene_script,dialogue_script=dialogue_script),'node_id':unique_id,'timeline':{k:v for k,v in json.loads(timeline_config or '{}').items() if k!='motion' and not str(k).startswith('_')},'motion_timeline':json.loads(timeline_config or '{}').get('motion',{})},ensure_ascii=False)
        return (packet,)
    def compile_scene(self, **kwargs):
        return super().run(**kwargs, native_packet=False)

NODE_CLASS_MAPPINGS = {'BartCzechPromptStudio':BartCzechPromptStudio, 'BartNativeScriptStudioV3':BartNativeScriptStudioV3}
NODE_DISPLAY_NAME_MAPPINGS = {'BartCzechPromptStudio':'Czech Prompt Studio 𝘽𝘼𝙍𝙏', 'BartNativeScriptStudioV3':'Czech Prompt Studio V3 𝘽𝘼𝙍𝙏'}
WEB_DIRECTORY = './web'
