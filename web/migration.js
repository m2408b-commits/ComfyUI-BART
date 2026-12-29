// Stable name-based serialization; support the two older widget layouts.
export const keys=['clip_index','header_mode','subject_cz','start_definition','continuation_definition','custom_definition','scene_script','dialogue_script','use_actual_context'];
const legacy=['clip_index','translation_model','translation_style',...keys.slice(1)];
const modes=new Set(['auto','start','continue','custom','off']);
const blank=()=>Array.from({length:30},(_,i)=>`${i+1}:`).join('\n===\n');
const isHead=x=>typeof x==='string' && /^\s*subject_definitions\s*:/i.test(x);
const isScript=x=>typeof x==='string' && /^\s*(?:(?:prompt|klip|scéna|scena|dialog)\s+)?\d{1,2}\s*[.:)]/i.test(x);
export function migrate(info){
 const stable=info?.properties?.bart_studio_fields_v022;
 if(stable && modes.has(stable.header_mode))return {values:stable,warning:''};
 const arr=info?.widgets_values;
 let v={}, warning='';
 if(Array.isArray(arr)){
  const hasClip=typeof arr[0]==='number'||(arr[0]==null&&arr.length>0); const a=hasClip?arr: [1,...arr];
  const isLegacy=typeof a[2]==='string' && ['faithful','cinematic'].includes(a[2]) && modes.has(a[3]) && a.length>=11;
  const names=isLegacy?legacy:keys;
  v=Object.fromEntries(names.map((k,i)=>[k,a[i]]));
  if(isLegacy)warning='Staré rozložení Ollama převedeno na Google.';
  // Already saved after the bad positional restore: recover headers only.
  if(['faithful','cinematic'].includes(v.subject_cz)&&modes.has(v.start_definition)&&isHead(v.custom_definition)&&isHead(v.scene_script)){
    v={...v,header_mode:v.start_definition,subject_cz:'',start_definition:v.custom_definition,continuation_definition:v.scene_script,custom_definition:'',scene_script:blank(),dialogue_script:isScript(v.dialogue_script)?v.dialogue_script:blank(),use_actual_context:true};
    warning='Opraveno posunuté rozložení. Pokud se scénář ze starého souboru ztratil, vlož jej znovu do Celého scénáře.';
  }
  // Named data may rescue a malformed array, but never override a valid current array.
  if(!modes.has(v.header_mode) && modes.has(info?.widgets_values_named?.header_mode))v={...info.widgets_values_named};
 }else if(info?.widgets_values_named)v={...info.widgets_values_named};
 const values={};for(const k of keys){const x=v[k];if(k==='clip_index'){if(Number.isInteger(x)&&x>=1&&x<=30)values[k]=x;}else if(k==='header_mode'){if(modes.has(x))values[k]=x;}else if(k==='use_actual_context'){if(typeof x==='boolean')values[k]=x;}else if(typeof x==='string')values[k]=x;}
 return {values,warning};
}
