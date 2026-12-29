import {bartViewportSettling} from './zoom_stability.js';
import {installBartButtonTheme} from './button_theme_v13.js';
import {installLanguage} from './language.js';
import {app} from '../../scripts/app.js';
import {api} from '../../scripts/api.js';
import {CSS,MARKUP} from './template.js?v=218';
const MAP={clip:[2456,'clip_name'],vvae:[2457,'vae_name'],avae:[2458,'vae_name'],sv:[2502,'shift_video'],sa:[2502,'shift_audio'],duration:[216,'value'],durationMode:[9637,'duration_mode'],aspect:[217,'aspect_ratio'],mp:[217,'megapixels'],sampler:[208,'sampler_name'],scheduler:[209,'scheduler'],steps:[209,'steps'],denoise:[209,'denoise'],seed:[206,'noise_seed'],seedMode:[206,'control_after_generate']};
const ADV={advancedModel:[[null,'weight_dtype','Weight Dtype'],[null,'allow_unverified','Povolit neověřený model'],[2456,'device','CLIP Device'],[2456,'type','CLIP typ']],advancedVideo:[[217,'multiple','Zarovnání rozlišení'],[191,'ref_image_size','Velikost reference']],advancedPerf:[[301,'fused_qkv','Fused QKV'],[301,'mlp_memory','MLP Memory'],[301,'chunk_rows','Chunk rows'],[301,'preserve_precision','Preserve precision'],[301,'precision_mode','Precision mode'],[301,'qkv_streaming_mode','QKV streaming'],[301,'embedding_memory_mode','Embedding memory'],[301,'kitchen_v_memory_mode','Kitchen V memory']]};
const SG='70ee82a8-00e2-4cc4-9a00-8a8a3f11c024';
const EXPECT={9635:'BartH3LoraStack',2456:'CLIPLoader',2457:'VAELoader',2458:'VAELoader',2502:'MiniMaxH3SigmaShift',216:'PrimitiveFloat',9637:'BartClipDuration',217:'ResolutionSelector',208:'KSamplerSelect',209:'BasicScheduler',206:'RandomNoise',191:'MiniMaxH3ReferenceToVideo',2455:'BartH3DirectorConsole',301:'H3MemoryOptimization'};
// IDs can be reassigned by ComfyUI during subgraph normalization.
// Graphs may be detached or still configuring during tab switches.
function safeInputNode(n,i){
 if(!n || !Number.isInteger(i) || i<0 || !n.inputs?.[i])return null;
 const g=n.graph;
 if(!g)return null;
 try { const src=n.getInputNode?.(i); if(src)return src; } catch(e) { if(!(e instanceof TypeError))throw e; }
 try {
  const id=n.inputs[i].link;
  if(id==null)return null;
  const l=g.getLink?.(id)??g.links?.get?.(id)??g.links?.[id];
  return l ? (g.getNodeById?.(l.origin_id)??null) : null;
 } catch(e) { if(!(e instanceof TypeError))throw e; return null; }
}
function findTarget(node,key){
 // The original reference node can now live inside Long Take Studio. Resolve the
 // instance actually fed by this Director, never an arbitrary other subgraph.
 if(key===191){
  const g=node.graph;const all=Array.from(g?.nodes??g?._nodes??[]);
  const isRef=x=>x&&(x.type===EXPECT[191]||x.comfyClass===EXPECT[191]);
  const source=safeInputNode;
  const studios=all.filter(x=>x.type==='aa842f2a-0f0d-4c12-9724-8cf37f89d301'&&x.inputs?.some((p,i)=>p.name==='Šířka'&&source(x,i)===node));
  if(studios.length){if(studios.length!==1)return null;const matches=Array.from(studios[0].subgraph?.nodes??studios[0].subgraph?._nodes??[]).filter(isRef);return matches.length===1?matches[0]:null;}
 }
 const graph=key===191?node.graph:node.subgraph;
 if(!graph)return null;
 const matches=t=>t&&(t.type===EXPECT[key]||t.comfyClass===EXPECT[key]);
 const nodes=Array.from(graph.nodes??graph._nodes??[]);
 const direct=graph.getNodeById?.(key)??graph.getNodeById?.(String(key));
 if(key===2457||key===2458){
   const role=key===2457?/video\s*vae/i:/audio\s*vae/i;
   const titled=nodes.filter(t=>matches(t)&&role.test(t.title??''));
   if(titled.length===1)return titled[0];
   if(matches(direct)&&role.test(direct.title??''))return direct;
   const named=nodes.filter(t=>matches(t)&&role.test(String(t.widgets?.find(w=>w.name==='vae_name')?.value??'').replace(/[_-]/g,' ')));
   return named.length===1?named[0]:null;
 }
 if(matches(direct))return direct;
 const same=nodes.filter(matches);
 return same.length===1?same[0]:null;
}
function optimizerTargets(node){const list=[301].map(id=>findTarget(node,id));return list.every(Boolean)?list:null;}
function isOptMode(n){return n.mode===0||n.mode===4||n.mode==='0'||n.mode==='4';}
function setOptimizerMode(node,active){const list=optimizerTargets(node);if(!list||!list.every(isOptMode))return false;for(const n of list){n.mode=active?0:4;n.setDirtyCanvas?.(true,true);}node.subgraph?.setDirtyCanvas?.(true,true);node.graph?.setDirtyCanvas?.(true,true);node.graph?.change?.();return true;}
function attach(node){
 if(!node || node._bartIntegratedUI || node.type!==SG || !findTarget(node,2455) || typeof node.addDOMWidget!=='function')return;
 node._bartIntegratedUI=true;node.properties ||= {};node.color='#1b1f2a';node.bgcolor='#12151e';
 const root=document.createElement('div');root.style.cssText='width:100%;height:100%;overflow:auto;';const shadow=root.attachShadow({mode:'open'});queueMicrotask(()=>{const st=document.createElement("style");st.textContent="input[type=range]{min-height:24px!important;min-width:0;cursor:ew-resize;touch-action:none}input[type=range]::-webkit-slider-thumb{width:22px!important;height:22px!important;cursor:grab}input[type=range]::-moz-range-thumb{width:22px!important;height:22px!important;cursor:grab}input[type=range]::-webkit-slider-runnable-track{min-height:10px;border-radius:6px}";shadow.append(st);});queueMicrotask(()=>installBartButtonTheme(shadow));shadow.innerHTML='<style>'+CSS+'</style>'+MARKUP;
 const $=id=>shadow.getElementById(id);const durationField=$('duration').parentElement;const modeBox=document.createElement('div');const modeLabel=document.createElement('label');modeLabel.textContent='Režim délky / Duration mode';const modeSelect=document.createElement('select');modeSelect.id='durationMode';modeBox.append(modeLabel,modeSelect);durationField.after(modeBox);const status=t=>{$('status').textContent=t};let entries=[],bindings=[],initial=null;
 const lookup=(id,name)=>{const key=id===null?2455:id;const target=findTarget(node,key);if(!target||(target.type!==EXPECT[key]&&target.comfyClass!==EXPECT[key]))return null;const w=target.widgets?.find(x=>x.name===name);return w?{target,w}:null};
 function write(id,name,value){const found=lookup(id,name);if(!found)return false;const {target,w}=found;if(target.inputs?.some(x=>x.name===name&&x.link!=null))return false;const old=w.value;w.value=value;try{w.callback?.(value,app.canvas,target)}catch(e){w.value=old;status(String(e));return false}target.setDirtyCanvas?.(true,true);node.graph?.setDirtyCanvas?.(true,true);node.graph?.change?.();return true}
 function options(w){let v=w.options?.values;if(typeof v==='function'){try{v=v.call(w)}catch{v=null}}return Array.isArray(v)?v:null}
 function fillSelect(e,values,current){e.replaceChildren();for(const v of [...new Set([...(values||[]),current].filter(x=>x!=null).map(String))]){const o=document.createElement('option');o.value=v;o.textContent=v;e.append(o)}e.value=String(current??'')}
 const numberControls=new WeakMap();
 function numericConfig(e,w,name){
  const o=w.options||{}, original=numberControls.get(e)?.original||{};
  const positive=x=>Number.isFinite(x)&&x>0;
  const step=name==='noise_seed'||name==='steps'?1:positive(o.step2)?o.step2:positive(o.step)?o.step/10:positive(Number(original.step))?Number(original.step):Number.isInteger(w.value)&&o.precision!==undefined&&o.precision===0?1:0.01;
  const min=name==='noise_seed'?0:Number.isFinite(o.min)?o.min:original.min!==null&&original.min!==undefined?Number(original.min):-Infinity;
  const max=name==='noise_seed'?Math.min(Number.isFinite(o.max)?o.max:Number.MAX_SAFE_INTEGER,Number.MAX_SAFE_INTEGER):Number.isFinite(o.max)?o.max:original.max!==null&&original.max!==undefined?Number(original.max):Infinity;
  return {step,min,max};
 }
 function setDisabled(e,disabled){e.disabled=!!disabled;const c=numberControls.get(e);if(c){c.up.disabled=c.down.disabled=e.disabled;if(c.slider)c.slider.disabled=e.disabled||c.outside;}}
 function prepareNumber(e,name){
  if(numberControls.has(e))return numberControls.get(e);
  const original={min:e.getAttribute('min'),max:e.getAttribute('max'),step:e.getAttribute('step')};
  const wasRange=e.type==='range', wrap=document.createElement('div'),buttons=document.createElement('div');wrap.className='bart-number';buttons.className='bart-arrows';
  const make=(symbol,desc)=>{const b=document.createElement('button');b.type='button';b.textContent=symbol;b.title=desc;b.setAttribute('aria-label',desc);return b};
  const up=make('▲','Zvýšit: '+name),down=make('▼','Snížit: '+name);buttons.append(up,down);
  e.before(wrap);wrap.append(e,buttons);e.type='text';e.inputMode=name==='noise_seed'||name==='steps'?'numeric':'decimal';e.setAttribute('aria-label',name);e.autocomplete='off';
  let slider=null;if(wasRange){slider=document.createElement('input');slider.type='range';slider.className='bart-fine-range';slider.setAttribute('aria-label','Posuvník: '+name);wrap.after(slider);const output=$(e.id+'O');if(output)output.hidden=true;}
  const c={original,up,down,slider,outside:false};numberControls.set(e,c);return c;
 }
 function bind(e,id,name){
  const found=lookup(id,name);setDisabled(e,!found||!!found?.target.inputs?.some(x=>x.name===name&&x.link!=null));if(!found)return;
  const {w}=found,v=w.value,vals=options(w);
  if(e.tagName==='SELECT')fillSelect(e,vals,v);
  else if(e.type==='checkbox')e.checked=Boolean(v);
  else if(typeof v==='number'){
   const c=prepareNumber(e,name),cfg=numericConfig(e,w,name),{min,max,step}=cfg;
   const display=()=>{e.value=String(w.value);if(c.slider){const lo=Math.max(min,Number(c.original.min??0)),hi=Math.min(max,Number(c.original.max??100));c.slider.min=String(lo);c.slider.max=String(Math.max(lo,hi));c.slider.step=String(step);c.outside=Number(w.value)<lo||Number(w.value)>hi||hi<=lo;c.slider.value=String(w.value);c.slider.title=c.outside?'Hodnota mimo jemný rozsah; použijte číslo a šipky.':'';c.slider.disabled=e.disabled||c.outside;}};
   const commit=raw=>{if(e.disabled)return;const str=String(raw).trim().replace(',','.');const value=Number(str);if(!str||!Number.isFinite(value)||value<min||value>max||(name==='noise_seed'&&!Number.isSafeInteger(value))||(name==='steps'&&!Number.isInteger(value))){status('Neplatná hodnota nebo mimo rozsah uzlu.');display();return}if(write(id,name,value)){status('Nastavení uloženo do modulu.');display();sync()}else{display();status('Parametr není dostupný nebo je řízen kabelem.')}};
   const nudge=dir=>{const current=Number(w.value);const next=Math.min(max,Math.max(min,Number((current+dir*step).toPrecision(15))));if(name==='noise_seed'){const seed=Math.min(max,Math.max(min,current+dir));if(seed!==current)commit(seed)}else if(next!==current)commit(next)};
   c.up.onclick=()=>nudge(1);c.down.onclick=()=>nudge(-1);
   e.onchange=()=>commit(e.value);e.onkeydown=ev=>{if(ev.key==='ArrowUp'||ev.key==='ArrowDown'){ev.preventDefault();ev.stopPropagation();nudge(ev.key==='ArrowUp'?1:-1)}else if(ev.key==='Enter'){ev.preventDefault();ev.stopPropagation();e.blur()}else if(ev.key==='Escape'){display();e.blur();}};
   if(c.slider){c.slider.oninput=()=>{e.value=c.slider.value};c.slider.onchange=()=>commit(c.slider.value);}
   display();setDisabled(e,e.disabled);return;
  }else e.value=String(v??'');
  e.onchange=()=>{const value=e.type==='checkbox'?e.checked:e.value;if(write(id,name,value)){status('Nastavení uloženo do modulu.');sync()}else status('Parametr není dostupný nebo je řízen kabelem.')};
 }

 // H3 LoRA settings belong to a real internal node; no graph bypass or model load on OFF.
 const loraPanel=document.createElement('section');loraPanel.className='panel bart-h3-lora';
 loraPanel.style.cssText='grid-column:1/-1;margin:0;border-color:#485276;';
 loraPanel.innerHTML=`<style>.bart-h3-lora .lora-head{display:flex;justify-content:space-between;align-items:center;gap:12px;padding:12px;border:1px solid #46516d;border-radius:10px;background:#1a2030}.bart-h3-lora[data-active="true"] .lora-head{background:linear-gradient(110deg,#213c57,#393356,#412936);border-color:#818cf8}.bart-h3-lora .lora-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;margin-top:12px}.bart-h3-lora .lora-row{display:grid;grid-template-columns:56px minmax(0,1fr);gap:8px;padding:8px;border:1px solid #343d53;background:#141925;border-radius:8px;min-width:0}.bart-h3-lora .lora-row[data-enabled="true"]{border-color:var(--slot-color);background:#222a3d}.bart-h3-lora .lora-thumb{width:56px;height:68px;display:grid;place-items:center;position:relative;background:#0e1320;color:#7e8ba6;border-radius:5px;overflow:hidden;font-size:23px}.bart-h3-lora .lora-thumb img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;background:#0e1320}.bart-h3-lora .lora-thumb img[hidden]{display:none}.bart-h3-lora .lora-strength{display:grid;grid-template-columns:1fr 1fr;gap:5px;margin-top:6px}.bart-h3-lora .lora-strength input{padding:5px}.bart-h3-lora .lora-row select{padding:6px}.bart-h3-lora .lora-row label{margin:0}.bart-h3-lora .lora-row .slot-on{display:flex;align-items:center;gap:5px;margin-bottom:4px}.bart-h3-lora details{margin-top:10px}.bart-h3-lora .lora-info{display:block;margin:8px 0}.bart-h3-lora .lora-head strong{font-size:15px;color:#c5d5ff}.bart-h3-lora .lora-head small{display:block;margin-top:3px}@media(max-width:650px){.bart-h3-lora .lora-grid{grid-template-columns:1fr}}</style><div class="lora-head"><div><strong>H3 LoRA MANAGEMENT</strong><small id="h3LoraStatus">VYPNUTO</small></div><label class="opt-switch"><input id="h3LoraOn" type="checkbox"><span>LoRA</span></label></div><details><summary>LoRA sloty a miniatury</summary><small class="lora-info">Používej pouze LoRA kompatibilní s vybraným H3 modelem.</small><button type="button" id="h3LoraReload">Obnovit LoRA</button><div class="lora-grid" id="h3LoraRows"></div></details>`;
 shadow.querySelector('.hero')?.after(loraPanel);
 // Give the actual internal optimizer nodes a visible, independent control.
 // Move the existing advanced fields (not clones) into the same panel.
 const optPanel=document.createElement('section');
 optPanel.className='panel bart-h3-optimization';
 optPanel.style.cssText='grid-column:1/-1;margin:0;border-color:#485276;';
 optPanel.innerHTML=`<style>
 .bart-h3-optimization .bart-master-button,.bart-h3-lora .bart-master-button{display:block;width:100%;margin:8px 0 2px;padding:15px 16px;font-weight:850;font-size:16px;letter-spacing:.3px;border:2px solid;border-radius:10px;cursor:pointer;transition:background .12s,border-color .12s;}
 .bart-h3-optimization .bart-master-button[data-active="true"],.bart-h3-lora .bart-master-button[data-active="true"]{background:#14532d;color:#dcfce7;border-color:#22c55e;}
 .bart-h3-optimization .bart-master-button[data-active="false"],.bart-h3-lora .bart-master-button[data-active="false"]{background:#7f1d1d;color:#fee2e2;border-color:#ef4444;}
 .bart-h3-optimization .bart-master-button:disabled,.bart-h3-lora .bart-master-button:disabled{opacity:.5;cursor:not-allowed;background:#343b4d;color:#cbd5e1;border-color:#64748b;}
 .bart-h3-optimization .optimization-control{margin:0;padding:8px;border-color:#353b52;background:#141925;}
 .bart-h3-optimization .optimization-control .opt-switch{display:none;}
 .bart-h3-optimization details{margin-top:10px;}
 .bart-h3-optimization details>summary{cursor:pointer;color:#c3cbff;font-weight:750;padding:7px;}
 .bart-h3-optimization #advancedPerf{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin-top:12px;}
 </style><h2>H3 OPTIMALIZACE</h2><button class="bart-master-button" id="bartOptimizeButton" type="button" data-active="false">OPTIMALIZACE • VYPNUTO</button><div id="bartOptimizerControls"></div><details><summary>Nastavení optimalizace H3 – výkon a paměť</summary><div id="bartOptimizerFields"></div></details>`;
 loraPanel.after(optPanel);
 const oldOptControl=shadow.querySelector('.optimization-control');
 const oldOptFields=$('advancedPerf');
 optPanel.querySelector('#bartOptimizerControls').append(oldOptControl);
 optPanel.querySelector('#bartOptimizerFields').append(oldOptFields);
 const optimizeButton=optPanel.querySelector('#bartOptimizeButton');
 // The checkbox remains the single source of truth for the existing optimizer logic.
 optimizeButton.onclick=()=>{const t=optimizerTargets(node);if(!t||!t.every(isOptMode)){syncOptimization();return status('Optimalizace není dostupná v interních uzlech.');}const enabled=t.every(n=>Number(n.mode)===0);if(setOptimization(!enabled))status(!enabled?'H3 optimalizace zapnuta.':'H3 optimalizace vypnuta (Bypass).');};
 const loraButton=document.createElement('button');loraButton.type='button';loraButton.id='bartLoraMasterButton';loraButton.className='bart-master-button';loraButton.dataset.active='false';loraButton.textContent='LoRA • VYPNUTO';
 // Keep the original checkbox wired to the existing settings node, but use the button as UI.
 const loraCheck=$('h3LoraOn');loraCheck.parentElement.style.display='none';
 loraPanel.querySelector('.lora-head').after(loraButton);
 loraButton.onclick=()=>{const d=readLora();if(!d)return status('LoRA konfigurace není dostupná.');setLora(v=>{v.enabled=!d.enabled;});};
 const loraRows=[];let loraCatalog=[],loraRaw=null,loraVersion=0;
 function readLora(){const f=lookup(9635,'settings');if(!f)return null;try{const d=JSON.parse(f.w.value);return {enabled:!!d.enabled,loras:Array.from({length:10},(_,i)=>({enabled:false,name:'',model:1,clip:1,...(d.loras?.[i]??{})}))};}catch{return null;}}
 function setLora(edit){const d=readLora();if(!d)return;edit(d);if(write(9635,'settings',JSON.stringify(d))){loraRaw=null;syncLora();}}
 for(let i=0;i<10;i++){
   const r=document.createElement('div');r.className='lora-row';r.style.setProperty('--slot-color',['#38bdf8','#818cf8','#f43f5e'][i%3]);
   r.innerHTML=`<div class="lora-thumb" title="Náhled LoRA">▧<img hidden alt=""></div><div><label class="slot-on"><input type="checkbox"><span>LoRA ${i+1}</span></label><select aria-label="LoRA ${i+1}"></select><div class="lora-strength"><label>Model<input type="number" min="-20" max="20" step="0.05"></label><label>CLIP<input type="number" min="-20" max="20" step="0.05"></label></div></div>`;
   $('h3LoraRows').append(r);const on=r.querySelector('input[type=checkbox]'),sel=r.querySelector('select'),[model,clip]=r.querySelectorAll('input[type=number]'),img=r.querySelector('img');
   on.onchange=()=>setLora(d=>{d.loras[i].enabled=on.checked;});sel.onchange=()=>setLora(d=>{d.loras[i].name=sel.value;if(!sel.value)d.loras[i].enabled=false;});
   for(const [e,k] of [[model,'model'],[clip,'clip']])e.onchange=()=>{const v=Number(e.value);if(!e.value.trim()||!Number.isFinite(v)||v< -20||v>20){loraRaw=null;syncLora();return;}setLora(d=>{d.loras[i][k]=v;});};
   loraRows.push({r,on,sel,model,clip,img,key:null});
 }
 function syncLora(force=false){const f=lookup(9635,'settings');loraPanel.hidden=!f;if(!f)return;const d=readLora();if(!d)return;if(!force&&loraRaw===f.w.value)return;loraRaw=f.w.value;
   loraPanel.dataset.active=String(d.enabled);$('h3LoraOn').checked=d.enabled;$('h3LoraStatus').textContent=d.enabled?'ZAPNUTO':'VYPNUTO';
   loraButton.dataset.active=String(d.enabled);loraButton.textContent=d.enabled?'● LoRA • ZAPNUTO':'○ LoRA • VYPNUTO';
   loraButton.disabled=!!f.target.inputs?.some(i=>i.name==='settings'&&i.link!=null);
   for(let i=0;i<10;i++){const x=d.loras[i],a=loraRows[i];a.r.dataset.enabled=String(d.enabled&&!!x.enabled);a.on.checked=!!x.enabled;a.on.disabled=!d.enabled; a.sel.disabled=!d.enabled; a.model.disabled=a.clip.disabled=!d.enabled||!x.enabled;
     if(shadow.activeElement!==a.sel||force){fillSelect(a.sel,['',...loraCatalog],x.name);if(a.sel.options[0]?.value==='')a.sel.options[0].textContent='Bez LoRA';}
     if(shadow.activeElement!==a.model)a.model.value=x.model;if(shadow.activeElement!==a.clip)a.clip.value=x.clip;
     const key=JSON.stringify([x.name,loraVersion]);if(a.key!==key){a.key=key;a.img.hidden=true;a.img.onload=()=>{if(a.key===key)a.img.hidden=false;};a.img.onerror=()=>{if(a.key===key)a.img.hidden=true;};if(x.name)a.img.src=api.apiURL('/bart/krea/lora-thumbnail?'+new URLSearchParams({name:x.name,v:String(loraVersion)}));else a.img.removeAttribute('src');}
   }
 }
 $('h3LoraOn').onchange=()=>setLora(d=>{d.enabled=$('h3LoraOn').checked;});
 async function reloadLora(){try{const res=await api.fetchApi('/object_info/LoraLoader');if(!res.ok)throw Error('HTTP '+res.status);const data=await res.json();loraCatalog=data.LoraLoader?.input?.required?.lora_name?.[0]??[];if(!Array.isArray(loraCatalog))loraCatalog=[];}catch{loraCatalog=[];}loraVersion++;syncLora(true);}
 $('h3LoraReload').onclick=reloadLora;

 function addAdvanced(){for(const [section,fields] of Object.entries(ADV)){$(section).replaceChildren();for(const [id,name,label] of fields){const div=document.createElement('div'),l=document.createElement('label');l.textContent=label;const found=lookup(id,name);const w=found?.w;let e=document.createElement(w&&options(w)?'select':'input');if(typeof w?.value==='boolean')e.type='checkbox';else if(typeof w?.value==='number'&&e.tagName==='INPUT'){e.type='number';e.step='any'}div.append(l,e);$(section).append(div);bind(e,id,name);bindings.push([e,id,name])}}}
 function pyRound(v){const floor=Math.floor(v),fraction=v-floor;return fraction===0.5?floor+(floor%2):Math.round(v)}
 function sync(){for(const k of ['sv','sa','steps','denoise'])if($(k+'O'))$(k+'O').textContent=$(k).value;const a=Math.max(5,pyRound(Number($('duration').value)*24));const n=a+(5-a%17+17)%17;$('frames').textContent=lookup(9637,'duration_mode')?.w.value==='scenario'?'SCENARIO · výchozí / default: '+n+' / '+(n/24).toFixed(2)+' s':n+' snímků / '+(n/24).toFixed(2)+' s';const ratio=String(lookup(217,'aspect_ratio')?.w.value??'').match(/(\d+):(\d+)/);const mp=Number(lookup(217,'megapixels')?.w.value),multiple=Number(lookup(217,'multiple')?.w.value);const linked=['aspect_ratio','megapixels','multiple'].some(k=>lookup(217,k)?.target.inputs?.some(i=>i.name===k&&i.link!=null));if(ratio&&mp>0&&multiple>0&&!linked){const w=+ratio[1],h=+ratio[2],scale=Math.sqrt(mp*1024*1024/(w*h)),width=pyRound(w*scale/multiple)*multiple,height=pyRound(h*scale/multiple)*multiple;if(width>0&&height>0){$('screen').style.aspectRatio=width+'/'+height;$('screen').style.width=Math.min(190,130*width/height)+'px';$('dimensions').textContent=width+' × '+height+' px';$('dimensions').title='Rozměry z ResolutionSelector, před upscalingem';return}}$('dimensions').textContent='— × — px';$('dimensions').title='Rozměry nelze určit z místních hodnot.'}
 const rates=[12,15,16,18,20,23.976,24,25,29.97,30,48,50,59.94,60];
 const nodeType=(n,t)=>n&&(n.type===t||n.comfyClass===t);
 const graphNodes=()=>Array.from(node.graph?.nodes??node.graph?._nodes??[]);
 function exportTarget(){const root=graphNodes(),studios=root.filter(n=>n.type==='91ac4ef3-c2df-4d53-83af-c69019d31034'&&Number(n.mode)===0&&n.inputs?.some((p,i)=>p.name==='VIDEO VAE'&&safeInputNode(n,i)===node));const saves=[...root,...studios.flatMap(n=>Array.from(n.subgraph?.nodes??n.subgraph?._nodes??[]))].filter(n=>(nodeType(n,'SaveVideo')||nodeType(n,'BartH3VideoExport'))&&Number(n.mode)===0);const candidates=saves.map(save=>{const i=save.inputs?.findIndex(x=>x.name==='video')??-1;return {save,i,source:i>=0?safeInputNode(save,i):null}}).filter(x=>x.source);const wired=candidates.filter(x=>nodeType(x.source,'BartH3OutputFPS')&&Number(x.source.mode)===0);return {wired,candidates:candidates.filter(x=>root.includes(x.save))};}
 function syncFps(){const {wired,candidates}=exportTarget();const select=$('outputFps'),button=$('connectFps');const found=wired.length===1?wired[0].source:null;const w=found?.widgets?.find(x=>x.name==='fps');const locked=found?.inputs?.some(x=>x.name==='fps'&&x.link!=null);if(w&&rates.includes(Number(w.value))){if(select.options.length!==rates.length)fillSelect(select,rates,w.value);select.value=String(w.value);select.disabled=!!locked;button.hidden=true;$('fpsNote').textContent=locked?'FPS řízeno kabelem.':Number(w.value)===24?'Nativní export • bez převodu.':'Export • výběr/opakování snímků, zvuk beze změny.';}else{select.disabled=true;button.hidden=!(wired.length===0&&candidates.length===1&&globalThis.LiteGraph?.createNode);$('fpsNote').textContent=wired.length>1?'Více exportních uzlů – nelze jednoznačně řídit.':'Připoj BART • Výstupní FPS před SaveVideo nebo načti nový workflow.';}}
 $('outputFps').onchange=()=>{const {wired}=exportTarget();if(wired.length!==1)return syncFps();const t=wired[0].source,w=t.widgets?.find(x=>x.name==='fps'),v=Number($('outputFps').value);if(!w||!rates.includes(v)||t.inputs?.some(x=>x.name==='fps'&&x.link!=null))return syncFps();w.value=v;w.callback?.(v,app.canvas,t);t.setDirtyCanvas?.(true,true);node.graph?.change?.();syncFps();};
 $('connectFps').onclick=()=>{const {wired,candidates}=exportTarget();if(wired.length||candidates.length!==1)return syncFps();const {save,i,source}=candidates[0],g=node.graph,linkId=save.inputs[i].link,link=g.getLink?.(linkId)??g.links?.get?.(linkId)??g.links?.[linkId];const slot=link?.origin_slot;if(!Number.isInteger(slot)||!globalThis.LiteGraph?.createNode)return;let added;try{added=globalThis.LiteGraph.createNode('BartH3OutputFPS');if(!added)throw Error('Uzel není registrován');added.pos=[save.pos[0]-310,save.pos[1]];g.add(added);const input=added.inputs?.findIndex(x=>x.name==='video');if(input<0||input==null)throw Error('Chybí VIDEO vstup');source.connect(slot,added,input);if(safeInputNode(added,input)!==source)throw Error('Nelze připojit vstup');added.connect(0,save,i);if(safeInputNode(save,i)!==added)throw Error('Nelze připojit výstup');g.change?.();status('Export FPS připojen. Ulož workflow.');}catch(e){if(added)g.remove?.(added);if(safeInputNode(save,i)!==source)source.connect(slot,save,i);status('Export nelze připojit: '+e.message);}syncFps();};

 // LiteGraph: ALWAYS = 0, BYPASS = 4. Do not treat mute (2) as bypass.
 function optimizer(){return optimizerTargets(node)}
 function syncOptimization(){const t=optimizer(),toggle=$('optimizationToggle'),fields=$('advancedPerf');const valid=!!t&&t.every(isOptMode);const active=valid&&t.every(x=>Number(x.mode)===0);const mixed=valid&&t.some(x=>Number(x.mode)===0)&&!active;toggle.disabled=!valid;toggle.checked=active;toggle.indeterminate=!!mixed;$('optimizationState').textContent=!valid?'Nedostupné':mixed?'ČÁSTEČNĚ':active?'ZAPNUTO':'VYPNUTO';$('optimizationNote').textContent=!valid?(!t?'Vnitřní uzly nenalezeny: '+[301].filter(id=>!findTarget(node,id)).map(id=>EXPECT[id]).join(', '):'Neplatný režim: '+t.map(x=>x.type+'='+x.mode).join(', ')):mixed?'Jeden z optimalizátorů je aktivní.':active?'H3 optimalizace paměti je aktivní.':'Bypass – hodnoty zůstávají uložené.';optimizeButton.disabled=!valid;optimizeButton.dataset.active=String(active);optimizeButton.textContent=!valid?'OPTIMALIZACE • NEDOSTUPNÁ':mixed?'◐ OPTIMALIZACE • ČÁSTEČNĚ':active?'● OPTIMALIZACE • ZAPNUTO':'○ OPTIMALIZACE • VYPNUTO';fields.classList.toggle('optimization-inactive',!active);for(const [e,id,name] of bindings){if(id!==301)continue;const f=lookup(id,name);setDisabled(e,!active||!f||!!f.target.inputs?.some(x=>x.name===name&&x.link!=null))}}
 function setOptimization(active){if(!setOptimizerMode(node,active))return false;syncOptimization();return true}
 $('optimizationToggle').onchange=()=>{const wanted=$('optimizationToggle').checked;if(setOptimization(wanted))status(wanted?'H3 optimalizace zapnuta.':'H3 optimalizace vypnuta (Bypass).');else{syncOptimization();status('H3 optimalizátor není dostupný.')}};
 // The source RandomNoise node owns the seed mode; the UI only selects
 // modes confirmed by its own COMBO options, never invents backend semantics.
 const seedModes=['fixed','decrement','increment','randomize'];
 const seedLabels={fixed:'🔒 Uzamčený',decrement:'−1',increment:'+1',randomize:'🎲 Náhodný'};
 const seedCycle=document.createElement('button');seedCycle.type='button';
 seedCycle.id='bart-seed-cycle-v1310';seedCycle.style.cssText='margin-top:5px;width:100%;border:1px solid #818cf8;border-radius:8px;padding:8px;cursor:pointer;background:#202d44;color:#dce4ff;font-weight:800;';
 $('seedMode')?.after(seedCycle);
 function syncSeedCycle(){const found=lookup(206,'control_after_generate');const avail=found?(options(found.w)??[]):[];
   const current=String(found?.w?.value??'fixed');
   seedCycle.textContent='REŽIM SEEDU • '+(seedLabels[current]??current);
   seedCycle.title='Přepínání: uzamčený → −1 → +1 → náhodný';
   seedCycle.disabled=!found || !!found.target.inputs?.some(i=>i.name==='control_after_generate'&&i.link!=null) || !avail.length;
   seedCycle.style.opacity=seedCycle.disabled?'.5':'1';
 }
 seedCycle.onclick=()=>{const found=lookup(206,'control_after_generate');if(!found)return;
   const avail=options(found.w)??[];const current=String(found.w.value);
   const valid=seedModes.filter(v=>avail.includes(v));
   if(!valid.length)return status('Režimy seedu nejsou dostupné v interním uzlu.');
   const next=valid[(valid.indexOf(current)+1+valid.length)%valid.length];
   if(write(206,'control_after_generate',next)){bind($('seedMode'),206,'control_after_generate');syncSeedCycle();status('Režim seedu: '+(seedLabels[next]??next));}
 };
 function refresh(){bindings=[];for(const [key,[id,name]] of Object.entries(MAP)){bind($(key),id,name);bindings.push([$(key),id,name])}addAdvanced();syncOptimization();sync();syncFps();syncLora();renderModels();syncSeedCycle()}
 function snapshot(){const s={};for(const [,id,name] of bindings){const f=lookup(id,name);if(f)s[id+':'+name]=f.w.value}const lw=lookup(9635,'settings');if(lw)s['9635:settings']=lw.w.value;const m=lookup(null,'model_key');if(m)s['null:model_key']=m.w.value;const t=optimizer();if(t&&t.every(isOptMode)&&t.every(x=>Number(x.mode)===Number(t[0].mode)))s['optimization:mode']=Number(t[0].mode);return s}
 function apply(s){let count=0;for(const [key,v] of Object.entries(s||{})){const [raw,name]=key.split(':');if(raw==='optimization'){if(name==='mode'&&(v===0||v===4)&&setOptimization(v===0))count++;continue}if(write(raw==='null'?null:Number(raw),name,v))count++}refresh();status('Obnoveno '+count+' hodnot.');}
 function sizeLabel(bytes){if(!Number.isFinite(bytes)||bytes<0)return 'nezjištěna';return bytes>=1e9?`${(bytes/1e9).toLocaleString('cs-CZ',{minimumFractionDigits:2,maximumFractionDigits:2})} GB`: `${(bytes/1e6).toLocaleString('cs-CZ',{minimumFractionDigits:2,maximumFractionDigits:2})} MB`}
 function archLabel(r){return ({h3_av:'MiniMax H3 video/audio • rozpoznáno z hlavičky',h3_image:'MiniMax H3 image • bez audio streamu',other:'Jiná / nerozpoznaná architektura',unknown:'Architektura neověřena'})[r?.architecture]||'Architektura neověřena'}
 function renderModels(){
  const current=lookup(null,'model_key')?.w.value||'';
  const rows=entries.filter(x=>($('category').value==='Všechny'||x.category===$('category').value)&&(!$('h3filter').checked||x.h3));
  const e=$('model');e.replaceChildren();
  const selected=entries.find(x=>x.key===current)||entries.find(x=>current.includes('||')&&x.name===current.split('||')[1]&&x.category!=='Checkpoints');
  if(selected&&!rows.includes(selected))rows.unshift(selected);
  if(!selected){const o=document.createElement('option');o.value=current;o.textContent=current.split('|').pop()||'Zvol model';e.append(o)}
  for(const r of rows){const o=document.createElement('option');o.value=r.key;o.textContent=r.folder+' / '+r.name+' · '+sizeLabel(r.bytes)+(r.gguf?' (pouze katalog)':'');e.append(o)}
  e.value=selected?.key||current;const r=selected;
  $('modelTitle').textContent=r?.name||current.split('|').pop()||'Model';
  $('modelSize').textContent=r?sizeLabel(r.bytes):'—';
  $('modelSize').title=r?`${r.bytes.toLocaleString('cs-CZ')} B na disku; nejde o VRAM`:'';
  $('modelMeta').textContent=r?`${r.category} • ${r.quant} • ${archLabel(r)}${$('h3filter').checked&&!r.h3?' • aktuální výběr mimo filtr':''}`:'Model není v načteném katalogu.';
  $('icon').replaceChildren();const b=document.createElement('b');b.textContent=r?.h3?'H3':'▧';const sm=document.createElement('small');sm.textContent=r?.quant||'BART MODEL';$('icon').append(b,sm);
  e.onchange=()=>{const r=entries.find(x=>x.key===e.value);if(!r)return;if(r.gguf){status('GGUF je zatím pouze v katalogu.');renderModels();return}if(write(null,'model_key',r.key)){status('Model vybrán. Kompatibilitu ověř při testu.');renderModels()}};
 }
 async function loadModels(){const button=$('refreshModels');button.disabled=true;button.textContent='Načítám…';try{const res=await api.fetchApi('/bart_h3_director/models');if(!res.ok)throw Error('HTTP '+res.status);entries=await res.json();renderModels();status('Nalezeno '+entries.length+' souborů v registrovaných složkách.')}catch(e){status('Katalog se nepodařilo načíst: '+e.message)}finally{button.disabled=false;button.textContent='Obnovit modely'}}
 $('category').onchange=renderModels;$('h3filter').onchange=renderModels;$('refreshModels').onclick=loadModels;
 $('random').onclick=()=>{const a=new Uint32Array(2);crypto.getRandomValues(a);const seed=(a[0]%2097152)*4294967296+a[1];write(206,'noise_seed',seed);refresh();status('Náhodný seed nastaven.');};
 $('save').onclick=()=>{node.properties.bart_h3_preset=snapshot();status('Předvolba uložena do vlastností uzlu. Ulož workflow.');};$('load').onclick=()=>{if(node.properties.bart_h3_preset)apply(node.properties.bart_h3_preset);else status('Předvolba zatím nebyla uložena.');};$('reset').onclick=()=>{if(initial)apply(initial)};
 const refreshBtn=document.createElement('button');refreshBtn.textContent='Načíst hodnoty modulu';refreshBtn.onclick=refresh;$('status').before(refreshBtn);
 const dom=node.addDOMWidget('bart_h3_director_ui','div',(installLanguage(node,root),root),{serialize:false,hideOnZoom:false,getMinHeight:()=>1040,getMaxHeight:()=>1900});
 if(dom)dom.computeSize=()=>[900,1040];
 node.setSize?.([Math.max(1050,node.size?.[0]||0),Math.max(1450,node.size?.[1]||0)]);
 const syncTimer=setInterval(()=>{if(node.graph&&!document.hidden&&!bartViewportSettling()){sync();syncFps();syncLora();syncOptimization();syncSeedCycle();}},700);const oldRemoved=node.onRemoved;node.onRemoved=function(){clearInterval(syncTimer);oldRemoved?.apply(this,arguments);};
 node._bartH3Init=()=>{refresh();if(!initial||!Object.keys(initial).some(k=>k.startsWith('209:')))initial=snapshot();loadModels();reloadLora()};node._bartH3Init();
}
function scan(){for(const n of app.graph?.nodes??[]){if(n.type!==SG)continue;try{if(!n._bartIntegratedUI)attach(n);else n._bartH3Init?.()}catch(e){console.error('[BART H3 integrated]',e)}}}
app.registerExtension({name:'BART.H3DirectorConsole.Integrated',
 afterConfigureGraph(){setTimeout(scan,100);},
 afterLoadGraph(){setTimeout(scan,100);},
 nodeCreated(node){if(node.type===SG)setTimeout(()=>{try{attach(node)}catch(e){console.error('[BART H3 integrated]',e)}},150);}
});
