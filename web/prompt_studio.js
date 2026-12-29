import {bartViewportSettling} from './zoom_stability.js';
import {registerStudio} from './ui_v31_lifecycle.js';
import {installLanguage} from './language.js';
import { app } from '../../scripts/app.js';
import { api } from '../../scripts/api.js';
import { createBartFooter } from './bart_brand.js';
import { migrate, keys } from './migration.js';
const handlers = new Map();
let activeVoiceStudioStop = null; // Only one browser speech session at a time.
api.addEventListener('bart_czech_prompt_result', e => handlers.get(String(e.detail?.node_id))?.(e.detail));
const css='background:#1b1f2a;color:#e2e8f0;border:1px solid #334155;border-radius:4px;padding:5px;box-sizing:border-box;font:12px Inter,Segoe UI,sans-serif;';
function el(tag,style='',text=''){const e=document.createElement(tag);e.style.cssText=style;e.textContent=text;return e;}
function parse(text,field='Scénář'){
 const lines=String(text??'').replace(/\r\n?/g,'\n').replace(/^\uFEFF/,'').split('\n');
 const divider=/^[ \t]*={3,}[ \t]*$/;
 const header=/^[ \t]*(?:(?:prompt|klip|scéna|scena|dialog)(?:[ \t]+(?:číslo|cislo|no\.?))?[ \t]+)?(\d{1,2})[ \t]*[.:)][ \t]?(.*)$/i;
 const explicit=lines.some(l=>divider.test(l)),out=new Map();let n=null,body=[];
 const finish=()=>{if(n!==null)out.set(n,body.join('\n').replace(/^\n+|\n+$/g,''));};
 lines.forEach((line,i)=>{if(divider.test(line)){finish();n=null;body=[];return;}const m=line.match(header);if(m&&(n===null||!explicit)){finish();n=Number(m[1]);body=[m[2]];if(n<1||n>30||out.has(n))throw Error(`${field}, řádek ${i+1}: neplatné nebo duplicitní číslo ${n}.`);}else if(n!==null){if(m&&explicit)throw Error(`${field}, řádek ${i+1}: chybí === před dalším blokem.`);body.push(line);}else if(line.trim())throw Error(`${field}, řádek ${i+1}: očekávám např. 1: nebo Prompt 1:.`);});finish();return out;
}
function serialize(map){return Array.from({length:30},(_,i)=>`${i+1}:${map.get(i+1)?' '+map.get(i+1):''}`).join('\n===\n');}
function parseTurns(raw){
 if(!raw.trim())return [];
 if(!raw.startsWith('@')){const i=raw.indexOf('\n');return i<0?[{speaker:'Vypravěč',speech:raw}]:raw.slice(i+1).trim()?[{speaker:raw.slice(0,i).trim()||'Vypravěč',speech:raw.slice(i+1)}]:[];}
 const turns=[];let current=null;
 for(const line of raw.split('\n')){if(line.startsWith('@')){if(current)turns.push(current);current={speaker:line.slice(1).trim(),speech:''};if(!current.speaker)throw Error('Za @ chybí jméno mluvčího.');current.lines=[];}else current.lines.push(line);}
 if(current)turns.push(current);
 return turns.map(t=>({speaker:t.speaker,speech:t.lines.join('\n')}));
}
function serializeTurns(turns){return turns.filter(t=>t.speech.trim()||t.speaker.trim()).map(t=>'@'+(t.speaker.trim()||'Vypravěč')+'\n'+t.speech).join('\n');}
function installPromptEmerald(root){
 const main=root,head=root.querySelector('[data-bart-main-title]'),footer=root.querySelector('[data-bart-footer]');
 if(!head||!footer)throw Error('Missing Prompt Studio frame');
 const lang=head.querySelector('span[data-bart-language]')||root.querySelector('span[data-bart-language]');
 root.dataset.promptUi2='1';root.dataset.bartStudioChrome='13';
 const css=document.createElement('style');css.textContent=`
[data-prompt-ui2]{position:relative!important;background:linear-gradient(90deg,#225b46 0%,#254335 34%,#141e30 68%,#080e19 100%)!important;border:1px solid #355648!important;padding:12px!important;border-radius:12px!important;color:#d9efe4!important}
[data-prompt-ui2] [data-bart-main-title]{height:65px!important;min-height:65px!important;max-height:65px!important;flex:0 0 65px!important;background:transparent!important;border:0!important;padding:0!important;overflow:visible!important;position:relative!important;z-index:3!important}
[data-prompt-ui2] [data-bart-language]{position:absolute!important;right:3px;top:15px;z-index:2;gap:3px!important}
[data-prompt-ui2] [data-bart-language] button{border:0!important;background:#273349!important;color:#d9efe4!important;font-size:10px!important;padding:5px!important;border-radius:5px!important;box-shadow:none!important}
[data-prompt-ui2] [data-bart-language] button[aria-pressed=true]{background:#28694e!important}
[data-prompt-ui2] [data-bart-header-accent]{display:none!important}
[data-prompt-ui2] .emerald-heading{display:block;width:100%;height:100%;overflow:visible;pointer-events:none}
[data-prompt-ui2] .glyph{fill:none;stroke:#eaf0fa;stroke-linecap:round;stroke-linejoin:round}
[data-prompt-ui2] .comet-tail{fill:#35d69a;filter:drop-shadow(0 0 3px #35d69a)}
[data-prompt-ui2] .comet-core{fill:#effff8;filter:drop-shadow(0 0 4px #35d69a)}
[data-prompt-ui2] .emerald-outline{position:absolute;inset:0;width:100%;height:100%;z-index:5;pointer-events:none;overflow:visible}
[data-prompt-ui2] .emerald-outline path{fill:none;stroke:#71e9b5;stroke-width:2;stroke-linecap:round;vector-effect:non-scaling-stroke;stroke-dasharray:10 115;stroke-dashoffset:10;animation:emerald-rise 9s linear infinite;filter:drop-shadow(0 0 3px #35d69a);opacity:.75}
[data-prompt-ui2] .emerald-meet{fill:#b0ffdb;filter:drop-shadow(0 0 5px #35d69a);animation:emerald-meet 9s linear infinite}
@keyframes emerald-rise{0%{stroke-dashoffset:10;opacity:0}5%{opacity:.75}92%{opacity:.9}100%{stroke-dashoffset:-100;opacity:0}}@keyframes emerald-meet{0%,88%,100%{opacity:0}94%{opacity:1}}
[data-prompt-ui2][data-emerald-state=work] .emerald-outline path,[data-prompt-ui2][data-emerald-state=work] .emerald-meet{animation-duration:3.8s}
[data-prompt-ui2][data-emerald-state=off] .emerald-outline{visibility:hidden}
[data-prompt-ui2] [data-bart-scroll-body]>details{background:linear-gradient(90deg,#295c46,#192b30 55%,#080e19)!important;border:0!important;border-radius:9px!important;padding:10px!important;box-shadow:none!important}
[data-prompt-ui2] [data-bart-scroll-body]>details>summary{list-style:none;padding:13px 12px!important;border-left:3px solid #52bd8b;color:#d9efe4!important;font-size:13px!important;font-weight:850!important;letter-spacing:.3px;cursor:pointer;text-transform:uppercase;display:flex;align-items:center;justify-content:space-between;gap:8px}
[data-prompt-ui2] summary::-webkit-details-marker{display:none}
[data-prompt-ui2] [data-bart-scroll-body]>details>summary::after{content:'⌄';font-size:19px;color:#8ce5b5}
[data-prompt-ui2] [data-bart-scroll-body]>details[open]>summary::after{content:'⌃'}
[data-prompt-ui2] [data-bart-scroll-body]>details[open]>summary{background:linear-gradient(90deg,#367b57,#243b36 65%,#0b1423);border-left-color:#8ce5b5}
[data-prompt-ui2] button:not([data-bart-mic-active]){border:0!important;background:linear-gradient(90deg,#36594a,#151e30)!important;color:#d9efe4!important;box-shadow:inset 0 1px 0 #ffffff17,0 2px 6px #0005!important;border-radius:8px!important}
[data-prompt-ui2] button[aria-pressed=true]:not([data-bart-mic-active]){background:linear-gradient(90deg,#3b9a6c,#245442 55%,#0b1423)!important;box-shadow:inset 0 1px 0 #b0f5d488,0 0 10px #43cb8566!important}
[data-prompt-ui2] button:hover:not(:disabled){filter:brightness(1.2)}[data-prompt-ui2] button:active:not(:disabled){transform:translateY(1px)}
[data-prompt-ui2] textarea,[data-prompt-ui2] select,[data-prompt-ui2] input:not([type=range]){background:#101b2d!important;color:#d9efe4!important;border:1px solid #3a6255!important}
[data-prompt-ui2] input[type=range]{accent-color:#42be83}
[data-prompt-ui2] [data-bart-voice-toolbar]{background:transparent!important;border:0!important}
[data-prompt-ui2] [data-bart-footer]{background:transparent!important;border:0!important;border-top:1px solid #303a4d!important;justify-content:flex-end!important;gap:10px!important;padding:5px 2px!important;min-height:26px!important}
[data-prompt-ui2] [data-bart-footer] svg,[data-prompt-ui2] [data-bart-footer] img{width:66px!important;height:22px!important;margin:0!important;filter:none!important}
[data-prompt-ui2] .emerald-version{font:700 10px system-ui;color:#98a6bb;letter-spacing:.7px}
@media(prefers-reduced-motion:reduce){[data-prompt-ui2] .emerald-outline,[data-prompt-ui2] .emerald-comet{visibility:hidden!important}}
`;root.append(css);
 head.replaceChildren();if(lang)head.append(lang);
 for(const a of root.querySelectorAll('[data-bart-header-accent]'))a.remove();
 const version=document.createElement('span');version.className='emerald-version';version.textContent='UI 2.0';footer.append(version);
 const TITLE_SCALE=0.8232235701906413;const glyphs=[["P", "M0 44 V9 H17 Q32 9 32 19 Q32 29 17 29 H0", 9, 2], ["R", "M0 44 V9 H17 Q32 9 32 19 Q32 29 17 29 H0 M17 29 L32 44", 48, 2], ["O", "M22 27 A11 18 0 1 0 0 27 A11 18 0 1 0 22 27", 87, 2], ["M", "M0 44 V9 L13 29 L25 9 V44", 116, 2], ["P", "M0 44 V9 H17 Q32 9 32 19 Q32 29 17 29 H0", 148, 2], ["T", "M0 9 H25 M13 9 V44", 187, 2], ["S", "M25 13 Q6 1 3 17 Q3 26 16 27 Q31 29 25 39 Q18 49 4 41", 232, 2], ["T", "M0 9 H25 M13 9 V44", 267, 2], ["U", "M0 9 V33 Q12 55 24 33 V9", 299, 2], ["D", "M0 44 V9 Q32 9 28 27 Q29 44 0 44", 331, 2], ["I", "M0 9 V44", 370, 2], ["O", "M22 27 A11 18 0 1 0 0 27 A11 18 0 1 0 22 27", 377, 2]];
 const ns='http://www.w3.org/2000/svg';const make=(tag,attrs,parent)=>{const e=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);if(parent)parent.append(e);return e;};
 const svg=make('svg',{viewBox:'0 0 600 65',class:'emerald-heading',role:'img','aria-label':'Prompt Studio',preserveAspectRatio:'xMinYMid meet'},head);
 const contours=[],groups=[];for(const [ch,d,x,w] of glyphs){const group=make('g',{transform:'translate('+(x*TITLE_SCALE)+' 7) scale('+TITLE_SCALE+' 1)'},svg);groups.push({group,x});make('path',{d,class:'glyph','stroke-width':w},group);for(const sub of d.split(/(?=M)/).filter(Boolean)){const path=make('path',{d:sub,fill:'none',stroke:'none'},group);contours.push({path,x});}}
 const cg=make('g',{class:'emerald-comet'},svg),tail=[];for(let i=11;i>=0;i--)tail.push(make('circle',{r:String(0.7+(11-i)*.12),class:'comet-tail',opacity:String(.04+(11-i)*.06)},cg));const dot=make('circle',{r:2.4,class:'comet-core'},cg);const flash=make('g',{opacity:'0'},cg);make('circle',{cx:586,cy:53,r:8,fill:'#35d69a',style:'filter:blur(4px)'},flash);make('circle',{cx:586,cy:53,r:2.8,fill:'#effff8'},flash);make('path',{d:'M574 53H598M586 41V65M580 47L592 59M580 59L592 47',stroke:'#82edc0','stroke-width':'1.1'},flash);
 // Sample the actual visible glyph outline; connect between letters, including word spaces.
 const samples=[];for(const c of contours){const len=c.path.getTotalLength();for(let i=0;i<=Math.ceil(len/1.5);i++){const pt=c.path.getPointAtLength(Math.min(len,i*1.5));samples.push([c.x+pt.x,pt.y]);}}
 let points=[],dist=[],total=0,lastGeometry='';
 function syncTitleGeometry(){
   const graphNodes=app.graph?.nodes??app.graph?._nodes??[];const k=graphNodes.find(n=>(n.comfyClass??n.type)==='BartKreaImageStudio');
   const widget=k?.widgets?.find(w=>w.name==='bart_krea_studio_ui');const ks=widget?.element?.shadowRoot?.querySelector('.ruby-heading');
   const kw=ks?.clientWidth||Math.max(1,(Number(k?.size?.[0])||506)-26),kh=ks?.clientHeight||65;
   const target=Math.min(1,kw/600,kh/65);const width=svg.clientWidth,height=svg.clientHeight;
   if(!width||!height)return;const scale=Math.min(target,height/65);const vw=width/scale;
   const reserve=Math.max(90,((lang?.offsetWidth||80)+12)/scale),xs=Math.min(TITLE_SCALE,Math.max(.15,(vw-reserve-8)/Math.max(...glyphs.map(g=>g[2]+32))));
   const signature=[vw.toFixed(2),xs.toFixed(4)].join(':');if(signature===lastGeometry)return;lastGeometry=signature;
   svg.setAttribute('viewBox',`0 0 ${vw} 65`);for(const {group,x} of groups)group.setAttribute('transform',`translate(${x*xs} 7) scale(${xs} 1)`);
   points=samples.map(([x,y])=>[x*xs,7+y]);points.push([Math.min(vw-20,Math.max(0,points.at(-1)[0]+14)),51],[vw-14,53]);flash.setAttribute('transform',`translate(${vw-600} 0)`);
   dist=[0];total=0;for(let i=1;i<points.length;i++){total+=Math.hypot(points[i][0]-points[i-1][0],points[i][1]-points[i-1][1]);dist.push(total);}
 }
 syncTitleGeometry();let lastGeometryCheck=-1000;

 function locate(v){v=Math.max(0,Math.min(total,v));let lo=0,hi=dist.length-1;while(hi-lo>1){const m=(lo+hi)>>1;if(dist[m]<v)lo=m;else hi=m;}const f=(v-dist[lo])/(dist[hi]-dist[lo]||1);return [points[lo][0]+f*(points[hi][0]-points[lo][0]),points[lo][1]+f*(points[hi][1]-points[lo][1])];}
 const orbit=make('svg',{viewBox:'0 0 500 800',preserveAspectRatio:'none',class:'emerald-outline','aria-hidden':'true'},main);for(const d of ['M250 798 H14 Q2 798 2 786 V14 Q2 2 14 2 H250','M250 798 H486 Q498 798 498 786 V14 Q498 2 486 2 H250'])make('path',{d,pathLength:100},orbit);make('circle',{cx:250,cy:2,r:3,class:'emerald-meet'},orbit);
 let raf=0,started=null,disposed=false;const reduced=matchMedia('(prefers-reduced-motion: reduce)');
 function frame(t){raf=0;if(disposed)return;if(!root.isConnected||document.hidden||reduced.matches){started=null;cg.setAttribute('opacity','0');return;}raf=requestAnimationFrame(frame);if(bartViewportSettling())return;if(t-lastGeometryCheck>500||!points.length){syncTitleGeometry();lastGeometryCheck=t;}if(!points.length)return;cg.setAttribute('opacity','1');if(started===null)started=t;const phase=((t-started)%14000)/14000,travel=Math.min(1,phase/.91),at=travel*total;const show=phase<.91;dot.setAttribute('opacity',show?'1':'0');tail.forEach((e,i)=>{const delta=(12-i)*2.1;const [px,py]=locate(at-delta);e.setAttribute('cx',px);e.setAttribute('cy',py);e.style.visibility=show&&at>delta?'visible':'hidden';});const [px,py]=locate(at);dot.setAttribute('cx',px);dot.setAttribute('cy',py);flash.setAttribute('opacity',String(phase>=.91?Math.max(0,1-(phase-.91)/.065):0));}
 const isWorking=()=>main.dataset.emeraldState==='work'||root.dataset.bartV3Executing==='1';
 const syncMotion=()=>{let effectsOn=true;try{effectsOn=localStorage.getItem('bart_effects_enabled')!=='0';}catch{}const work=effectsOn&&isWorking();orbit.style.visibility=work?'visible':'hidden';orbit.querySelectorAll('path,circle').forEach(e=>e.style.animationPlayState=work?'running':'paused');const alive=work&&!document.hidden&&!reduced.matches&&root.isConnected;if(alive&&!raf)raf=requestAnimationFrame(frame);if(!alive){cancelAnimationFrame(raf);raf=0;started=null;cg.setAttribute('opacity','0');}};window.addEventListener('bart-effects-change',syncMotion);
 const motionObserver=new MutationObserver(syncMotion);motionObserver.observe(main,{attributes:true,attributeFilter:['data-emerald-state']});if(main!==root)motionObserver.observe(root,{attributes:true,attributeFilter:['data-bart-v3-executing']});else motionObserver.observe(root,{attributes:true,attributeFilter:['data-emerald-state','data-bart-v3-executing']});
 document.addEventListener('visibilitychange',syncMotion);reduced.addEventListener?.('change',syncMotion);syncMotion();
 return {update(off,work){if(main.dataset.emeraldState!==(work?'work':off?'off':'ready'))main.dataset.emeraldState=work?'work':off?'off':'ready';},dispose(){disposed=true;cancelAnimationFrame(raf);motionObserver.disconnect();document.removeEventListener('visibilitychange',syncMotion);reduced.removeEventListener?.('change',syncMotion);}};
}

function mount(node){
 const nodeData={name:node.comfyClass??node.type};
 if(!['BartCzechPromptStudio','BartNativeScriptStudioV3'].includes(nodeData.name))return;
  if(node.widgets?.some(w=>w.name==='bart_prompt_studio_ui'))return;
  node.color='#1b1f2a';node.bgcolor='#12151e';
  let promptRunning=false, promptPulsing=false, voiceRunning=false, emerald=null;
  const signalPrompt = () => {
    const active=promptRunning||promptPulsing||voiceRunning;
    emerald?.update(false,active);
    // Keep the actual local DOM in sync even after Nodes 2.0 detaches/re-attaches it.
    const line=(root.shadowRoot||root).querySelector('[data-bart-header-accent="13.7"]');
    if(line)line.dataset.running=active?'1':'0';
    root.dataset.bartPromptLocalActive=active?'1':'0';
    root.dataset.bartRunningV137=active?'1':'0';
    window.dispatchEvent(new CustomEvent('bart:studio-activity',{detail:{nodeId:node.id,active}}));
  };
  // Text parsing and script import are short CPU tasks; the indication is
  // briefly visible rather than falsely claiming constant GPU generation.
  let promptPulseTimer=null;
  const pulsePrompt=()=>{promptPulsing=true;signalPrompt();clearTimeout(promptPulseTimer);
    promptPulseTimer=setTimeout(()=>{promptPulsing=false;signalPrompt();},850);};
  // Main run: show prompt loading until the matching prompt result arrives.
  // Terminal execution events provide a fallback if no prompt result is emitted.
  const onPromptRunStart=()=>{promptRunning=true;signalPrompt();};
  const onPromptRunEnd=()=>{promptRunning=false;signalPrompt();};
  api.addEventListener('execution_start',onPromptRunStart);
  for(const eventName of ['execution_success','execution_error','execution_interrupted'])
    api.addEventListener(eventName,onPromptRunEnd);
  const w=n=>node.widgets?.find(x=>x.name===n);
  function write(n,value){const a=w(n);if(!a)return;a.value=value;a.callback?.(value,app.canvas,node);node.setDirtyCanvas?.(true,true);}
  const root=el('div','width:100%;height:100%;background:#12151e;border:1px solid #353d50;border-radius:12px;box-sizing:border-box;padding:12px;display:flex;flex-direction:column;gap:6px;overflow:auto;color:#e2e8f0;font:12px Inter,Segoe UI,sans-serif;');
  const title=el('div','font-size:25px;font-weight:850;color:#dce4ff;padding:14px;background:linear-gradient(115deg,#182637,#252641 58%,#342431);border:1px solid #46516d;border-radius:9px;');title.style.display='flex';title.style.justifyContent='space-between';title.style.flexShrink='0';title.dataset.bartMainTitle='2';title.append(document.createTextNode('Czech Prompt Studio'),el('strong','font-style:italic;font-weight:900;','BART'));root.append(title,el('div','color:#38bdf8;','GOOGLE TRANSLATE • CZ → EN')); 
  const status=el('div','color:#94a3b8;','Google Translate • překlad proběhne při spuštění workflow.');
  root.append(el('div','color:#94a3b8;','Celý scénář vlož do režimu Celý scénář; jednotlivý klip uprav v režimu Jeden klip. Rozšířené parametry jsou v nastavení postav a hlavičky.'));
  let characterDrawer=null,timelineDrawer=null;
  const headerFields={};if(nodeData.name==='BartNativeScriptStudioV3'){const drawer=el('details','padding:14px;border:1px solid #7c6de2;border-left:4px solid #a78bfa;border-radius:11px;background:#201e32;box-shadow:0 2px 9px #0e0e1c88;');characterDrawer=drawer;drawer.append(el('summary','color:#e2d9ff;font-size:15px;letter-spacing:.35px;font-weight:850;cursor:pointer;padding:7px 2px;','♟ POSTAVY A HLAVIČKA  ▸  · identity / definice'));for(const [k,l] of [['header_mode','Automatická hlavička (auto = dle Timeline)'],['subject_cz','Společný popis postav (CZ) – zadat jednou pro celý film'],['start_definition','Úvodní definice'],['continuation_definition','Pokračování'],['custom_definition','Vlastní definice']]){drawer.append(el('div','color:#b9c5df;padding-top:6px;',l));const a=el(k==='header_mode'?'select':'textarea',css+'width:100%;');if(k==='header_mode'){for(const v of ['auto','start','continue','custom','off']){const o=el('option','',v);o.value=v;a.append(o);}}else {a.rows=9;a.style.minHeight='180px';a.style.resize='vertical';a.style.lineHeight='1.55';a.style.overscrollBehavior='contain';a.addEventListener('wheel',e=>e.stopPropagation(),{passive:true});}a.value=String(w(k)?.value??(k==='header_mode'?'auto':''));a.onchange=()=>{pulsePrompt();write(k,a.value);};headerFields[k]=a;drawer.append(a);}root.append(drawer);}
  if(nodeData.name==='BartNativeScriptStudioV3'){
   const drawer=el('details','padding:14px;border:1px solid #42baca;border-left:4px solid #67e8f9;border-radius:11px;background:#172932;box-shadow:0 2px 9px #0e0e1c88;');timelineDrawer=drawer;drawer.append(el('summary','color:#b4fbff;font-size:16px;letter-spacing:.5px;font-weight:900;cursor:pointer;padding:8px 2px;','🎬 CINEMA TIMELINE • 1–30  ▸  · přechody / délky'));
   const list=el('div','overflow:visible;display:grid;gap:8px;padding:5px;');list.addEventListener('wheel',e=>e.stopPropagation(),{passive:true});const total=el('div','color:#86efac;');drawer.append(total,list);root.append(drawer);
   function renderTimeline(){let data={};try{data=JSON.parse(w('timeline_config')?.value||'{}');}catch{} const director=app.graph?._nodes?.find(n=>n.type==='BartNativeCinemaIntegratedV3');const fallback=Number(director?.widgets?.find(x=>x.name==='frames')?.value)||124;
    list.replaceChildren();const locked=!!data._bart_one_length;const update=()=>{total.textContent=(locked?'🔒 JEDNA DÉLKA (řízeno z Directoru) · ':'')+'Celkem / Total: '+(Array.from({length:30},(_,i)=>data[i+1]??fallback).reduce((a,b)=>a+b,0)/24).toFixed(2)+' s';total.style.color=locked?'#5eead4':'#86efac';};
    for(let i=1;i<=30;i++){
     // A transition governs the INCOMING clip i, never the preceding clip.
     // The first clip cannot have a transition from a nonexistent clip 0.
     if(i>1){
      const crossing=el('div','display:grid;grid-template-columns:104px minmax(0,1fr);align-items:center;gap:8px;padding:8px 10px 8px 16px;margin:2px 0 2px 12px;background:#172338;border-left:3px solid #67e8f9;border-radius:7px;min-width:0;');
      const fromTo=el('strong','color:#a7f3d0;font-size:12px;white-space:nowrap;',`${i-1} → ${i}`);
      const m=el('select',css+'width:100%;min-width:0;font-size:12px;');
      for(const [v,t] of [['','Výchozí návaznost'],['VIDEO_REF','↪ Plynulá návaznost'],['OFF','✂ Nový záběr'],['FILM_CUT','✂ FILMOVÝ STŘIH']]){
       const o=el('option','',t);o.value=v;m.append(o);
      }
      m.value=data.motion?.[i]??'';
      m.setAttribute('aria-label',`Přechod klip ${i-1} → klip ${i}`);
      m.title=`Přechod ${i-1} → ${i}: volba platí pro ZAČÁTEK klipu ${i}. Výchozí návaznost respektuje H3 Director; filmový střih nepřenáší předchozí pohyb, ale zachovává projekt a schválené postavy.`;
      m.onchange=()=>{data.motion??={};if(m.value)data.motion[i]=m.value;else delete data.motion[i];write('timeline_config',JSON.stringify(data));};
      crossing.append(fromTo,m);list.append(crossing);
     }
     const row=el('div','display:grid;grid-template-columns:65px minmax(0,1fr) 85px;gap:5px;align-items:center;padding:6px;border:1px solid #343d53;background:#191f2c;border-radius:7px;min-width:0;');
     const label=el('strong','color:#cbd5e1;',`Klip ${i}`);
     const slider=el('input');slider.type='range';slider.min=39;slider.max=719;slider.step=17;slider.value=data[i]??fallback;
     const num=el('input',css+'width:100%;');num.type='number';num.min=1.625;num.max=29.9584;num.step=.01;num.value=(Number(slider.value)/24).toFixed(3);
     const reset=el('button',css,'Výchozí délka');reset.style.gridColumn='2 / 4';
     reset.title=`Obnovit výchozí DÉLKU klipu ${i} (nemění přechod)`;
     const set=v=>{if(!Number.isFinite(v))return;data[i]=Math.max(39,Math.min(719,5+17*Math.round((v-5)/17)));slider.value=data[i];num.value=(data[i]/24).toFixed(3);write('timeline_config',JSON.stringify(data));update();};
     slider.oninput=()=>set(Number(slider.value));num.onchange=()=>set(Number(num.value)*24);
     reset.onclick=()=>{delete data[i];write('timeline_config',JSON.stringify(data));renderTimeline();};
     if(locked){slider.disabled=true;num.disabled=true;reset.disabled=true;row.style.opacity='0.78';}
     row.append(label,slider,num,reset);list.append(row);
    }
    update();}
   node._bartTimelineRefresh=()=>{if(drawer.open)renderTimeline();};drawer.addEventListener('toggle',()=>{if(drawer.open)renderTimeline();});
  }
  // The timeline must be discoverable before character/header settings.
  if(timelineDrawer&&characterDrawer)root.insertBefore(timelineDrawer,characterDrawer);
  const tabs=el('div','display:flex;gap:8px;width:100%;');
  // Pure frontend voice-to-text: no Python/model dependency and no API keys.
  const voiceBar=el('div','display:flex;align-items:center;flex-wrap:wrap;gap:7px;padding:8px;border:1px solid #46516d;border-radius:8px;background:#1a2030;');
  const voiceButton=el('button',css+'cursor:pointer;font-weight:800;min-width:132px;','🎙 Diktovat');voiceButton.type='button';
  voiceButton.setAttribute('aria-label','Spustit nebo zastavit hlasové zadávání promptu');
  voiceButton.setAttribute('aria-pressed','false');
  const voiceLang=el('select',css+'max-width:145px;');voiceLang.setAttribute('aria-label','Jazyk diktování');
  for(const [code,label] of [['cs-CZ','Čeština'],['en-US','English']]){const opt=el('option','',label);opt.value=code;voiceLang.append(opt);}
  const voiceInfo=el('span','flex:1;min-width:145px;color:#aab8d4;font-size:11px;','Mikrofon → aktivní textové pole');
  voiceBar.append(voiceButton,voiceLang,voiceInfo);
  // Place visible mode selectors and microphone together near the very top,
  // BEFORE the character and timeline drawers that can become many pixels high.
  // Sticky toolbar prevents a scrolled panel hiding both functions.
  const quickToolbar=el('div','position:relative;display:flex;flex-direction:column;gap:6px;padding:8px 0;background:#12151e;border-bottom:1px solid #46516d;flex-shrink:0;');
  quickToolbar.dataset.bartVoiceToolbar='2';
  const versionTag=el('span','align-self:flex-end;color:#94a3b8;font-size:10px;','BART PROMPT V13.12 • hlasové zadávání');
  quickToolbar.append(voiceBar);
  title.after(quickToolbar);
  voiceButton.textContent='🎙 NADIKTOVAT PROMPT';
  voiceButton.style.background='linear-gradient(115deg,#1d4764,#3c326b)';
  voiceButton.style.border='1px solid #818cf8';
  voiceButton.style.color='#ffffff';
  const scriptDrawer=el('details','padding:14px;border:1px solid #3c8767;border-left:4px solid #76d9a1;border-radius:11px;background:#152b22;min-width:0;');
  const scriptSummary=el('summary','color:#b4ffce;font-size:16px;font-weight:900;cursor:pointer;padding:8px 2px;','▤ CELÝ SCÉNÁŘ • 1–30  ▸');
  scriptDrawer.append(scriptSummary,el('div','color:#9bc8b1;padding:4px 0 10px;','Celý film nebo jeden vybraný klip • velký editor • diktování'));scriptDrawer.open=true;
  const tabsHolder=el('div','display:flex;gap:8px;padding-bottom:10px;');tabsHolder.append(tabs);scriptDrawer.append(tabsHolder);
  const full=el('div','display:flex;flex-direction:column;gap:9px;padding:12px;background:#17271f;border:1px solid #3c8767;border-radius:9px;min-width:0;');scriptDrawer.append(full);
  root.append(scriptDrawer);
  const dialoguesDrawer=el('details','padding:14px;border:1px solid #e6b94c;border-left:4px solid #facc65;border-radius:11px;background:#2c281a;min-width:0;');
  dialoguesDrawer.append(el('summary','color:#fff0bf;font-size:16px;font-weight:900;cursor:pointer;padding:8px 2px;','◉ DIALOGY • 1–30  ▸'),el('div','color:#ddc990;padding:4px 0 10px;','Repliky postav a více mluvčích • samostatné diktování'));
  dialoguesDrawer.open=false;
  const dialogueFull=el('div','display:flex;flex-direction:column;gap:8px;padding:12px;background:#292616;border:1px solid #8e7539;border-radius:9px;min-width:0;');
  const singleDialogue=el('div','display:none;flex-direction:column;gap:8px;padding:12px;background:#292616;border:1px solid #8e7539;border-radius:9px;min-width:0;');
  dialoguesDrawer.append(dialogueFull,singleDialogue);root.append(dialoguesDrawer);
  function fullField(label){full.append(el('div','color:#a8f4c3;font-size:14px;font-weight:850;padding-top:7px;',label));const a=el('textarea',css+'width:100%;min-height:150px;resize:vertical;overflow-y:auto;overscroll-behavior:contain;line-height:1.55;background:#101b19;border:1px solid #457d69;');a.addEventListener('wheel',e=>e.stopPropagation(),{passive:true});full.append(a);return a;}
  const fullScene=fullField('SCÉNÁŘ FILMU • VŠECH 30 KLIPŮ');
  dialogueFull.append(el('div','color:#fff0bf;font-size:14px;font-weight:850;','DIALOGY CELÉHO FILMU • 1–30'));
  const fullDialogue=el('textarea',css+'width:100%;min-height:180px;resize:vertical;overflow-y:auto;overscroll-behavior:contain;line-height:1.55;background:#18170f;border:1px solid #967b39;');
  fullDialogue.addEventListener('wheel',e=>e.stopPropagation(),{passive:true});dialogueFull.append(fullDialogue);
  dialogueFull.append(el('div','color:#dccd9c;','Více mluvčích: @Jméno na vlastním řádku, pod ním replika. Opakuj v pořadí řeči.'));fullDialogue.placeholder='1:\n@<Subject 1>\nAhoj!\n@<Subject 2>\nDobrý den.\n===';
  // V13.1: ComfyUI saves the node size, but does NOT serialize the browser's
  // native textarea resize handle. Remember deliberate editor resizing in the
  // node's ordinary serialized properties; otherwise use available viewport
  // height to show as much of the 30-clip script as possible.
  const sceneHeightKey='bart_prompt_scene_height_px';
  const dialogueHeightKey='bart_prompt_dialogue_height_px';
  let editorSizeObserver=null;
  function editorViewportHeight(){
    const body=root.querySelector('[data-bart-scroll-body]');
    const measured=body?.clientHeight || root.clientHeight;
    if(Number.isFinite(measured) && measured>250)return measured;
    return Math.max(450,(Number(node.size?.[1])||900)-180);
  }
  function storedEditorHeight(key){
    const value=Number(node.properties?.[key]);
    return Number.isFinite(value) && value>=150 && value<=6000 ? value : null;
  }
  function applyEditorHeights(){
    const viewport=editorViewportHeight();
    // Prioritise the scene itself. Dialogue stays editable and can be enlarged
    // separately, while all lower actions remain reachable via the body scroll.
    const sceneAuto=Math.min(2400,Math.max(620,Math.round(viewport*0.64)));
    const dialogueAuto=Math.min(1200,Math.max(320,Math.round(viewport*0.35)));
    fullScene.style.height=(storedEditorHeight(sceneHeightKey)??sceneAuto)+'px';
    fullDialogue.style.height=(storedEditorHeight(dialogueHeightKey)??dialogueAuto)+'px';
  }
  function rememberManualHeight(field,key){
    field.addEventListener('pointerdown',event=>{
      // Only a drag starting at the browser's bottom-right resize handle
      // counts as a requested editor height, not text selection or typing.
      const rect=field.getBoundingClientRect();
      if(event.clientX < rect.right-30 || event.clientY < rect.bottom-30)return;
      const original=rect.height;
      const finish=()=>{
        window.removeEventListener('pointerup',finish,true);
        const changed=field.getBoundingClientRect().height;
        if(Math.abs(changed-original)<3)return;
        node.properties ||= {};
        node.properties[key]=Math.round(changed);
        node.setDirtyCanvas?.(true,true);
      };
      window.addEventListener('pointerup',finish,true);
    });
  }
  rememberManualHeight(fullScene,sceneHeightKey);
  rememberManualHeight(fullDialogue,dialogueHeightKey);
  function observeEditorHeight(){
    applyEditorHeights();
    if(typeof ResizeObserver==='undefined')return;
    editorSizeObserver?.disconnect();
    editorSizeObserver=new ResizeObserver(()=>applyEditorHeights());
    editorSizeObserver.observe(root);
    const body=root.querySelector('[data-bart-scroll-body]');
    if(body)editorSizeObserver.observe(body);
  }
  // Apply once after DOM attachment and again after the V13 fixed-frame
  // wrapper is installed. No layout or saved node size is modified.
  for(const ms of [0,150,700])setTimeout(observeEditorHeight,ms);
  const single=el('div','display:none;flex-direction:column;gap:12px;min-width:0;');scriptDrawer.append(single);
  let editorMode='full';
  const modeButtons=new Map();
  function markMode(){for(const [mode,b] of modeButtons){const active=editorMode===mode;b.style.background=active?'#45417e':'#242a3d';b.style.borderColor=active?'#a5b4fc':'#46516d';b.setAttribute('aria-pressed',String(active));}}
  function applyMode(){full.style.display=editorMode==='full'?'flex':'none';single.style.display=editorMode==='single'?'flex':'none';dialogueFull.style.display=editorMode==='full'?'flex':'none';singleDialogue.style.display=editorMode==='single'?'flex':'none';}
  function tab(label,mode){const b=el('button',css+'flex:1;cursor:pointer;font-weight:800;min-height:42px;',label);b.type='button';b.onclick=()=>{if(recognition)stopVoice();voiceTarget=null;editorMode=mode;applyMode();markMode();refresh();};modeButtons.set(mode,b);tabs.append(b);}

  tab('CELÝ SCÉNÁŘ • 30 KLIPŮ','full');tab('JEDEN KLIP / ČÁST','single');applyMode();markMode();
  function fullChanged(name,a){write(name,a.value);try{const blocks=parse(a.value,name);if(name==='dialogue_script')for(const [n,raw] of blocks)if(parseTurns(raw).some(t=>!t.speech.trim()))throw Error('Klip '+n+': chybí replika.');status.textContent='Text uložen; formát je platný.';}catch(e){status.textContent=e.message;}}
  fullScene.addEventListener('input',()=>{pulsePrompt();fullChanged('scene_script',fullScene)});fullDialogue.addEventListener('input',()=>{pulsePrompt();fullChanged('dialogue_script',fullDialogue)});
  const grid=el('div','display:grid;grid-template-columns:repeat(auto-fit,minmax(83px,1fr));gap:7px;min-width:0;');single.append(grid);
  let editing=1;const buttons=[],clipMics=[];
  const editLabel=el('div','font-weight:700;color:#38bdf8;');
  function field(label,rows){single.append(el('div','color:#94a3b8;',label));const a=el('textarea',css+'width:100%;resize:vertical;min-height:360px;line-height:1.6;font-size:14px;background:#10231f;border:1px solid #429b75;overscroll-behavior:contain;');a.addEventListener('wheel',e=>e.stopPropagation(),{passive:true});a.rows=rows;single.append(a);return a;}
  const editBar=el('div','display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;');
  editBar.append(editLabel);single.append(editBar);
  const scene=field('Český popis scény',5);
  const dialogueHeader=el('div','display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:6px;color:#38bdf8;font-weight:700;');
  const dialogueClipLabel=el('span','','DIALOGY • KLIP 01 • VÍCE MLUVČÍCH');dialogueHeader.append(dialogueClipLabel);
  const dialogueMic=el('button',css+'cursor:pointer;color:#8ce5ff;','🎙 Diktovat repliku');dialogueMic.type='button';
  const add=el('button',css+'cursor:pointer;','+ Přidat repliku');add.type='button';
  dialogueHeader.append(dialogueMic,add);singleDialogue.append(dialogueHeader);
  const turnList=el('div','display:flex;flex-direction:column;gap:10px;');singleDialogue.append(turnList);let rows=[];
  singleDialogue.append(el('div','color:#e1c986;','Pořadí replik shora dolů. Stejný mluvčí může vystupovat opakovaně.'));
  function readRows(){return rows.map(r=>({speaker:r.speaker.value,speech:r.speech.value}));}
  function renderTurns(turns){turnList.replaceChildren();rows=[];for(const [i,t] of turns.entries()){
    const box=el('div','padding:12px;border:1px solid #907744;background:#201d14;border-radius:8px;display:flex;flex-direction:column;gap:9px;');
    const top=el('div','display:flex;align-items:center;gap:4px;');top.append(el('span','color:#818cf8;font-weight:700;',String(i+1).padStart(2,'0')));
    const speaker=el('input',css+'flex:1;min-width:0;');speaker.type='text';speaker.placeholder='Jméno / <Subject N>';speaker.value=t.speaker;top.append(speaker);
    function action(label,title,fn,disabled=false){const b=el('button',css+'cursor:pointer;',label);b.type='button';b.title=title;b.disabled=disabled;b.onclick=fn;top.append(b);}
    function move(delta){const a=readRows();[a[i],a[i+delta]]=[a[i+delta],a[i]];renderTurns(a);save();}
    action('↑','Posunout repliku nahoru',()=>move(-1),i===0);action('↓','Posunout repliku dolů',()=>move(1),i===turns.length-1);
    action('×','Odstranit repliku',()=>{const a=readRows();a.splice(i,1);renderTurns(a);save();});box.append(top);
    const speech=el('textarea',css+'width:100%;min-height:130px;resize:vertical;background:#19190f;border:1px solid #aa8e50;font-size:14px;line-height:1.5;');speech.rows=6;speech.placeholder='Přesná česká řeč (volitelné)';speech.value=t.speech;box.append(speech);turnList.append(box);rows.push({speaker,speech});[speaker,speech].forEach(a=>a.addEventListener('input',()=>{pulsePrompt();save();}));
  }}
  add.onclick=()=>{if(recognition)stopVoice();renderTurns([...readRows(),{speaker:'',speech:''}]);rows.at(-1)?.speaker.focus();};
  dialogueMic.onclick=()=>{
    if(recognition&&voiceOwner===dialogueMic){finishVoice();return;}
    if(recognition)stopVoice();
    if(!rows.length){renderTurns([{speaker:'Vypravěč',speech:''}]);}
    voiceTarget=rows[rows.length-1].speech;
    voiceTarget.focus();voiceTarget.setSelectionRange(voiceTarget.value.length,voiceTarget.value.length);
    voiceInfo.textContent='Diktuji repliku klipu '+editing;
    startVoice(dialogueMic);
  };

  const output=el('textarea',css+'width:100%;min-height:120px;resize:vertical;');output.readOnly=true;output.placeholder='Finální anglický prompt po spuštění...';
  function refresh(){for(const [k,a] of Object.entries(headerFields))if(document.activeElement!==a)a.value=String(w(k)?.value??'');fullScene.value=String(w('scene_script')?.value??'');fullDialogue.value=String(w('dialogue_script')?.value??'');try{const a=parse(w('scene_script')?.value,'Popis scény'),b=parse(w('dialogue_script')?.value,'Dialogy');scene.value=a.get(editing)||'';renderTurns(parseTurns(b.get(editing)||''));editLabel.textContent=`EDITACE KLIPU ${String(editing).padStart(2,'0')} / 30`;dialogueClipLabel.textContent=`DIALOGY • KLIP ${String(editing).padStart(2,'0')} • VÍCE MLUVČÍCH`;buttons.forEach((v,i)=>{v.style.background=i+1===editing?'#164b6c':a.get(i+1)?.trim()?'#19392f':'#1b1f2a';v.style.color=i+1===editing?'#7dd3fc':a.get(i+1)?.trim()?'#4ade80':'#94a3b8';});}catch(e){status.textContent=e.message;}}
  function save(){try{const turns=readRows();if([scene.value,...turns.flatMap(t=>[t.speaker,t.speech])].some(s=>/^\s*===\s*$/m.test(s)))throw Error('Řádek === je vyhrazený oddělovač.');if(turns.some(t=>/[\r\n]/.test(t.speaker)||/^@/m.test(t.speech)))throw Error('Znak @ na začátku řádku je vyhrazený pro mluvčí.');const a=parse(w('scene_script')?.value,'Popis scény'),b=parse(w('dialogue_script')?.value,'Dialogy');a.set(editing,scene.value);b.set(editing,serializeTurns(turns));write('scene_script',serialize(a));write('dialogue_script',serialize(b));fullScene.value=w('scene_script').value;fullDialogue.value=w('dialogue_script').value;buttons[editing-1].style.color=scene.value.trim()?'#4ade80':'#7dd3fc';status.textContent=turns.some(t=>t.speaker.trim()&&!t.speech.trim())?'Doplň chybějící repliku před generováním.':'Scéna uložena do workflow.';return true;}catch(e){status.textContent=e.message;return false;}}
  for(let i=1;i<=30;i++){
    const cell=el('div','display:grid;grid-template-columns:minmax(0,1fr) 42px;gap:4px;min-width:0;align-items:stretch;');
    const b=el('button',css+'cursor:pointer;min-height:38px;min-width:0;',String(i).padStart(2,'0'));
    b.type='button';b.onclick=()=>{pulsePrompt();if(recognition)stopVoice();editing=i;voiceTarget=null;refresh();};
    const mic=el('button',css+'cursor:pointer;font-size:16px;min-height:38px;min-width:40px;background:#1a4560;color:#ffffff;border-color:#5198b2;','🎙');
    mic.type='button';mic.title='Nadiktovat český popis scény pro klip '+i;
    mic.dataset.bartClipMic=String(i);
    mic.setAttribute('aria-label','Mikrofon klipu '+i);
    clipMics.push(mic);
    mic.onclick=()=>{
      if(recognition&&voiceOwner===mic){finishVoice();return;}
      if(recognition)stopVoice();
      editing=i;editorMode='single';applyMode();scriptDrawer.open=true;dialoguesDrawer.open=true;
      markMode();refresh();voiceTarget=scene;
      scene.focus();scene.setSelectionRange(scene.value.length,scene.value.length);
      startVoice(mic);
    };
    buttons.push(b);cell.append(b,mic);grid.append(cell);
  }
  scene.addEventListener('input',()=>{pulsePrompt();save();});
  // The actual source of truth is the existing scene_script/dialogue_script
  // native widget; insertion always dispatches input to the normal handlers.
  let voiceTarget=null, recognition=null, voiceOwner=null, voiceStopping=false;
  const SpeechCtor=window.SpeechRecognition||window.webkitSpeechRecognition;
  const voiceFields=()=>[fullScene,fullDialogue,scene,...rows.map(r=>r.speech)];
  root.addEventListener('focusin',e=>{
    if(voiceFields().includes(e.target)){
      voiceTarget=e.target;
      voiceInfo.textContent='Cíl: '+(e.target===fullScene?'celý scénář':e.target===fullDialogue?'celé dialogy':e.target===scene?'scéna klipu '+editing:'vybraná replika');
    }
  });
  function paintMic(button,active){
    button.setAttribute('aria-pressed',String(active));
    button.dataset.bartMicActive=active?'1':'0';
    button.style.setProperty('background',active?'#15803d':'#b91c1c','important');
    button.style.setProperty('color','#ffffff','important');
    button.style.setProperty('border-color',active?'#4ade80':'#f87171','important');
    button.style.setProperty('box-shadow',active?'0 0 10px #22c55e88':'none','important');
  }
  function voiceState(listening,message){
    for(const button of [voiceButton,dialogueMic,...clipMics])paintMic(button,listening&&button===voiceOwner);
    voiceButton.textContent=listening&&voiceOwner===voiceButton?'■ ZASTAVIT MIKROFON':'🎙 NADIKTOVAT PROMPT';
    voiceRunning=listening;signalPrompt();
    if(message)voiceInfo.textContent=message;
  }
  const stopVoice=(message='Mikrofon vypnutý.')=>{
    const old=recognition;recognition=null;voiceOwner=null;voiceStopping=false;
    if(activeVoiceStudioStop===stopVoice)activeVoiceStudioStop=null;
    try{old?.abort?.();}catch{try{old?.stop?.();}catch{}}
    voiceState(false,message);
  };
  function finishVoice(){
    if(!recognition||voiceStopping)return;
    voiceStopping=true;
    // Stop (rather than abort) allows the final recognised words to arrive.
    voiceInfo.textContent='Dokončuji diktování…';
    try{recognition.stop();}catch{stopVoice();}
  }
  function voiceInsert(target,text){
    if(!target?.isConnected)return;
    const content=String(text||'').trim();if(!content)return;
    const start=Number.isInteger(target.selectionStart)?target.selectionStart:target.value.length;
    const end=Number.isInteger(target.selectionEnd)?target.selectionEnd:start;
    const prefix=target.value.slice(0,start);
    const suffix=target.value.slice(end);
    const insert=(prefix.length&&!/\s$/.test(prefix)?' ':'')+content+(suffix&&/^\s/.test(suffix)?'':' ');
    target.setRangeText(insert,start,end,'end');
    target.dispatchEvent(new Event('input',{bubbles:true}));
    target.dispatchEvent(new Event('change',{bubbles:true}));
  }
  voiceState(false);
  if(!SpeechCtor){for(const mic of [voiceButton,dialogueMic,...clipMics])mic.disabled=true;voiceInfo.textContent='Rozpoznávání řeči není v tomto prohlížeči dostupné.';}
  function startVoice(owner){
    if(!SpeechCtor)return;
    if(activeVoiceStudioStop)activeVoiceStudioStop();
    if(!voiceTarget?.isConnected||voiceTarget===fullScene&&editorMode!=='full'||voiceTarget===fullDialogue&&editorMode!=='full'||voiceTarget===scene&&editorMode!=='single'){
      editorMode='single';applyMode();scriptDrawer.open=true;dialoguesDrawer.open=true;markMode();refresh();voiceTarget=scene;scene.focus();scene.setSelectionRange(scene.value.length,scene.value.length);
    }
    const target=voiceTarget;
    let rec;
    try{rec=new SpeechCtor();}catch(e){voiceState(false,'Mikrofon: '+e.message);return;}
    recognition=rec;voiceOwner=owner;voiceStopping=false;activeVoiceStudioStop=stopVoice;
    const used=new Set();
    rec.lang=voiceLang.value;rec.continuous=true;rec.interimResults=true;rec.maxAlternatives=1;
    const markListening=()=>{if(recognition===rec&&!voiceStopping)voiceState(true,'Poslouchám ('+rec.lang+')…');};
    rec.onaudiostart=markListening;
    rec.onaudioend=()=>{if(recognition===rec)voiceState(false,'Zpracovávám řeč…');};
    rec.onresult=e=>{
      if(recognition!==rec)return;
      let partial='';
      for(let i=e.resultIndex;i<e.results.length;i++){
        const result=e.results[i];const transcript=result?.[0]?.transcript??'';
        if(result?.isFinal){if(!used.has(i)){used.add(i);voiceInsert(target,transcript);}}
        else partial+=transcript;
      }
      if(partial)voiceInfo.textContent='Rozpoznávám: '+partial.slice(0,100);
      else voiceInfo.textContent='Text vložen do '+(target===scene?'scény':'aktivního pole')+'.';
    };
    rec.onerror=e=>{
      if(recognition!==rec)return;
      const hints={'not-allowed':'Povol mikrofon v nastavení webu.','audio-capture':'Mikrofon nebyl nalezen.',network:'Služba rozpoznávání řeči není dostupná.','no-speech':'Nezachytila jsem řeč.'};
      stopVoice('Diktování: '+(hints[e.error]||e.error||'chyba'));
    };
    rec.onend=()=>{
      if(recognition!==rec)return;
      recognition=null;voiceOwner=null;voiceStopping=false;
      if(activeVoiceStudioStop===stopVoice)activeVoiceStudioStop=null;
      voiceState(false,'Mikrofon vypnutý.');
    };
    try{voiceState(false,'Čekám na aktivaci mikrofonu…');rec.start();}
    catch(e){stopVoice('Mikrofon: '+e.message);}
  }
  voiceButton.onclick=()=>{
    if(recognition&&voiceOwner===voiceButton){finishVoice();return;}
    if(recognition)stopVoice();
    startVoice(voiceButton);
  };
  node._bartVoiceStop=()=>{emerald?.dispose();stopVoice();clearTimeout(promptPulseTimer);promptRunning=false;promptPulsing=false;signalPrompt();editorSizeObserver?.disconnect();api.removeEventListener('execution_start',onPromptRunStart);for(const eventName of ['execution_success','execution_error','execution_interrupted'])api.removeEventListener(eventName,onPromptRunEnd);};
  const row=el('div','display:flex;gap:5px;flex-wrap:wrap;');root.append(row);
  function btn(label,fn){const b=el('button',css+'cursor:pointer;flex:1;',label);b.type='button';b.onclick=fn;row.append(b);return b;}
  btn('Obnovit z horních polí',()=>{if(recognition)stopVoice();refresh();});
  btn('Sjednotit formát',()=>{if(recognition)stopVoice();try{const a=parse(w('scene_script')?.value,'Popis scény'),b=parse(w('dialogue_script')?.value,'Dialogy');write('scene_script',serialize(a));write('dialogue_script',serialize(b));refresh();status.textContent='Formát sjednocen: 1–30, oddělovače ===.';}catch(e){status.textContent=e.message;}});
  btn('Nastavit klip (samostatně)',()=>{if(nodeData.name==='BartNativeScriptStudioV3'||w('native_packet')?.value){status.textContent='Číslo klipu řídí Native Cinema Director podle schválené historie.';return;}if(node.inputs?.find(i=>i.name==='clip_index')?.link!=null){status.textContent='Číslo klipu řídí připojená kostka Quality MASTER.';return;}write('clip_index',editing);status.textContent='Číslo generovaného klipu nastaveno; spusť Run.';});
  btn('Export CZ scénáře',()=>{const obj={scene_script:w('scene_script')?.value,dialogue_script:w('dialogue_script')?.value};const u=URL.createObjectURL(new Blob([JSON.stringify(obj,null,2)],{type:'application/json'}));const a=el('a');a.href=u;a.download='BART_scenar.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);});
  const file=el('input','display:none;');file.type='file';file.accept='.json,application/json';root.append(file);
  btn('Import CZ scénáře',()=>file.click());file.onchange=async()=>{if(recognition)stopVoice();try{const f=file.files?.[0];if(!f)return;if(f.size>1000000)throw Error('Soubor příliš velký.');const obj=JSON.parse(await f.text());if(typeof obj.scene_script!=='string'||typeof obj.dialogue_script!=='string')throw Error('Neplatný scénář.');parse(obj.scene_script);parse(obj.dialogue_script);write('scene_script',obj.scene_script);write('dialogue_script',obj.dialogue_script);refresh();status.textContent='Scénář načten.';}catch(e){status.textContent=e.message;}finally{file.value='';}};
  root.append(status,el('div','font-weight:700;color:#38bdf8;','POSLEDNÍ FINÁLNÍ PROMPT'),output,createBartFooter());
  const ui=node.addDOMWidget('bart_prompt_studio_ui','div',(installLanguage(node,root),root),{serialize:false,hideOnZoom:false});ui.computeSize=()=>[520,610];
  try{emerald=installPromptEmerald(root);signalPrompt();}catch(e){console.error('[BART Prompt UI 2.0]',e);}
  if(ui&&nodeData.name==='BartNativeScriptStudioV3'){for(const name of [...keys,'use_actual_context','native_packet','timeline_config']){const a=w(name);if(a){a.hidden=true;a.type='hidden';a.computeSize=()=>[0,-4];}}node.__bartBrandPanel=true;}
  root.dataset.bartPromptVoiceVersion='6';root.scrollTop=0;root.querySelectorAll('textarea').forEach(t=>{if(t!==fullScene&&t!==fullDialogue){t.style.overscrollBehavior='contain';t.addEventListener('wheel',e=>e.stopPropagation(),{passive:true});}});
  // Hidden native fields remain the serialized source of truth.
  node._bartRefresh=()=>{if(recognition)stopVoice();pulsePrompt();refresh();};node._bartRestore=(info)=>{if(recognition)stopVoice();const r=migrate(info);for(const [k,v] of Object.entries(r.values)){if(w(k)){w(k).value=v;}}refresh();applyEditorHeights();if(r.warning)status.textContent=r.warning;};handlers.set(String(node.id),d=>{onPromptRunEnd();pulsePrompt();output.value=d.prompt;status.textContent=`Klip ${d.clip} • hlavička ${d.header} • překlad dokončen`;});
  // Newly added nodes may receive their graph ID only after onNodeCreated.
  node._bartRegister=()=>handlers.set(String(node.id),d=>{onPromptRunEnd();pulsePrompt();output.value=d.prompt;status.textContent=`Klip ${d.clip} • hlavička ${d.header} • překlad dokončen`;});
  setTimeout(()=>{node._bartRegister();if(node.__bartPendingPrompt){node._bartRestore(node.__bartPendingPrompt);delete node.__bartPendingPrompt;}else refresh();applyEditorHeights();},0);
}
// Independent registration also works when ComfyUI registers definitions before this module loads.
registerStudio(['BartCzechPromptStudio','BartNativeScriptStudioV3'],'bart_prompt_studio_ui',mount);
app.registerExtension({name:'BART.CzechPromptStudio',async beforeRegisterNodeDef(nodeType,nodeData){
 if(!['BartCzechPromptStudio','BartNativeScriptStudioV3'].includes(nodeData.name))return;
 const oldConfigure=nodeType.prototype.onConfigure,oldSerialize=nodeType.prototype.onSerialize,oldRemoved=nodeType.prototype.onRemoved;
 nodeType.prototype.onConfigure=function(info){oldConfigure?.apply(this,arguments);const snapshot=info?JSON.parse(JSON.stringify(info)):null;if(snapshot)this.__bartPendingPrompt=snapshot;setTimeout(()=>{this._bartRegister?.();if(snapshot&&this._bartRestore){this._bartRestore(snapshot);delete this.__bartPendingPrompt;}else this._bartRefresh?.();},0);};
 nodeType.prototype.onSerialize=function(info){oldSerialize?.apply(this,arguments);info.properties=info.properties||{};info.properties.bart_studio_fields_v022=Object.fromEntries(keys.map(k=>[k,this.widgets?.find(w=>w.name===k)?.value]).filter(([,v])=>v!==undefined));};
 nodeType.prototype.onRemoved=function(){this._bartVoiceStop?.();handlers.delete(String(this.id));oldRemoved?.apply(this,arguments);};
 // The title in the custom panel uses real bold italic typography. Canvas title uses the registered suffix.
}});
