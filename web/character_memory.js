import {bartViewportSettling} from './zoom_stability.js';
import {BART_LOGO_URL} from './bart_brand.js';
import {installBartButtonTheme} from './button_theme_v13.js';
import {installLanguage} from './language.js';
/* BART Character Memory V3.4 – CPU-first, safely isolated DOM controls.
 * Character names are cast slots until a human confirms an actual face.
 * Neither sampling, Temporal Anchor nor the scene graph is modified here.
 */
import {app} from '../../scripts/app.js';
import {api} from '../../scripts/api.js';
import {registerStudio} from './ui_v31_lifecycle.js';
const TYPE='BartCharacterMemoryGallery';
const EMPTY=()=>({characters:[],candidates:[],approved_clips:[],scan_errors:{}});

function installFinalTheme(root,sh){
 const main=sh.querySelector('main'),head=sh.querySelector('header');let footer=sh.querySelector('footer');if(!footer){footer=document.createElement('footer');const logo=document.createElement('img');logo.alt='BART';logo.src=BART_LOGO_URL;footer.append(logo);main.append(footer);}
 if(!head||!footer)throw Error('Missing Prompt Studio frame');
 const lang=head.querySelector('span[data-bart-language]')||sh.querySelector('span[data-bart-language]');
 main.dataset.indigoUi2='1';root.dataset.bartStudioChrome='13';
 const css=document.createElement('style');css.textContent=`
main[data-indigo-ui2]{position:relative!important;background:linear-gradient(90deg,#443b82 0%,#302b58 34%,#141e30 68%,#080e19 100%)!important;border:1px solid #4e477c!important;padding:12px!important;border-radius:12px!important;color:#e4dff8!important}
main[data-indigo-ui2]>header{height:65px!important;min-height:65px!important;max-height:65px!important;background:transparent!important;border:0!important;padding:0!important;overflow:visible!important;position:relative!important;z-index:3!important;display:block!important;box-shadow:none!important}
header [data-bart-language]{position:absolute!important;right:3px;top:15px;z-index:2;gap:3px!important}
main[data-indigo-ui2]:is(main,#bart-indigo-style-priority) button{border:0!important;border-radius:8px!important;background:linear-gradient(90deg,#514884 0%,#2c2b50 55%,#0b1423 100%)!important;color:#e4dff8!important;box-shadow:inset 0 1px 0 #ffffff17,0 2px 6px #0005!important;transition:filter .15s,transform .12s,box-shadow .15s!important}
main[data-indigo-ui2]:is(main,#bart-indigo-style-priority) button:not(:disabled):hover{filter:brightness(1.19);box-shadow:inset 0 1px 0 #ffffff28,0 0 12px #a9a0ff44!important}main[data-indigo-ui2]:is(main,#bart-indigo-style-priority) button:not(:disabled):active{transform:translateY(1px)}main[data-indigo-ui2]:is(main,#bart-indigo-style-priority) button:focus-visible{outline:2px solid #d7d0ff;outline-offset:2px}
main[data-indigo-ui2]:is(main,#bart-indigo-style-priority) button[aria-pressed=true],main[data-indigo-ui2]:is(main,#bart-indigo-style-priority) button[data-on=true],main[data-indigo-ui2]:is(main,#bart-indigo-style-priority) button[data-active=true],main[data-indigo-ui2]:is(main,#bart-indigo-style-priority) button[data-ready=true],main[data-indigo-ui2]:is(main,#bart-indigo-style-priority) button[data-current=true],main[data-indigo-ui2]:is(main,#bart-indigo-style-priority) button[data-edit=true],main[data-indigo-ui2]:is(main,#bart-indigo-style-priority) button[data-selected=true]{background:linear-gradient(90deg,#7868c6,#4c407f 50%,#0b1423)!important;box-shadow:inset 0 1px 0 #c4b8ff88,0 0 10px #a9a0ff40!important}
main[data-indigo-ui2]:is(main,#bart-indigo-style-priority) button:disabled{opacity:.42!important;cursor:not-allowed!important;box-shadow:none!important}
main[data-indigo-ui2]:is(main,#bart-indigo-style-priority) header [data-bart-language] button{appearance:none!important;border:0!important;background:linear-gradient(90deg,#514777,#24223c)!important;color:#dcd5f5!important;font-size:10px!important;padding:5px 7px!important;border-radius:5px!important;box-shadow:none!important;min-height:24px!important}
main[data-indigo-ui2]:is(main,#bart-indigo-style-priority) header [data-bart-language] button[aria-pressed=true]{background:linear-gradient(90deg,#8170ce,#3f356d 70%,#0b1423)!important;color:#f5efff!important;box-shadow:inset 0 1px 0 #c7bfff66!important}

[data-bart-header-accent]{display:none!important}.emerald-heading{display:block;width:100%;height:100%;overflow:visible;pointer-events:none}.glyph{fill:none;stroke:#eaf0fa;stroke-linecap:round;stroke-linejoin:round}.comet-tail{fill:#a9a0ff;filter:drop-shadow(0 0 3px #a9a0ff)}.comet-core{fill:#f8f3ff;filter:drop-shadow(0 0 4px #a9a0ff)}
.emerald-outline{position:absolute;inset:0;width:100%;height:100%;z-index:5;pointer-events:none;overflow:visible}.emerald-outline path{fill:none;stroke:#b0a1f2;stroke-width:2;stroke-linecap:round;vector-effect:non-scaling-stroke;stroke-dasharray:10 115;stroke-dashoffset:10;animation:indigo-rise 9s linear infinite;filter:drop-shadow(0 0 3px #a9a0ff);opacity:.75}.emerald-meet{fill:#d9d0ff;filter:drop-shadow(0 0 5px #a9a0ff);animation:indigo-meet 9s linear infinite}@keyframes indigo-rise{0%{stroke-dashoffset:10;opacity:0}5%{opacity:.75}92%{opacity:.9}100%{stroke-dashoffset:-100;opacity:0}}@keyframes indigo-meet{0%,88%,100%{opacity:0}94%{opacity:1}}
main[data-emerald-state=work] .emerald-outline path,main[data-emerald-state=work] .emerald-meet{animation-duration:3.8s}
main[data-indigo-ui2]>footer{display:flex!important;justify-content:flex-end!important;align-items:center!important;gap:10px!important;border:0!important;border-top:1px solid #514777!important;background:transparent!important;padding:5px 2px!important;min-height:26px!important}footer img{width:66px!important;height:22px!important}.emerald-version{font:700 10px system-ui;color:#98a6bb;letter-spacing:.7px}
@media(prefers-reduced-motion:reduce){.emerald-outline,.emerald-comet{visibility:hidden!important}}
main[data-indigo-ui2] [data-bart-header-accent],main[data-indigo-ui2] [data-bart-original-subtitle]{display:none!important}
main[data-indigo-ui2] section,main[data-indigo-ui2] details{background:linear-gradient(90deg,#302b58,#252737 58%,#0b1423)!important;border:1px solid #4e477c88!important;border-radius:9px!important}
main[data-indigo-ui2] summary{color:#e4dff8!important;padding:10px;border-left:3px solid #a9a0ff;background:linear-gradient(90deg,#514884,#302933 60%,#0b1423);border-radius:7px}
main[data-indigo-ui2] input,main[data-indigo-ui2] select,main[data-indigo-ui2] textarea{background:#121b2c;color:#e4dff8;border-color:#4e477c}main[data-indigo-ui2] input[type=checkbox],main[data-indigo-ui2] input[type=range]{accent-color:#a9a0ff}
main[data-indigo-ui2] .line{display:none!important}@media(prefers-reduced-motion:reduce){.emerald-outline,.emerald-comet{visibility:hidden!important}}
`;sh.append(css);
 head.replaceChildren();if(lang)head.append(lang);for(const e of [...footer.children])if(e.tagName!=='IMG'){if(e.textContent.trim())footer.title=e.textContent;e.remove();}
 for(const a of sh.querySelectorAll('[data-bart-header-accent]'))a.remove();
 const version=document.createElement('span');version.className='emerald-version';version.textContent='UI 2.0';footer.append(version);
 const TITLE_SCALE=0.8392226148409894;const glyphs=[["C", "M25 14 Q0 0 0 26 Q0 51 25 40", 9, 2], ["H", "M0 9 V44 M25 9 V44 M0 26 H25", 41, 2], ["A", "M0 44 L13 9 L26 44 M6 29 H20", 73, 2], ["R", "M0 44 V9 H17 Q32 9 32 19 Q32 29 17 29 H0 M17 29 L32 44", 105, 2], ["A", "M0 44 L13 9 L26 44 M6 29 H20", 144, 2], ["C", "M25 14 Q0 0 0 26 Q0 51 25 40", 176, 2], ["T", "M0 9 H25 M13 9 V44", 208, 2], ["E", "M23 9 H0 V44 H24 M0 26 H21", 240, 2], ["R", "M0 44 V9 H17 Q32 9 32 19 Q32 29 17 29 H0 M17 29 L32 44", 272, 2], ["M", "M0 44 V9 L13 29 L25 9 V44", 324, 2], ["E", "M23 9 H0 V44 H24 M0 26 H21", 356, 2], ["M", "M0 44 V9 L13 29 L25 9 V44", 388, 2], ["O", "M22 27 A11 18 0 1 0 0 27 A11 18 0 1 0 22 27", 420, 2], ["R", "M0 44 V9 H17 Q32 9 32 19 Q32 29 17 29 H0 M17 29 L32 44", 452, 2], ["Y", "M0 9 L13 27 L26 9 M13 27 V44", 491, 2]];
 const ns='http://www.w3.org/2000/svg';const make=(tag,attrs,parent)=>{const e=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);if(parent)parent.append(e);return e;};
 const svg=make('svg',{viewBox:'0 0 600 65',class:'emerald-heading',role:'img','aria-label':'Character Memory',preserveAspectRatio:'xMinYMid meet'},head);
 const contours=[],groups=[];for(const [ch,d,x,w] of glyphs){const group=make('g',{transform:'translate('+(x*TITLE_SCALE)+' 7) scale('+TITLE_SCALE+' 1)'},svg);groups.push({group,x});make('path',{d,class:'glyph','stroke-width':w},group);for(const sub of d.split(/(?=M)/).filter(Boolean)){const path=make('path',{d:sub,fill:'none',stroke:'none'},group);contours.push({path,x});}}
 const cg=make('g',{class:'emerald-comet'},svg),tail=[];for(let i=11;i>=0;i--)tail.push(make('circle',{r:String(0.7+(11-i)*.12),class:'comet-tail',opacity:String(.04+(11-i)*.06)},cg));const dot=make('circle',{r:2.4,class:'comet-core'},cg);const flash=make('g',{opacity:'0'},cg);make('circle',{cx:586,cy:53,r:8,fill:'#a9a0ff',style:'filter:blur(4px)'},flash);make('circle',{cx:586,cy:53,r:2.8,fill:'#f8f3ff'},flash);make('path',{d:'M574 53H598M586 41V65M580 47L592 59M580 59L592 47',stroke:'#c6baff','stroke-width':'1.1'},flash);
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
function mount(n){
  if(n.__bartCharacterMounted)return;
  // Mark as mounted only after addDOMWidget succeeds; otherwise allow retry.
  n.__bartBrandPanel=true;
  const root=document.createElement('div');root.style.cssText='width:100%;height:100%;overflow:auto;min-width:0';
  const shadow=root.attachShadow({mode:'open'});queueMicrotask(()=>{const st=document.createElement("style");st.textContent="input[type=range]{min-height:24px!important;min-width:0;cursor:ew-resize;touch-action:none}input[type=range]::-webkit-slider-thumb{width:22px!important;height:22px!important;cursor:grab}input[type=range]::-moz-range-thumb{width:22px!important;height:22px!important;cursor:grab}input[type=range]::-webkit-slider-runnable-track{min-height:10px;border-radius:6px}";shadow.append(st);});queueMicrotask(()=>installBartButtonTheme(shadow));
  shadow.innerHTML=`<style>
    :host{font:14px system-ui;color:#e3e8ff}*{box-sizing:border-box}
    main{background:#12151e;min-width:0;padding:14px;display:grid;gap:12px;border-radius:12px}
    header{padding:12px;background:linear-gradient(120deg,#1d3044,#26243f 60%,#382c3b);border:1px solid #54607b;border-radius:10px;display:flex;align-items:center;justify-content:space-between;font-size:19px;font-weight:850}
    .line{height:3px;background:linear-gradient(90deg,#2cadd8,#818cf8,#ed7a96)}
    .row{display:flex;gap:9px;align-items:center;flex-wrap:wrap}.row>label{flex:1;min-width:120px}
    label{display:grid;gap:4px;font-size:12px;color:#b5c2d8}
    input,select,button{background:#222b3b;border:1px solid #516179;color:#e6eeff;padding:8px;border-radius:8px;font:inherit;min-width:0}
    input,select{width:100%;user-select:text;cursor:text}select{cursor:pointer}
    input:focus-visible,select:focus-visible,button:focus-visible{outline:2px solid #42d9ff;outline-offset:1px}
    button{cursor:pointer;user-select:none}button:disabled{opacity:.5;cursor:default}
    button.primary{background:#2b4668;border-color:#48729d;font-weight:700}
    section{display:grid;gap:8px}h3{margin:0;font-size:16px;color:#eff4ff}
    .gallery{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
    .card{min-width:0;border:1px solid #414a62;background:#1a2030;border-radius:12px;padding:10px;display:grid;gap:9px}
    .photo{width:100%;height:190px;object-fit:contain;background:#101521;border-radius:8px;pointer-events:none}
    .empty-photo{height:90px;display:grid;place-items:center;background:#101521;border:1px dashed #49516b;border-radius:8px;color:#a6b0c8}
    .name{font-size:15px;font-weight:800}.muted{color:#a6b0c8;font-size:12px}.summary{color:#bacde0;font-size:13px}
    .alternates{display:flex;gap:6px;max-width:100%;overflow:auto}.alternates img{height:54px;width:54px;border-radius:5px;object-fit:cover;cursor:pointer;border:2px solid #434c64;pointer-events:auto}.alternates img.active{border-color:#47cba1}
    .editor{display:grid;gap:8px;background:#101521;padding:12px;border-radius:10px;border:1px solid #58708d}
    .editor[hidden]{display:none}.framing{position:relative;width:100%;max-height:720px;overflow:hidden;user-select:none;touch-action:none;border:1px solid #49516d;border-radius:8px}
    .framing img{display:block;width:100%;height:auto;max-height:690px;object-fit:contain;pointer-events:none;-webkit-user-drag:none}
    .framing[data-edit=true]{cursor:crosshair}.selectbox{display:none;position:absolute;border:2px solid #42d9ff;background:#42d9ff25;cursor:move;touch-action:none}
    .handle{position:absolute;background:#d9faff;border:1px solid #246389;width:13px;height:13px;border-radius:3px;transform:translate(-50%,-50%);pointer-events:auto;cursor:nwse-resize}
    .handle.ne{cursor:nesw-resize}.handle.sw{cursor:nesw-resize}
    .handle.nw{left:0;top:0}.handle.ne{left:100%;top:0}.handle.sw{left:0;top:100%}.handle.se{left:100%;top:100%}
    .rectvals{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}
    .error{color:#ffb4b4}.good{color:#86eac1}.warn{color:#f7ce85}.fieldline{display:flex;gap:8px;align-items:center}.fieldline input[type=checkbox]{width:auto}
    footer{border-top:1px solid #344057;padding-top:8px;display:flex;justify-content:space-between;align-items:center}footer img{height:30px;width:100px;object-fit:contain}
    @media(max-width:650px){.gallery{grid-template-columns:1fr}}
  </style><main><header><span>CHARACTER MEMORY</span><span style="font-size:12px;color:#93e5d2">CPU FIRST</span></header><div class="line"></div>
  <div class="row"><label>Projekt<input id="project" spellcheck="false" placeholder="Název projektu"></label><button id="refresh">↻ Načíst</button></div>
  <div class="row"><label>Skenovat schválený klip<select id="clip"></select></label><button id="scan" class="primary">Detekovat postavy (CPU)</button></div>
  <div id="status" class="summary" role="status">Načítám knihovnu…</div>
  <div class="row"><label>Hlavní postava z Picture 1 (volitelně)<input id="masterName" placeholder="Například Eliška"></label><button id="masterImport">Přiřadit Picture 1 ke známé postavě</button></div>
  <section><h3>Ruční výběr postavy ze schváleného klipu</h3>
  <div class="row"><label>Číslo snímku<input id="frame" type="number" min="0" step="1" value="0"></label><button id="frameLoad">Zobrazit snímek</button><button id="startEdit" class="primary">Vybrat obličej</button></div>
  <div id="editor" class="editor" hidden><div id="frameStatus" class="muted">Vyznač obličej a vlasy z rohu do rohu. Výřez můžeš přesunout, zvětšit i opravit.</div>
  <div class="framing" id="framing" data-edit="false"><img id="frameImage" alt="Snímek z vybraného klipu" draggable="false"><div id="selection" class="selectbox"><i data-handle="nw" class="handle nw"></i><i data-handle="ne" class="handle ne"></i><i data-handle="sw" class="handle sw"></i><i data-handle="se" class="handle se"></i></div></div>
  <div class="rectvals"><label>X %<input id="rx" type="number" step="0.5" min="0" max="100"></label><label>Y %<input id="ry" type="number" step="0.5" min="0" max="100"></label><label>Šířka %<input id="rw" type="number" step="0.5" min="1" max="100"></label><label>Výška %<input id="rh" type="number" step="0.5" min="1" max="100"></label></div>
  <div class="row"><button id="cancelEdit">Zrušit výběr</button><button id="resetRect">Nový výřez</button><button id="addManual" class="primary">✓ Potvrdit výřez</button></div></div></section>
  <section><h3>Postavy ze scénáře a schválené identity</h3><div id="approved" class="gallery"></div></section>
  <section><h3>Kandidáti – vhodné a k ověření</h3><div id="candidates" class="gallery"></div><h3>Odložené: nízká kvalita / neúplné obličeje</h3><div id="weakCandidates" class="gallery"></div></section>
  <footer><span class="muted">Vlastní lokální databáze · identita pouze po potvrzení · pohybová paměť beze změny</span><img alt="BART"></footer></main>`;
  shadow.querySelector('footer img').src=new URL('./assets/bart_logo.svg',import.meta.url).href;

  // ComfyUI listens globally for shortcuts, drag/canvas clicks and Ctrl+V (node paste).
  // In a Shadow DOM the event target retargets to the host, so the canvas does not
  // recognise these inputs as form fields unless the event is stopped locally.
  for(const name of ['keydown','keyup','keypress','beforeinput','input','paste','copy','cut','compositionstart','compositionend',
    'pointerdown','pointermove','pointerup','pointercancel','mousedown','mouseup','click','dblclick','contextmenu','wheel']){
    shadow.addEventListener(name,ev=>ev.stopPropagation());
    root.addEventListener(name,ev=>ev.stopPropagation());
  }
  const $=id=>shadow.getElementById(id);
  const element=(tag,text,klass)=>{const a=document.createElement(tag);a.textContent=String(text);if(klass)a.className=klass;return a;};
  const btn=(text,handler,klass)=>{const b=element('button',text,klass);b.type='button';b.addEventListener('click',handler);return b;};
  const field=(label,value)=>{const wrap=document.createElement('label');wrap.append(element('span',label));const i=document.createElement('input');i.type='text';i.value=value??'';i.autocomplete='off';wrap.append(i);return [wrap,i];};
  const native=n.widgets?.find(w=>w.name==='project');
  let dat=EMPTY(),closed=false,busy=false,seq=0,chosen=null,gesture=null,editMode=false,paintedSignature=null;
  let manualScan = false, previousScanActivity=null;
  function updateScanActivity(){
    const active = manualScan || (dat.scanning_clips?.length > 0);
    if(root.dataset.bartStudioChrome==='13'){
      const main=shadow.querySelector('main'),next=active?'work':'ready';
      if(main.dataset.emeraldState!==next)main.dataset.emeraldState=next;
    }
    if(previousScanActivity!==active){previousScanActivity=active;window.dispatchEvent(new CustomEvent('bart:studio-activity', {detail:{nodeId:n.id,active}}));}
  }
  let loadedProject='',lastLoad=0;
  function state(text,error=false){$('status').textContent=text;$('status').className=error?'error':'summary';}
  const project=()=>String($('project').value).trim();
  const nodes=()=>app.graph?._nodes??[];
  const director=()=>nodes().find(x=>(x.comfyClass??x.type)==='BartNativeCinemaIntegratedV3');
  const directorProject=()=>String(director()?.widgets?.find(w=>w.name==='project')?.value??'').trim();
  const activeInput=()=>{const a=shadow.activeElement;return !!(a&&['INPUT','TEXTAREA','SELECT'].includes(a.tagName));};
  const img=(image)=>{const a=document.createElement('img');a.className='photo';a.alt='Referenční snímek postavy';a.loading='lazy';a.draggable=false;
    a.src='/bart/character/image?'+new URLSearchParams({project:project(),image});return a;};
  async function fetchJSON(url,options){const res=await api.fetchApi(url,options);const json=await res.json();if(!res.ok)throw Error(json.error||'HTTP '+res.status);return json;}
  async function write(body){if(busy)return;busy=true;state('Ukládám změny…');try{
    const result=await fetchJSON('/bart/character/update',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({project:project(),...body})});
    await load(true);state(result.message||'Změna byla uložena.');
  }catch(ex){state('Uložení selhalo: '+ex.message,true);}finally{busy=false;}}
  function scenarioFields(){const s=nodes().find(x=>(x.comfyClass??x.type)==='BartNativeScriptStudioV3');
    return {dialogue_script:String(s?.widgets?.find(w=>w.name==='dialogue_script')?.value??''),
            scene_script:String(s?.widgets?.find(w=>w.name==='scene_script')?.value??'')};}
  async function seedRoster(){const id=project();if(!id||!director()||directorProject()!==id)return;
    const fields=scenarioFields();if(!fields.dialogue_script)return;
    try{await fetchJSON('/bart/character/roster',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({project:id,fields})});}
    catch(e){state('Scénář postav: '+e.message,true);}}
  function clearGallery(){++seq;dat=EMPTY();paintedSignature=null;chosen=null;gesture=null;editMode=false;loadedProject='';
    $('clip').replaceChildren();$('approved').replaceChildren();$('candidates').replaceChildren();$('weakCandidates').replaceChildren();$('frameImage').removeAttribute('src');
    $('editor').hidden=true;$('selection').style.display='none';state('Čistá galerie projektu '+project()+'.');}
  async function switchTo(id){if(!id||id===project()&&loadedProject===id)return;
    if(native)native.value=id;$('project').value=id;n.__bartCustomProject=false;clearGallery();await seedRoster();await load(true);}
  function onProjectChange(ev){const next=ev?.detail?.project;if(closed||!next)return;
    if(directorProject()===String(next))void switchTo(String(next));}
  window.addEventListener('bart:project-changed',onProjectChange);
  function syncProject(){const current=directorProject();
    if(current&&!n.__bartCustomProject&&String(current)!==project())void switchTo(String(current));}

  function renderCharacters(){const slot=$('approved');slot.replaceChildren();if(!dat.characters.length){slot.append(element('div','Ve scénáři zatím nejsou pojmenované postavy.','muted'));return;}
    for(const c of dat.characters){
      const card=document.createElement('div');card.className='card';if(c.image)card.append(img(c.image));else card.append(element('div','Bez schválené fotografie · role ze scénáře','empty-photo'));
      card.append(element('div',`${c.name} · ${c.id}`,'name'));
      card.append(element('div',`${c.image?'Potvrzená vizuální identita':'Čeká na první schválený obličej'} · ${c.images?.length??0} referencí${c.first_clip?' · klip '+c.first_clip:''}`,'muted'));
      const [nf,ni]=field('Jméno / přejmenovat',c.name),[af,ai]=field('Aliasy (odděluj |)',c.aliases||''),[hf,hi]=field('Vlasy a vzhled – poznámka',c.hair||''),[cf,ci]=field('Vynutit výskyt v klipech',c.clip_rules||'');
      card.append(nf,af,hf,cf);
      if(c.images?.length){const al=document.createElement('div');al.className='alternates';for(const name of c.images){const photo=img(name);photo.className=name===c.image?'active':'';photo.title='Použít jako hlavní referenci';photo.addEventListener('click',()=>write({action:'edit',character:c.id,image:name}));al.append(photo);}card.append(al);}
      const row=document.createElement('div');row.className='row';
      const lb=document.createElement('label');lb.className='fieldline';const cb=document.createElement('input');cb.type='checkbox';cb.checked=!!c.approved;cb.disabled=!c.image;cb.addEventListener('change',()=>write({action:'edit',character:c.id,approved:cb.checked}));lb.append(cb,element('span','Používat jako referenci'));row.append(lb);
      row.append(btn('Uložit jméno a popis',()=>write({action:'edit',character:c.id,name:ni.value,aliases:ai.value,hair:hi.value,clip_rules:ci.value}),'primary'));card.append(row);slot.append(card);
    }}
  function renderCandidates(){const slot=$('candidates'),weak=$('weakCandidates');slot.replaceChildren();weak.replaceChildren();if(!dat.candidates.length){slot.append(element('div','Bez kandidátů. Po schválení klipu proběhne CPU sken, případně ho spusť ručně.','muted'));return;}
    for(const c of dat.candidates){
      const card=document.createElement('div');card.className='card';card.append(img(c.image));card.append(element('div',`Klip ${c.clip}, snímek ${c.frame} · ${c.source==='manual'?'ruční':'CPU'} výřez`,'name'));
      const quality=c.quality??{};const l=quality.level||'review',label=l==='suitable'?'Vhodný kandidát':l==='low'?'Nízká kvalita – ověř výřez':'Vyžaduje kontrolu';
      card.append(element('div',`${label}${quality.pixels?' · '+quality.pixels.join('×')+' px':''}${quality.reasons?.length?' · '+quality.reasons.join('; '):''}`,l==='low'?'warn':'muted'));
      const [nf,ni]=field('Nová postava – jméno','');card.append(nf);
      const bypass=document.createElement('label');bypass.className='fieldline';const override=document.createElement('input');override.type='checkbox';bypass.append(override,element('span','Výslovně povolit slabší referenci'));if(l==='low')card.append(bypass);
      card.append(btn('✓ Uložit jako novou postavu',()=>write({action:'accept',candidate:c.id,name:ni.value,override_low_quality:override.checked}),'primary'));
      if(dat.characters.length){const lb=document.createElement('label');lb.append(element('span','Přiřadit existující postavě'));const sel=document.createElement('select');sel.append(new Option('Vyber správnou postavu…',''));dat.characters.forEach(p=>sel.append(new Option(`${p.name} (${p.id})`,p.id)));lb.append(sel);card.append(lb);
        card.append(btn('Přiřadit další referenci',()=>sel.value?write({action:'accept',candidate:c.id,character:sel.value,override_low_quality:override.checked}):state('Nejdřív vyber správnou postavu ze seznamu.',true)));
      }
      if(c.similarity_hints?.length)card.append(element('div',`Orientační vizuální podobnost (NENÍ ověření identity): ${c.similarity_hints.map(x=>x.name).join(', ')}. Vždy přiřaď ručně.`,'muted'));
      card.append(btn('Zahodit kandidáta',()=>write({action:'dismiss',candidate:c.id})));(l==='low'?weak:slot).append(card);
    }
    if(!slot.children.length)slot.append(element('div','Momentálně žádné vhodné nebo kontrolované kandidáty.','muted'));
    if(!weak.children.length)weak.append(element('div','Žádné slabé výřezy.','muted'));
  }
  function draw(){renderCharacters();renderCandidates();const old=$('clip').value;const clips=dat.approved_clips??[];
    $('clip').replaceChildren(...clips.map(i=>new Option(`Klip ${i}`,i)));if(clips.map(String).includes(old))$('clip').value=old;
    const errs=Object.entries(dat.scan_errors??{}).map(([k,v])=>`Klip ${k}: ${v}`);
    const stat=dat.scan_stats?.[String($('clip').value)];const detail=stat?` · prohlédnuto VŠECH ${stat.frames_checked} snímků, detekcí ${stat.face_detections}, známých potlačeno ${stat.known_faces_suppressed??0}, nových kandidátů ${stat.candidates_created} · ${stat.detector||'CPU'}${stat.elapsed_ms!=null?' · '+(stat.elapsed_ms/1000).toFixed(1)+' s':''}${stat.detection_ms!=null?' (detekce '+(stat.detection_ms/1000).toFixed(1)+' s, popis tváří '+((stat.embedding_ms??0)/1000).toFixed(1)+' s)':''}`:'';
    const processing=(dat.scanning_clips??[]).map(i=>`klip ${i} (${dat.scan_progress?.[String(i)]??0} snímků)`);
    state(`${dat.characters.filter(x=>x.image).length} potvrzených identit · ${dat.characters.filter(x=>!x.image).length} rolí bez fotografie · ${dat.candidates.length} kandidátů · ${clips.length} schválených klipů${processing.length?' · CPU ANALÝZA PROBÍHÁ: '+processing.join(', '):''}${detail}${errs.length?' | CPU CHYBA: '+errs.join(' | '):''}`,!!errs.length);
  }
  async function load(force=false){if(!force&&(busy||activeInput()||!$('editor').hidden||bartViewportSettling()))return;const id=++seq,p=project();
    try{const next=await fetchJSON('/bart/character/gallery?'+new URLSearchParams({project:p}),{cache:'no-store'});
      if(id!==seq||closed||p!==project())return;
      // Do not replace active controls, otherwise the first key erases focus.
      if(!force&&(activeInput()||!$('editor').hidden||bartViewportSettling()))return;
      const signature=JSON.stringify(next);
      // Do not tear down unchanged cards, images, controls on a polling tick.
      const changed=force||loadedProject!==p||signature!==paintedSignature;
      dat=next;loadedProject=p;if(changed){draw();paintedSignature=signature;}updateScanActivity();lastLoad=Date.now();}
    catch(ex){if(id===seq)state('Galerie: '+ex.message,true);}}

  // Manual crop: explicit editor only; clicking any thumbnail never starts a
  // canvas interaction and never triggers ComfyUI's native Load Image dialog.
  const image=$('frameImage'),framing=$('framing'),overlay=$('selection');
  const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
  const rectInputs=['rx','ry','rw','rh'].map($);
  function dims(){const r=image.getBoundingClientRect();const area=framing.getBoundingClientRect();
    const scale=image.naturalWidth&&image.naturalHeight?Math.min(r.width/image.naturalWidth,r.height/image.naturalHeight):1;
    const w=(image.naturalWidth||r.width)*scale,h=(image.naturalHeight||r.height)*scale;
    return {r,area,w,h,left:r.left+(r.width-w)/2-area.left,top:r.top+(r.height-h)/2-area.top,
      sx:area.width/Math.max(1,framing.offsetWidth),sy:area.height/Math.max(1,framing.offsetHeight)};}
  function xy(ev){const d=dims();return {x:clamp((ev.clientX-d.area.left-d.left)/Math.max(1,d.w),0,1),y:clamp((ev.clientY-d.area.top-d.top)/Math.max(1,d.h),0,1)};}
  function drawBox(){if(!chosen||!image.naturalWidth)return overlay.style.display='none';const d=dims();const [x,y,w,h]=chosen;
    Object.assign(overlay.style,{display:'block',left:`${(d.left+x*d.w)/d.sx}px`,top:`${(d.top+y*d.h)/d.sy}px`,width:`${w*d.w/d.sx}px`,height:`${h*d.h/d.sy}px`});
    rectInputs.forEach((v,i)=>{if(shadow.activeElement!==v)v.value=(chosen[i]*100).toFixed(1);});}
  function setRect(r){if(!r)return;let [x,y,w,h]=r.map(Number);if(![x,y,w,h].every(Number.isFinite))return;
    x=clamp(x,0,1);y=clamp(y,0,1);w=clamp(w,.02,1-x);h=clamp(h,.02,1-y);chosen=[x,y,w,h];drawBox();}
  function setImage(){const clip=Number($('clip').value);if(!clip){state('Nejdřív schval klip, ze kterého chceš vybrat postavu.',true);return false;}
    const max=(dat.frame_lengths??{})[String(clip)];let f=clamp(Number($('frame').value)||0,0,max?max-1:9999);$('frame').value=String(f);
    const url='/bart/character/frame?'+new URLSearchParams({project:project(),clip,frame:f});
    if(image.getAttribute('src')!==url){image.src=url;chosen=null;overlay.style.display='none';}return true;}
  function showEditor(edit){if(!setImage())return;editMode=edit;$('editor').hidden=false;framing.dataset.edit=String(edit);
    $('frameStatus').textContent=edit?'Myší vyznač tvář a vlasy; obdélník lze přesunout nebo změnit úchyty. Potom potvrď.':'Náhled. Pro označení klikni na „Vybrat obličej“.';
    if(edit&&!chosen)state('Režim výběru je aktivní.');requestAnimationFrame(drawBox);}
  $('frameLoad').onclick=()=>showEditor(false);
  $('startEdit').onclick=()=>showEditor(true);
  $('cancelEdit').onclick=()=>{gesture=null;editMode=false;chosen=null;$('editor').hidden=true;overlay.style.display='none';};
  $('resetRect').onclick=()=>{chosen=null;gesture=null;editMode=true;framing.dataset.edit='true';overlay.style.display='none';};
  image.onload=()=>requestAnimationFrame(drawBox);
  image.onerror=()=>state('Snímek nelze načíst. Ověř schválení klipu a aktivní projekt.',true);
  for(const box of rectInputs)box.addEventListener('change',()=>setRect(rectInputs.map(x=>Number(x.value)/100)));
  framing.addEventListener('pointerdown',ev=>{if(!editMode||!image.naturalWidth||ev.button!==0)return;
    ev.preventDefault();ev.stopPropagation();const point=xy(ev);let mode='new',corner=ev.target?.dataset?.handle;
    if(corner&&chosen)mode='resize';else if((ev.target===overlay||overlay.contains(ev.target))&&chosen)mode='move';
    gesture={mode,corner,start:point,original:chosen?.slice()||null,pointerId:ev.pointerId};
    try{framing.setPointerCapture(ev.pointerId);}catch{}
    if(mode==='new')chosen=[point.x,point.y,.001,.001];drawBox();});
  framing.addEventListener('pointermove',ev=>{if(!gesture||gesture.pointerId!==ev.pointerId)return;ev.preventDefault();const p=xy(ev),g=gesture;
    if(g.mode==='new'){const x=Math.min(g.start.x,p.x),y=Math.min(g.start.y,p.y);chosen=[x,y,Math.max(.001,Math.abs(p.x-g.start.x)),Math.max(.001,Math.abs(p.y-g.start.y))];}
    else if(g.mode==='move'){const [x,y,w,h]=g.original;chosen=[clamp(x+p.x-g.start.x,0,1-w),clamp(y+p.y-g.start.y,0,1-h),w,h];}
    else if(g.mode==='resize'){const [x,y,w,h]=g.original;let l=x,t=y,r=x+w,b=y+h;
      if(g.corner.includes('w'))l=clamp(p.x,0,r-.02);if(g.corner.includes('e'))r=clamp(p.x,l+.02,1);
      if(g.corner.includes('n'))t=clamp(p.y,0,b-.02);if(g.corner.includes('s'))b=clamp(p.y,t+.02,1);
      chosen=[l,t,r-l,b-t];}drawBox();});
  function endGesture(ev){if(!gesture||gesture.pointerId!==ev.pointerId)return;ev.preventDefault();gesture=null;
    if(!chosen||chosen[2]<.04||chosen[3]<.04){chosen=null;state('Označ větší oblast obličeje (alespoň 4 % šířky a výšky).',true);}drawBox();}
  framing.addEventListener('pointerup',endGesture);framing.addEventListener('pointercancel',endGesture);
  $('addManual').onclick=async()=>{if(busy||!chosen||chosen[2]<.04||chosen[3]<.04)return state('Nejprve vyznač větší oblast tváře.',true);
    busy=true;state('Ukládám ruční výřez na CPU…');try{
      await fetchJSON('/bart/character/manual',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({project:project(),clip:Number($('clip').value),frame:Number($('frame').value),rect:chosen})});
      chosen=null;gesture=null;editMode=false;$('editor').hidden=true;await load(true);state('Ruční výřez byl uložen jako nepotvrzený kandidát.');
    }catch(ex){state('Výřez se neuložil: '+ex.message,true);}finally{busy=false;}};
  $('masterImport').onclick=async()=>{if(busy)return;busy=true;state('Načítám Picture 1…');try{
    const result=await fetchJSON('/bart/character/master',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({project:project(),name:$('masterName').value})});
    await load(true);state(result.already_exists?'Picture 1 už je v galerii; duplicita nevznikla.':'Picture 1 přiřazena ke známé postavě.');
  }catch(ex){state('Picture 1: '+ex.message,true);}finally{busy=false;}};
  $('scan').onclick=async()=>{if(busy||!$('clip').value)return state('Nejdřív vyber schválený klip.',true);busy=true;manualScan=true;updateScanActivity();state('CPU sken schváleného klipu…');try{
    const result=await fetchJSON('/bart/character/scan',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({project:project(),clip:Number($('clip').value)})});
    await load(true);state(`CPU sken dokončen: ${result.count} nových kandidátů.`);
  }catch(ex){state('CPU sken: '+ex.message,true);}finally{busy=false;manualScan=false;updateScanActivity();}};
  $('refresh').onclick=()=>{void seedRoster().then(()=>load(true));};
  $('project').value=directorProject()||native?.value||'';
  $('project').addEventListener('change',()=>{n.__bartCustomProject=true;if(native)native.value=project();clearGallery();void seedRoster().then(()=>load(true));});
  installLanguage(n,root);const finalTheme=installFinalTheme(root,shadow);
  const dom=n.addDOMWidget('bart_character_memory_ui','div',root,{serialize:false,hideOnZoom:false,getMinHeight:()=>1000});if(!dom){finalTheme.dispose();return;}
  n.__bartCharacterMounted=true;
  dom.computeSize=()=>[980,1100];if(dom.options)dom.options.serialize=false;dom.serialize=false;
  n.color='#1b1f2a';n.bgcolor='#12151e';if(native){native.computeSize=()=>[0,-4];native.hidden=true;}
  const oldRemoved=n.onRemoved;n.onRemoved=function(){finalTheme.dispose();closed=true;manualScan=false;dat.scanning_clips=[];updateScanActivity();clearInterval(timer);window.removeEventListener('bart:project-changed',onProjectChange);return oldRemoved?.apply(this,arguments);};
  syncProject();void seedRoster().then(()=>load(true));
  const timer=setInterval(()=>{if(!closed&&root.isConnected&&!busy&&!bartViewportSettling()){syncProject();if(Date.now()-lastLoad>7000)void load();}},1500);
}
registerStudio(TYPE,'bart_character_memory_ui',mount);
