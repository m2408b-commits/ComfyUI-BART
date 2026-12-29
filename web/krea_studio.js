const hiddenSize=()=>[0,-4];
import {bartViewportSettling,setBartText,setBartAttr} from './zoom_stability.js';
import {resolutionControls} from './resolution_controls_bart.js';
import {addNumericControls} from './numeric_controls.js';
import {registerStudio} from './ui_v31_lifecycle.js';
import {installLanguage} from './language.js';
import {app} from '../../scripts/app.js';
import {api} from '../../scripts/api.js';
import {BART_LOGO_URL} from './bart_brand.js';
const TYPE='BartKreaImageStudio';
const CATALOG_FIELDS={UNETLoader:['unet_name','weight_dtype'],CLIPLoader:['clip_name','type'],VAELoader:['vae_name'],LoraLoader:['lora_name'],KSamplerSelect:['sampler_name'],BasicScheduler:['scheduler'],UpscaleModelLoader:['model_name']};
// ComfyUI V1 and V3 expose combo choices differently. An empty list is valid.
function comboChoices(spec){
 const v=Array.isArray(spec)?(Array.isArray(spec[0])?spec[0]:spec[0]==='COMBO'?spec[1]?.options:undefined):spec?.options;
 return Array.isArray(v)?[...new Set(v.filter(x=>typeof x==='string'))]:undefined;
}
function objectCatalog(payload,kind){
 const input=payload?.[kind]?.input??payload?.input??{};
 const fields={...input.optional,...input.required};const out={};
 for(const key of CATALOG_FIELDS[kind]){const v=comboChoices(fields[key]);if(v!==undefined)out[key]=v;}
 return out;
}

const SEED_MAX=Number.MAX_SAFE_INTEGER;
const SEED_MODES=['fixed','decrement','increment','randomize'];
const SEED_LABELS={fixed:'Uzamčený (Fixed)',decrement:'Seed −1',increment:'Seed +1',randomize:'Náhodný (Randomize)'};
function validSeed(v,fallback){return Number.isSafeInteger(v)&&v>=0?v:fallback;}
function randomSeed(previous){let value=Math.floor(Math.random()*(SEED_MAX+1));if(value===previous)value=(value===SEED_MAX?0:value+1);return value;}
function nextSeed(value,mode){if(mode==='increment')return value===SEED_MAX?0:value+1;if(mode==='decrement')return value===0?SEED_MAX:value-1;if(mode==='randomize')return randomSeed(value);return value;}

const defaults=()=>({engine:'krea',engine_profiles:{},file:'',image_to_image:false,reference_files:[],reference_origin:'',prompt:'',translate:false,unet:'WKB-KREA2-V3-int8.safetensors',dtype:'default',clip:'qwen3vl_4b_fp8_scaled.safetensors',clip_type:'krea2',vae:'qwenImageVAE.safetensors',width:1920,height:1080,seed:667587980005337,seed_mode:'fixed',sampler:'euler',scheduler:'sgm_uniform',steps:8,cfg:1,denoise:1,loras:Array.from({length:10},(_,i)=>({enabled:false,name:i===0?'zy_Cinematic_Shot_K2.safetensors':'',model:i===0?3:1,clip:i===0?3:1})),hires:true,upscale:'4x-UltraMix_Balanced.pth',hires_width:1920,hires_height:1080,hires_seed:56744376192455,hires_seed_mode:'fixed',hires_sampler:'res_multistep',hires_scheduler:'beta',hires_steps:3,hires_denoise:.25,cleanup:true,save:true,prefix:'BART_Long_Movie_30/images/Picture_1'});
function parse(raw){const d=defaults();try{const x=JSON.parse(raw);for(const k of Object.keys(d))if(k!=='loras'&&k in x)d[k]=x[k];for(let i=0;i<10;i++)Object.assign(d.loras[i],x.loras?.[i]);}catch{}for(const k of ['seed','hires_seed']){d[k]=validSeed(d[k],defaults()[k]);if(!SEED_MODES.includes(d[k+'_mode']))d[k+'_mode']='fixed';}return d;}

// UI 2.0 RUBIN — KREA only. Original widget IDs, settings and queue handlers are preserved.
function installKreaRubin(root,sh){
 const main=sh.querySelector('main'),head=sh.querySelector('header'),footer=sh.querySelector('footer');
 const body=sh.querySelector('[data-bart-scroll-body]')||main;
 const lang=head.querySelector('[data-bart-language]');
 const css=document.createElement('style');css.textContent=`
 :host{--ruby:#d74861;--ruby-light:#ff9aac;--ruby-deep:#7b293e;color:#eef3fb}
 main{position:relative!important;background:linear-gradient(90deg,#662b40 0%,#38263c 34%,#141e30 68%,#080e19 100%)!important;border:1px solid #3c3345!important;padding:12px!important;border-radius:12px!important}
 header{height:65px!important;min-height:65px!important;max-height:65px!important;background:transparent!important;border:0!important;padding:0!important;overflow:visible!important;position:relative!important;z-index:3!important}
 header [data-bart-language]{position:absolute!important;right:3px;top:15px;z-index:2;gap:3px!important}
 header [data-bart-language] button{border:0!important;background:#273349!important;color:#c5cfdf!important;font-size:10px!important;padding:5px!important;border-radius:5px!important;box-shadow:none!important}
 header [data-bart-language] button[aria-pressed=true]{background:#733246!important;color:#fff!important}
 [data-bart-header-accent]{display:none!important}

 .krea-model-preview-row{display:grid;grid-template-columns:66px minmax(0,1fr);align-items:center;gap:8px;min-width:0}.krea-gallery-wrap{margin-top:8px;padding:8px;border:1px solid #4a3346;border-radius:9px;background:#12131f}.krea-gallery-head{display:flex;align-items:center;gap:6px;margin-bottom:6px;font-size:11px;font-weight:800;letter-spacing:.4px;color:#ff9aab}.krea-gallery-head span:last-child{margin-left:auto;color:#9aa7bc;font-weight:600}.krea-gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(124px,1fr));gap:8px;max-height:260px;overflow-y:auto;overscroll-behavior:contain;padding:2px}.kmg-card{display:flex;flex-direction:column;gap:5px;padding:6px;border-radius:8px;border:1px solid #3c364d;background:#1a1d2d;color:#e5dae4;cursor:pointer;text-align:left;transition:border-color .15s,background .15s;position:relative;min-width:0}.kmg-card:hover:not(:disabled){border-color:#ff647f;background:#272033}.kmg-card[data-selected='true']{border:2px solid #ff647f!important;background:#3a1d2d!important;box-shadow:0 0 10px #ff395e44}.kmg-card:disabled{opacity:.45;cursor:not-allowed}.kmg-thumb{width:100%;aspect-ratio:1/1;border-radius:6px;background:linear-gradient(135deg,#2d2238,#1b2438);border:1px solid #4e3b52;display:grid;place-items:center;overflow:hidden;position:relative;color:#e0a8b8;font-size:15px;font-weight:900}.kmg-thumb img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;background:#0d1017;opacity:0;transition:opacity .15s}.kmg-thumb img[data-loaded='1']{opacity:1}.kmg-name{font-size:11px;font-weight:750;line-height:1.25;word-break:break-word;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}.krea-model-preview-row select{width:100%;min-width:0}.krea-model-thumb{width:66px;height:66px;display:grid;place-items:center;position:relative;overflow:hidden;border-radius:8px;background:linear-gradient(90deg,#4c283b,#101a2b);color:#c9a8b5;font-size:10px;font-weight:700;box-shadow:inset 0 0 0 1px #bc738744}.krea-model-thumb img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;background:#101a2b}.krea-model-thumb img[hidden]{display:none!important}
 .ruby-heading{display:block;width:100%;height:100%;overflow:visible;pointer-events:none}
 .ruby-heading .glyph{fill:none;stroke:#eaf0fa;stroke-linecap:round;stroke-linejoin:round}
 .ruby-heading .comet-tail{fill:#ff395e;filter:drop-shadow(0 0 3px #ff3355)}
 .ruby-heading .comet-core{fill:#fff0f3;filter:drop-shadow(0 0 4px #ff375c)}
 .ruby-outline{position:absolute;inset:0;width:100%;height:100%;z-index:5;pointer-events:none;overflow:visible}
 .ruby-outline path{fill:none;stroke:#ff647f;stroke-width:2;stroke-linecap:round;vector-effect:non-scaling-stroke;stroke-dasharray:10 115;stroke-dashoffset:10;animation:ruby-rise 9s linear infinite;filter:drop-shadow(0 0 3px #ff3658);opacity:.75}
 .ruby-outline .ruby-meet{fill:#ffadb9;filter:drop-shadow(0 0 5px #ff3658);animation:ruby-meet 9s linear infinite}
 @keyframes ruby-rise{0%{stroke-dashoffset:10;opacity:0}5%{opacity:.75}92%{opacity:.9}100%{stroke-dashoffset:-100;opacity:0}}
 @keyframes ruby-meet{0%,88%,100%{opacity:0}94%{opacity:1}}
 main[data-ruby-state=work] .ruby-outline path,main[data-ruby-state=work] .ruby-meet{animation-duration:3.8s}
 main[data-ruby-state=off] .ruby-outline{visibility:hidden}
 main[data-ruby-state=off] .ruby-actions,main[data-ruby-state=off] #generation{filter:saturate(.45)}
 section,details{background:#19263a;border:0;border-radius:9px;padding:10px}
 .ruby-actions{display:grid;gap:9px;background:transparent!important;padding:0!important}
 .ruby-actions .ruby-mini{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:7px}
 button{border:0;background:linear-gradient(180deg,#2c3b52,#202d41);box-shadow:inset 0 1px 0 #ffffff12,0 2px 6px #0003;border-radius:8px;transition:filter .15s,transform .12s,box-shadow .15s;min-height:30px}
 button:not(:disabled):hover{filter:brightness(1.2);box-shadow:inset 0 1px 0 #ffffff22,0 0 12px #f33b5730}
 button:not(:disabled):active{transform:translateY(1px);filter:brightness(1.35)}
 button:focus-visible,summary:focus-visible{outline:2px solid #ff9aab;outline-offset:2px}
 button:disabled{opacity:.45;cursor:not-allowed}
 .ruby-mini button{font-weight:700;font-size:11px;min-height:43px;position:relative;padding:7px 4px 10px}
 .ruby-mini #use-result{background:linear-gradient(90deg,#843449,#35263b 65%,#142035);color:#fff;font-weight:850;box-shadow:inset 0 1px 0 #f99daf55,0 2px 9px #b63a5333}
 #reload{width:calc(100% - 20px);margin:8px 10px 10px;min-height:32px}
 .ruby-mini button::after{content:'';position:absolute;bottom:3px;left:15%;right:15%;height:2px;border-radius:3px;background:linear-gradient(90deg,transparent,#df5d76,transparent)}
 #generate-photo{position:relative;overflow:hidden;border:0;background:linear-gradient(90deg,#ad4059 0%,#702e43 40%,#252338 76%,#101a2b 100%);box-shadow:inset 0 1px 0 #ffafbd99,inset 0 -2px 0 #421c2c66,0 4px 14px #df355a30;color:white;padding:13px;font-size:15px;font-weight:850;min-height:49px;letter-spacing:.35px}
 #generate-photo::before{content:'';position:absolute;inset:0;background:linear-gradient(110deg,transparent 30%,#ffffff24 48%,transparent 66%);transform:translateX(-110%);pointer-events:none}
 #generate-photo:hover::before,main[data-ruby-state=work] #generate-photo::before{animation:ruby-sheen 1.9s linear infinite}
 #generate-photo small{color:#f5c2cc;font-size:10px}
 main[data-ruby-state=work] #generate-photo{opacity:.9;box-shadow:0 0 15px #ed45665c}
 @keyframes ruby-sheen{to{transform:translateX(110%)}}
 #generation{gap:7px}
 #generation>details{padding:0;overflow:hidden;background:linear-gradient(90deg,#482637,#151e30 75%,#0b1423)}
 #generation>details>summary{list-style:none;padding:13px 12px;border-left:3px solid #b74a63;color:#f5dce2;font-size:13px;font-weight:850;letter-spacing:.3px;cursor:pointer;display:flex;align-items:center;justify-content:space-between;text-transform:uppercase;gap:8px}
 #generation>details>summary::-webkit-details-marker{display:none}
 #generation>details>summary::after{content:'⌄';font-size:19px;color:#ff95aa;line-height:15px}
 #generation>details[open]>summary{background:linear-gradient(90deg,#713047,#202436 65%,#0b1423);border-left-color:#ff8098}
 #generation>details[open]>summary::after{content:'⌃'}
 #generation>details>:not(summary){margin:8px 10px 10px}
 #generation>details>details{background:#1b263a;border:0;padding:9px}
 #generation>details>details>summary{color:#eab2bf}
 .stage span{border:0;padding:8px 2px;border-radius:7px;background:linear-gradient(180deg,#253247,#192539);color:#a7b3c5;min-height:32px;font-size:10px;font-weight:750;white-space:normal}
 .stage span[data-state=active]{background:linear-gradient(180deg,#a63b53,#6f293e);color:#fff;box-shadow:0 0 10px #df45665c;animation:ruby-stage 1.5s ease-in-out infinite}
 .stage span[data-state=done]{color:#ffb5c3;background:#49283a}
 .stage span[data-state=skipped]{color:#8e9aae;background:#222c3d}
 .stage span[data-state=error]{color:#fff;background:#a32741}
 @keyframes ruby-stage{50%{filter:brightness(1.22)}}
 .preview{height:auto!important;aspect-ratio:var(--bart-media-ratio,16/9);background:#0b1423}
 input,select,textarea{background:#101b2d;border:1px solid #3a465c;color:#e8edff}
 /* The prompt gets its own larger, content-sized editor; no other field changes. */
 #prompt{width:100%;min-height:260px;line-height:1.55;resize:vertical;overflow-wrap:anywhere}
 @supports(field-sizing:content){#prompt{field-sizing:content;overflow-y:auto}}

 input[type=checkbox]{accent-color:#d94d69}
 h3{color:#e9a1b0}.source{color:#e5a0ae}
 footer{justify-content:space-between!important;background:transparent!important;border-top:1px solid #303a4d!important;padding:5px 2px!important;min-height:26px!important}
 footer img{width:66px!important;height:22px!important}.ruby-version{font:700 10px system-ui;color:#98a6bb;letter-spacing:.7px}
 main[data-krea-build="G5"] #generate-photo{background:linear-gradient(90deg,#bd4860 0%,#763148 40%,#28273e 72%,#080e19 100%)!important;border:0!important;color:#fff!important;box-shadow:inset 0 1px 0 #ffafbd99,inset 0 -2px 0 #421c2c66,0 4px 14px #df355a30!important}
 main[data-krea-build="G5"] .ruby-mini button{border:0!important;background:linear-gradient(90deg,#34435a,#111b2c)!important;box-shadow:inset 0 1px 0 #ffffff17,0 2px 6px #0005!important}
 main[data-krea-build="G5"] .ruby-mini #use-result{background:linear-gradient(90deg,#a34057,#45293e 55%,#0b1423 100%)!important;color:#fff!important}
 main[data-krea-build="G5"] #generation>details{background:linear-gradient(90deg,#723147 0%,#30263c 48%,#080e19 100%)!important}
 main[data-krea-build="G5"] #generation>details[open]>summary{background:linear-gradient(90deg,#a14359,#35283e 60%,#080e19)!important}
 main[data-krea-build="G5"] button:not(:disabled),main[data-krea-build="G5"] #generate-photo:not(:disabled),main[data-krea-build="G5"] .ruby-mini #use-result:not(:disabled){color:#efdae1!important}
 main[data-krea-build="G5"] h3,main[data-krea-build="G5"] .source{color:#efdae1!important}
 main[data-krea-build="G5"] .ruby-mini button[aria-pressed=true]{background:linear-gradient(90deg,#a34057,#45293e 55%,#0b1423)!important;color:#efdae1!important;box-shadow:inset 0 1px 0 #f99daf88,0 0 10px #b63a5366!important;opacity:1!important}
 .ruby-mini button[aria-pressed=true]::after{background:#ff9aac}.ruby-mini button[aria-pressed=true]::before{content:'✓ ';color:#4ade80;font-weight:900}

 main[data-krea-build="G5"] #split{appearance:none;-webkit-appearance:none;width:100%;height:8px;padding:0;border:0!important;border-radius:8px;background:linear-gradient(90deg,#bd4860,#763148 40%,#28273e 72%,#080e19)!important;box-shadow:inset 0 1px 2px #0005;margin:10px 0;cursor:pointer}
 main[data-krea-build="G5"] #split::-webkit-slider-thumb{-webkit-appearance:none;appearance:none;width:19px;height:19px;border:0;border-radius:50%;background:radial-gradient(circle at 35% 30%,#ffadb7,#d33b54 45%,#812238);box-shadow:0 0 8px #ec3b6555,inset 0 1px 2px #ffffff77}
 main[data-krea-build="G5"] #split::-moz-range-thumb{width:19px;height:19px;border:0;border-radius:50%;background:radial-gradient(circle at 35% 30%,#ffadb7,#d33b54 45%,#812238);box-shadow:0 0 8px #ec3b6555,inset 0 1px 2px #ffffff77}
 main[data-krea-build="G5"] #split:focus-visible{outline:2px solid #ff9aab;outline-offset:5px}
 main[data-krea-build="G5"] .stage span{border:0!important;background:linear-gradient(90deg,#583044,#25283b 60%,#080e19)!important;color:#b9a2ad!important;box-shadow:inset 0 1px 0 #ffffff17;animation:none}
 main[data-krea-build="G5"] .stage span[data-state=active]{background:linear-gradient(90deg,#bd4860,#763148 40%,#28273e 72%,#080e19)!important;color:#efdae1!important;box-shadow:inset 0 1px 0 #ffafbd88,0 0 10px #df456650;animation:ruby-stage-soft 2s ease-in-out infinite}
 main[data-krea-build="G5"] .stage span[data-state=done]{background:linear-gradient(90deg,#a34057,#45293e 55%,#0b1423)!important;color:#efdae1!important;box-shadow:inset 0 1px 0 #f99daf66}
 main[data-krea-build="G5"] .stage span[data-state=skipped]{background:linear-gradient(90deg,#34313f,#111b2c)!important;color:#8e9aae!important}
 main[data-krea-build="G5"] .stage span[data-state=error]{background:linear-gradient(90deg,#a32741,#371c2a)!important;color:#ffe0e7!important}
 @keyframes ruby-stage-soft{0%,100%{filter:brightness(.85)}50%{filter:brightness(1.25)}}
 @media(prefers-reduced-motion:reduce){main[data-krea-build="G5"] .stage span[data-state=active]{animation:none!important}}
 @media(prefers-reduced-motion:reduce){.ruby-outline path,.ruby-outline .ruby-meet,.stage span,#generate-photo::before{animation:none!important}.ruby-outline,.ruby-comet{visibility:hidden!important}button{transition:none!important}}
 `;sh.append(css);
 // Keep actual language switch (including its existing event listeners), remove old chrome metadata.
 head.replaceChildren();if(lang)head.append(lang);root.dataset.bartStudioChrome='13';main.dataset.kreaBuild='G5';
 // Original thin, rounded vector lettering from the approved COMET preview.
 const glyphs=[
 ['I','M154 44 V9',-145,2],
 ['M','M163 44 V9 L176 29 L188 9 V44',-145,2],
 ['A','M196 44 L209 9 L222 44 M201 30 H217',-145,2],
 ['G','M253 14 Q230 1 230 27 Q230 51 253 40 V28 H243',-145,2],
 ['E','M280 9 H261 V44 H281 M261 26 H278',-145,2],
 ['S','M310 13 Q291 1 288 17 Q288 26 301 27 Q316 29 310 39 Q303 49 289 41',-136,2],
 ['T','M318 9 H343 M331 9 V44',-136,2],
 ['U','M350 9 V33 Q362 55 374 33 V9',-136,2],
 ['D','M383 44 V9 Q415 9 411 27 Q412 44 383 44',-136,2],
 ['I','M421 9 V44',-136,2],
 ['O','M452 27 A11 18 0 1 0 430 27 A11 18 0 1 0 452 27',-136,2]];
 const ns='http://www.w3.org/2000/svg';const make=(tag,attrs,parent)=>{const e=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);if(parent)parent.append(e);return e;};
 const svg=make('svg',{viewBox:'0 0 600 65',class:'ruby-heading',role:'img','aria-label':'Image Studio',preserveAspectRatio:'xMinYMid meet'},head);
 const contours=[];for(const [ch,d,x,w] of glyphs){const group=make('g',{transform:'translate('+x+' 7)'},svg);make('path',{d,class:'glyph','stroke-width':w},group);for(const sub of d.split(/(?=M)/).filter(Boolean)){const path=make('path',{d:sub,fill:'none',stroke:'none'},group);contours.push({path,x});}}
 const cg=make('g',{class:'ruby-comet'},svg),tail=[];for(let i=11;i>=0;i--)tail.push(make('circle',{r:String(0.7+(11-i)*.12),class:'comet-tail',opacity:String(.04+(11-i)*.06)},cg));const dot=make('circle',{r:2.4,class:'comet-core'},cg);const flash=make('g',{opacity:'0'},cg);make('circle',{cx:586,cy:53,r:8,fill:'#ff3658',style:'filter:blur(4px)'},flash);make('circle',{cx:586,cy:53,r:2.8,fill:'#fff1f4'},flash);make('path',{d:'M574 53H598M586 41V65M580 47L592 59M580 59L592 47',stroke:'#ff829a','stroke-width':'1.1'},flash);
 // Sample the actual visible glyph outline; connect between letters, including word spaces.
 const points=[];for(const c of contours){const len=c.path.getTotalLength();for(let i=0;i<=Math.ceil(len/1.5);i++){const pt=c.path.getPointAtLength(Math.min(len,i*1.5));points.push([c.x+pt.x,7+pt.y]);}}points.push([330,51],[586,53]);let total=0;const dist=[0];for(let i=1;i<points.length;i++){total+=Math.hypot(points[i][0]-points[i-1][0],points[i][1]-points[i-1][1]);dist.push(total);}
 function locate(v){v=Math.max(0,Math.min(total,v));let lo=0,hi=dist.length-1;while(hi-lo>1){const m=(lo+hi)>>1;if(dist[m]<v)lo=m;else hi=m;}const f=(v-dist[lo])/(dist[hi]-dist[lo]||1);return [points[lo][0]+f*(points[hi][0]-points[lo][0]),points[lo][1]+f*(points[hi][1]-points[lo][1])];}
 const orbit=make('svg',{viewBox:'0 0 500 800',preserveAspectRatio:'none',class:'ruby-outline','aria-hidden':'true'},main);for(const d of ['M250 798 H14 Q2 798 2 786 V14 Q2 2 14 2 H250','M250 798 H486 Q498 798 498 786 V14 Q498 2 486 2 H250'])make('path',{d,pathLength:100},orbit);make('circle',{cx:250,cy:2,r:3,class:'ruby-meet'},orbit);
 const gen=sh.getElementById('generate-photo'),actions=document.createElement('section');actions.className='ruby-actions';const mini=document.createElement('div');mini.className='ruby-mini';actions.append(gen,mini);body.prepend(actions);for(const id of ['clear','upload','use-result'])mini.append(sh.getElementById(id));sh.getElementById('files').parentElement.hidden=true;sh.getElementById('files').parentElement.style.setProperty('display','none','important');sh.getElementById('upload').title='Načíst obrázek z disku';const oldRow=sh.getElementById('upload-file').parentElement;oldRow.hidden=true; // file input stays mounted and callable
 body.prepend(actions);actions.after(sh.getElementById('stages'));
 const details=[...sh.querySelector('#generation').children].filter(e=>e.tagName==='DETAILS');if(details.length===6){details[0].append(sh.getElementById('reload'),details[1]);for(const d of details)d.open=false;}
 const version=document.createElement('span');version.className='ruby-version';version.textContent='UI 2.0 · G6';footer.append(version);
 let raf=0,started=null,disposed=false;const reduced=matchMedia('(prefers-reduced-motion: reduce)');
 function frame(t){raf=0;if(disposed)return;if(!root.isConnected||document.hidden||reduced.matches){started=null;cg.setAttribute('opacity','0');return;}raf=requestAnimationFrame(frame);if(bartViewportSettling())return;cg.setAttribute('opacity','1');if(started===null)started=t;const phase=((t-started)%14000)/14000,travel=Math.min(1,phase/.91),at=travel*total;const show=phase<.91;dot.setAttribute('opacity',show?'1':'0');tail.forEach((e,i)=>{const delta=(12-i)*2.1;const [px,py]=locate(at-delta);e.setAttribute('cx',px);e.setAttribute('cy',py);e.style.visibility=show&&at>delta?'visible':'hidden';});const [px,py]=locate(at);dot.setAttribute('cx',px);dot.setAttribute('cy',py);flash.setAttribute('opacity',String(phase>=.91?Math.max(0,1-(phase-.91)/.065):0));}
 const isWorking=()=>main.dataset.rubyState==='work'||root.dataset.bartV3Executing==='1';
 const syncMotion=()=>{let effectsOn=true;try{effectsOn=localStorage.getItem('bart_effects_enabled')!=='0';}catch{}const work=effectsOn&&isWorking();orbit.style.visibility=work?'visible':'hidden';orbit.querySelectorAll('path,circle').forEach(e=>e.style.animationPlayState=work?'running':'paused');const alive=work&&!document.hidden&&!reduced.matches&&root.isConnected;if(alive&&!raf)raf=requestAnimationFrame(frame);if(!alive){cancelAnimationFrame(raf);raf=0;started=null;cg.setAttribute('opacity','0');}};window.addEventListener('bart-effects-change',syncMotion);
 const motionObserver=new MutationObserver(syncMotion);motionObserver.observe(main,{attributes:true,attributeFilter:['data-ruby-state']});if(main!==root)motionObserver.observe(root,{attributes:true,attributeFilter:['data-bart-v3-executing']});else motionObserver.observe(root,{attributes:true,attributeFilter:['data-ruby-state','data-bart-v3-executing']});
 document.addEventListener('visibilitychange',syncMotion);reduced.addEventListener?.('change',syncMotion);syncMotion();
 return {update(off,work){if(main.dataset.rubyState!==(work?'work':off?'off':'ready'))main.dataset.rubyState=work?'work':off?'off':'ready';},dispose(){disposed=true;cancelAnimationFrame(raf);motionObserver.disconnect();document.removeEventListener('visibilitychange',syncMotion);reduced.removeEventListener?.('change',syncMotion);}};
}

const graphNodes=g=>g?.nodes??g?._nodes??[];
function attach(n){if(n.type!==TYPE&&n.comfyClass!==TYPE)return;const w=n.widgets?.find(x=>x.name==='settings');if(!w||!n.addDOMWidget)return;const hide=()=>{if(!w.hidden)w.hidden=true;if(w.type!=='hidden')w.type='hidden';if(w.computeSize!==hiddenSize)w.computeSize=hiddenSize;};hide();if(n._bartKrea){n._bartKrea();return;}
 n.color='#1b1f2a';n.bgcolor='#12151e';if(/krea image studio/i.test(String(n.title||'')))n.title='BART Image Studio';const root=document.createElement('div');root.style.cssText='width:100%;height:100%;min-width:0;min-height:0;max-height:100%;overflow:auto;overscroll-behavior:contain';const sh=root.attachShadow({mode:'open'});queueMicrotask(()=>{const st=document.createElement("style");st.textContent="input[type=range]{min-height:24px!important;min-width:0;cursor:ew-resize;touch-action:none}input[type=range]::-webkit-slider-thumb{width:22px!important;height:22px!important;cursor:grab}input[type=range]::-moz-range-thumb{width:22px!important;height:22px!important;cursor:grab}input[type=range]::-webkit-slider-runnable-track{min-height:10px;border-radius:6px}";sh.append(st);});queueMicrotask(()=>{const box=sh.querySelector('#preview');if(!box)return;const sync=()=>{const m=[...box.querySelectorAll('video,img')].find(x=>!x.hidden&&getComputedStyle(x).display!=='none'&&(x.videoWidth||x.naturalWidth));if(m){box.style.setProperty('--bart-media-ratio',`${m.videoWidth||m.naturalWidth}/${m.videoHeight||m.naturalHeight}`);}else box.style.removeProperty('--bart-media-ratio');};box.addEventListener('load',sync,true);box.addEventListener('loadedmetadata',sync,true);new MutationObserver(sync).observe(box,{subtree:true,attributes:true,attributeFilter:['hidden','src']});sync();});sh.innerHTML=`<style>
 :host{font:13px system-ui;color:#e0e7fa}*{box-sizing:border-box}[hidden]{display:none!important}main{display:grid;gap:10px;padding:12px;background:#12151e;border:1px solid #343d53;border-radius:12px;min-width:0}header,.row{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}header{font-weight:800;font-size:17px;color:#b9c5ff}header img{width:90px}section,details{background:#191f30;border:1px solid #343d53;border-radius:8px;padding:10px;min-width:0}h3,summary{font-size:13px;font-weight:700;color:#b9c5ff;margin:0}summary{cursor:pointer}small{display:block;color:#a7b3cd;line-height:1.4;overflow-wrap:anywhere}button,input,select,textarea{font:inherit;border:1px solid #46516d;border-radius:5px;background:#111725;color:#e8edff;padding:6px;max-width:100%;min-width:0}button{cursor:pointer;background:#242a3d}button:disabled,fieldset:disabled{opacity:.5}fieldset{border:0;margin:0;padding:0;min-width:0;display:grid;gap:10px}label{display:grid;gap:4px;color:#bac6df;font-size:12px;min-width:0}label.check{display:flex;align-items:center;gap:5px}input[type=checkbox]{accent-color:#818cf8}input[type=file]{display:none}textarea{resize:vertical;min-height:80px;width:100%}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:7px;margin-top:8px}.wide{grid-column:1/-1}.source{font-weight:700;color:#7dd3fc}.preview{background:#080b12;position:relative;aspect-ratio:var(--bart-media-ratio,16/9);height:auto;border-radius:6px;overflow:hidden;margin:8px 0;display:grid;place-items:center}.preview img{position:absolute;width:100%;height:100%;object-fit:contain;inset:0}.preview:fullscreen{height:100%!important;background:#000}.preview #fs{position:absolute;right:6px;top:6px;z-index:3}.preview #empty{color:#8790a3}.preview img[hidden]{display:none}.stage{display:grid;grid-template-columns:repeat(7,minmax(0,1fr));gap:4px}.stage span{border:1px solid #343d53;border-radius:5px;background:#151b27;padding:5px;text-align:center;font-size:11px;color:#8790a3;overflow:hidden}.stage span[data-state=active]{background:var(--c);color:#090c15}.stage span[data-state=done]{color:var(--c);border-color:var(--c)}.stage span[data-state=skipped]{border-style:dashed}.stage span[data-state=error]{color:#f43f5e;border-color:#f43f5e}.lora{display:grid;grid-template-columns:46px 22px minmax(0,2fr) minmax(0,1fr) minmax(0,1fr);gap:4px;align-items:center;margin-top:5px}.lora input,.lora select{width:100%}.lora input[type=checkbox]{width:auto}.lora[data-enabled=false] select,.lora[data-enabled=false] input[type=number]{opacity:.5}.warn{color:#fbbf24}#split{width:100%}#notice{min-height:17px}#filename{width:100%}.ref-thumbs{display:flex;flex-wrap:wrap;gap:6px;margin:4px 0 2px}.ref-thumb{width:54px;height:54px;border-radius:6px;border:1px solid #46516d;background:#0b1423;position:relative;overflow:hidden;flex:0 0 auto}.ref-thumb img{width:100%;height:100%;object-fit:cover;display:block}.ref-thumb span{position:absolute;left:2px;bottom:2px;font-size:9px;font-weight:800;background:#090d16cc;color:#fff;padding:1px 4px;border-radius:4px;line-height:1.2}.lora-thumb{width:44px;height:44px;border-radius:6px;border:1px solid #46516d;background:#101725;display:grid;place-items:center;overflow:hidden;position:relative;color:#8790a3;font-size:10px;font-weight:700}.lora-thumb img{width:100%;height:100%;object-fit:contain;position:absolute;inset:0}.lora[data-enabled=false] .lora-thumb{opacity:.55}.generate-photo{width:100%;border:1px solid transparent;background:linear-gradient(#1b2336,#1b2336) padding-box,linear-gradient(100deg,#38bdf8,#818cf8,#f43f5e) border-box;border-radius:9px;padding:12px 10px;font-size:14px;font-weight:800;letter-spacing:.3px;color:#e8edff;box-shadow:0 0 12px #818cf822}.generate-photo:not(:disabled):hover{background:linear-gradient(#293751,#293751) padding-box,linear-gradient(100deg,#38bdf8,#818cf8,#f43f5e) border-box;box-shadow:0 0 18px #818cf855}.generate-photo small{font-weight:500;letter-spacing:0;margin-top:3px}.generate-photo:disabled{cursor:default}
 </style><main><header style="padding:16px;background:linear-gradient(115deg,#182637,#252641 58%,#342431);border:1px solid #46516d;border-radius:9px"><span style="font-size:24px;font-weight:850">BART IMAGE STUDIO</span><span style="font-size:16px;font-weight:900;font-style:italic;color:#c5ceff">𝘽𝘼𝙍𝙏</span></header><section><div class="row"><h3>Picture 1</h3><span class="source" id="source"></span></div><div class="preview" id="preview"><span id="empty">Náhled fotografie</span><img id="after" hidden><img id="before" hidden><button id="fs" title="Celá obrazovka / návrat">⛶</button></div><div class="row"><small id="dims">— × —</small><button id="use-result" disabled>Použít vytvořený obrázek</button></div><label id="compare" hidden>Porovnání před / po Hires<input id="split" type="range" min="0" max="100" value="50"></label><div class="grid"><label class="wide">Fotografie z disku<select id="files"></select></label><div class="row wide"><button id="upload">Načíst obrázek z disku</button><button id="clear">Bez fotky (Text-to-Image)</button><button id="reload" title="Obnovit seznamy modelů a souborů">Obnovit seznamy</button><input id="upload-file" type="file" accept="image/*"></div></div><small id="catalog-status" role="status">Načítám seznamy ComfyUI…</small><label>Režim fotografie<select id="image-mode"><option value="disk">Použít přímo z disku</option><option value="img">Image-to-Image / MiniMax H3 REF2VA Reference</option></select></label><small id="ref-studio-status" role="status"></small><div id="ref-thumbs" class="ref-thumbs" hidden></div><button id="generate-photo" class="generate-photo">✦ VYGENEROVAT FOTOGRAFII<small>Krea / MiniMax H3 / MOSS Image</small></button><small id="notice" role="status"></small></section><div class="stage" id="stages"></div><section id="live-image-panel" hidden><h3>Živý náhled generování</h3><div class="preview" id="live-image-box"><span id="live-image-status">Čekám na náhled sampleru…</span><img id="live-image" hidden></div></section><fieldset id="generation"><details open><summary>Model management</summary><div class="row" style="margin-bottom:6px"><small style="color:#9aa7bc">Po stažení nových modelů klikni Obnovit</small><button id="reload-models" type="button" title="Obnovit seznamy UNET, CLIP, VAE a Upscaler modelů">⟳ Obnovit modely</button></div><div class="grid" id="models"></div></details><details><summary>LoRA management · 10 slotů</summary><small>Aktivní moduly se aplikují v pořadí 1–10. Síla modelu / CLIP.</small><div id="loras"></div></details><details open><summary>Prompt</summary><label>Popis fotografie<textarea id="prompt"></textarea></label><label class="check"><input id="translate" type="checkbox"> Přeložit CZ → EN (Google Translate)</label></details><details><summary>Sampling a rozlišení</summary><div class="grid" id="sampling"></div><small>Režim mění seed pro další generování po zařazení do fronty. Při načtení z disku se seed nemění.</small><button id="new-seed">Nový seed</button></details><details><summary>Upscaler</summary><label class="check"><input id="upscaler_enabled" type="checkbox"> Upscaler zapnutý</label><fieldset id="upscaler-fields"><div class="grid" id="upscaler-grid"></div></fieldset></details><details><summary>Hires &amp; detail</summary><label class="check"><input id="hires" type="checkbox"> Hires zapnuto</label><fieldset id="hires-fields"><div class="grid" id="hires-grid"></div></fieldset></details><details><summary>Uložení a paměť</summary><div class="grid" id="saving"></div></details></fieldset><section id="stage-previews" hidden><div class="grid"><div><h3>Upscaler Preview</h3><img id="up-preview" style="width:100%;object-fit:contain;border-radius:6px" alt="Upscaler"></div><div><h3>Hires Fix Preview</h3><img id="hi-preview" style="width:100%;object-fit:contain;border-radius:6px" alt="Hires Fix"></div></div></section><footer style="display:flex;justify-content:flex-end;border-top:1px solid #353d50;padding-top:8px"><img alt="BART" style="width:110px;height:36px;object-fit:contain"></footer></main>`;
 // Keep text editing inside the Shadow DOM; ComfyUI's canvas shortcuts must not consume Space or Ctrl+V.
 for(const event of ['keydown','keyup','keypress','beforeinput','input','paste','copy','cut','compositionstart','compositionend']){
   sh.addEventListener(event,ev=>{const target=ev.composedPath()[0];if(target?.matches?.('textarea,input,select,[contenteditable="true"]')||target?.isContentEditable)ev.stopPropagation();});
 }
 // Shadow DOM retargets the keyboard event to a DIV outside the editor.
 // Intercept plain Space before document/canvas capture handlers can cancel it.
 const spaceGuard=ev=>{const target=ev.composedPath()[0];if(!sh.contains(target)||!target?.matches?.('textarea,input:not([type]),input[type=text],input[type=search]')||target.disabled||target.readOnly||ev.isComposing||ev.code!=='Space'||ev.ctrlKey||ev.altKey||ev.metaKey)return;ev.stopImmediatePropagation();if(ev.type==='keydown'&&ev.defaultPrevented){const a=target.selectionStart,b=target.selectionEnd;if(a!==null&&b!==null){target.setRangeText(' ',a,b,'end');target.dispatchEvent(new Event('input',{bubbles:true,composed:true}));}}};
 window.addEventListener('keydown',spaceGuard,true);window.addEventListener('keyup',spaceGuard,true);
 const $=id=>sh.getElementById(id);const bypass=()=>!!d.file&&!d.image_to_image;function readReferenceStudioFiles(){try{const nodes=graphNodes(n.graph??app?.graph);const refNode=nodes.find(x=>x&&(x.type==='BartH3ReferenceStudio'||x.comfyClass==='BartH3ReferenceStudio'));if(!refNode)return [];const rw=refNode.widgets?.find(x=>x.name==='settings');if(!rw?.value)return [];const rd=JSON.parse(rw.value);if(rd?.targets&&rd.targets.image===false)return [];return [2,3,4].map(i=>rd?.pictures?.[String(i)]).filter(p=>p&&p.enabled&&p.file).map(p=>String(p.file));}catch{return [];}}sh.querySelector('footer img').src=BART_LOGO_URL;let rubin=null;let d=parse(w.value),last=w.value,disposed=false,catalog={},picFiles=[],result=null,displayed='',graphIds={},running=null,solo=null,thumbVersion=0,catalogRequest=0;const fields=[],loraRows=[];const stages=['Model','LoRA','Reference','Prompt','Sample','Hires','Save'];const colors=Array(7).fill('#ff829a');for(let i=0;i<7;i++){const e=document.createElement('span');e.style.setProperty('--c',colors[i]);e.dataset.state='idle';e.textContent=stages[i];$('stages').append(e);}
 const state=(i,s)=>{const e=$('stages').children[i];if(!e)return;e.dataset.state=s;e.textContent=stages[i]+({active:' •',done:' ✓',skipped:' —',error:' ×',idle:''}[s]??'');};
 function save(){w.value=JSON.stringify(d);last=w.value;w.callback?.(w.value,app.canvas,n);n.graph?.change?.();n.setDirtyCanvas?.(true,true);refresh();}
 // Keep the submitted seed in the queued prompt. Advance only the next-run value.
 function advanceSeeds(submitted){
   if(disposed||!submitted||(submitted.file&&!submitted.image_to_image))return;
   if(w.value!==last){d=parse(w.value);last=w.value;}
   if(bypass())return;
   let changed=false;
   for(const k of ['seed','hires_seed']){
     if(k==='hires_seed'&&(!submitted.hires||!d.hires))continue;
     const m=k+'_mode';
     if(d[k]!==submitted[k]||d[m]!==submitted[m])continue;
     const next=nextSeed(submitted[k],submitted[m]);
     if(next!==d[k]){d[k]=next;changed=true;}
   }
   if(changed)save();
 }
 let queuedSettings=null;
 const oldBeforeQueued=w.beforeQueued,oldAfterQueued=w.afterQueued;
 w.beforeQueued=function(context){const wantRefs=(d.engine==='minimax'&&!bypass())||(d.image_to_image&&d.engine==='minimax');const rf=wantRefs?readReferenceStudioFiles():[];if(JSON.stringify(d.reference_files)!==JSON.stringify(rf)){d.reference_files=rf;w.value=JSON.stringify(d);last=w.value;}const out=oldBeforeQueued?.apply(this,arguments);queuedSettings=context?.isPartialExecution||n.mode===2||n.mode===4?null:parse(w.value);return out;};
 w.afterQueued=function(context){const out=oldAfterQueued?.apply(this,arguments);const snapshot=queuedSettings;queuedSettings=null;if(!context?.isPartialExecution)advanceSeeds(snapshot);return out;};
 function notice(text,err=false){$('notice').textContent=text;$('notice').className=err?'warn':'';}
 function options(e,list,v,blank=false,labels=null){const vals=[...new Set([...(blank?['']:[]),...(list??[]),...(v!==''&&v!=null?[v]:[])])].map(String),sig=JSON.stringify(vals);if(e.dataset.sig!==sig){e.replaceChildren(...vals.map(x=>{const o=document.createElement('option');o.value=x;o.textContent=labels?.[x]??(x||'— nevybráno —');return o;}));e.dataset.sig=sig;}e.value=String(v??'');}
 function add(parent,k,label,kind,config={}){const l=document.createElement('label');l.textContent=label;let e=document.createElement(kind==='select'?'select':'input');if(kind!=='select')e.type=kind;if(config.wide)l.classList.add('wide');if(kind==='checkbox')l.classList.add('check');for(const key of ['min','max','step'])if(config[key]!=null)e[key]=config[key];l.append(e);$(parent).append(l);e.dataset.key=k;fields.push({k,e,kind,config});e.onchange=()=>{let v=kind==='checkbox'?e.checked:kind==='number'?Number(e.value):e.value;if(kind==='number'&&(!Number.isFinite(v)||v<Number(e.min)||v>Number(e.max)||((k==='seed'||k==='hires_seed')&&!Number.isSafeInteger(v)))){e.value=d[k];refresh();return;}d[k]=v;save();};}
 const engineBar=document.createElement('div');engineBar.className='row';engineBar.style.cssText='padding:8px;border:1px solid #46516d;border-radius:8px';
 const engineLabel=document.createElement('span');engineLabel.textContent='IMAGE ENGINE';engineBar.append(engineLabel);
 const engineSelect=document.createElement('select');for(const [value,label] of [['krea','KREA'],['minimax','MINIMAX H3 IMAGE'],['moss','MOSS IMAGE']]){const o=document.createElement('option');o.value=value;o.textContent=label;engineSelect.append(o);}engineBar.append(engineSelect);sh.querySelector('main').insertBefore(engineBar,$('stages'));
 const profileKeys=['unet','dtype','clip','clip_type','vae','width','height','seed','seed_mode','sampler','scheduler','steps','cfg','denoise','loras','upscaler_enabled','upscaler_method','upscaler_scale','hires','upscale','hires_width','hires_height','hires_seed','hires_seed_mode','hires_sampler','hires_scheduler','hires_steps','hires_denoise'];
 const miniDefaults=()=>({...defaults(),unet:'minimax_h3_image_pruned_int8_convrot.safetensors',clip:'qwen3vl_32b_minimax_h3_int8_convrot.safetensors',clip_type:'minimax',vae:'minimax_h3_image_vae_fp16.safetensors',steps:6,sampler:'euler',scheduler:'simple',denoise:1,hires:false,loras:defaults().loras.map(x=>({...x,enabled:false}))});
 const mossDefaults=()=>({...defaults(),unet:'',dtype:'default',clip:'',clip_type:'',vae:'',width:1280,height:768,steps:25,cfg:2.5,sampler:'er_sde',scheduler:'simple',denoise:1.0,hires:false,upscaler_enabled:false,upscale:'',hires_width:1920,hires_height:1080,hires_sampler:'er_sde',hires_scheduler:'simple',hires_steps:6,hires_denoise:0.30,loras:defaults().loras.map(x=>({...x,enabled:false}))});
 engineSelect.onchange=()=>{if(solo||running){engineSelect.value=d.engine;return;}const target=engineSelect.value;if(target===d.engine)return;d.engine_profiles??={};d.engine_profiles[d.engine]=Object.fromEntries(profileKeys.map(k=>[k,JSON.parse(JSON.stringify(d[k]??null))]));const profile=d.engine_profiles[target]??(target==='minimax'?miniDefaults():target==='moss'?mossDefaults():defaults());for(const k of profileKeys)if(profile[k]!==undefined)d[k]=profile[k];d.engine=target;if(target==='minimax'){d.clip_type='minimax';d.hires=false;}save();};
 const sel=(p,k,label,list,wide=false)=>add(p,k,label,'select',{list,wide});const num=(p,k,label,min,max,step)=>add(p,k,label,'number',{min,max,step});
 function filteredUnets(){
  const all=catalog.UNETLoader?.unet_name;
  if(!Array.isArray(all))return all;
  const archMap=catalog._unet_arch||{};
  const isH3Image=name=>{
    const a=archMap[name];
    if(a==='h3_image')return true;
    if(a==='h3_av'||a==='other')return false;
    const s=String(name||'');
    return /minimax.*image|h3.*image|ph3.*image/i.test(s)&&!/ref2va|fl2va|10eros/i.test(s);
  };
  const isAnyH3=name=>{
    const a=archMap[name];
    if(a==='h3_av'||a==='h3_image')return true;
    if(a==='other')return false;
    return /minimax|ref2va|fl2va|10eros|[-_ .]h3[-_ .]|h3_image|h3_av|ph3/i.test(String(name||''));
  };
  const isMoss=name=>{const s=String(name||'');return /moss/i.test(s)&&!/krea/i.test(s);};
  if(d.engine==='minimax'){
    const imgs=all.filter(isH3Image);
    return imgs;
  }
  if(d.engine==='moss'){
    return all.filter(isMoss);
  }
  const krea=all.filter(x=>!isAnyH3(x)&&!isMoss(x));
  return krea;
 }
 sel('models','unet','UNET',filteredUnets,true);
 const modelSelect=fields.find(f=>f.k==='unet').e,modelRow=document.createElement('div');modelRow.className='krea-model-preview-row';const modelThumb=document.createElement('div');modelThumb.className='krea-model-thumb';modelThumb.setAttribute('role','img');modelThumb.setAttribute('aria-label','Náhled vybraného modelu');const modelFallback=document.createElement('span');modelFallback.textContent='MODEL';modelThumb.append(modelFallback);modelSelect.before(modelRow);modelRow.append(modelThumb,modelSelect);
 const kreaGalleryWrap=document.createElement('div');kreaGalleryWrap.className='krea-gallery-wrap';
 const kreaGalleryHead=document.createElement('div');kreaGalleryHead.className='krea-gallery-head';
 const kreaGalleryTitle=document.createElement('span');kreaGalleryTitle.textContent='VIZUÁLNÍ VÝBĚR MODELU';
 const kreaGalleryCount=document.createElement('span');
 kreaGalleryHead.append(kreaGalleryTitle,kreaGalleryCount);
 const kreaGallery=document.createElement('div');kreaGallery.className='krea-gallery';
 kreaGalleryWrap.append(kreaGalleryHead,kreaGallery);
 modelRow.after(kreaGalleryWrap);
 let kreaGallerySig='';
 function paintKreaModelGallery(){
  const list=filteredUnets()||[];
  const active=String(d.unet||'');
  const locked=!!(solo||running);
  const eng=d.engine==='minimax'?'MINIMAX H3 IMAGE':d.engine==='moss'?'MOSS IMAGE':'KREA';
  kreaGalleryTitle.textContent='VIZUÁLNÍ VÝBĚR MODELU · '+eng;
  kreaGalleryCount.textContent=list.length+' modelů';
  const sig=JSON.stringify([thumbVersion,d.engine,locked,active,list]);
  if(kreaGallerySig===sig)return;
  kreaGallerySig=sig;
  kreaGallery.replaceChildren();
  if(!list.length){
    const empty=document.createElement('small');empty.style.color='#9aa7bc';
    empty.textContent=d.engine==='minimax'?'Nenalezen žádný MiniMax H3 Image model.':d.engine==='moss'?'Zatím není stažený žádný MOSS model. Stáhni ho do diffusion_models a klikni Obnovit modely.':'Nenalezen žádný Krea model.';
    kreaGallery.append(empty);return;
  }
  for(const name of list){
    const btn=document.createElement('button');btn.type='button';btn.className='kmg-card';
    btn.dataset.selected=String(name===active);
    btn.disabled=locked;
    btn.title=name;
    const th=document.createElement('div');th.className='kmg-thumb';
    const ph=document.createElement('span');ph.textContent=d.engine==='minimax'?'H3 IMG':d.engine==='moss'?'MOSS':'KREA';th.append(ph);
    const img=document.createElement('img');img.alt=name;
    img.onload=()=>{img.dataset.loaded='1';ph.style.visibility='hidden';};
    img.onerror=()=>{img.remove();};
    img.src=api.apiURL('/bart/v31/model-thumbnail?'+new URLSearchParams({kind:'model',name,v:String(thumbVersion)}));
    th.append(img);
    const nm=document.createElement('div');nm.className='kmg-name';
    nm.textContent=String(name).replace(/^.*[\\/]/,'').replace(/\.(safetensors|ckpt|pt|gguf)$/i,'');
    btn.append(th,nm);
    btn.onclick=()=>{
      if(solo||running)return;
      d.unet=name;
      modelSelect.value=name;
      save();
    };
    kreaGallery.append(btn);
  }
 }
 function refreshModelThumbnail(){paintKreaModelGallery();const name=String(d.unet||''),key=JSON.stringify([name,thumbVersion]);if(modelThumb.dataset.key===key)return;modelThumb.dataset.key=key;modelThumb.querySelector('img')?.remove();modelThumb.title=name?name+' — lokální náhled není k dispozici':'Není vybrán model';if(!name)return;const img=document.createElement('img');img.hidden=true;img.alt='';modelThumb.append(img);img.onload=()=>{if(modelThumb.dataset.key!==key||!img.isConnected)return;img.hidden=false;modelThumb.title=name;};img.onerror=()=>{if(modelThumb.dataset.key===key)img.hidden=true;};img.src=api.apiURL('/bart/v31/model-thumbnail?'+new URLSearchParams({kind:'model',name,v:String(thumbVersion)}));}
sel('models','dtype','Weight dtype',()=>catalog.UNETLoader?.weight_dtype??['default']);sel('models','clip_type','Architektura CLIP',()=>catalog.CLIPLoader?.type??['krea2']);sel('models','clip','CLIP',()=>catalog.CLIPLoader?.clip_name,true);sel('models','vae','VAE',()=>catalog.VAELoader?.vae_name,true);
 for(let i=0;i<10;i++){const r=document.createElement('div');r.className='lora';r.innerHTML='<div class="lora-thumb" title="Lokální náhled LoRA"><span>LoRA</span><img hidden alt=""></div><input type="checkbox"><select></select><input type="number" min="-10" max="10" step="0.05" title="Síla modelu"><input type="number" min="-10" max="10" step="0.05" title="Síla CLIP">';const [thumb,on,name,model,clip]=r.children;on.title='LoRA '+(i+1);name.title='LoRA '+(i+1)+' — soubor';$('loras').append(r);for(const [e,key] of [[on,'enabled'],[name,'name'],[model,'model'],[clip,'clip']])e.onchange=()=>{const v=e.type==='checkbox'?e.checked:e.type==='number'?Number(e.value):e.value;if(e.type==='number'&&(!Number.isFinite(v)||Math.abs(v)>10)){refresh();return;}d.loras[i][key]=v;save();};loraRows.push({r,thumb,on,name,model,clip});}
 num('sampling','width','Šířka',16,8192,8);num('sampling','height','Výška',16,8192,8);sel('sampling','sampler','Sampler',()=>catalog.KSamplerSelect?.sampler_name);sel('sampling','scheduler','Scheduler',()=>catalog.BasicScheduler?.scheduler);num('sampling','steps','Steps',1,1000,1);num('sampling','cfg','CFG',0,100,.1);num('sampling','denoise','Denoise',0,1,.01);num('sampling','seed','Seed',0,SEED_MAX,1);add('sampling','seed_mode','Režim seedu','select',{list:()=>SEED_MODES,labels:SEED_LABELS});
 sel('upscaler-grid','upscale','Upscale model',()=>catalog.UpscaleModelLoader?.model_name,true);sel('upscaler-grid','upscaler_method','Metoda',()=>['lanczos','bicubic','bilinear','area','nearest-exact']);num('upscaler-grid','upscaler_scale','Měřítko',0.25,8,0.25);sel('hires-grid','upscale','Upscale model',()=>catalog.UpscaleModelLoader?.model_name,true);num('hires-grid','hires_width','Šířka',16,8192,8);num('hires-grid','hires_height','Výška',16,8192,8);sel('hires-grid','hires_sampler','Sampler',()=>catalog.KSamplerSelect?.sampler_name);sel('hires-grid','hires_scheduler','Scheduler',()=>catalog.BasicScheduler?.scheduler);num('hires-grid','hires_steps','Steps',1,1000,1);num('hires-grid','hires_denoise','Denoise',0,1,.01);num('hires-grid','hires_seed','Hires seed',0,SEED_MAX,1);add('hires-grid','hires_seed_mode','Režim Hires seedu','select',{list:()=>SEED_MODES,labels:SEED_LABELS});
 add('saving','save','Uložit PNG','checkbox');add('saving','cleanup','Uvolnit modely / cache','checkbox');add('saving','prefix','Prefix souboru','text',{wide:true});
 n.properties??={};
{const a=fields.find(f=>f.k==='width').e,b=fields.find(f=>f.k==='height').e;const commit=(x,y)=>{if(a.disabled||b.disabled)return false;d.width=x;d.height=y;a.value=x;b.value=y;save();return true;};const change=resolutionControls($('sampling'),a,b,()=>[Number(d.width),Number(d.height)],commit,()=>false,n.properties,'bart_ratio_width');for(const [e,i] of [[a,0],[b,1]]){const old=e.onchange;e.onchange=()=>{const v=Number(e.value);if(!Number.isFinite(v)||v<Number(e.min)||v>Number(e.max)){old();return;}if(!change(i,v))old();else{a.value=d.width;b.value=d.height;}};}}
{const a=fields.find(f=>f.k==='hires_width').e,b=fields.find(f=>f.k==='hires_height').e;const commit=(x,y)=>{if(a.disabled||b.disabled)return false;d.hires_width=x;d.hires_height=y;a.value=x;b.value=y;save();return true;};const change=resolutionControls($('hires-grid'),a,b,()=>[Number(d.hires_width),Number(d.hires_height)],commit,()=>false,n.properties,'bart_ratio_hires_width');for(const [e,i] of [[a,0],[b,1]]){const old=e.onchange;e.onchange=()=>{const v=Number(e.value);if(!Number.isFinite(v)||v<Number(e.min)||v>Number(e.max)){old();return;}if(!change(i,v))old();else{a.value=d.hires_width;b.value=d.hires_height;}};}}
function previewKey(){return 'bart.krea.previews.v1:'+String(n.id)+':'+String(d.prefix);}
 function rememberResult(){try{if(result?.before?.length&&result?.after?.length)localStorage.setItem(previewKey(),JSON.stringify({before:result.before,after:result.after}));}catch{}}
 try{const saved=JSON.parse(localStorage.getItem(previewKey())||'null');if(saved?.before?.length&&saved?.after?.length)result=saved;}catch{}
 function mediaURL(desc){return api.apiURL('/view?'+new URLSearchParams({filename:desc.filename,subfolder:desc.subfolder??'',type:desc.type??'input'}));}function fileURL(file){const parts=file.split('/');return mediaURL({filename:parts.pop(),subfolder:parts.join('/'),type:'input'});}
 function show(before,after,key){if(displayed===key)return;displayed=key;const a=$('after'),b=$('before');for(const [el,src] of [[a,after],[b,before]]){el.hidden=!src;if(src)el.src=src;else el.removeAttribute('src');}b.style.clipPath=`inset(0 ${100-Number($('split').value)}% 0 0)`;$('compare').hidden=!before||!after||before===after;$('empty').hidden=!!after;a.onload=()=>{$('dims').textContent=a.naturalWidth+' × '+a.naturalHeight;};a.onerror=()=>{a.hidden=true;$('empty').hidden=false;notice('Náhled souboru nedostupný.',true);};}
 if(d.upscaler_enabled===undefined)d.upscaler_enabled=false;if(!d.upscaler_method)d.upscaler_method='lanczos';if(d.upscaler_scale===undefined)d.upscaler_scale=2.0;$('upscaler_enabled').onchange=()=>{d.upscaler_enabled=$('upscaler_enabled').checked;save();};function refresh(forceCatalog=false){if(disposed)return;const mini=d.engine==='minimax',moss=d.engine==='moss';engineSelect.value=d.engine;engineSelect.disabled=!!solo||!!running;for(const {k,e} of fields)e.disabled=mini&&k==='clip_type';fields.find(f=>f.k==='cfg').e.closest('label').hidden=!(mini||moss);$('loras').closest('details').hidden=mini;$('hires').closest('details').hidden=mini;refreshModelThumbnail();rubin?.update(!!d.file,!!solo||!!running);const pair=result?.before?.[0]&&result?.after?.[0]&&!d.file&&d.hires;$('stage-previews').hidden=!pair;if(pair){for(const [id,desc] of [['up-preview',result.before[0]],['hi-preview',result.after[0]]]){const el=$(id),url=mediaURL(desc);if(el.getAttribute('src')!==url)el.src=url;}}const disk=bypass();const refFiles=readReferenceStudioFiles();$('image-mode').value=d.image_to_image?'img':'disk';$('image-mode').disabled=!!solo||!!running;const refEl=$('ref-studio-status');if(refEl){refEl.textContent=!mini?(d.image_to_image?'Krea Image-to-Image (pouze 1 fotka z disku; Reference Studio jen pro MiniMax H3)':''):(refFiles.length?`MiniMax H3 Image Reference: ${refFiles.length} z Reference Studia (${refFiles.map(f=>f.split('/').pop()).join(', ')})`:(d.image_to_image?'MiniMax H3 REF2VA: použije se Picture 1 z disku':'Ref. pro Image: vypnuto nebo bez aktivních fotek'));}const thumbBox=$('ref-thumbs');if(thumbBox){const items=[];if(d.file)items.push(['P1',d.file]);if(mini)refFiles.forEach((f,idx)=>items.push(['P'+(idx+2),f]));const tsig=JSON.stringify(items);thumbBox.hidden=!items.length;if(thumbBox.dataset.sig!==tsig){thumbBox.dataset.sig=tsig;thumbBox.replaceChildren(...items.map(([lbl,file])=>{const box=document.createElement('div');box.className='ref-thumb';box.title=lbl+': '+file;const im=document.createElement('img');im.src=fileURL(file);im.alt=lbl;const tag=document.createElement('span');tag.textContent=lbl;box.append(im,tag);return box;}));}}const generated=disk&&d.reference_origin==='generated';setBartText($('source'),generated?'IMAGE STUDIO · Použití vytvořeného obrázku':disk?'DISK · generování přeskočeno':(mini?'MINIMAX H3 · vytvoření fotografie':moss?'MOSS · vytvoření fotografie':'KREA · vytvoření fotografie'));for(const [id,selected] of [['clear',!disk],['upload',disk&&!generated],['use-result',generated]])$(id).setAttribute('aria-pressed',String(selected));$('generation').disabled=disk;$('upscaler_enabled').checked=!!d.upscaler_enabled;$('upscaler_enabled').disabled=false;$('upscaler-fields').disabled=!d.upscaler_enabled;$('hires-fields').disabled=!d.hires;$('clear').disabled=!!solo||!!running||!d.file;$('generate-photo').disabled=disk||!!solo||!String(sh.activeElement===$('prompt')?$('prompt').value:d.prompt).trim();options($('files'),picFiles,d.file,true);$('use-result').disabled=!!solo||!!running||generated||!result?.after?.[0]||result.after[0].type!=='output';$('upload').disabled=!!solo||!!running;if(disk)show(null,fileURL(d.file),'disk:'+d.file);else if(result?.after?.[0])show(result.before?.[0]?mediaURL(result.before[0]):null,mediaURL(result.after[0]),'result:'+JSON.stringify(result.after[0]));else{show(null,null,'empty');setBartText($('dims'),d.hires?`${d.hires_width} × ${d.hires_height} (plán)`:`${d.width} × ${d.height} (plán)`);}
 for(const {k,e,kind,config} of fields){if(sh.activeElement===e&&!(forceCatalog&&kind==='select'))continue;if(kind==='select'){const allowBlank=(d.engine==='moss'&&['unet','clip','clip_type','vae','upscale'].includes(k))||d[k]==='';options(e,config.list?.(),d[k],allowBlank,config.labels);}else if(kind==='checkbox')e.checked=!!d[k];else e.value=d[k];}for(let i=0;i<10;i++){const {r,thumb,on,name,model,clip}=loraRows[i],x=d.loras[i];const key=JSON.stringify([x.name,thumbVersion]);if(thumb.dataset.key!==key){thumb.dataset.key=key;const img=thumb.querySelector('img');img.hidden=true;img.onload=()=>{if(thumb.dataset.key===key)img.hidden=false;};img.onerror=()=>{if(thumb.dataset.key===key)img.hidden=true;};if(x.name)img.src=api.apiURL('/bart/krea/lora-thumbnail?'+new URLSearchParams({name:x.name,v:String(thumbVersion)}));else img.removeAttribute('src');}r.dataset.enabled=String(!!x.enabled);on.checked=!!x.enabled;options(name,catalog.LoraLoader?.lora_name,x.name,true);for(const [e,k] of [[model,'model'],[clip,'clip']])if(sh.activeElement!==e)e.value=x[k];}if(sh.activeElement!==$('prompt'))$('prompt').value=d.prompt;$('translate').checked=!!d.translate;$('hires').checked=!!d.hires;if(disk&&!running)for(let i=0;i<7;i++)state(i,'skipped');}
 $('image-mode').onchange=()=>{d.image_to_image=$('image-mode').value==='img';d.reference_files=(d.image_to_image&&d.engine==='minimax')?readReferenceStudioFiles():[];if(d.image_to_image&&d.denoise===1)d.denoise=.75;save();};$('files').onchange=()=>{d.file=$('files').value;d.reference_origin=d.file?'disk':'';notice('');save();};$('clear').onclick=()=>{d.file='';d.image_to_image=false;d.reference_origin='';for(let i=0;i<7;i++)state(i,'idle');notice('Krea se spustí při dalším generování.');save();};$('upload').onclick=()=>$('upload-file').click();$('upload-file').onchange=async()=>{const f=$('upload-file').files?.[0];if(!f)return;const fd=new FormData();fd.append('image',f);fd.append('type','input');fd.append('subfolder','bart_krea');try{notice('Nahrávám…');const r=await api.fetchApi('/upload/image',{method:'POST',body:fd});if(!r.ok)throw Error('HTTP '+r.status);const x=await r.json();if(!x.name)throw Error('Chybí název');d.file=[x.subfolder,x.name].filter(Boolean).join('/');d.reference_origin='disk';save();notice('Fotografie načtena. Pro generování vyber Krea Image-to-Image.');await reload();}catch(e){notice('Nahrání selhalo: '+e.message,true);}finally{$('upload-file').value='';}};
 // Copy an output PNG into input explicitly, using standard upload; never change source on its own.
 $('use-result').onclick=async()=>{const x=result?.after?.[0];if(!x||x.type!=='output')return;try{const r=await fetch(mediaURL(x));if(!r.ok)throw Error('HTTP '+r.status);const fd=new FormData();fd.append('image',await r.blob(),x.filename);fd.append('type','input');fd.append('subfolder','bart_krea');const u=await api.fetchApi('/upload/image',{method:'POST',body:fd});if(!u.ok)throw Error('HTTP '+u.status);const f=await u.json();if(!f.name)throw Error('Chybí název');d.file=[f.subfolder,f.name].filter(Boolean).join('/');d.reference_origin='generated';d.image_to_image=false;save();notice('Výsledek uložen jako hlavní reference.');await reload();}catch(e){notice('Převzetí výsledku selhalo: '+e.message,true);}};
 for(const k of ['translate','hires'])$(k).onchange=()=>{d[k]=$(k).checked;save();};$('prompt').oninput=()=>{d.prompt=$('prompt').value;save();};$('prompt').onchange=()=>{if(d.prompt!==$('prompt').value){d.prompt=$('prompt').value;save();}};$('new-seed').onclick=()=>{d.seed=randomSeed(d.seed);save();};$('split').oninput=()=>{$('before').style.clipPath=`inset(0 ${100-Number($('split').value)}% 0 0)`;};$('fs').onclick=async()=>{try{if(document.fullscreenElement||sh.fullscreenElement)await document.exitFullscreen();else await $('preview').requestFullscreen();}catch(e){notice('Celá obrazovka není dostupná.',true);}};
 root.addEventListener('pointerdown',e=>{if(e.composedPath()[0]?.tagName==='SELECT')void reload();});
 addNumericControls(sh);
async function reload(){
   const request=++catalogRequest;const status=$('catalog-status');status.textContent='Načítám seznamy ComfyUI…';status.className='';
   const specs=Object.keys(CATALOG_FIELDS), fresh={};
   const read=async path=>{const r=await api.fetchApi(path);if(!r.ok)throw Error('HTTP '+r.status);return r.json();};
   const pictures=read('/bart/reference-files').then(x=>{if(request===catalogRequest&&!disposed&&Array.isArray(x.picture))picFiles=x.picture;}).catch(()=>{});
   await Promise.all(specs.map(async kind=>{try{fresh[kind]=objectCatalog(await read('/object_info/'+kind),kind);}catch{fresh[kind]={};}}));
   let kreaBackup=null;
   try{kreaBackup=await read('/bart/krea/catalog');}catch(e){console.warn('[BART Krea] catalog fallback:',e);}
   if(kreaBackup){
     for(const kind of specs)for(const key of CATALOG_FIELDS[kind]){const v=kreaBackup?.[kind]?.[key];if(fresh[kind][key]===undefined&&Array.isArray(v))fresh[kind][key]=v.filter(x=>typeof x==='string');}
   }
   await pictures;if(disposed||request!==catalogRequest)return;
   // Preserve the saved choice and any last known list when a request fails; report incomplete data.
   if(kreaBackup&&kreaBackup.unet_arch&&typeof kreaBackup.unet_arch==='object')catalog._unet_arch=kreaBackup.unet_arch;
   const missing=[];for(const kind of specs){catalog[kind]??={};for(const key of CATALOG_FIELDS[kind]){if(fresh[kind][key]===undefined)missing.push(kind+'.'+key);else catalog[kind][key]=fresh[kind][key];}}
   const counts=[catalog.KSamplerSelect?.sampler_name?.length,catalog.BasicScheduler?.scheduler?.length,catalog.UpscaleModelLoader?.model_name?.length];
   status.textContent='Sampler / Scheduler / Upscale: '+counts.map(x=>x??'—').join(' / ')+(missing.length?' · Některé seznamy nedostupné. Použij Obnovit seznamy.':counts[2]===0?' · Žádný upscale model nalezen.':'');
   status.className=missing.length||counts.some(x=>!x)?'warn':'';status.title=missing.join(', ');refresh(true);
 } const doReload=()=>{thumbVersion++;kreaGallerySig='';return reload();};$('reload').onclick=doReload;if($('reload-models'))$('reload-models').onclick=doReload;
 // The regular workflow is neither serialized nor queued by this button.
 function setKreaActivity(active){window.dispatchEvent(new CustomEvent('bart:studio-activity',{detail:{nodeId:n.id,active}}));}
 function finishSolo(job,message,error=false){if(solo!==job)return;setKreaActivity(false);solo=null;running=null;notice(message,error);refresh();}
 async function monitorSolo(job){
   while(!disposed&&solo===job){
     try{
       const response=await api.fetchApi('/history/'+encodeURIComponent(job.promptId));
       if(response.ok){const all=await response.json(),entry=all[job.promptId];if(entry){
         const status=entry.status??{}, failed=status.status_str==='error'||(status.messages??[]).some(x=>['execution_error','execution_interrupted'].includes(x?.[0]));
         if(failed){const detail=(status.messages??[]).find(x=>x?.[0]==='execution_error')?.[1];finishSolo(job,'Generování selhalo: '+(detail?.exception_message??'viz fronta ComfyUI'),true);return;}
         if(status.completed||status.status_str==='success'||entry.outputs?.[job.outputId]?.images){
           if(!job.received){const finalEntry=Object.entries(entry.outputs??{}).find(([id,value])=>id.startsWith(job.rootId+'.')&&id.endsWith('.finish')&&value?.images?.length);const after=finalEntry?.[1]?.images??entry.outputs?.[job.outputId]?.images;if(after?.length){result={after,before:finalEntry?.[1]?.bart_before??[]};displayed='';rememberResult();}}
           if(!bypass()){const hasRef=!!job.settings.image_to_image&&(!!job.settings.file||!!job.settings.reference_files?.length);for(let i=0;i<7;i++)state(i,i===1&&!job.settings.loras.some(l=>l.enabled)||i===2&&!hasRef||i===5&&!job.settings.hires?'skipped':'done');}
           finishSolo(job,'Fotografie hotová. MiniMax H3 nebyl součástí úlohy.');return;
         }
       }}
     }catch{} // A disconnected browser can resume polling without submitting the job again.
     await new Promise(resolve=>setTimeout(resolve,1500));
   }
 }
 $('generate-photo').onclick=async()=>{
   if(solo||bypass())return;
   // Commit the current text even if its change event has not fired yet.
   d.prompt=$('prompt').value;if(!String(d.prompt).trim()){notice('Zadej prompt fotografie.',true);return;}d.reference_files=(d.engine==='minimax')?readReferenceStudioFiles():[];save();
   const uid=globalThis.crypto?.randomUUID?.()??(Date.now().toString(36)+'-'+Math.random().toString(36).slice(2));
   const job={rootId:'bart-krea-'+String(n.id)+'-'+uid,outputId:'bart-krea-preview-'+uid,settings:JSON.parse(JSON.stringify(d)),promptId:null,received:false};
   solo=job;result=null;try{localStorage.removeItem(previewKey());}catch{}displayed='';running=null;for(let i=0;i<7;i++)state(i,'idle');notice('Zařazuji samostatnou fotografii do fronty…');refresh();
   try{
     const prompt={[job.rootId]:{class_type:TYPE,inputs:{settings:JSON.stringify(job.settings)}},[job.outputId]:{class_type:'PreviewImage',inputs:{images:[job.rootId,0]}}};
     const body={prompt,client_id:api.clientId};
     const response=await api.fetchApi('/prompt',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
     const data=await response.json();if(!response.ok||!data.prompt_id)throw Error(data.error?.message??data.error?.details??('HTTP '+response.status));
     job.promptId=String(data.prompt_id);advanceSeeds(job.settings);setKreaActivity(true);notice('Fotografie ve frontě · '+job.settings.engine);void monitorSolo(job);
   }catch(e){finishSolo(job,'Samostatné spuštění selhalo: '+e.message,true);}
 };
 // Track meaningful graph work, not the order of independent preparatory nodes.
 function finishPhase(i){if(!running||running.skips.includes(i))return;running.done.add(i);state(i,'done');}
 function completeNode(){if(!running?.current)return;const id=running.current;running.current=null;const i=graphIds[id];if(i===undefined)return;running.completed.add(id);if(Object.keys(graphIds).filter(k=>graphIds[k]===i).every(k=>running.completed.has(k)))finishPhase(i);}
 function startPhase(id,i){if(running.skips.includes(i)||running.done.has(i))return;
   // Actual sample/scale/final nodes depend on the preceding phases. Cached prerequisites need not emit executing events.
   if(i>=4)for(let j=0;j<i;j++)finishPhase(j);
   if(i===3&&Object.keys(graphIds).some(k=>graphIds[k]===1))finishPhase(1);
   running.current=id;running.active=i;state(i,'active');
 }
 function event(e){const a=e.detail;const owner=String(a?.node_id??'');const pid=a?.prompt_id==null?null:String(a.prompt_id);
   if(solo&&pid&&solo.promptId&&pid!==String(solo.promptId))return;
   const owns=owner===String(n.id)||owner===solo?.rootId;
   if(e.type==='execution_start'){clearLive();running=null;rubin?.update(!!d.file,!!solo);graphIds={};if(!bypass())for(let i=0;i<7;i++)state(i,'idle');return;}
   if(e.type==='bart_krea_plan'){if(!owns)return;clearLive();$('live-image-panel').hidden=false;$('live-image-box').style.setProperty('--bart-media-ratio',`${d.width}/${d.height}`);rubin?.update(false,true);running={active:null,current:null,done:new Set(),completed:new Set(),skips:a.skipped??[],pid:pid??solo?.promptId??null};graphIds=a.activity_nodes??a.nodes??{};for(let i=0;i<7;i++)state(i,running.skips.includes(i)?'skipped':'idle');return;}
   if(running?.pid&&pid&&running.pid!==pid)return;
   if(e.type==='bart_krea_preview'){if(!owns)return;clearLive();result=a;rememberResult();if(solo&&owner===solo.rootId)solo.received=true;displayed='';if(running){for(let i=0;i<7;i++)finishPhase(i);running.current=null;running.active=null;}refresh();return;}
   if(!running)return;if(pid&&!running.pid)running.pid=pid;
   if(e.type==='execution_error'||e.type==='execution_interrupted'){clearLive();for(let i=0;i<7;i++)if($('stages').children[i].dataset.state==='active')state(i,'error');running=null;rubin?.update(!!d.file,!!solo);return;}
   if(e.type==='execution_success'){clearLive();for(let i=0;i<7;i++)finishPhase(i);running=null;rubin?.update(!!d.file,!!solo);return;}
   if(e.type==='execution_cached'){for(const raw of a?.nodes??[]){const id=String(raw),i=graphIds[id];if(i===undefined)continue;running.completed.add(id);if(Object.keys(graphIds).filter(k=>graphIds[k]===i).every(k=>running.completed.has(k)))finishPhase(i);}return;}
   if(e.type!=='executing'&&e.type!=='progress')return;
   const raw=typeof a==='object'&&a!==null?a.node_id??a.node??a.display_node:a;
   const id=String(raw),i=graphIds[id];
   if(e.type==='executing'){if(running.current!==id)completeNode();if(i!==undefined)startPhase(id,i);else running.active=null;}
   else if(i!==undefined&&(!running.current||running.current===id))startPhase(id,i);
 }
 let liveURL=null;
 function clearLive(){if(liveURL)URL.revokeObjectURL(liveURL);liveURL=null;$('live-image').removeAttribute('src');$('live-image').hidden=true;$('live-image-status').hidden=false;$('live-image-panel').hidden=true;}
 function liveEvent(e){if(!running||![4,5].includes(running.active)||!running.current)return;const blob=e.detail;if(!(blob instanceof Blob))return;const next=URL.createObjectURL(blob);if(liveURL)URL.revokeObjectURL(liveURL);liveURL=next;const img=$('live-image');img.onload=()=>{if(img.naturalWidth&&img.naturalHeight)$('live-image-box').style.setProperty('--bart-media-ratio',`${img.naturalWidth}/${img.naturalHeight}`);};img.src=next;img.hidden=false;$('live-image-status').hidden=true;$('live-image-panel').hidden=false;}
 api.addEventListener('b_preview',liveEvent);
 const events=['execution_start','execution_success','execution_error','execution_interrupted','execution_cached','executing','progress','bart_krea_plan','bart_krea_preview'];for(const k of events)api.addEventListener(k,event);
 n._bartImageInput=()=>({file:d.file||'',url:d.file?fileURL(d.file):'',canUse:!$('use-result').disabled});n._bartKreaControl={get enabled(){return !bypass();},get busy(){return !!solo||!!running;},toggle(){if(solo||running)return false;if(d.file){$('clear').click();return true;}if(!$('use-result').disabled){$('use-result').click();return true;}return false;}};n._bartImageUse=()=>$('use-result').click();n._bartImageUpload=()=>$('upload').click();
 const dom=n.addDOMWidget('bart_krea_studio_ui','div',(installLanguage(n,root),rubin=installKreaRubin(root,sh),root),{serialize:false,hideOnZoom:false,getMinHeight:()=>550,getMaxHeight:()=>1800});if(dom)dom.computeSize=()=>[580,900];n._bartKrea=()=>{hide();if(w.value!==last){d=parse(w.value);last=w.value;}refresh();};refresh();reload();const timer=setInterval(()=>{if(!n.graph){dispose();return;}if(root.isConnected&&!bartViewportSettling())n._bartKrea();},500);function dispose(){if(disposed)return;setKreaActivity(false);disposed=true;clearLive();api.removeEventListener('b_preview',liveEvent);rubin?.dispose();w.beforeQueued=oldBeforeQueued;w.afterQueued=oldAfterQueued;clearInterval(timer);window.removeEventListener('keydown',spaceGuard,true);window.removeEventListener('keyup',spaceGuard,true);for(const k of events)api.removeEventListener(k,event);}const old=n.onRemoved;n.onRemoved=function(){dispose();return old?.apply(this,arguments);};}
function scan(){for(const n of graphNodes(app.graph))try{attach(n);}catch(e){console.error('[BART Krea]',e);}}
registerStudio(TYPE,'bart_krea_studio_ui',attach);
