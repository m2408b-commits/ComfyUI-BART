import {bartViewportSettling} from './zoom_stability.js';
import {installLanguage} from './language.js';
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { createBartFooter } from "./bart_brand.js";

function installPreviewAmber(root){
 const main=root,head=root.querySelector('[data-bart-main-title]'),footer=root.querySelector('[data-bart-footer]');
 if(!head||!footer)throw Error('Missing Preview frame');
 const lang=head.querySelector('span[data-bart-language]')||root.querySelector('span[data-bart-language]');
 root.dataset.previewUi2='1';root.dataset.bartStudioChrome='13';
 const css=document.createElement('style');css.textContent=`
[data-preview-ui2]{position:relative!important;background:linear-gradient(90deg,#795728 0%,#493b2c 34%,#141e30 68%,#080e19 100%)!important;border:1px solid #665034!important;padding:12px!important;border-radius:12px!important;color:#f1e2c6!important}
[data-preview-ui2] [data-bart-main-title]{height:65px!important;min-height:65px!important;max-height:65px!important;flex:0 0 65px!important;background:transparent!important;border:0!important;padding:0!important;overflow:visible!important;position:relative!important;z-index:3!important}
[data-preview-ui2] [data-bart-language]{position:absolute!important;right:3px;top:15px;z-index:2;gap:3px!important}
[data-preview-ui2] [data-bart-language] button{border:0!important;background:#273349!important;color:#f1e2c6!important;font-size:10px!important;padding:5px!important;border-radius:5px!important;box-shadow:none!important}
[data-preview-ui2] [data-bart-language] button[aria-pressed=true]{background:#8d652d!important}
[data-preview-ui2] [data-bart-header-accent]{display:none!important}
[data-preview-ui2] .amber-heading{display:block;width:100%;height:100%;overflow:visible;pointer-events:none}
[data-preview-ui2] .glyph{fill:none;stroke:#eaf0fa;stroke-linecap:round;stroke-linejoin:round}
[data-preview-ui2] .comet-tail{fill:#e6ae4b;filter:drop-shadow(0 0 3px #e6ae4b)}
[data-preview-ui2] .comet-core{fill:#fff4d8;filter:drop-shadow(0 0 4px #e6ae4b)}
[data-preview-ui2] .amber-outline{position:absolute;inset:0;width:100%;height:100%;z-index:5;pointer-events:none;overflow:visible}
[data-preview-ui2] .amber-outline path{fill:none;stroke:#e9bd69;stroke-width:2;stroke-linecap:round;vector-effect:non-scaling-stroke;stroke-dasharray:10 115;stroke-dashoffset:10;animation:amber-rise 9s linear infinite;filter:drop-shadow(0 0 3px #e6ae4b);opacity:.75}
[data-preview-ui2] .amber-meet{fill:#ffe4a3;filter:drop-shadow(0 0 5px #e6ae4b);animation:amber-meet 9s linear infinite}
@keyframes amber-rise{0%{stroke-dashoffset:10;opacity:0}5%{opacity:.75}92%{opacity:.9}100%{stroke-dashoffset:-100;opacity:0}}@keyframes amber-meet{0%,88%,100%{opacity:0}94%{opacity:1}}
[data-preview-ui2][data-amber-state=work] .amber-outline path,[data-preview-ui2][data-amber-state=work] .amber-meet{animation-duration:3.8s}
[data-preview-ui2][data-amber-state=off] .amber-outline{visibility:hidden}
[data-preview-ui2] [data-bart-scroll-body]>details{background:linear-gradient(90deg,#684c29,#302a29 55%,#080e19)!important;border:0!important;border-radius:9px!important;padding:10px!important;box-shadow:none!important}
[data-preview-ui2] [data-bart-scroll-body]>details>summary{list-style:none;padding:13px 12px!important;border-left:3px solid #bd9140;color:#f1e2c6!important;font-size:13px!important;font-weight:850!important;letter-spacing:.3px;cursor:pointer;text-transform:uppercase;display:flex;align-items:center;justify-content:space-between;gap:8px}
[data-preview-ui2] summary::-webkit-details-marker{display:none}
[data-preview-ui2] [data-bart-scroll-body]>details>summary::after{content:'⌄';font-size:19px;color:#e9bd69}
[data-preview-ui2] [data-bart-scroll-body]>details[open]>summary::after{content:'⌃'}
[data-preview-ui2] [data-bart-scroll-body]>details[open]>summary{background:linear-gradient(90deg,#8d652d,#393026 65%,#0b1423);border-left-color:#e9bd69}
[data-preview-ui2] button:not([data-bart-mic-active]){border:0!important;background:linear-gradient(90deg,#76572f,#151e30)!important;color:#f1e2c6!important;box-shadow:inset 0 1px 0 #ffffff17,0 2px 6px #0005!important;border-radius:8px!important}
[data-preview-ui2] button[aria-pressed=true]:not([data-bart-mic-active]){background:linear-gradient(90deg,#ac7935,#58432c 55%,#0b1423)!important;box-shadow:inset 0 1px 0 #ffdc9b88,0 0 10px #dfaa4666!important}
[data-preview-ui2] button:hover:not(:disabled){filter:brightness(1.2)}[data-preview-ui2] button:active:not(:disabled){transform:translateY(1px)}
[data-preview-ui2] textarea,[data-preview-ui2] select,[data-preview-ui2] input:not([type=range]){background:#101b2d!important;color:#f1e2c6!important;border:1px solid #665034!important}
[data-preview-ui2] input[type=range]{accent-color:#e4b85d}
[data-preview-ui2] [data-bart-voice-toolbar]{background:transparent!important;border:0!important}
[data-preview-ui2] [data-bart-footer]{background:transparent!important;border:0!important;border-top:1px solid #303a4d!important;justify-content:flex-end!important;gap:10px!important;padding:5px 2px!important;min-height:26px!important}
[data-preview-ui2] [data-bart-footer] svg,[data-preview-ui2] [data-bart-footer] img{width:66px!important;height:22px!important;margin:0!important;filter:none!important}
[data-preview-ui2] .amber-version{font:700 10px system-ui;color:#98a6bb;letter-spacing:.7px}
@media(prefers-reduced-motion:reduce){[data-preview-ui2] .amber-outline,[data-preview-ui2] .amber-comet{visibility:hidden!important}}
[data-preview-ui2] input[type=range]{appearance:none;height:7px;border-radius:8px;background:linear-gradient(90deg,#bd9140,#52412d 45%,#080e19)!important;accent-color:#e4b85d}
[data-preview-ui2] input[type=range]::-webkit-slider-thumb{appearance:none;width:17px;height:17px;border-radius:50%;background:radial-gradient(circle at 35% 30%,#fff0bd,#d7a348 48%,#88612c);box-shadow:0 0 8px #dca74777;cursor:pointer}
[data-preview-ui2] input[type=range]::-moz-range-thumb{width:17px;height:17px;border:0;border-radius:50%;background:#d7a348}
`;root.append(css);
 head.replaceChildren();if(lang)head.append(lang);
 for(const a of root.querySelectorAll('[data-bart-header-accent]'))a.remove();
 const version=document.createElement('span');version.className='amber-version';version.textContent='UI 2.0';footer.append(version);
 const TITLE_SCALE=0.8232235701906413;const glyphs=[["L", "M0 9 V44 H24", 9, 2], ["I", "M0 9 V44", 41, 2], ["V", "M0 9 L13 44 L26 9", 48, 2], ["E", "M23 9 H0 V44 H24 M0 26 H21", 80, 2], ["V", "M0 9 L13 44 L26 9", 125, 2], ["I", "M0 9 V44", 157, 2], ["D", "M0 44 V9 Q32 9 28 27 Q29 44 0 44", 164, 2], ["E", "M23 9 H0 V44 H24 M0 26 H21", 203, 2], ["O", "M22 27 A11 18 0 1 0 0 27 A11 18 0 1 0 22 27", 235, 2], ["P", "M0 44 V9 H17 Q32 9 32 19 Q32 29 17 29 H0", 277, 2], ["R", "M0 44 V9 H17 Q32 9 32 19 Q32 29 17 29 H0 M17 29 L32 44", 316, 2], ["E", "M23 9 H0 V44 H24 M0 26 H21", 355, 2], ["V", "M0 9 L13 44 L26 9", 387, 2], ["I", "M0 9 V44", 419, 2], ["E", "M23 9 H0 V44 H24 M0 26 H21", 426, 2], ["W", "M0 9 L8 44 L18 22 L28 44 L36 9", 458, 2]];
 const ns='http://www.w3.org/2000/svg';const make=(tag,attrs,parent)=>{const e=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);if(parent)parent.append(e);return e;};
 const svg=make('svg',{viewBox:'0 0 600 65',class:'amber-heading',role:'img','aria-label':'Live Video Preview',preserveAspectRatio:'xMinYMid meet'},head);
 const contours=[],groups=[];for(const [ch,d,x,w] of glyphs){const group=make('g',{transform:'translate('+(x*TITLE_SCALE)+' 7) scale('+TITLE_SCALE+' 1)'},svg);groups.push({group,x});make('path',{d,class:'glyph','stroke-width':w},group);for(const sub of d.split(/(?=M)/).filter(Boolean)){const path=make('path',{d:sub,fill:'none',stroke:'none'},group);contours.push({path,x});}}
 const cg=make('g',{class:'amber-comet'},svg),tail=[];for(let i=11;i>=0;i--)tail.push(make('circle',{r:String(0.7+(11-i)*.12),class:'comet-tail',opacity:String(.04+(11-i)*.06)},cg));const dot=make('circle',{r:2.4,class:'comet-core'},cg);const flash=make('g',{opacity:'0'},cg);make('circle',{cx:586,cy:53,r:8,fill:'#e6ae4b',style:'filter:blur(4px)'},flash);make('circle',{cx:586,cy:53,r:2.8,fill:'#fff4d8'},flash);make('path',{d:'M574 53H598M586 41V65M580 47L592 59M580 59L592 47',stroke:'#f2cd88','stroke-width':'1.1'},flash);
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
 const orbit=make('svg',{viewBox:'0 0 500 800',preserveAspectRatio:'none',class:'amber-outline','aria-hidden':'true'},main);for(const d of ['M250 798 H14 Q2 798 2 786 V14 Q2 2 14 2 H250','M250 798 H486 Q498 798 498 786 V14 Q498 2 486 2 H250'])make('path',{d,pathLength:100},orbit);make('circle',{cx:250,cy:2,r:3,class:'amber-meet'},orbit);
 let raf=0,started=null,disposed=false;const reduced=matchMedia('(prefers-reduced-motion: reduce)');
 function frame(t){raf=0;if(disposed)return;if(!root.isConnected||document.hidden||reduced.matches){started=null;cg.setAttribute('opacity','0');return;}raf=requestAnimationFrame(frame);if(bartViewportSettling())return;if(t-lastGeometryCheck>500||!points.length){syncTitleGeometry();lastGeometryCheck=t;}if(!points.length)return;cg.setAttribute('opacity','1');if(started===null)started=t;const phase=((t-started)%14000)/14000,travel=Math.min(1,phase/.91),at=travel*total;const show=phase<.91;dot.setAttribute('opacity',show?'1':'0');tail.forEach((e,i)=>{const delta=(12-i)*2.1;const [px,py]=locate(at-delta);e.setAttribute('cx',px);e.setAttribute('cy',py);e.style.visibility=show&&at>delta?'visible':'hidden';});const [px,py]=locate(at);dot.setAttribute('cx',px);dot.setAttribute('cy',py);flash.setAttribute('opacity',String(phase>=.91?Math.max(0,1-(phase-.91)/.065):0));}
 const isWorking=()=>main.dataset.amberState==='work'||root.dataset.bartV3Executing==='1';
 const syncMotion=()=>{let effectsOn=true;try{effectsOn=localStorage.getItem('bart_effects_enabled')!=='0';}catch{}const work=effectsOn&&isWorking();orbit.style.visibility=work?'visible':'hidden';orbit.querySelectorAll('path,circle').forEach(e=>e.style.animationPlayState=work?'running':'paused');const alive=work&&!document.hidden&&!reduced.matches&&root.isConnected;if(alive&&!raf)raf=requestAnimationFrame(frame);if(!alive){cancelAnimationFrame(raf);raf=0;started=null;cg.setAttribute('opacity','0');}};window.addEventListener('bart-effects-change',syncMotion);
 const motionObserver=new MutationObserver(syncMotion);motionObserver.observe(main,{attributes:true,attributeFilter:['data-amber-state']});if(main!==root)motionObserver.observe(root,{attributes:true,attributeFilter:['data-bart-v3-executing']});else motionObserver.observe(root,{attributes:true,attributeFilter:['data-amber-state','data-bart-v3-executing']});
 document.addEventListener('visibilitychange',syncMotion);reduced.addEventListener?.('change',syncMotion);syncMotion();
 return {update(off,work){if(main.dataset.amberState!==(work?'work':off?'off':'ready'))main.dataset.amberState=work?'work':off?'off':'ready';},dispose(){disposed=true;cancelAnimationFrame(raf);motionObserver.disconnect();document.removeEventListener('visibilitychange',syncMotion);reduced.removeEventListener?.('change',syncMotion);}};
}


const previewNodes = new Map();

function formatTime(ms) {
    if (ms === null || ms === undefined || isNaN(ms) || ms < 0) return "--:--";
    const totalSec = Math.max(0, Math.round(ms / 1000));
    const m = Math.floor(totalSec / 60);
    const s = totalSec % 60;
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function getSegmentColor(ratio) {
    const colors=[[235,188,100],[180,132,57],[95,70,43]]; const t=Math.max(0,Math.min(1,ratio))*2;const i=Math.min(1,Math.floor(t)),f=t-i;return `rgb(${colors[i].map((v,j)=>Math.round(v+(colors[i+1][j]-v)*f)).join(",")})`;
}

function b64ToBlobUrl(b64, mime) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return URL.createObjectURL(new Blob([bytes], { type: mime }));
}

api.addEventListener("bart_live_preview", (e) => {
    const data = e.detail;
    if (!data) return;
    const handler = previewNodes.get(String(data.node_id));
    if (handler) handler(data);
    // Some MiniMax preview frames carry the real producer's node ID, not
    // the display studio's ID. With exactly one preview studio in this graph,
    // it is the only unambiguous owner of those frames.
    else if (previewNodes.size === 1) {
        const fallback = previewNodes.values().next().value;
        if (typeof fallback === 'function') fallback(data);
    }
});

app.registerExtension({
    name: "BART.LiveVideoPreview",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!["BartLiveVideoPreview", "BartV31LivePreviewSettings"].includes(nodeData.name)) return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            onNodeCreated?.apply(this, arguments);
            this.color = "#1b1f2a";
            this.bgcolor = "#12151e";

            const managedNames = [
                "max_resolution",
                "jpeg_quality",
                "suppress_default_preview",
                "preview_frames",
                "preview_fps",
                "tiny_vae",
                "enabled",
            ];
            const widgetMap = {};
            if (this.widgets) {
                for (const w of this.widgets) {
                    if (managedNames.includes(w.name)) {
                        widgetMap[w.name] = w;
                        w.hidden = true;
                        w.type = "hidden";
                        w.computeSize = () => [0, -4];
                    }
                }
            }

            const root = document.createElement("div");
            root.style.cssText = `
                position: relative;
                width: 100%;
                height: 100%;
                display: flex;
                flex-direction: column;
                background: #0d1017;
                border-radius: 8px;
                border: 1px solid #252b3b;
                overflow: hidden;
                font-family: Inter, Segoe UI, sans-serif;
                color: #e2e8f0;
                box-sizing: border-box;
                padding: 8px;
                gap: 8px;
            `;

            // 1. Horní HUD lišta
            const topHud = document.createElement("div");
            topHud.style.cssText = `
                display: flex;
                justify-content: space-between;
                align-items: center;
                font-size: 11px;
                font-weight: 600;
            `;

            const statusBadge = document.createElement("div");
            statusBadge.style.cssText = `
                display: flex;
                align-items: center;
                gap: 6px;
                padding: 3px 8px;
                border-radius: 99px;
                background: #1a1f2e;
                border: 1px solid #2b3245;
                color: #94a3b8;
            `;
            const statusDot = document.createElement("span");
            statusDot.style.cssText = "width:7px; height:7px; border-radius:50%; background:#64748b; display:inline-block;";
            const statusText = document.createElement("span");
            statusText.textContent = "IDLE • Čeká na generování";
            statusBadge.appendChild(statusDot);
            statusBadge.appendChild(statusText);

            const rightHud = document.createElement("div");
            rightHud.style.cssText = "display:flex; align-items:center; gap:6px;";

            const metaLabel = document.createElement("span");
            metaLabel.style.cssText = "color:#94a3b8; font-size:11px;";
            metaLabel.textContent = widgetMap.tiny_vae ? String(widgetMap.tiny_vae.value) : "taeh3";

            const btnStyle = `
                background: linear-gradient(#252b3e,#252b3e) padding-box, linear-gradient(112deg,#38bdf8,#818cf8,#c084fc,#f43f5e) border-box;
                color: #cbd5e1; border: 1px solid transparent;
                border-radius: 9px; padding: 2px 7px; cursor: pointer; font-size: 12px;
            `;

            const btnSettings = document.createElement("button");
            btnSettings.textContent = "⚙";
            btnSettings.title = "Nastavení náhledu";
            btnSettings.style.cssText = btnStyle;

            const btnFull = document.createElement("button");
            btnFull.textContent = "⛶";
            btnFull.title = "Celá obrazovka";
            btnFull.style.cssText = btnStyle;

            if (widgetMap.enabled) {
                const toggle = document.createElement("button");toggle.style.cssText=btnStyle;toggle.type="button";
                const sync = () => {toggle.textContent=widgetMap.enabled.value?"● PREVIEW ON":"○ PREVIEW OFF";toggle.style.color=widgetMap.enabled.value?"#b8fbd5":"#ffced1";toggle.style.background=`linear-gradient(${widgetMap.enabled.value?"#1b4835":"#40282f"},${widgetMap.enabled.value?"#1b4835":"#40282f"}) padding-box, linear-gradient(112deg,#38bdf8,#818cf8,#c084fc,#f43f5e) border-box`;};
                if(nodeData.name==='BartV31LivePreviewSettings'){toggle.disabled=true;toggle.title='Ovládání v Cinema Enhancements';}else toggle.onclick=()=>{widgetMap.enabled.value=!widgetMap.enabled.value;this.graph?.change?.();this.setDirtyCanvas?.(true,true);this._bartPreviewRefresh?.();};
                this._bartPreviewRefresh=sync;sync();rightHud.appendChild(toggle);
            }
            rightHud.appendChild(metaLabel);
            rightHud.appendChild(btnSettings);
            rightHud.appendChild(btnFull);
            topHud.appendChild(statusBadge);
            topHud.appendChild(rightHud);
            const title=document.createElement("div");title.dataset.bartMainTitle="2";title.textContent="Live Video Preview";root.append(title,topHud);

            // 2. Obrazovka
            const stage = document.createElement("div");
            stage.style.cssText = `
                position: relative;
                flex: 0 0 auto;
                width:100%;
                min-height: 0;
                aspect-ratio:16/9;
                background: #07090d;
                border-radius: 6px;
                border: 1px solid #1e2433;
                display: flex;
                align-items: center;
                justify-content: center;
                overflow: hidden;
            `;

            const placeholder = document.createElement("div");
            placeholder.style.cssText = "color:#475569; font-size:13px; text-align:center;";
            placeholder.textContent = "Živý náhled videa (spusť Run)";
            stage.appendChild(placeholder);

            const videoEl = document.createElement("video");
            videoEl.loop = true;
            videoEl.muted = true;
            videoEl.playsInline = true;
            videoEl.autoplay = true;
            videoEl.style.cssText = "display:none; width:100%; height:100%; object-fit:contain;";
            stage.appendChild(videoEl);
            videoEl.addEventListener("loadedmetadata", () => {
                if (videoEl.videoWidth > 0 && videoEl.videoHeight > 0) {
                    stage.style.aspectRatio = `${videoEl.videoWidth}/${videoEl.videoHeight}`;
                    videoEl.style.aspectRatio = stage.style.aspectRatio;
                    videoEl.style.objectFit = "contain";
                }
            });

            const imgEl = document.createElement("img");
            imgEl.style.cssText = "display:none; width:100%; height:auto; object-fit:contain;"; imgEl.addEventListener("load",()=>{if(imgEl.naturalWidth&&imgEl.naturalHeight)stage.style.aspectRatio=`${imgEl.naturalWidth}/${imgEl.naturalHeight}`;});
            stage.appendChild(imgEl);

            // Zásuvka s nastavením
            const drawer = document.createElement("div");
            drawer.style.cssText = `
                display: none;
                position: absolute;
                inset: 0;
                background: rgba(13, 16, 23, 0.94);
                
                padding: 12px;
                overflow-y: auto;
                z-index: 10;
                flex-direction: column;
                gap: 8px;
                font-size: 12px;
            `;

            const drawerTitle = document.createElement("div");
            drawerTitle.style.cssText = "font-weight:700; color:#e6b75d; margin-bottom:4px; display:flex; justify-content:space-between;";
            drawerTitle.innerHTML = `<span>⚙ Nastavení živého náhledu</span>`;
            const closeDrawer = document.createElement("button");
            closeDrawer.textContent = "✕";
            closeDrawer.style.cssText = "background:none; border:none; color:#94a3b8; cursor:pointer; font-size:14px;";
            closeDrawer.onclick = () => (drawer.style.display = "none");
            drawerTitle.appendChild(closeDrawer);
            drawer.appendChild(drawerTitle);

            const previewOwner = this;
            function addSettingRow(label, widgetName, type) {
                const w = widgetMap[widgetName];
                if (!w) return;
                const row = document.createElement("div");
                row.style.cssText = "display:flex; justify-content:space-between; align-items:center; gap:8px;";
                const lbl = document.createElement("span");
                lbl.textContent = label;
                lbl.style.color = "#cbd5e1";
                row.appendChild(lbl);

                if (type === "bool") {
                    const cb = document.createElement("input");
                    cb.type = "checkbox";
                    cb.checked = Boolean(w.value);
                    cb.onchange = () => { w.value = cb.checked; previewOwner.graph?.change?.(); previewOwner._bartPreviewRefresh?.(); };
                    if (widgetName === "enabled") { const previous = previewOwner._bartPreviewRefresh; previewOwner._bartPreviewRefresh = () => { previous?.(); cb.checked = Boolean(w.value); }; }
                    row.appendChild(cb);
                } else if (type === "combo") {
                    const sel = document.createElement("select");
                    sel.style.cssText = "background:#1e2433; color:#e2e8f0; border:1px solid #334155; border-radius:4px; padding:2px 6px; max-width:190px;";
                    let opts = w.options?.values; if(typeof opts==="function")try{opts=opts.call(w);}catch{opts=[];} if(!Array.isArray(opts))opts=["none"];
                    for (const o of opts) {
                        const op = document.createElement("option");
                        op.value = o;
                        op.textContent = o;
                        if (o === w.value) op.selected = true;
                        sel.appendChild(op);
                    }
                    sel.onchange = () => {
                        w.value = sel.value;
                        metaLabel.textContent = sel.value;
                    };
                    row.appendChild(sel);
                } else {
                    const inp = document.createElement("input");
                    inp.type = "number";
                    inp.value = w.value;
                    inp.style.cssText = "background:#1e2433; color:#e2e8f0; border:1px solid #334155; border-radius:4px; padding:2px 6px; width:80px;";
                    inp.onchange = () => { w.value = Number(inp.value); };
                    row.appendChild(inp);
                }
                drawer.appendChild(row);
            }

            if(nodeData.name!=='BartV31LivePreviewSettings')addSettingRow("Živý náhled zapnutý", "enabled", "bool");
            addSettingRow("Tiny VAE dekodér", "tiny_vae", "combo");
            addSettingRow("Max rozlišení (px)", "max_resolution", "number");
            addSettingRow("Počet snímků (frames)", "preview_frames", "number");
            addSettingRow("FPS přehrávání", "preview_fps", "number");
            addSettingRow("JPEG kvalita", "jpeg_quality", "number");
            addSettingRow("Skrýt původní náhled", "suppress_default_preview", "bool");

            stage.appendChild(drawer);
            root.appendChild(stage);

            btnSettings.onclick = () => {
                drawer.style.display = drawer.style.display === "none" ? "flex" : "none";
            };
            btnFull.onclick = () => {
                if (stage.requestFullscreen) stage.requestFullscreen();
            };

            // 3. Ovládací lišta přehrávače
            const controls = document.createElement("div");
            controls.style.cssText = "display:flex; align-items:center; gap:6px; font-size:11px;";

            const btnPlay = document.createElement("button");
            btnPlay.textContent = "⏸";
            btnPlay.style.cssText = btnStyle;
            btnPlay.onclick = () => {
                if (videoEl.paused) {
                    videoEl.play();
                    btnPlay.textContent = "⏸";
                } else {
                    videoEl.pause();
                    btnPlay.textContent = "▶";
                }
            };

            const btnPrev = document.createElement("button");
            btnPrev.textContent = "◀";
            btnPrev.title = "Předchozí snímek";
            btnPrev.style.cssText = btnStyle;
            btnPrev.onclick = () => {
                videoEl.pause();
                btnPlay.textContent = "▶";
                videoEl.currentTime = Math.max(0, videoEl.currentTime - 1 / 24);
            };

            const btnNext = document.createElement("button");
            btnNext.textContent = "▶|";
            btnNext.title = "Další snímek";
            btnNext.style.cssText = btnStyle;
            btnNext.onclick = () => {
                videoEl.pause();
                btnPlay.textContent = "▶";
                videoEl.currentTime = Math.min(videoEl.duration || 0, videoEl.currentTime + 1 / 24);
            };

            const scrubber = document.createElement("input");
            scrubber.type = "range";
            scrubber.min = "0";
            scrubber.max = "100";
            scrubber.value = "0";
            scrubber.style.cssText = "flex:1; accent-color:#e6b75d; cursor:pointer;";
            scrubber.oninput = () => {
                if (videoEl.duration) {
                    videoEl.currentTime = (Number(scrubber.value) / 100) * videoEl.duration;
                }
            };
            videoEl.ontimeupdate = () => {
                if (videoEl.duration) {
                    scrubber.value = String((videoEl.currentTime / videoEl.duration) * 100);
                }
            };

            let userMuted = true;
            const btnMute = document.createElement("button");
            btnMute.textContent = "🔇";
            btnMute.title = "Zapnout / vypnout zvuk (vyžaduje připojený audio_vae)";
            btnMute.style.cssText = btnStyle + "opacity: 0.45;";
            btnMute.onclick = () => {
                userMuted = !userMuted;
                videoEl.muted = userMuted;
                btnMute.textContent = userMuted ? "🔇" : "🔊";
                btnMute.style.borderColor = userMuted ? "#334155" : "#e6b75d";
                btnMute.style.color = userMuted ? "#cbd5e1" : "#e6b75d";
            };

            const btnSpeed = document.createElement("button");
            btnSpeed.textContent = "1×";
            btnSpeed.title = "Přepnout rychlost 0.5× / 1×";
            btnSpeed.style.cssText = btnStyle;
            btnSpeed.onclick = () => {
                if (videoEl.playbackRate === 1) {
                    videoEl.playbackRate = 0.5;
                    btnSpeed.textContent = "0.5×";
                } else {
                    videoEl.playbackRate = 1;
                    btnSpeed.textContent = "1×";
                }
            };

            controls.appendChild(btnPlay);
            controls.appendChild(btnPrev);
            controls.appendChild(btnNext);
            controls.appendChild(scrubber);
            controls.appendChild(btnMute);
            controls.appendChild(btnSpeed);
            root.appendChild(controls);

            // 4. Segmentový Progress Bar + Procenta + ETA
            const progWrap = document.createElement("div");
            progWrap.style.cssText = "display:flex; flex-direction:column; gap:4px;";

            const barBg = document.createElement("div");
            barBg.style.cssText = `
                display: flex; gap: 3px; background: #090b10;
                padding: 4px; border-radius: 6px; border: 1px solid #222736;
            `;
            const segs = [];
            let totalSegs = 25;
            function resizeSegments(count){
              totalSegs=Math.min(100,Math.max(1,Math.trunc(count)||25));barBg.replaceChildren();segs.length=0;
              for (let i = 0; i < totalSegs; i++) {
                const s = document.createElement("div");
                s.style.cssText = "flex:1; height:10px; border-radius:2px; background:#232733; transition:background 0.25s;";
                barBg.appendChild(s);
                segs.push(s);
              }
            }
            resizeSegments(totalSegs);

            const statsRow = document.createElement("div");
            statsRow.style.cssText = "display:flex; justify-content:space-between; font-size:11.5px; font-weight:600;";
            const pctLabel = document.createElement("span");
            pctLabel.style.color = "#cbd5e1";
            pctLabel.textContent = "Hotovo 0 % • Zbývá 100 %";
            const etaLabel = document.createElement("span");
            etaLabel.style.color = "#e6b75d";
            etaLabel.textContent = "Zbývá --:-- • Uplynulo 00:00";

            statsRow.appendChild(pctLabel);
            statsRow.appendChild(etaLabel);
            progWrap.appendChild(barBg);
            progWrap.appendChild(statsRow);
            root.appendChild(progWrap);

            // 5. BART logo v patičce
            root.appendChild(createBartFooter());

            installLanguage(this,root);let amber=null;try{amber=installPreviewAmber(root);}catch(e){console.error("[BART Preview UI 2.0]",e);}
            this.addDOMWidget("bart_live_preview_ui", "div", root, {
                serialize: false,
                hideOnZoom: false,
            });
            this.setSize([Math.max(640,this.size?.[0]||0),Math.max(480,this.size?.[1]||0)]);

            let currentBlobUrl = null;
            let liveState = { running: false, etaMs: null, elapsedMs: 0, lastTick: 0 };

            const tickTimer = setInterval(() => {
                if (!liveState.running) return;
                const now = performance.now();
                const dt = now - liveState.lastTick;
                liveState.lastTick = now;
                liveState.elapsedMs += dt;
                if (liveState.etaMs !== null) {
                    liveState.etaMs = Math.max(0, liveState.etaMs - dt);
                }
                etaLabel.textContent = `Zbývá ~${formatTime(liveState.etaMs)} • Uplynulo ${formatTime(liveState.elapsedMs)}`;
            }, 1000);

            const updateProgress = (pct) => {
                const p = Math.min(100, Math.max(0, pct));
                const active = Math.round((p / 100) * totalSegs);
                for (let i = 0; i < totalSegs; i++) {
                    if (i < active) {
                        const col = getSegmentColor(i / Math.max(1,totalSegs - 1));
                        segs[i].style.background = col;
                        segs[i].style.boxShadow = `0 0 6px ${col}`;
                    } else {
                        segs[i].style.background = "#232733";
                        segs[i].style.boxShadow = "none";
                    }
                }
                const rem = Math.max(0, 100 - p);
                pctLabel.textContent = `Hotovo ${p.toFixed(0)} % • Zbývá ${rem.toFixed(0)} %`;
            };

            let lastStep=-1;
            // V13.8: Preview's backend sends its own per-node status events,
            // not a normal ComfyUI 'executing' event for the visible studio.
            const setPreviewActivity = active => {amber?.update(widgetMap.enabled?.value===false,active);window.dispatchEvent(new CustomEvent('bart:studio-activity',{detail:{nodeId:this.id,active}}));};
            amber?.update(widgetMap.enabled?.value===false,false);
            const oldPreviewRefresh=this._bartPreviewRefresh;this._bartPreviewRefresh=()=>{oldPreviewRefresh?.();amber?.update(widgetMap.enabled?.value===false,liveState.running);};
            const onMessage = (data) => {
                if(data.status==="running"&&data.step===0)lastStep=-1;
                if(data.status==="running"&&Number(data.step)<lastStep&&!data.image)return;
                if(data.status==="running"&&!data.image)lastStep=Math.max(lastStep,Number(data.step)||0);
                if (data.status === "running") {
                    setPreviewActivity(true);
                    if(Number.isFinite(data.total)&&data.total>0&&data.total!==totalSegs)resizeSegments(data.total);
                    liveState.running = true;
                    liveState.lastTick = performance.now();
                    if(Number(data.step)>=lastStep){
                      lastStep=Number(data.step)||0;
                      if (data.elapsed_ms !== undefined) liveState.elapsedMs = data.elapsed_ms;
                      if (data.eta_ms !== undefined) liveState.etaMs = data.eta_ms;
                    }

                    statusDot.style.background = "#ef4444";
                    statusDot.style.boxShadow = "0 0 8px #ef4444";
                    statusBadge.style.color = "#f8fafc";
                    statusText.textContent = `LIVE • Krok ${lastStep} / ${data.total}`;

                    const pct = data.total > 0 ? (lastStep / data.total) * 100 : 0;
                    updateProgress(pct);
                    etaLabel.textContent = `Zbývá ~${formatTime(liveState.etaMs)} • Uplynulo ${formatTime(liveState.elapsedMs)}`;

                    if (data.has_audio) {
                        btnMute.style.opacity = "1";
                    } else if (data.has_audio === false) {
                        btnMute.style.opacity = "0.45";
                    }

                    if (data.w && data.h) {
                        const audTag = data.has_audio ? " • 🔊" : "";
                        metaLabel.textContent = `${data.w}×${data.h} • ${data.fps || 24} FPS • ${data.decoder || "taeh3"}${audTag}`;
                    }

                    if (data.image && data.mime) {
                        placeholder.style.display = "none";
                        if (data.mime === "video/mp4") {
                            if (currentBlobUrl) URL.revokeObjectURL(currentBlobUrl);
                            currentBlobUrl = b64ToBlobUrl(data.image, "video/mp4");
                            imgEl.style.display = "none";
                            videoEl.style.display = "block";
                            videoEl.muted = userMuted;
                            videoEl.src = currentBlobUrl;
                            videoEl.play().catch(() => {});
                            btnPlay.textContent = "⏸";
                        } else {
                            videoEl.style.display = "none";
                            imgEl.style.display = "block";
                            imgEl.src = `data:${data.mime};base64,${data.image}`;
                        }
                    }
                } else if (data.status === "error") {
                    setPreviewActivity(false);
                    liveState.running=false;statusDot.style.background="#ef4444";statusText.textContent="PŘERUŠENO / CHYBA";
                    etaLabel.textContent=`Vzorkování ukončeno po ${formatTime(data.elapsed_ms)}`;
                } else if (data.status === "done") {
                    setPreviewActivity(false);
                    liveState.running = false;
                    statusDot.style.background = "#22c55e";
                    statusDot.style.boxShadow = "0 0 8px #22c55e";
                    statusText.textContent = "✓ SAMPLER HOTOVO";
                    updateProgress(100);
                    etaLabel.textContent = `Dokončeno za ${formatTime(data.elapsed_ms)}`;
                }
            };

            const registerId = () => {
                if (this.id !== undefined && this.id !== null) {
                    previewNodes.set(String(this.id), onMessage);
                }
            };
            registerId();
            setTimeout(registerId, 50);
            const oldConfigure = this.onConfigure;
            this.onConfigure = function(){const r=oldConfigure?.apply(this,arguments);setTimeout(()=>{registerId();this._bartPreviewRefresh?.();},0);return r;};

            const origOnRemoved = this.onRemoved;
            this.onRemoved = function () {
                setPreviewActivity(false);
                clearInterval(tickTimer);amber?.dispose();
                if (currentBlobUrl) URL.revokeObjectURL(currentBlobUrl);
                previewNodes.delete(String(this.id));
                origOnRemoved?.apply(this, arguments);
            };
        };
    },
});
