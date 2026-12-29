// R53: do not mutate geometry during viewport motion. One motion transition
// per gesture; effects are paused, never the sampler or functional controls.
import {app} from '../../scripts/app.js';
let lastMotion=-Infinity,lastScale=NaN,timer=null,moving=false;
const quietMs=420, listeners=new Set();
function notify(active){
 if(moving===active)return;moving=active;
 for(const fn of [...listeners]){try{fn(active);}catch(e){console.warn('[BART viewport]',e);}}
}
function readScale(){
 const scale=Number(app.canvas?.ds?.scale);
 if(!Number.isFinite(scale))return;
 if(Number.isFinite(lastScale)&&Math.abs(lastScale-scale)>1e-5){
   lastMotion=performance.now();notify(true);
 }
 lastScale=scale;
}
function settle(){
 timer=null;readScale();const left=quietMs-(performance.now()-lastMotion);
 if(left>0){timer=setTimeout(settle,Math.ceil(left)+2);return;}
 notify(false);
}
function schedule(){
 if(timer===null)timer=setTimeout(settle,quietMs+2);
}
export function markBartViewportMotion(){
 lastMotion=performance.now();readScale();notify(true);schedule();
}
export function bartViewportSettling(){
 readScale();
 if(performance.now()-lastMotion<quietMs){schedule();return true;}
 if(moving&&timer===null)notify(false);
 return false;
}
export function onBartViewportMotion(callback){
 listeners.add(callback);callback(moving);return ()=>listeners.delete(callback);
}
if(typeof window!=='undefined'){
 window.addEventListener('wheel',markBartViewportMotion,{capture:true,passive:true});
 window.addEventListener('touchmove',e=>{if(e.touches?.length>1)markBartViewportMotion();},{capture:true,passive:true});
 window.addEventListener('pointerdown',markBartViewportMotion,{capture:true,passive:true});
 window.addEventListener('resize',markBartViewportMotion,{passive:true});
}
export function setBartText(el,value){if(!el)return;const s=String(value??'');if(el.__bartLangBase===s&&el.textContent===el.__bartLangShown)return;const rn=el.getRootNode?.();const lang=rn?.__bartLangCode;const tr=typeof window!=='undefined'?window.__bartTranslate:null;if(lang&&tr){const shown=tr(s,lang);el.__bartLangBase=s;el.__bartLangShown=shown;if(el.textContent!==shown)el.textContent=shown;return;}if(el.textContent!==s)el.textContent=s;}
export function setBartAttr(el,key,value){const s=String(value);if(el?.getAttribute(key)!==s)el?.setAttribute(key,s);}
export function setBartStyle(el,key,value,priority=''){if(el.style.getPropertyValue(key)!==value||el.style.getPropertyPriority(key)!==priority)el.style.setProperty(key,value,priority);}

// R55: retain logical state immediately in callers, coalesce only view paint.
// The latest snapshot is applied once when the native viewport settles.
// No graph settings, input values, user actions, or processing are delayed.
export function latestBartVisual(paint){
 let pending=false,args=[];
 onBartViewportMotion(active=>{if(!active&&pending){pending=false;const v=args;args=[];paint(...v);}});
 return (...next)=>{
   if(bartViewportSettling()){args=next;pending=true;return;}
   pending=false;args=[];paint(...next);
 };
}
