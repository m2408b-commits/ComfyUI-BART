import {bartViewportSettling,onBartViewportMotion,setBartStyle,setBartAttr} from './zoom_stability.js';
// BART UI CORE V13 (V12 geometry preserved): viewport / scroll / load diagnostics.
// This code never changes node position, saved node dimensions, connections,
// serialized widget values, model inference, or backend settings.
// Nodes 2.0 must see a growable DOM widget, NOT a fixed computeSize row.
function isBartVueNodes2() {
  return globalThis.LiteGraph?.vueNodesMode === true;
}

const protectedWidgets = new WeakSet();
const witnessedRoots = new Set();
let bannerDisplayed = false;

function rootOf(widget) {
  const root = widget?.__bartRoot ?? widget?.element ?? widget?.inputEl;
  return root instanceof HTMLElement ? root : null;
}
function visibleViewport(root) {
  // The actual ComfyUI wrapper is responsible for placement. Keep the studio
  // inside that wrapper and let scrolling remain inside the studio only.
  root.style.boxSizing = 'border-box';
  root.style.minWidth = '0';
  root.style.minHeight = '0';
  root.style.maxWidth = '100%';
  root.style.maxHeight = '100%';
  root.style.width = '100%';
  root.style.height = '100%';
  // Scrolling belongs to the inner body, never to the DOM widget host.
  root.style.overflow = 'hidden';
  root.style.overscrollBehavior = 'contain';
  root.dataset.bartUIVersion = '11';
}
// Pause only decorative CSS animation during a zoom burst. Do not hide
// nodes, override native transforms or force GPU-backed layers.
const motionRoots=new WeakSet();
function installMotionProtection(root){
 if(motionRoots.has(root))return;motionRoots.add(root);
 const scope=root.shadowRoot??root;
 const el=document.createElement('style');el.dataset.bartMotionCss='531';
 const selector=root.shadowRoot?':host([data-bart-motion="1"])':'[data-bart-motion="1"]';
 el.textContent=
  `${selector} *,${selector} *::before,${selector} *::after{animation-play-state:paused!important;transition:none!important;backdrop-filter:none!important;-webkit-backdrop-filter:none!important;}` +
  `${selector} svg.emerald-outline,${selector} svg.ruby-outline,${selector} svg.amber-outline,${selector} .emerald-comet,${selector} .ruby-comet,${selector} .amber-comet{visibility:hidden!important;}` +
  `[data-bart-scroll-body]{contain:layout style paint;}`;
 scope.append(el);
}
function retainToolbar(root) {
  // The first studio header remains visible in scrollable panels. This also
  // fixes the symptom in which AUTO H3 is visible but the title is hidden.
  const tree = root.shadowRoot ?? root;
  const header = tree.querySelector('main > header, [data-bart-main-title], [data-bartMainTitle]');
  if (!header || header.dataset.bartStickyV12) return;
  header.dataset.bartStickyV12 = '1';
  header.style.position = 'sticky';
  header.style.top = '0px';
  header.style.zIndex = '11';
  if (!header.style.background && !header.style.backgroundColor) {
    header.style.background = 'linear-gradient(115deg,#182637,#252641 58%,#342431)';
    header.style.borderRadius = '8px';
  }
  header.style.isolation = 'isolate';
  // UI build indicator is rendered by studio_chrome_v12.js; no extra marker.

}
function revealStart(root) {
  const reset = () => { if (root.isConnected && root.scrollTop > 0) root.scrollTop = 0; };
  queueMicrotask(reset);
  for (const delay of [0, 100, 450]) setTimeout(reset, delay);
}
function notice() {
  if (bannerDisplayed) return;
  bannerDisplayed = true;
  const tag = document.createElement('div');
  tag.setAttribute('data-bart-ui-status', '11');
  tag.textContent = 'BART UI R53 · STABILITA';
  tag.style.cssText = 'position:fixed;left:50%;top:12px;transform:translateX(-50%);z-index:2147483640;padding:8px 14px;border:1px solid #38bdf8;border-radius:8px;background:#111827;color:#e0e7ff;box-shadow:0 4px 18px #0008;font:700 13px system-ui;pointer-events:none;';
  document.body.append(tag);
  setTimeout(() => tag.remove(), 5000);
}

// V12: DOM widget sizing compatibility for Nodes 1.0 AND Nodes 2.0.
// V11 only changed getMinHeight/getMaxHeight. In Nodes 1.0 several older BART
// panels ALSO override widget.computeSize() with fixed values. That legacy
// value was still 1000/1100px and left the footer stranded above the node end.
// Keep the native minimum (no forced node growth); ask layout to fill the
// available space via preferred percentage height and legacy computeSize.
const BART_RESIZABLE_STUDIOS = new Set([
  'BartKreaImageStudio','BartH3ReferenceStudio','BartNativeScriptStudioV3',
  'BartSystemMonitorAll','BartH3QualityMasterV05',
  'BartNativeCinemaIntegratedV3','BartCinemaUpscale','BartVideoJoin',
  'BartV31LivePreviewSettings','BartV31RefinerSettings',
  'BartV31EnhancementsPanel','BartCinemaProgress','BartCinemaPlayback',
  'BartCharacterMemoryGallery','BartV3CinemaOutput',
]);
// A stable reserve for the top title/ports and lower node frame. At a saved
// 1000px node, the DOM view should not extend beyond the node itself.
function availableHeight(node, widget) {
  const nodeH = Number(node.size?.[1]);
  if (!Number.isFinite(nodeH) || nodeH < 180) return null;
  const ports = document.documentElement.dataset.bartFilmMode==='1' ? 0 : Math.max(node.inputs?.length || 0, node.outputs?.length || 0);
  const safeTop = Math.max(72, Math.min(540, 45 + ports * 13));
  const currentY = Number(widget.y);
  const top = Number.isFinite(currentY) && currentY >= 42 && currentY < nodeH - 120
    ? Math.max(currentY, 42) : safeTop;
  // Reserve footer of canvas node, widget padding, possible slot line.
  return Math.max(84, Math.floor(nodeH - top - 24));
}
// In Vue Nodes 2.0 the node body is a CSS widget-grid/flex layout, not a
// LiteGraph canvas overlay. The original widget may NOT be marked growable;
// the grid therefore needs a real minimum height to reserve the saved area.
// This is derived from the user-saved node height and independent of widget.y,
// which has different semantics in Canvas and Vue modes.
function vueAvailableHeight(node) {
  const nodeH = Number(node?.size?.[1]);
  if (!Number.isFinite(nodeH) || nodeH < 180) return null;
  const ports = document.documentElement.dataset.bartFilmMode==='1' ? 0 : Math.max(node.inputs?.length || 0, node.outputs?.length || 0);
  const reservedTop = Math.max(96, Math.min(600, 56 + ports * 18));
  return Math.max(84, Math.floor(nodeH - reservedTop - 34));
}

const sizingState = new WeakMap();
function installSavedHeight(node, widget, root) {
  const kind = String(node?.comfyClass ?? node?.type ?? '');
  if (!BART_RESIZABLE_STUDIOS.has(kind) || root.dataset.bartFooterFrame !== '12' || !widget.options) return;
  let state = sizingState.get(widget);
  if (!state) {
    state = {
      min: widget.options.getMinHeight,
      max: widget.options.getMaxHeight,
      pref: widget.options.getHeight,
      wrappedCompute: null,
      sourceCompute: null,
    };
    sizingState.set(widget, state);
    // Never demand the full node height as a MINIMUM: that can recursively
    // inflate LGraphNode's layout when inputs/slots are positioned again.
    widget.options.getMinHeight = (...args) => {
      const val = Number(state.min?.apply(widget.options,args));
      const original = Number.isFinite(val) && val > 0 ? val : 100;
      const available = availableHeight(node,widget);
      if (isBartVueNodes2()) {
        // A growable WidgetGrid row needs a small FLOOR, not the whole height.
        // Vue allocates the remaining node body to it automatically.
        return 110;
      }
      return available === null ? original : Math.max(50,Math.min(original,available));
    };
    widget.options.getMaxHeight = (...args) => {
      const old = Number(state.max?.apply(widget.options,args));
      if (isBartVueNodes2()) return undefined;
      const desired = availableHeight(node,widget) || 100;
      return Math.max(Number.isFinite(old)?old:0, desired);
    };
    // The modern layout's preferred height is the entire free widget area.
    widget.options.getHeight = () => '100%';
    root.style.setProperty('--comfy-widget-height','100%');
    root.dataset.bartWidgetFill = '12';
  }
  // ComfyUI frontend 1.61.13: getWidgetSizing checks computeSize FIRST.
  // Its presence makes a Vue WidgetGrid row FIXED (flex-none), even when
  // computeLayoutSize would otherwise declare a growable DOM widget.
  // Canvas/Nodes 1.0 must retain computeSize. Expose it only in Canvas mode;
  // Vue sees undefined and uses DOMWidgetImpl.computeLayoutSize => growable.
  // Use a property accessor rather than repeatedly assigning computeSize:
  // several BART studios assign their legacy computeSize AFTER addDOMWidget.
  if (!state.computeAdapterInstalled) {
    const descriptor = Object.getOwnPropertyDescriptor(widget, 'computeSize');
    state.sourceCompute = widget.computeSize;
    state.wrappedCompute = function(width) {
      const native = typeof state.sourceCompute === 'function'
        ? state.sourceCompute.call(this, width) : undefined;
      const h = availableHeight(node,widget);
      const w = Array.isArray(native) && Number.isFinite(+native[0]) ? +native[0]
        : (Number.isFinite(+width) ? +width : node.size?.[0] || 500);
      const nativeH = Array.isArray(native) && Number.isFinite(+native[1]) ? +native[1] : 100;
      return [w, kind === 'BartV3CinemaOutput' ? Math.max(h ?? 0, nativeH) : (h ?? nativeH)];
    };
    try {
      Object.defineProperty(widget, 'computeSize', {
        configurable: true,
        enumerable: descriptor?.enumerable ?? true,
        get() { return isBartVueNodes2() ? undefined : state.wrappedCompute; },
        set(next) {
          if (typeof next === 'function' && next !== state.wrappedCompute) {
            state.sourceCompute = next;
          }
        },
      });
      state.computeAdapterInstalled = true;
    } catch (error) {
      console.warn('[BART UI V13.5] Cannot install Vue/Canvas sizing bridge:', node.id, error);
      widget.computeSize = state.wrappedCompute;
    }
  }
}


const r8Decorated=new WeakSet();
function installR8Decorations(root,node){
 if(r8Decorated.has(root))return;r8Decorated.add(root);
 const scope=root.shadowRoot??root,kind=node.comfyClass??node.type;
 const palette={BartKreaImageStudio:'#dc8798',BartH3ReferenceStudio:'#bb96d9',BartNativeScriptStudioV3:'#85c9ab',BartCzechPromptStudio:'#85c9ab',BartNativeCinemaIntegratedV3:'#8cb5e7',BartV31LivePreviewSettings:'#d5b77c',BartV31EnhancementsPanel:'#8acacb',BartV31RefinerSettings:'#d7a58d',BartCinemaUpscale:'#b2c4dc',BartVideoJoin:'#e6a1cb',BartCharacterMemoryGallery:'#a9a0ff'};
 const edge=palette[kind]??'#9aafc9';root.dataset.bartR8Decor='1';
 const prefix=root.shadowRoot?':host([data-bart-r8-decor])':'[data-bart-r8-decor]';
 const css=document.createElement('style');css.textContent=`${prefix} button:not(:focus-visible),${prefix} summary:not(:focus-visible){outline:1px solid ${edge}85!important;outline-offset:-1px!important}${prefix} button:focus-visible,${prefix} summary:focus-visible{outline:2px solid ${edge}!important;outline-offset:1px!important}${prefix} summary[data-bart-drawer-icon]::before{content:attr(data-bart-drawer-icon);display:inline-block;flex:0 0 auto;margin-right:8px;color:${edge};font-family:'Segoe UI Symbol','Arial Unicode MS',sans-serif;font-size:15px;line-height:1;text-align:center;min-width:16px}${prefix} summary[data-bart-drawer-icon]{justify-content:flex-start!important}${prefix} summary[data-bart-drawer-icon]::after{margin-left:auto}`;
 scope.append(css);
 const icon=(t)=>{t=t.toLowerCase();if(/lora|model|encoder|vae|profil/.test(t))return '◈';if(/fotograf|picture|image|obraz|reference|referenc/.test(t))return '▧';if(/audio|zvuk|dialog/.test(t))return '♫';if(/video|přehr|playback|film|klip|clip/.test(t))return '▣';if(/timeline|čas|progress|průběh/.test(t))return '◴';if(/scénář|prompt|script|text/.test(t))return '▤';if(/rozlišení|resolution|upscale|hires/.test(t))return '⛶';if(/ulož|save|export|projekt|project/.test(t))return '▣';if(/seed|sampl|gener|motor|engine/.test(t))return '✦';if(/mask/.test(t))return '⬒';return '⚙';};
 const scan=()=>{for(const h of scope.querySelectorAll('summary')){if(h.hasAttribute('data-bart-drawer-icon'))continue;const t=h.textContent.trim();if(/^[♟🎬▤◉▧◈⚙✦⬒⛶♫▣◴]/u.test(t))continue;h.dataset.bartDrawerIcon=icon(t);}};
 scan();let pending=false;const obs=new MutationObserver(records=>{if(pending||!records.some(r=>[...r.addedNodes].some(n=>n.nodeType===1&&(n.matches?.('summary')||n.querySelector?.('summary')))))return;pending=true;queueMicrotask(()=>{pending=false;scan();});});obs.observe(scope,{childList:true,subtree:true});const old=node.onRemoved;node.onRemoved=function(){obs.disconnect();return old?.apply(this,arguments);};
}

export function protectBartWidget(node, widget) {
  const type = String(node?.comfyClass ?? node?.type ?? '');
  if (!type.startsWith('Bart') || !widget) return false;
  if (protectedWidgets.has(widget)) {
    const root = rootOf(widget);
    if (root) {installSavedHeight(node,widget,root); observeStudioFrame(node,widget,root);}
    return false;
  }
  const root = rootOf(widget);
  if (!root) return false;
  protectedWidgets.add(widget);
  widget.__bartRoot = root;
  widget.__bartGeometryV12 = true;
  if(widget.options&&widget.options.hideOnZoom!==false)widget.options.hideOnZoom=false;
  // Keep the native DOMWidgetImpl.computeLayoutSize intact; the sizing bridge
  // exposes it in Vue and keeps computeSize for legacy Canvas.
  visibleViewport(root);
  installMotionProtection(root);
  installR8Decorations(root,node);
  // The UI's outer widget is a viewport, never the scroller.
  // Fit that viewport into the original saved node height.
  installSavedHeight(node, widget, root);
  if (!root.dataset.bartFooterFrame) retainToolbar(root);
  revealStart(root);
  witnessedRoots.add({node,widget,root});
  if(bartViewportSettling())setBartAttr(root,'data-bart-motion','1');
  observeStudioFrame(node,widget,root);
  notice();
  console.info('[BART UI V13] mounted:', {nodeId:node.id,type,widget:widget.name});
  node.setDirtyCanvas?.(true,true);
  return true;
}

// R9: match the real rendered Control Studio bottom, even when Vue allocates
// a fixed-height widget row. No graph resize or saved widget changes.
const frameAdjustments=new WeakMap();
const frameObservers=new WeakMap();
let frameTimer=null;
let referenceGap=null,referenceGraph=null;

// All layout decisions use local CSS pixels, never the zoomed viewport.
// offsetParent chains may skip wrapper elements or cross shadow hosts.
function offsetChain(el){
 const map=new Map();let y=0,steps=0;
 for(let e=el;e&&steps++<64;){
   map.set(e,y);
   if(!Number.isFinite(e.offsetTop))return map;
   y+=e.offsetTop;
   const parent=e.offsetParent;
   if(!parent)break;
   y+=Number(parent.clientTop)||0;e=parent;
 }
 return map;
}
export function localTop(el,host){
 if(el===host)return 0;
 const a=offsetChain(el),b=offsetChain(host);
 for(const [parent,y] of a)if(b.has(parent))return y-b.get(parent);
 // Compatibility fallback for a native renderer with a different
 // offset-parent tree. Read only once after motion and round to CSS px.
 const r=el.getBoundingClientRect?.(),h=host.getBoundingClientRect?.();
 const scale=h?.width/host.offsetWidth;
 if(!r||!h||!Number.isFinite(scale)||scale<.05||scale>8)return null;
 return Math.round((r.top-h.top)/scale);
}
function cssHeight(el,host){
 if(Number.isFinite(el.offsetHeight)&&el.offsetHeight>0)return el.offsetHeight;
 const scale=host.getBoundingClientRect?.().width/host.offsetWidth;
 const r=el.getBoundingClientRect?.();
 return r&&Number.isFinite(scale)&&scale>.05?Math.round(r.height/scale):0;
}
const isBody=el=>el.matches?.('[data-testid^="node-body"],.node-body,.node-slots');
function findHost(root){return root.closest?.('.lg-node,.litegraph-node,[data-node-id]')??null;}
function findMain(root){return root.shadowRoot?.querySelector('main')??root;}
function findFooter(main){return main.querySelector?.(':scope > footer, :scope > [data-bart-footer="1"]')??null;}
function requestStudioFit(){
 if(frameTimer!==null)return;
 frameTimer=setTimeout(()=>{frameTimer=null;if(document.hidden)return;if(bartViewportSettling()){requestStudioFit();return;}fitStudioFrames();},320);
}
function observeStudioFrame(node,widget,root){
 const host=findHost(root),main=findMain(root),footer=findFooter(main),parent=root.parentElement;
 const previous=frameObservers.get(root);
 if(previous?.host===host&&previous?.main===main&&previous?.footer===footer&&previous?.parent===parent)return;
 previous?.observer?.disconnect();
 if(previous&&(previous.host!==host||previous.parent!==parent))releaseFrame(root);
 const observer=typeof ResizeObserver==='function'&&host?new ResizeObserver(requestStudioFit):null;
 if(observer)for(const e of new Set([host,parent,root,main,footer]))if(e)observer.observe(e);
 frameObservers.set(root,{host,main,footer,parent,observer});
 if(!previous){
   const old=node.onRemoved;node.onRemoved=function(){
     frameObservers.get(root)?.observer?.disconnect();frameObservers.delete(root);
     releaseFrame(root);for(const item of witnessedRoots)if(item.root===root)witnessedRoots.delete(item);
     return old?.apply(this,arguments);
   };
 }
 requestStudioFit();
}
// v5.32: Never mutate DOM attributes or re-run layout fit on zoom/pan;
// toggling attributes on 15 Shadow DOMs during wheel zoom forces Chromium to drop/re-rasterize GPU tiles (flicker).
onBartViewportMotion(active=>{
 if(active)return;
 for(const i of witnessedRoots){
   if(i.root.getAttribute('data-bart-motion')!==null)i.root.removeAttribute('data-bart-motion');
 }
});
window.addEventListener('bart:film-mode',requestStudioFit);
document.addEventListener('visibilitychange',()=>{if(!document.hidden)requestStudioFit();});

function frameGeometry(item){
 const {node,root}=item;if(!root.isConnected||!node.graph)return null;
 const host=findHost(root);if(!host||host===root)return null;
 const main=findMain(root),footer=findFooter(main);
 const h=cssHeight(host,host),r=localTop(root,host),mainY=localTop(main,host);
 if(h<180||r===null||mainY===null||r< -10||r>=h)return null;
 const mainBottom=mainY+cssHeight(main,host);
 const footerY=footer?localTop(footer,host):mainY;
 const footerBottom=footerY===null?mainBottom:(footer?footerY+cssHeight(footer,host):mainBottom);
 // The expected footer inset is the panel's own padding/border, not a
 // potentially stale actual footer rectangle (e.g. a short grid).
 let inset=mainBottom-footerBottom;
 if(footer&&typeof getComputedStyle==='function'){
   const computed=getComputedStyle(main);
   inset=(parseFloat(computed.paddingBottom)||0)+(parseFloat(computed.borderBottomWidth)||0);
 }
 inset=Math.max(0,Math.min(64,Math.round(inset)));
 return {root,host,main,footer,h,r,mainY,mainBottom,footerBottom,inset,node};
}
function releaseFrame(root){
 const state=frameAdjustments.get(root);if(!state)return;
 for(const [el,props] of state)for(const [key,value,priority] of props){
   if(value)setBartStyle(el,key,value,priority);else if(el.style.getPropertyValue(key))el.style.removeProperty(key);
 }
 frameAdjustments.delete(root);
}
function setFrame(root,el,key,value){
 let state=frameAdjustments.get(root);if(!state){state=new Map();frameAdjustments.set(root,state);}
 let props=state.get(el);if(!props){props=[];state.set(el,props);}
 if(!props.some(p=>p[0]===key))props.push([key,el.style.getPropertyValue(key),el.style.getPropertyPriority(key)]);
 setBartStyle(el,key,value,'important');
}
function fitStudioFrames(){
 const items=[...witnessedRoots].filter(i=>i.node.graph&&i.root.isConnected&&i.root.dataset.bartFooterFrame==='12');
 if(!isBartVueNodes2()||document.documentElement.dataset.bartFilmMode!=='1'){
   for(const i of witnessedRoots)releaseFrame(i.root);referenceGap=null;referenceGraph=null;return;
 }
 const control=items.find(i=>i.node.type==='BartV31EnhancementsPanel'&&i.node.properties?.bart_control_studio);
 const graph=items[0]?.node.graph;if(referenceGraph!==graph){referenceGraph=graph;referenceGap=null;}
 const ref=control&&frameGeometry(control);
 if(ref){
   const gap=ref.h-ref.footerBottom;
   if(Number.isFinite(gap)&&gap>=0&&gap<=96)referenceGap=Math.round(gap);
 }
 // If Control Studio was culled before it could be measured, defer rather
 // than guess a gap. Previously measured anchor survives native remount.
 if(referenceGap===null)return;
 // Read all geometry before writing to avoid interleaved layout/repaint.
 const frames=[];
 for(const i of items){
   const kind=i.node.comfyClass??i.node.type;
   if(i===control||kind==='BartV31LivePreviewSettings'||!BART_RESIZABLE_STUDIOS.has(kind))continue;
   const g=frameGeometry(i);if(!g)continue;
   const height=Math.round(g.h-g.r-referenceGap+g.inset-(g.mainY-g.r));
   if(height<110)continue;
   const target=g.h-referenceGap+g.inset;
   // Even if node.size didn't change, a remounted wrapper or revised
   // slot-row/inner padding can shift the footer. Recheck actual geometry.
   const wrappers=[];
   for(let el=g.root.parentElement;el&&el!==g.host;el=el.parentElement){
     if(isBody(el)||el.children.length!==1)break;
     const top=localTop(el,g.host);if(top===null)break;
     const needed=Math.ceil(target-top);if(needed<110)break;
     if(top+cssHeight(el,g.host)<target-1||frameAdjustments.get(g.root)?.has(el))wrappers.push([el,needed]);
   }
   frames.push({g,height,wrappers});
 }
 for(const {g,height,wrappers} of frames){
   // Idempotent writes only; no fit writes when existing footer already aligns.
   if(Math.abs(g.h-g.footerBottom-referenceGap)<=3)continue;
   const set=(el,key,value)=>setFrame(g.root,el,key,value);
   set(g.root,'height',height+'px');set(g.root,'max-height','none');set(g.root,'min-height','0');set(g.root,'flex-shrink','0');
   if(g.main!==g.root){set(g.main,'height','100%');set(g.main,'max-height','none');}
   if(g.footer)set(g.footer,'margin-top','auto');
   for(const [el,needed] of wrappers){set(el,'height',needed+'px');set(el,'max-height','none');set(el,'flex-shrink','0');}
 }
}
// No viewport-driven screen measurements or repeated writes. Native
// ResizeObserver reports layout changes; the end of zoom checks remounts.

export function diagnoseBartPanels() {
  const records = [];
  for (const item of witnessedRoots) {
    const {node,widget,root} = item;
    if (!node.graph || !root.isConnected) { witnessedRoots.delete(item); continue; }
    const r = root.getBoundingClientRect();
    const p = root.parentElement?.getBoundingClientRect();
    const nodeEl = root.closest('.lg-node, .litegraph-node');
    const nr = nodeEl?.getBoundingClientRect();
    records.push({id:node.id, type:node.type, widget:widget.name, mounted:root.isConnected,
      top:Math.round(r.top), height:Math.round(r.height), parentTop:p&&Math.round(p.top),
      nodeTop:nr&&Math.round(nr.top), scroll:root.scrollTop, cssHeight:root.style.height,
      nodeHeight:Number(node.size?.[1]) || null, widgetY:widget.y,
      computedHeight:widget.computedHeight ?? null,
      requestedHeight:availableHeight(node,widget),
      requestedVueHeight:vueAvailableHeight(node),
      hasComputeSize:typeof widget.computeSize === 'function',
      layoutSize:widget.computeLayoutSize?.() ?? null,
      minHeight:widget.options?.getMinHeight?.()??null,
      parentHeight:root.parentElement?.getBoundingClientRect?.().height ?? null,
      parentClass:root.parentElement?.className ?? null,
      scrollBodyHeight:(root.shadowRoot ?? root).querySelector?.('[data-bart-scroll-body]')?.clientHeight ?? null,
      scrollBodyTop:(root.shadowRoot ?? root).querySelector?.('[data-bart-scroll-body]')?.scrollTop ?? null,
      vueMode:!!globalThis.LiteGraph?.vueNodesMode});
  }
  return records;
}

export function resetBartPanelScroll(node) {
  for (const widget of node?.widgets ?? []) {
    if (!widget.__bartGeometryV12) continue;
    const root = rootOf(widget);
    if (root?.isConnected && root.scrollTop > 0) root.scrollTop = 0;
  }
}
if (typeof window !== 'undefined') {
  window.BART_UI_V13_DIAGNOSTICS = diagnoseBartPanels;
  window.BART_UI_NODES2_DIAGNOSTICS = diagnoseBartPanels;
}
