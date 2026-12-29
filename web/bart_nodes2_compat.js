import {app} from '../../scripts/app.js';
import {bartViewportSettling,setBartAttr} from './zoom_stability.js';
/* BART Nodes 2.0 compatibility v13.3 — browser geometry adapter.
 * Does not move/resize LGraphNode or alter its saved workflow. It makes a
 * conditional padding allowance ONLY if the Vue host places the panel above
 * the last real input/output socket. In Nodes 1.0 the CSS is left alone.
 * No backend calls, model changes, network, or new BART nodes.
 */
const originalPads = new WeakMap();
const adapted = new WeakMap();

export function isBartVueNodes2() {
  return globalThis.LiteGraph?.vueNodesMode === true;
}

function studioHeader(root) {
  const scope = root.shadowRoot ?? root;
  return scope.querySelector?.('main > header, header, [data-bart-main-title]') ?? null;
}
function lastPortLocalY(node) {
  const nY = Number(node?.pos?.[1]) || 0;
  const candidates = [];
  // The actual port positions are more reliable than an arbitrary slot count.
  for (const [slots, method] of [[node.inputs, 'getInputPos'],[node.outputs, 'getOutputPos']]) {
    if (!Array.isArray(slots) || typeof node[method] !== 'function') continue;
    for (let i=0; i<slots.length; i++) {
      try {
        const v = node[method](i);
        const y = Number(v?.[1]) - nY;
        if (Number.isFinite(y) && y >= 0 && y <= Number(node.size?.[1]) * 0.65) candidates.push(y);
      } catch { /* Older plugin implementations may lack connection geometry. */ }
    }
  }
  if (candidates.length) return Math.max(...candidates);
  const maxSlots = Math.max(node.inputs?.length || 0,node.outputs?.length || 0);
  return Math.min(400, 40 + maxSlots * 13);
}
/** Exported for bounded, deterministic geometry unit tests. */
export function calculateNodes2TopInset({nodeTop, headerTop, nodeWidth, visualWidth,
                                     contentScale, portBottom, basePadding = 0}) {
  const zoom = visualWidth / nodeWidth;
  if (![nodeTop,headerTop,nodeWidth,visualWidth,contentScale,portBottom,basePadding]
      .every(Number.isFinite) || zoom < 0.08 || zoom > 4 || contentScale < 0.08 || contentScale > 4) {
    return 0;
  }
  // Below the native title and the last port. Never add scrollbars to the
  // outer frame; only the pre-existing middle section may scroll.
  const safeLogicalTop = Math.max(48,Math.min(450, portBottom + 14));
  const expectedHeaderTop = nodeTop + safeLogicalTop * zoom;
  const required = Math.max(0,(expectedHeaderTop - headerTop) / contentScale);
  return Math.round(Math.min(450,Math.max(0,required + basePadding)) * 100) / 100;
}

export function syncBartNodes2Geometry(node, root) {
  if (!node || !root || bartViewportSettling()) return false;
  const baseline = (originalPads.get(root) ?? Number.parseFloat(root.style.paddingTop)) || 0;
  if (!originalPads.has(root)) originalPads.set(root,baseline);
  if (isBartFilmMode() || !isBartVueNodes2()) {
    if (adapted.has(root)) {
      root.style.paddingTop = `${baseline}px`;
      root.dataset.bartNodes2Inset = '0';
      adapted.delete(root);
    }
    return false;
  }
  if (!root.isConnected) return false;
  const head = studioHeader(root);
  const el = root.closest?.('.lg-node, .litegraph-node, [data-node-id]');
  if (!head || !el) return false;
  const rootRect = root.getBoundingClientRect();
  const nodeRect = el.getBoundingClientRect();
  const headRect = head.getBoundingClientRect();
  const currentCorrection = adapted.get(root) || 0;
  const contentScale = root.offsetWidth > 0 ? rootRect.width / root.offsetWidth
    : nodeRect.width / Math.max(1,Number(node.size?.[0]) || 1);
  // Subtract our own previous padding before computing a new correction.
  // This prevents feedback/oscillation on repeated zoom or resize passes.
  const headerWithoutCorrection = headRect.top - currentCorrection * contentScale;
  const wantedTotal = calculateNodes2TopInset({
    nodeTop:nodeRect.top, headerTop:headerWithoutCorrection,
    nodeWidth:Number(node.size?.[0]),visualWidth:nodeRect.width,
    contentScale,portBottom:lastPortLocalY(node),basePadding:baseline,
  });
  const correction = Math.max(0,wantedTotal - baseline);
  if (Math.abs(correction - currentCorrection) < 0.8) return false;
  root.style.boxSizing='border-box';
  root.style.paddingTop=`${wantedTotal}px`;
  root.dataset.bartNodes2Inset=String(correction);
  adapted.set(root,correction);
  return true;
}

// UI-only display controller; graph topology is never touched.
let studioGraph=null, film=false, previousLinkMode=null, modeApplied=false, settingBusy=false;
const KEY='Comfy.LinkRenderMode', HIDDEN=-1;
function setting(){return app.extensionManager?.setting;}
function readLinkMode(){try{const v=setting()?.get?.(KEY)??app.ui?.settings?.getSettingValue?.(KEY)??app.canvas?.links_render_mode;return Number.isFinite(v)?v:null;}catch{return null;}}
function writeLinkMode(value){try{const api=setting();let r;if(typeof api?.set==='function')r=api.set(KEY,value);else if(typeof app.ui?.settings?.setSettingValue==='function')r=app.ui.settings.setSettingValue(KEY,value);else if(app.canvas&&'links_render_mode' in app.canvas)app.canvas.links_render_mode=value;else return false;Promise.resolve(r).catch(e=>{modeApplied=false;console.warn('[BART UI2 wiring]',e);});app.canvas?.setDirty?.(true,true);return true;}catch(e){console.warn('[BART UI2 wiring]',e);return false;}}
export function isBartFilmMode(){return film&&studioGraph===app.graph;}
export function bartWiringState(){return {film:isBartFilmMode(),linksHidden:readLinkMode()===HIDDEN,applied:modeApplied};}
function restore(){document.documentElement.removeAttribute('data-bart-film-mode');if(modeApplied&&readLinkMode()===HIDDEN&&previousLinkMode!==null)writeLinkMode(previousLinkMode);modeApplied=false;previousLinkMode=null;}
export function setBartFilmMode(graph,on){if(!graph||graph!==app.graph)return false;if(studioGraph!==graph){restore();studioGraph=graph;}film=!!on;if(film){setBartAttr(document.documentElement,'data-bart-film-mode','1');const v=readLinkMode();if(!modeApplied&&v!==null){previousLinkMode=v===HIDDEN?2:v;modeApplied=writeLinkMode(HIDDEN);}}else restore();syncFilmSlots();window.dispatchEvent(new Event('bart:film-mode'));return true;}
const style=document.createElement('style');style.id='bart-film-slots-ui2';style.textContent=`html[data-bart-film-mode="1"] [data-bart-film-ports="1"]{display:none!important;margin:0!important;padding:0!important;min-height:0!important;height:0!important;gap:0!important}html[data-bart-film-mode="1"] [data-bart-film-root="1"]{padding-top:0!important}`;document.head.append(style);
function syncFilmSlots(){if(studioGraph&&studioGraph!==app.graph){restore();studioGraph=null;film=false;}if(!isBartFilmMode()||bartViewportSettling())return;
 if(!modeApplied&&!settingBusy&&readLinkMode()!==null){settingBusy=true;previousLinkMode=readLinkMode()===HIDDEN?2:readLinkMode();modeApplied=writeLinkMode(HIDDEN);settingBusy=false;}
 for(const n of app.graph?._nodes??app.graph?.nodes??[]){if(!String(n.comfyClass??n.type??'').startsWith('Bart'))continue;
  for(const w of n.widgets??[]){const root=w.__bartRoot??w.element;if(!(root instanceof HTMLElement)||!root.isConnected)continue;
   setBartAttr(root,'data-bart-film-root','1');const host=root.closest('.lg-node,.litegraph-node,[data-node-id]');if(!host||!(n.inputs?.length||n.outputs?.length))continue;
   const body=root.closest('[data-testid^="node-body-"]')??host.querySelector('[data-testid="node-body-'+CSS.escape(String(n.id))+'"]');
   if(!body||!body.contains(root))continue;
   // Vue LGraphNode: NodeSlots is the first child of node-body, before NodeWidgets.
   // Only hide a preceding element, never any ancestor containing our widget.
   const first=body.firstElementChild;if(first&&first!==root&&!first.contains(root)&&!first.querySelector('input,textarea,select,button,[data-bart-film-root]'))setBartAttr(first,'data-bart-film-ports','1');
  }
 }
}
export function ensureBartFilmMode(graph){if(!graph||graph!==app.graph){syncFilmSlots();return;}if(studioGraph!==graph)setBartFilmMode(graph,true);else syncFilmSlots();}
