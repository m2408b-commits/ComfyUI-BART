import { app } from '../../scripts/app.js';
import { BART_LOGO_URL, BART_HEADER_COLOR, BART_BODY_COLOR, BART_TAG, BART_FOOTER_HEIGHT, createBartImageFooter } from './bart_brand.js';

const nativeTypes = new Set([]);
const studioTypes = new Set(['70ee82a8-00e2-4cc4-9a00-8a8a3f11c024','9ad24c09-5886-4d91-824f-26d16f08eb30','aa842f2a-0f0d-4c12-9724-8cf37f89d301','91ac4ef3-c2df-4d53-83af-c69019d31034']);
const managedTypes = new Set(['BartCinemaPlayback','BartCinemaProgress','BartKreaImageStudio','BartLiveVideoPreview','BartSystemMonitorAll','BartLiveMonitorGPU','BartLiveMonitorRAM','BartH3QualityMasterV05','BartCzechPromptStudio','BartNativeScriptStudioV3','BartH3ReferenceStudio','BartCinemaUpscale','BartVideoJoin','BartNativeCinemaIntegratedV3','BartNativeCinemaStudioV3','BartV3CinemaOutput','BartV3ReadMemory','BartV3StageClip','BartV31LivePreviewSettings','BartV31RefinerSettings','BartV31EnhancementsPanel',...studioTypes]);
const own = n => [n?.type,n?.comfyClass].some(t => typeof t === 'string' && (t.startsWith('Bart') || nativeTypes.has(t) || studioTypes.has(t)));
export const shouldBrand = n => Boolean(n?.properties?.bart_brand_v21 || own(n));
const seen = new WeakSet();
const marked = new WeakSet();
let artwork;
function imageFor(node) {
  if (!artwork) { artwork = new Image(); artwork.src = BART_LOGO_URL; }
  if (!artwork.complete) artwork.addEventListener('load', () => node.setDirtyCanvas?.(true,true), {once:true});
  return artwork;
}
function addCanvasBrand(node, drawFooter) {
  const previous = node.onDrawForeground;
  const img = drawFooter ? imageFor(node) : null;
  node.onDrawForeground = function(ctx) {
    const result = previous?.apply(this,arguments);
    if (!ctx || this.flags?.collapsed) return result;
    const w=Number(this.size?.[0]||0),h=Number(this.size?.[1]||0);
    if (!w || !h) return result;
    ctx.save();
    try {
      // Canvas mode: retain native title (and suffix). Place a small right-aligned
      // tag only if enough space remains, so socket labels and titles are safe.
      ctx.font='italic 900 13px system-ui, sans-serif';
      const title=String(this.title??'');
      const titleH=Number(globalThis.LiteGraph?.NODE_TITLE_HEIGHT||30);
      if (false) {
        ctx.fillStyle='#c4cce1';ctx.textAlign='right';ctx.textBaseline='middle';
        ctx.fillText(BART_TAG,w-12,-titleH/2);
      }
      if (drawFooter && !this.__bartBrandPanel && img?.complete && img.naturalWidth>0) {
        ctx.drawImage(img,Math.max(4,w-74),Math.max(4,h-26),66,22);
      }
    } finally {ctx.restore();}
    return result;
  };
}
export function applyBrand(node) {
  if (!shouldBrand(node)) return false;
  if (node.color!==BART_HEADER_COLOR) node.color=BART_HEADER_COLOR;
  if (node.bgcolor!==BART_BODY_COLOR) node.bgcolor=BART_BODY_COLOR;
  const title=String(node.title||node.comfyClass||node.type||'');
  if (!title.endsWith(BART_TAG)) node.title=title.trimEnd()+' '+BART_TAG;
  if (seen.has(node)) return true;
  seen.add(node);
  if (node.__bartBrandPanel) return true;
  // Native Cinema/final preview and BART studios own their own layout.
  // They receive in-flow chrome inside their existing DOM widget, not a second
  // widget, even if a delayed frontend registration has not yet finished.
  if (managedTypes.has(node.type) || managedTypes.has(node.comfyClass)) return true;
  if (typeof node.addDOMWidget==='function') {
    const footer=createBartImageFooter();
    const widget=node.addDOMWidget('bart_brand_footer_v21','div',footer,{
      serialize:false,hideOnZoom:false,getMinHeight:()=>BART_FOOTER_HEIGHT,getMaxHeight:()=>BART_FOOTER_HEIGHT
    });
    if(widget) {
      widget.computeSize=(width)=>[Number(width)||140,BART_FOOTER_HEIGHT];
      if(widget.options) widget.options.serialize=false;
      addCanvasBrand(node,false);
      // Only grow to the native computed minimum, never force a fixed size.
      try{const min=node.computeSize?.();if(min?.[1]>node.size?.[1])node.setSize?.([node.size[0],min[1]]);}catch{}
      return true;
    }
  }
  addCanvasBrand(node,true);
  return true;
}
function walk(graph,visited=new WeakSet()) {
  if(!graph||visited.has(graph))return;
  visited.add(graph);
  for(const node of Array.from(graph.nodes??graph._nodes??[])) {
    try{applyBrand(node);}catch(e){console.warn('[BART V2.1 branding]',e);}
    walk(node.subgraph,visited);
  }
}
function scan(){walk(app.graph);app.graph?.setDirtyCanvas?.(true,true);}
function schedule(){setTimeout(scan,1200);}
app.registerExtension({name:'BART.CinemaBrandSystemV21',afterConfigureGraph:schedule,afterLoadGraph:schedule,nodeCreated(node){if(marked.has(node))return;marked.add(node);setTimeout(()=>{if(node.graph)try{applyBrand(node);node.setDirtyCanvas?.(true,true);}catch(e){console.warn('[BART V2.1 branding]',e);}},1200);}});
