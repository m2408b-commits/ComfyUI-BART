import { api } from '../../scripts/api.js';
import {applyBartStudioChrome} from './studio_chrome_v13.js';
import {app} from '../../scripts/app.js';
let bartFooterSequence = 0;
// Sdílené vizuální prvky a logo pro všechny uzly ComfyUI-BART

export function createBartFooter() {
    const footer = document.createElement("div");
    footer.dataset.bartFooter = "1";
    footer.style.cssText = `
        display: flex;
        justify-content: flex-end;
        align-items: center;
        flex: 0 0 auto;
        width: 100%;
        box-sizing: border-box;
        grid-column: 1 / -1;
        min-height: 28px;
        padding: 3px 4px;
        pointer-events: none;
        border-top: 1px solid #222736;
    `;

    const gradientId = `bartReferenceGrad${++bartFooterSequence}`;
    footer.innerHTML = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 220 72" width="66" height="22" style="display:block; opacity:0.95;">
  <defs>
    <linearGradient id="${gradientId}" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#38bdf8"/>
      <stop offset="55%" stop-color="#818cf8"/>
      <stop offset="100%" stop-color="#f43f5e"/>
    </linearGradient>
  </defs>
  <rect x="2" y="2" width="216" height="68" rx="14" fill="#0d1017" stroke="url(#${gradientId})" stroke-width="4"/>
  <g transform="translate(34, 16) skewX(-12)">
    <!-- B -->
    <path d="M 4 0 H 24 C 31 0 35 3.5 35 9.5 C 35 13.8 32.5 17 28.5 18.5 C 33.5 19.8 36.5 23.5 36.5 28.8 C 36.5 35.5 31.8 40 24.5 40 H 4 Z M 13 7.5 V 15.8 H 22.5 C 25.2 15.8 26.8 14.3 26.8 11.6 C 26.8 9 25.2 7.5 22.5 7.5 Z M 13 22.8 V 32.5 H 23.2 C 26.2 32.5 28 30.8 28 27.6 C 28 24.5 26.2 22.8 23.2 22.8 Z" fill="url(#${gradientId})"/>
    <!-- A -->
    <path d="M 55 0 H 65 L 80 40 H 70.5 L 67.4 31 H 52.6 L 49.5 40 H 40 Z M 64.8 23.5 L 60 9.5 L 55.2 23.5 Z" fill="url(#${gradientId})"/>
    <!-- R -->
    <path d="M 86 0 H 107 C 114.5 0 119 4.2 119 11.5 C 119 17 116 21 110.8 22.6 L 120 40 H 110 L 101.8 23.8 H 95 V 40 H 86 Z M 95 7.8 V 16.5 H 105.5 C 108.5 16.5 110.2 14.8 110.2 12.1 C 110.2 9.4 108.5 7.8 105.5 7.8 Z" fill="url(#${gradientId})"/>
    <!-- T -->
    <path d="M 124 0 H 158 V 8 H 145.5 V 40 H 136.5 V 8 H 124 Z" fill="url(#${gradientId})"/>
  </g>
</svg>`;
    return footer;
}

export const BART_LOGO_URL = new URL("./assets/bart_logo.svg", import.meta.url).href;


// CINEMA V2.1: original BART palette, isolated presentation-only helpers.
export const BART_HEADER_COLOR = '#1b1f2a';
export const BART_BODY_COLOR = '#12151e';
export const BART_TAG = '𝘽𝘼𝙍𝙏';
export const BART_HEADER_HEIGHT = 20;
export const BART_FOOTER_HEIGHT = 28;
export const BART_CHROME_HEIGHT = BART_HEADER_HEIGHT + BART_FOOTER_HEIGHT;
export function createBartTopLabel() {
    const badge = document.createElement('span');
    badge.dataset.bartTopLabel = '1';
    badge.textContent = BART_TAG;
    badge.style.cssText = 'display:inline-flex;align-items:center;justify-content:flex-end;flex:0 0 auto;margin-left:auto;padding:0 4px;color:#c4cce1;font:italic 800 11px/16px system-ui,sans-serif;letter-spacing:0;white-space:nowrap;pointer-events:none;';
    return badge;
}
export function createBartHeader() {
    const header = document.createElement('div');
    header.dataset.bartHeader = '1';
    header.style.cssText = `display:flex;justify-content:flex-end;align-items:center;box-sizing:border-box;width:100%;height:${BART_HEADER_HEIGHT}px;flex:0 0 ${BART_HEADER_HEIGHT}px;grid-column:1/-1;pointer-events:none;`;
    header.append(createBartTopLabel());
    return header;
}
export function createBartImageFooter() {
    const footer = document.createElement('div');
    footer.dataset.bartFooter = '1';
    footer.style.cssText = `display:flex;justify-content:flex-end;align-items:center;box-sizing:border-box;width:100%;height:${BART_FOOTER_HEIGHT}px;flex:0 0 ${BART_FOOTER_HEIGHT}px;grid-column:1/-1;padding:2px 4px;border-top:1px solid #222736;pointer-events:none;`;
    const img = document.createElement('img');
    img.src = BART_LOGO_URL;
    img.alt = 'BART';
    img.width = 66; img.height = 22;
    img.style.cssText = 'display:block;width:66px;height:22px;object-fit:contain;opacity:.95;pointer-events:none;';
    footer.append(img);
    return footer;
}
// BART UI V7 — non-invasive DOM handling.
// Each studio owns its own HTML header, height, scrolling and interactions.
// ComfyUI DOMWidgetImpl owns the element placement, size and pointer events.
// No global CSS/padding/height/pointer overrides; no injected resize grip.
export function prepareBartSurface(node, root) {
  if (!node || !root || !root.dataset) return;
  const kind = String(node.comfyClass ?? node.type ?? '');
  if (!kind.startsWith('Bart')) return;
  root.dataset.bartGeometryVersion = '8';
}

// Compatibility export retained for older modules; native ComfyUI resize is used.
export function addBartResizeHandle(_node, _root) {}

export function brandBartPanel(node, root) {
  if (!node || !root) return;
  prepareBartSurface(node, root);
  root.dataset.bartBrandPanel = '13';
  applyBartStudioChrome(node, root);
  node.__bartBrandPanel = true;
  installV3Surface(node,root);
}

const v3Surfaces=new Map();let v3Listeners=false;
function installV3Surface(node,root){
 if(root.dataset.bartV3Surface)return;root.dataset.bartV3Surface='1';
 const scope=root.shadowRoot||root;const css=document.createElement('style');
 css.textContent=`
 :host, [data-bart-v3-surface], [data-bart-v3-surface] * {scrollbar-width:auto!important;}
 *::-webkit-scrollbar{width:24px!important;height:24px!important;}
 *::-webkit-scrollbar-track{background:#111b29;border-radius:8px;}
 *::-webkit-scrollbar-thumb{background-color:#58728d;background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='16' height='18'%3E%3Cpath d='M3 4H13M3 9H13M3 14H13' stroke='%23e4edf7' stroke-width='2' stroke-linecap='round'/%3E%3C/svg%3E");background-position:center;background-repeat:no-repeat;border:3px solid #111b29;border-radius:8px;min-height:44px;}
 *::-webkit-scrollbar-thumb:hover{background-color:#7898b8;}
 `;
 // Scope non-shadow styles to this panel, not the entire ComfyUI page.
 if(!root.shadowRoot)css.textContent=css.textContent.replaceAll('*::-webkit','[data-bart-v3-surface] *::-webkit');
 scope.append(css);
 const normalize=()=>{for(const b of scope.querySelectorAll('[data-bart-language] button')){for(const [k,v] of Object.entries({'font-family':'system-ui','font-size':'10px','font-weight':'700','line-height':'14px','padding':'5px','border-radius':'5px','min-height':'24px','min-width':'0','box-sizing':'border-box','box-shadow':'none'}))b.style.setProperty(k,v,'important');}};
 queueMicrotask(normalize);
 v3Surfaces.set(root,node);const old=node.onRemoved;node.onRemoved=function(){v3Surfaces.delete(root);return old?.apply(this,arguments);};
 if(!v3Listeners){v3Listeners=true;const set=id=>{for(const [r,n] of v3Surfaces){const yes=id!=null&&String(n.id)===String(id);r.dataset.bartV3Executing=yes?'1':'0';}};api.addEventListener('executing',e=>{const d=e.detail;set(d?.node??d?.display_node??(typeof d==='string'||typeof d==='number'?d:null));});for(const name of ['execution_start','execution_success','execution_error','execution_interrupted'])api.addEventListener(name,()=>set(null));}
}
