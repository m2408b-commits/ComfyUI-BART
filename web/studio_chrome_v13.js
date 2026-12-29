/* BART CINEMA UI V13 — unified Prompt Studio 25px typography of existing DOM widgets.
 * No node sockets, execution widgets, backend values or workflow layout are changed.
 * Keep live CZ/English controls and move existing BART artwork to the bottom right.
 */
import { BART_LOGO_URL } from './bart_brand.js';
import { api } from '../../scripts/api.js';

export const BART_UI_BUILD = 'BUILD UI V13.8';
const TITLES = Object.freeze({
  BartKreaImageStudio: 'BART Image Studio',
  BartH3ReferenceStudio: 'H3 Reference Studio',
  BartNativeScriptStudioV3: 'Czech Prompt Studio',
  BartCzechPromptStudio: 'Czech Prompt Studio',
  BartSystemMonitorAll: 'System Monitor',
  BartH3QualityMasterV05: 'H3 Quality Master',
  BartNativeCinemaIntegratedV3: 'H3 DIRECTOR CONSOLE',
  BartV3CinemaOutput: 'Clip Approval Studio',
  BartCinemaUpscale: 'H3 Cinema Upscale Studio',
  BartVideoJoin: 'Video Join Studio',
  BartV31LivePreviewSettings: 'Live Video Preview',
  BartV31RefinerSettings: 'Refine Mask Studio',
  BartV31EnhancementsPanel: 'Cinema Enhancements',
  BartCinemaProgress: 'Cinema Progress',
  BartCinemaPlayback: 'Cinema Playback',
  BartCharacterMemoryGallery: 'Character Memory',
});

// V13.7: styles MUST be inside each studio's ShadowRoot. Global CSS cannot
// cross a Shadow DOM boundary (the root cause of V13.6 missing accents).
const activeStudioRoots = new Map();
let activityListenersReady = false;
let activeNodeId = null;
const localStudioActivity = new Map();
const studioTypes = new Map();
let graphExecutionRunning = false;
const LIVE_AMBIENT_TYPES = new Set(['BartV31LivePreviewSettings','BartSystemMonitorAll']);

function setRunning(root, yes) {
  if (!root?.dataset) return;
  yes = !!yes || root.dataset.bartPromptLocalActive === '1';
  let effOn = true;
  try { effOn = localStorage.getItem('bart_effects_enabled') !== '0'; } catch {}
  root.dataset.bartRunningV137 = (effOn && yes) ? '1' : '0';
  root.dataset.bartV3Executing = yes ? '1' : '0';
  const scope = root.shadowRoot || root;
  const line = scope.querySelector?.('[data-bart-header-accent="13.7"]');
  if (line) line.dataset.running = (effOn && yes) ? '1' : '0';
}
function setActiveNode(id) {
  activeNodeId = id === undefined || id === null ? null : String(id).split(':')[0];
  for (const [key, roots] of activeStudioRoots) {
    for (const root of roots) {
      if (!root.isConnected && root.dataset.bartStudioChrome === '13.7') {
        roots.delete(root);
        continue;
      }
      setRunning(root, key === activeNodeId || localStudioActivity.get(key) === true);
    }
    if (!roots.size) activeStudioRoots.delete(key);
  }
}
function registerActivity(node, root) {
  const id = String(node.id);
  studioTypes.set(id,String(node.comfyClass ?? node.type ?? ''));
  if (!activeStudioRoots.has(id)) activeStudioRoots.set(id, new Set());
  activeStudioRoots.get(id).add(root);
  if(studioTypes.get(id)==='BartSystemMonitorAll'&&graphExecutionRunning)localStudioActivity.set(id,true);
  setRunning(root, activeNodeId === id || localStudioActivity.get(id) === true);
  const accent = (root.shadowRoot || root).querySelector('[data-bart-header-accent="13.7"]');
  if (accent && LIVE_AMBIENT_TYPES.has(studioTypes.get(id))) accent.dataset.bartAmbient = 'mirror';
  if (activityListenersReady) return;
  activityListenersReady = true;
  // V13.8: Some studios (Krea solo, Live Preview) are not represented by
  // the graph node ID during execution. They report their own actual lifecycle.
  window.addEventListener('bart:studio-activity', event => {
    const detail = event?.detail || {};
    if (detail.nodeId === undefined || detail.nodeId === null) return;
    const id = String(detail.nodeId);
    if (detail.active === true) localStudioActivity.set(id, true);
    else localStudioActivity.delete(id);
    for (const root of activeStudioRoots.get(id) || []) {
      setRunning(root, id === activeNodeId || localStudioActivity.get(id) === true);
    }
  });
  // Use real ComfyUI execution events. Never animate an idle/waiting node.
  // System Monitor samples during graph execution. Its bar represents
  // the active monitored session, not a per-node execution slot.
  const setGlobalSession = active => {
    graphExecutionRunning = !!active;
    for(const [id,type] of studioTypes) {
      if(type === 'BartSystemMonitorAll' || type === 'BartCinemaProgress') {
        if(active) localStudioActivity.set(id,true);
        else localStudioActivity.delete(id);
      }
    }
    setActiveNode(activeNodeId);
  };
  api.addEventListener('execution_start', () => {setActiveNode(null);setGlobalSession(true);});
  api.addEventListener('executing', event => {
    const value = event?.detail;
    const id = value?.node ?? value?.display_node ?? (typeof value === 'string' || typeof value === 'number' ? value : null);
    setActiveNode(id);
  });
  api.addEventListener('executed', event => {
    const id = event?.detail?.node ?? event?.detail?.display_node;
    if (id != null && String(id).split(':')[0] === activeNodeId) setActiveNode(null);
  });
  for (const name of ['execution_error','execution_interrupted','execution_success']) {
    api.addEventListener(name, () => {localStudioActivity.clear();setActiveNode(null);setGlobalSession(false);});
  }
}
function installAccentStyles(root) {
  const scope = root.shadowRoot || root;
  if (scope.querySelector('[data-bart-accent-style="13.7"]')) return;
  const css = makeEl(root, 'style');
  css.dataset.bartAccentStyle = '13.7';
  css.textContent = `
    @keyframes bart_v137_scan { from { transform: translateX(-120%); } to { transform: translateX(450%); } }
    [data-bart-header-accent="13.7"] {
      position:relative !important; display:block !important; box-sizing:border-box !important;
      width:100% !important; min-height:4px !important; height:4px !important;
      flex:0 0 4px !important; margin:7px 0 5px !important;
      border:0 !important; border-radius:999px !important; overflow:hidden !important;
      background:linear-gradient(90deg, #38bdf8 0%, #818cf8 52%, #f43f5e 100%) !important;
      opacity:1 !important; pointer-events:none !important;
    }
    [data-bart-header-accent="13.7"]::after {
      content:''; position:absolute; top:0; bottom:0; left:0; width:24%;
      background:linear-gradient(90deg,transparent,rgba(255,255,255,.9),transparent);
      transform:translateX(-120%); opacity:0;
    }
    [data-bart-header-accent="13.7"][data-running="1"]::after {
      opacity:.8; animation:bart_v137_scan 1.4s linear infinite;
    }
    /* Live Preview and System Monitor have an ambient two-way heartbeat,
       independent of the ComfyUI queue. Each light returns from the middle. */
    @keyframes bart_v1310_mirror_left {
      0%, 100% { transform:translateX(-125%); opacity:.2; }
      50% { transform:translateX(205%); opacity:.98; }
    }
    @keyframes bart_v1310_mirror_right {
      0%, 100% { transform:translateX(425%); opacity:.2; }
      50% { transform:translateX(95%); opacity:.98; }
    }
    [data-bart-header-accent="13.7"][data-bart-ambient="mirror"][data-running="1"]::after {
      width:30%; left:0; opacity:1; animation:bart_v1310_mirror_left 2.8s ease-in-out infinite;
    }
    [data-bart-header-accent="13.7"][data-bart-ambient="mirror"][data-running="1"]::before {
      content:'';position:absolute;inset:0 auto 0 0;width:30%;z-index:1;
      pointer-events:none;opacity:1;
      background:linear-gradient(90deg,transparent,rgba(248,250,252,.94),transparent);
      animation:bart_v1310_mirror_right 2.8s ease-in-out infinite;
    }
    @media(prefers-reduced-motion:reduce) {
      [data-bart-header-accent="13.7"][data-bart-ambient="mirror"][data-running="1"]::before,
      [data-bart-header-accent="13.7"][data-bart-ambient="mirror"][data-running="1"]::after { animation:none !important; opacity:.2; }
    }
    [data-bart-studio-header="13.7"]::after { content:none !important; display:none !important; }
    [data-bart-top-signature="1"] { font-size:11px !important; line-height:15px !important;
      font-weight:800 !important; transform:skewX(-4deg) !important; letter-spacing:0 !important; }
  `;
  if (scope instanceof ShadowRoot) scope.prepend(css);
  else root.prepend(css);
}
function ensureAccent(root, main, head, type) {
  const scope = root.shadowRoot || root;
  installAccentStyles(root);
  head.dataset.bartStudioHeader = '13.7';
  // H3 Director: the old stripe was a header::after pseudo-element. Hide it;
  // the new stripe is a separate fixed flex row BELOW the entire header.
  if (type === 'BartNativeCinemaIntegratedV3') head.style.borderBottom = '1px solid #4a5677';
  let line = [...main.children].find(el => el.dataset?.bartHeaderAccent === '13.7');
  if (!line) {
    line = makeEl(root, 'div');
    line.dataset.bartHeaderAccent = '13.7';
    line.setAttribute('role','presentation');
  }
  if (line.previousElementSibling !== head) head.after(line);
  if (LIVE_AMBIENT_TYPES.has(type)) line.dataset.bartAmbient='mirror';
  // Playback, Progress and Character Memory have legacy .line nodes. They
  // must not create a second independently scrolling/accented stripe.
  for (const old of [...main.children]) {
    if (old !== line && old.classList?.contains('line')) old.style.display='none';
  }
  // ShadowRoot stylesheet handles appearance, while these inline values also
  // keep the stripe visible if a browser delays applying the stylesheet.
  style(line,{display:'block',width:'100%',height:'4px',minHeight:'4px',flex:'0 0 4px',
    background:'linear-gradient(90deg,#38bdf8 0%,#818cf8 52%,#f43f5e 100%)',
    margin:'7px 0 5px',border:'0',borderRadius:'999px',overflow:'hidden'});
  return line;
}
function reduceTopSignature(head) {
  // Existing studio code can contain a separate signature in addition to the
  // signature added by the common chrome. Normalize all HEADER-ONLY brands.
  for (const el of head.querySelectorAll('[data-bart-top-signature="1"], .tag, .brand')) {
    if (el.dataset.bartUiMeta === '1') continue;
    if (!/b[aá]rt|𝘽𝘼𝙍𝙏/i.test(el.textContent || '')) continue;
    style(el,{fontSize:'11px',lineHeight:'15px',fontWeight:'800',letterSpacing:'0',
      fontStyle:'italic',transform:'skewX(-4deg)',color:'#cbd2e2'});
  }
}

const logoText = text => /^(?:b[aá]rt|𝘽𝘼𝙍𝙏)$/i.test(String(text || '').trim());
const logoImage = e => e?.tagName === 'IMG' && (/bart_logo\.svg/i.test(e.getAttribute('src') || '') || logoText(e.alt));
function makeEl(scope, tag) {
  const doc = scope?.ownerDocument || document;
  return doc.createElement(tag);
}
function style(el, obj) { for (const [k,v] of Object.entries(obj)) el.style[k] = v; }
function directChildren(el) { return [...(el?.children || [])]; }
function removeTopTextBrands(head) {
  for (const el of [...head.querySelectorAll('span,strong,b,em,i')]) {
    if (el.closest('[data-bart-ui-meta]')) continue;
    if (logoText(el.textContent) && !el.querySelector('button')) el.remove();
  }
}
function ensureFooter(root, main) {
  let footer = directChildren(main).find(x => x.tagName === 'FOOTER' || x.dataset?.bartFooter === '1') || null;
  if (!footer) footer = main.querySelector('footer, [data-bart-footer="1"]');
  // Legacy native panels use a plain DIV with the logo as their footer. Reuse it.
  if (!footer) footer = directChildren(main).find(x => x.tagName!=='HEADER' && !x.dataset?.bartMainTitle && [...x.querySelectorAll('img')].some(logoImage));
  if (!footer) {
    footer = makeEl(main, 'footer');
    footer.dataset.bartFooter = '1';
    main.append(footer);
  }
  style(footer, {display:'flex', alignItems:'center', justifyContent:'flex-end',
    width:'100%', boxSizing:'border-box', minHeight:'38px', padding:'6px 8px',
    borderTop:'1px solid #343d53', gap:'6px'});
  // Reuse and preserve pre-existing color logo, including inline SVG variants.
  const images = [...footer.querySelectorAll('img')].filter(logoImage);
  const svgLogo = footer.querySelector('svg');
  if (!images.length && !svgLogo) {
    const img = makeEl(main,'img');
    img.src = BART_LOGO_URL; img.alt = 'BART';
    footer.append(img); images.push(img);
  }
  for (const img of images) style(img,{display:'block',width:'100px',height:'30px',objectFit:'contain',marginLeft:'auto',opacity:'.96'});
  if (svgLogo) style(svgLogo,{width:'100px',height:'30px',marginLeft:'auto'});
  return footer;
}
function findLanguage(scope, head) {
  // Existing generic translation controls are live; never clone the buttons.
  const lang = scope.querySelector('[data-bart-language="1"]');
  if (lang) {
    if (lang.tagName === 'SPAN' && lang.querySelector('button')) return lang;
    const inner = lang.querySelector?.('button') ? lang : null;
    if (inner) return inner;
  }
  // Playback/Progress have their own working language handlers.
  return head?.querySelector('.lang') || null;
}
function headerTitle(head, type) {
  // Prompt Studio V3's original large title is a direct TEXT NODE, not a
  // <span>. V12 inserted an additional small title and left the original
  // large lettering on the right. Move the original into a styleable span,
  // instead of creating a second heading.
  const originalText = [...head.childNodes].find(n => n.nodeType === 3 &&
    /Czech\s+Prompt\s+Studio/i.test(n.textContent || ''));
  if (originalText) {
    const title = makeEl(head, 'span');
    title.textContent = originalText.textContent.trim();
    title.dataset.bartExistingTitle = '1';
    head.replaceChild(title, originalText);
    head.dataset.bartExistingTitle = '1';
    return title;
  }
  let title = directChildren(head).find(x => x.dataset?.bartExistingTitle === '1');
  if (title) return title;
  const skip = x => x.dataset?.bartUiMeta || x.dataset?.bartLanguage ||
    x.classList?.contains('lang') || logoText(x.textContent) || logoImage(x) ||
    x.querySelector?.('button');
  title = directChildren(head).find(x => x.tagName === 'H1' && !skip(x));
  if (!title) title = directChildren(head).find(x => !skip(x) &&
    ['SPAN','STRONG','DIV','H2'].includes(x.tagName) &&
    (x.textContent || '').trim());
  if (!title) {
    title = makeEl(head, 'span');
    head.prepend(title);
  }
  // The displayed name is standardised, but no functional controls are
  // replaced. The director console is deliberately excluded upstream.
  const titleText = TITLES[type] || (title.textContent || '').trim() || 'BART CINEMA STUDIO';
  title.textContent = titleText;
  title.title = titleText;
  title.dataset.bartExistingTitle = '1';
  head.dataset.bartExistingTitle = '1';
  return title;
}

function ensureHeader(scope,main,type) {
  let head = directChildren(main).find(x => x.tagName === 'HEADER' || x.dataset?.bartMainTitle);
  if (!head) {
    head = makeEl(main,'header');
    head.dataset.bartCreatedHeader = '1';
    head.append(makeEl(head,'span'));
    head.firstElementChild.textContent = TITLES[type] || 'BART CINEMA STUDIO';
    main.prepend(head);
  }
  return head;
}
// V12: one viewport, three independent rows (header / scrolling body / footer).
// Never reposition the actual ComfyUI DOM widget; preserve the saved graph.
function installStudioFrame(root, main, head, footer, type) {
  if (!footer || !head || !main || root.dataset.bartFooterFrame === '12') return;
  const shadowRoot = root.shadowRoot;
  const isShadowAsMain = main === shadowRoot;
  const host = isShadowAsMain ? root : main;
  const accent = [...main.children].find(el => el.dataset?.bartHeaderAccent === '13.7');
  const candidates = [...main.children].filter(el =>
    el !== head && el !== accent && el !== footer && !['STYLE', 'LINK', 'SCRIPT', 'DIALOG'].includes(el.tagName) &&
    !el.hasAttribute('data-bart-scroll-body'));
  const body = makeEl(root, 'div');
  body.dataset.bartScrollBody='12';
  for (const child of candidates) body.append(child);
  main.insertBefore(body, footer);
  if (accent) main.insertBefore(accent, body);

  // Original descendants keep their event handlers, inputs, and IDs. Only the
  // outer frame layout changes. The node/widget retains its original dimensions.
  style(host, { display:'flex', flexDirection:'column', minHeight:'0', maxHeight:'100%',
    height:'100%', width:'100%', boxSizing:'border-box', overflow:'hidden',
    gap:'0', alignItems:'stretch', justifyContent:'flex-start' });
  if (isShadowAsMain) {
    // Shadow children are the flex items of the shadow host, not of ShadowRoot.
    style(root, { display:'flex', flexDirection:'column', minHeight:'0',
      height:'100%', width:'100%', overflow:'hidden' });
  }
  style(root,{ boxSizing:'border-box', overflow:'hidden', overscrollBehavior:'contain', minHeight:'0' });
  style(head,{flex:'0 0 auto', alignSelf:'stretch', position:'relative', top:'auto',zIndex:'3'});
  if (accent) style(accent,{flex:'0 0 4px',alignSelf:'stretch'});
  style(body,{display:'grid',gridTemplateColumns:'minmax(0,1fr)',gridAutoRows:'max-content',
    alignContent:'start', gap: type==='BartCharacterMemoryGallery'?'12px':'10px',
    width:'100%',minWidth:'0',minHeight:'0',flex:'1 1 0',overflowY:'auto',overflowX:'hidden',
    scrollbarWidth:'auto',scrollbarGutter:'stable',overscrollBehavior:'contain',padding:'8px 2px 6px 0'});
  // V13.2: LIVE VIDEO PREVIEW is special: video stage must stretch into the
  // larger user-saved node height. The generic grid keeps the video at its
  // original 220px minimum and leaves the rest of the studio unused.
  // Use a responsive flex viewport ONLY for live preview. Scrubbing, progress,
  // toggles, settings drawer and footer stay in their original DOM elements.
  if (type === 'BartV31LivePreviewSettings') {
    style(body, {display:'flex',flexDirection:'column',alignItems:'stretch',
      justifyContent:'flex-start',gap:'8px',overflowY:'auto',overflowX:'hidden'});
    const stage = [...body.children].find(el =>
      el.querySelector?.('video') && el.querySelector?.('img'));
    if (stage) {
      style(stage, {flex:'1 1 0',minHeight:'240px',width:'100%',maxWidth:'100%'});
      stage.dataset.bartLivePreviewElastic = '13.2';
    }
    for (const child of body.children) {
      if (child !== stage) style(child, {flex:'0 0 auto',minWidth:'0'});
    }
    body.dataset.bartPreviewFlex = '13.2';
  }
  style(footer,{ flex:'0 0 auto', marginTop:'0', alignSelf:'stretch',
    position:'relative',bottom:'auto',zIndex:'3',background:'#12151e',
    boxSizing:'border-box', width:'100%' });
  root.dataset.bartFooterFrame='12';
}

export function applyBartStudioChrome(node, root) {
  if (!root || !node || root.dataset?.bartStudioChrome === '13') return false;
  const type = String(node.comfyClass || node.type || '');
  if (!type.startsWith('Bart')) return false;
  if ((type === 'BartNativeScriptStudioV3' || type === 'BartCzechPromptStudio') && root.dataset.bartStudioChrome === '13.7') {
    registerActivity(node, root);
    return true;
  }
  const scope = root.shadowRoot || root;
  const main = scope.querySelector('main') || scope;
  const director = type === 'BartNativeCinemaIntegratedV3';
  let head = ensureHeader(scope,main,type);
  const footer = ensureFooter(root,main);
  const accent = ensureAccent(root,main,head,type);
  // Colored artwork belongs exclusively to the foot of the studio panel.
  for (const img of [...head.querySelectorAll('img')].filter(logoImage)) {
    if (footer.querySelector('img') || footer.querySelector('svg')) img.remove();
    else footer.append(img);
  }
  removeTopTextBrands(head);
  const lang = findLanguage(scope,head);
  const meta = makeEl(head,'span');
  meta.dataset.bartUiMeta='1';
  style(meta,{display:'inline-flex', alignItems:'center', justifyContent:'flex-end',
    gap:'6px', minWidth:'max-content', marginLeft:'auto', whiteSpace:'nowrap', flex:'0 0 auto'});
  if (lang) {
    const oldParent = lang.parentElement;
    lang.dataset.bartLanguageControlsV10='1';
    style(lang,{display:'inline-flex', alignItems:'center', marginLeft:'0', gap:'3px', flex:'0 0 auto'});
    for (const button of lang.querySelectorAll('button')) {
      style(button,{minWidth:'0',fontSize:'10px',padding:'4px 5px',lineHeight:'14px'});
    }
    meta.append(lang);
    if (oldParent && oldParent!==head && oldParent.dataset?.bartLanguage==='1' && !oldParent.textContent.trim()) oldParent.remove();
  }
  const tag = makeEl(head,'span'); tag.textContent = '𝘽𝘼𝙍𝙏';
  tag.dataset.bartTopSignature='1';
  style(tag,{display:'inline-block',color:'#cbd2e2',font:'italic 800 11px/15px system-ui, sans-serif',
    letterSpacing:'0',transform:'skewX(-4deg)',whiteSpace:'nowrap'});
  const ver = makeEl(head,'span'); ver.textContent = BART_UI_BUILD;
  ver.dataset.bartBuild='1';
  style(ver,{color:'#9aa8c2',font:'700 10px/16px system-ui, sans-serif',whiteSpace:'nowrap'});
  meta.append(tag,ver);

  const title = director ? null : headerTitle(head,type);
  if (director) {
    const row = head.querySelector(':scope > .row') || head;
    row.append(meta);
    head.dataset.bartDirectorHeader='1';
    // The Director's larger signature header remains as originally designed.
  } else {
    // Keep an identical 62px colored title strip in every other BART panel.
    head.append(meta);
    // Typography is copied from the original Czech Prompt Studio V3 title:
    // 25px / weight 850 / #dce4ff / inherited Inter, Segoe UI, sans-serif.
    // Allow two balanced lines in narrow studios rather than shrinking the font.
    const titleStyle = {display:'block', flex:'1 1 auto', minWidth:'0',
      fontFamily:'Inter, Segoe UI, sans-serif', fontSize:'25px', fontWeight:'850',
      lineHeight:'26px', color:'#dce4ff', letterSpacing:'normal',
      textTransform:'none', whiteSpace:'normal', overflow:'hidden',
      overflowWrap:'normal', wordBreak:'normal', maxHeight:'52px',
      textAlign:'left', margin:'0', padding:'0'};
    if (title) { style(title,titleStyle); title.dataset.bartUnifiedTitle='13'; }
    // Move secondary status/subtitles out of the title strip, retaining information.
    const rest = directChildren(head).filter(x=>x!==title && x!==meta &&
      !x.dataset?.bartUiMeta && !x.dataset?.bartLanguageControlsV10);
    for (const e of rest) {
      if (e.tagName === 'IMG' && logoImage(e)) { e.remove(); continue; }
      if (!e.textContent?.trim() && !e.querySelector('button')) { e.remove(); continue; }
      if (logoText(e.textContent)) { e.remove(); continue; }
      if (e.tagName==='SMALL' || e.tagName==='DIV' || e.tagName==='SPAN') {
        // Except title, source-specific subtitle is still displayed just below header.
        const sub = makeEl(head,'div'); sub.dataset.bartOriginalSubtitle='1';
        style(sub,{font:'600 10px/16px system-ui',color:'#9faaca',margin:'0 0 2px 3px'});
        sub.append(e);
        head.after(sub);
      }
    }
    style(head,{display:'flex', flexDirection:'row', alignItems:'center', justifyContent:'space-between',
      gap:'8px',height:'62px',minHeight:'62px',maxHeight:'62px',width:'100%',boxSizing:'border-box',
      padding:'4px 10px',margin:'0',border:'1px solid #4b5975',borderRadius:'9px',
      background:'linear-gradient(125deg,#182637,#252641 58%,#342431)',flexWrap:'nowrap',
      position:'relative',overflow:'hidden'});
  }
  installStudioFrame(root, main, head, footer, type);
  reduceTopSignature(head);
  registerActivity(node, root);
  // No color logo in header: all footer artwork remains colored.
  root.dataset.bartStudioChrome='13.7';
  node.__bartBrandPanel = true;
  return true;
}
