import { app } from '../../scripts/app.js';

/**
 * BART Render Guard v1.1 — vlastní vykreslovací vrstva pro VŠECHNA BART studia (Shadow DOM + Light DOM).
 * 1) Viewport Culling: kostky mimo obrazovku přepne na content-visibility: hidden.
 * 2) Zoom Proxy: až při velkém oddálení pod 22 % (ds.scale < 0.22) nahradí těžký obsah
 *    čistou lehkou kartou s velkým názvem a barvou studia.
 */
(function () {
  if (window.__BART_RENDER_GUARD_V1__) return;
  window.__BART_RENDER_GUARD_V1__ = true;

  const GUARD_KEY = 'bart_render_guard_v1';
  const COLORS_KEY = 'bart_minimap_colors_v1';
  const PROXY_SCALE_KEY = 'bart_render_guard_scale_v1';
  const DEFAULT_PROXY_SCALE = 0.14;
  function getProxyScale() {
    try {
      const v = Number(localStorage.getItem(PROXY_SCALE_KEY));
      if (Number.isFinite(v) && v >= 0.05 && v <= 0.60) return v;
    } catch {}
    return DEFAULT_PROXY_SCALE;
  }
  const CULL_MARGIN = 220;

  const DEFAULT_COLORS = {
    director: '#34d399',
    krea: '#f43f5e',
    preview: '#f59e0b',
    enhancements: '#2dd4bf',
    prompt: '#60a5fa',
    upscale: '#a78bfa',
    bart_other: '#38bdf8',
    other: '#64748b',
  };

  function isEnabled() {
    try { return localStorage.getItem(GUARD_KEY) !== '0'; } catch { return true; }
  }

  function getCategory(n) {
    const t = String(n?.comfyClass ?? n?.type ?? '').toLowerCase();
    if (t.includes('integrated') || t.includes('director')) return 'director';
    if (t.includes('krea')) return 'krea';
    if (t.includes('preview')) return 'preview';
    if (t.includes('enhancements')) return 'enhancements';
    if (t.includes('prompt')) return 'prompt';
    if (t.includes('upscale') || t.includes('video')) return 'upscale';
    if (t.startsWith('bart')) return 'bart_other';
    return 'other';
  }

  function getColor(n) {
    const cat = getCategory(n);
    try {
      const saved = JSON.parse(localStorage.getItem(COLORS_KEY) || '{}');
      if (saved && typeof saved[cat] === 'string') return saved[cat];
    } catch {}
    return DEFAULT_COLORS[cat] || '#38bdf8';
  }

  const CARD_CSS = `
    .bart-rg-card {
      position: absolute;
      inset: 0;
      z-index: 99999;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      text-align: center;
      padding: 18px;
      background: linear-gradient(145deg, #0d1522 0%, #142033 100%);
      border: 4px solid var(--bart-rg-accent, #38bdf8);
      border-radius: 12px;
      color: #eef6ff;
      font-family: system-ui, -apple-system, sans-serif;
      pointer-events: none;
      box-sizing: border-box;
    }
    .bart-rg-card-title {
      font-size: 42px;
      font-weight: 900;
      letter-spacing: 0.8px;
      color: var(--bart-rg-accent, #38bdf8);
      text-shadow: 0 2px 14px rgba(0, 0, 0, 0.75);
      line-height: 1.18;
      word-break: break-word;
    }
    .bart-rg-card-sub {
      margin-top: 12px;
      font-size: 20px;
      font-weight: 700;
      color: #9fb6cc;
      opacity: 0.9;
    }
  `;

  const docStyle = document.createElement('style');
  docStyle.id = 'bart-render-guard-css';
  docStyle.textContent = `
    [data-bart-rg-culled="1"] {
      content-visibility: hidden !important;
      pointer-events: none !important;
    }
    [data-bart-rg-proxy="1"] {
      position: relative !important;
      overflow: hidden !important;
    }
    [data-bart-rg-proxy="1"] > *:not(.bart-rg-card) {
      visibility: hidden !important;
      pointer-events: none !important;
    }
    ${CARD_CSS}
  `;
  document.head.appendChild(docStyle);

  const styledScopes = new WeakSet();
  const proxyCards = new WeakMap();

  function ensureShadowCss(scope) {
    if (!(scope instanceof ShadowRoot) || styledScopes.has(scope)) return;
    styledScopes.add(scope);
    const st = document.createElement('style');
    st.dataset.bartRgCss = '1';
    st.textContent = `
      :host([data-bart-rg-proxy="1"]) {
        position: relative !important;
        overflow: hidden !important;
      }
      :host([data-bart-rg-proxy="1"]) > *:not(.bart-rg-card):not(style) {
        visibility: hidden !important;
        pointer-events: none !important;
      }
      ${CARD_CSS}
    `;
    scope.appendChild(st);
  }

  function ensureCard(root, node) {
    const scope = root.shadowRoot ?? root;
    if (root.shadowRoot) ensureShadowCss(root.shadowRoot);
    let card = proxyCards.get(root);
    const color = getColor(node);
    const title = String(node?.title || node?.comfyClass || node?.type || 'BART Studio');
    if (!card) {
      card = document.createElement('div');
      card.className = 'bart-rg-card';
      card.innerHTML = '<div class="bart-rg-card-title"></div><div class="bart-rg-card-sub">BART · Zoom Proxy</div>';
      proxyCards.set(root, card);
    }
    card.style.setProperty('--bart-rg-accent', color);
    const tEl = card.firstElementChild;
    if (tEl && tEl.textContent !== title) tEl.textContent = title;
    if (card.parentNode !== scope) scope.appendChild(card);
    return card;
  }

  function removeCard(root) {
    const card = proxyCards.get(root);
    if (card && card.parentNode) card.remove();
  }

  function clearNode(root) {
    if (root.getAttribute('data-bart-rg-culled') !== null) root.removeAttribute('data-bart-rg-culled');
    if (root.getAttribute('data-bart-rg-proxy') !== null) root.removeAttribute('data-bart-rg-proxy');
    removeCard(root);
  }

  function getBartRoots() {
    const nodes = app?.graph?._nodes ?? app?.graph?.nodes ?? [];
    const list = [];
    for (const n of nodes) {
      const cls = String(n?.comfyClass ?? n?.type ?? '');
      if (!cls.startsWith('Bart')) continue;
      for (const w of n.widgets ?? []) {
        const root = w?.__bartRoot ?? w?.element ?? w?.inputEl;
        if (root instanceof HTMLElement && root.isConnected) {
          list.push({ node: n, root });
        }
      }
    }
    return list;
  }

  function update() {
    const items = getBartRoots();
    if (!items.length) return;
    if (!isEnabled()) {
      for (const { root } of items) clearNode(root);
      return;
    }

    const ds = app?.canvas?.ds;
    const lgCanvas = app?.canvas?.canvas;
    if (!ds || !lgCanvas) return;

    const scale = Number(ds.scale || 1);
    const dpr = window.devicePixelRatio || 1;
    const cw = lgCanvas.clientWidth || lgCanvas.width / dpr;
    const ch = lgCanvas.clientHeight || lgCanvas.height / dpr;
    const viewMinX = -ds.offset[0] - CULL_MARGIN / Math.max(0.05, scale);
    const viewMinY = -ds.offset[1] - CULL_MARGIN / Math.max(0.05, scale);
    const viewMaxX = -ds.offset[0] + (cw + CULL_MARGIN) / Math.max(0.05, scale);
    const viewMaxY = -ds.offset[1] + (ch + CULL_MARGIN) / Math.max(0.05, scale);

    const useProxy = scale < getProxyScale();

    for (const { node, root } of items) {
      const nx = Number(node?.pos?.[0]);
      const ny = Number(node?.pos?.[1]);
      const nw = Math.max(120, Number(node?.size?.[0]) || 300);
      const nh = Math.max(80, Number(node?.size?.[1]) || 200);
      const visible = Number.isFinite(nx) && Number.isFinite(ny)
        ? !(nx + nw < viewMinX || nx > viewMaxX || ny + nh < viewMinY || ny > viewMaxY)
        : true;

      if (!visible) {
        if (root.getAttribute('data-bart-rg-culled') !== '1') root.setAttribute('data-bart-rg-culled', '1');
        if (root.getAttribute('data-bart-rg-proxy') !== null) root.removeAttribute('data-bart-rg-proxy');
        removeCard(root);
      } else if (useProxy) {
        if (root.getAttribute('data-bart-rg-culled') !== null) root.removeAttribute('data-bart-rg-culled');
        if (root.getAttribute('data-bart-rg-proxy') !== '1') root.setAttribute('data-bart-rg-proxy', '1');
        ensureCard(root, node);
      } else {
        clearNode(root);
      }
    }
  }

  let rafPending = false;
  function schedule() {
    if (rafPending || document.hidden) return;
    rafPending = true;
    requestAnimationFrame(() => {
      rafPending = false;
      update();
    });
  }

  window.addEventListener('wheel', schedule, { passive: true });
  window.addEventListener('pointerup', schedule, { passive: true });
  window.addEventListener('resize', schedule, { passive: true });
  window.addEventListener('bart-render-guard-change', update);
  window.addEventListener('bart-minimap-colors-change', update);
  setInterval(() => { if (!document.hidden) update(); }, 700);

  window.BART_RENDER_GUARD = { update, isEnabled };

  app.registerExtension({
    name: 'BART.RenderGuard.V1',
    setup() {
      setTimeout(update, 1000);
    },
  });
})();
