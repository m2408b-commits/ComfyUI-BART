import { app } from '../../scripts/app.js';

/**
 * BART Minimap v2.0 — přesouvatelná minimapa s vlastním nastavením barev a Render Guardem.
 * - Přesouvání (Drag & Drop) tažením za horní lištu kamkoli po obrazovce (pozice se ukládá).
 * - Ozubené kolečko ⚙: vlastní barvy pro jednotlivé typy kostek + přepínač Render Guardu.
 * - Kolečko myši v mapě zoomuje přímo na kostku pod kurzorem, dvojklik vycentruje kostku.
 * - Zkratka Alt + M mapu skryje / zobrazí.
 */
(function () {
  if (window.__BART_MINIMAP_V1__) return;
  window.__BART_MINIMAP_V1__ = true;

  const STORAGE_KEY = 'bart_minimap_open_v1';
  const POS_KEY = 'bart_minimap_pos_v1';
  const COLORS_KEY = 'bart_minimap_colors_v1';
  const GUARD_KEY = 'bart_render_guard_v1';
  const W = 250;
  const H = 156;
  const PAD = 12;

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

  const COLOR_LABELS = [
    ['director', 'H3 Director'],
    ['krea', 'Image Studio'],
    ['preview', 'Live Preview'],
    ['enhancements', 'Control Studio'],
    ['prompt', 'Prompt Studio'],
    ['upscale', 'Upscale / Video'],
    ['bart_other', 'Ostatní BART'],
    ['other', 'Ostatní uzly'],
  ];

  let isOpen = true;
  try { isOpen = localStorage.getItem(STORAGE_KEY) !== '0'; } catch {}

  let customColors = { ...DEFAULT_COLORS };
  try {
    const saved = JSON.parse(localStorage.getItem(COLORS_KEY) || '{}');
    if (saved && typeof saved === 'object') customColors = { ...DEFAULT_COLORS, ...saved };
  } catch {}

  function saveColors() {
    try { localStorage.setItem(COLORS_KEY, JSON.stringify(customColors)); } catch {}
    window.dispatchEvent(new CustomEvent('bart-minimap-colors-change'));
    draw();
  }

  function guardEnabled() {
    try { return localStorage.getItem(GUARD_KEY) !== '0'; } catch { return true; }
  }

  function setGuardEnabled(on) {
    try { localStorage.setItem(GUARD_KEY, on ? '1' : '0'); } catch {}
    window.dispatchEvent(new CustomEvent('bart-render-guard-change'));
  }

  const style = document.createElement('style');
  style.id = 'bart-minimap-css';
  style.textContent = `
    #bart-minimap-wrap {
      position: fixed;
      right: 16px;
      bottom: 16px;
      z-index: 9500;
      font-family: system-ui, -apple-system, sans-serif;
      user-select: none;
      pointer-events: auto;
    }
    #bart-minimap-box {
      background: rgba(11, 16, 26, 0.94);
      border: 1px solid #334a66;
      border-radius: 10px;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.58);
      overflow: hidden;
      width: ${W}px;
    }
    #bart-minimap-bar {
      display: flex;
      align-items: center;
      gap: 4px;
      padding: 5px 8px;
      background: linear-gradient(90deg, #132236, #1b2840);
      border-bottom: 1px solid #2a3e58;
      color: #c8e6ff;
      font-size: 11px;
      font-weight: 800;
      letter-spacing: 0.3px;
      cursor: grab;
    }
    #bart-minimap-bar:active {
      cursor: grabbing;
    }
    #bart-minimap-bar button {
      background: #1f324a;
      color: #cfe9ff;
      border: 1px solid #3b5878;
      border-radius: 5px;
      padding: 1px 5px;
      font-size: 11px;
      font-weight: 700;
      cursor: pointer;
      flex: none;
    }
    #bart-minimap-bar button:hover {
      background: #2b4768;
      border-color: #60a5fa;
    }
    #bart-minimap-bar button[data-active="1"] {
      background: #164e3b;
      border-color: #34d399;
      color: #d1fae5;
    }
    #bart-minimap-canvas {
      display: block;
      width: ${W}px;
      height: ${H}px;
      cursor: crosshair;
    }
    #bart-minimap-settings {
      display: none;
      padding: 8px;
      background: #0d1421;
      border-top: 1px solid #263952;
      color: #d4e4f7;
      font-size: 11px;
    }
    #bart-minimap-settings[data-open="1"] {
      display: block;
    }
    .bmm-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      margin-bottom: 5px;
    }
    .bmm-colors {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 4px 8px;
      margin: 6px 0;
    }
    .bmm-color-item {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 4px;
      font-size: 10.5px;
      color: #b9cde3;
    }
    .bmm-color-item input[type="color"] {
      width: 24px;
      height: 18px;
      padding: 0;
      border: 1px solid #3c5675;
      border-radius: 4px;
      background: transparent;
      cursor: pointer;
    }
    .bmm-btn-reset {
      width: 100%;
      margin-top: 4px;
      padding: 4px 6px;
      border-radius: 6px;
      border: 1px solid #3c5675;
      background: #17273b;
      color: #cfe6ff;
      font-size: 11px;
      font-weight: 700;
      cursor: pointer;
    }
    .bmm-btn-reset:hover {
      background: #223854;
      border-color: #60a5fa;
    }
    #bart-minimap-fab {
      background: linear-gradient(135deg, #16304d, #0f1d30);
      color: #c8f0ff;
      border: 1px solid #3c658f;
      border-radius: 8px;
      padding: 6px 10px;
      font-size: 12px;
      font-weight: 800;
      cursor: pointer;
      box-shadow: 0 4px 14px rgba(0, 0, 0, 0.45);
    }
    #bart-minimap-fab:hover {
      border-color: #67e8f9;
      background: #1d4268;
    }
  `;
  document.head.appendChild(style);

  const wrap = document.createElement('div');
  wrap.id = 'bart-minimap-wrap';

  const box = document.createElement('div');
  box.id = 'bart-minimap-box';

  const bar = document.createElement('div');
  bar.id = 'bart-minimap-bar';
  bar.title = 'Táhni myší pro přesunutí mapy';

  const titleEl = document.createElement('span');
  titleEl.style.cssText = 'overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1;min-width:0;';
  titleEl.textContent = '🗺 BART MAPA';

  const btnFit = document.createElement('button');
  btnFit.type = 'button';
  btnFit.textContent = '⊞';
  btnFit.title = 'Zobrazit celé workflow';

  const btnGear = document.createElement('button');
  btnGear.type = 'button';
  btnGear.textContent = '⚙';
  btnGear.title = 'Nastavení barev a Render Guardu';

  const btnHide = document.createElement('button');
  btnHide.type = 'button';
  btnHide.textContent = '✕';
  btnHide.title = 'Skrýt mapu (Alt+M)';

  const langWrap = document.createElement('span');
  langWrap.style.cssText = 'display:inline-flex;align-items:center;gap:2px;flex:none;';
  const btnCz = document.createElement('button');
  btnCz.type = 'button';
  btnCz.textContent = 'CZ';
  btnCz.title = 'Přepnout celé studio do češtiny';
  const btnEn = document.createElement('button');
  btnEn.type = 'button';
  btnEn.textContent = 'EN';
  btnEn.title = 'Switch entire studio to English';
  function setGlobalLang(code) {
    try { localStorage.setItem('bart_ui_language_global', code); } catch {}
    window.dispatchEvent(new CustomEvent('bart-language-change', { detail: { lang: code, nodeId: 'minimap' } }));
  }
  btnCz.onclick = (e) => { e.stopPropagation(); setGlobalLang('cz'); };
  btnEn.onclick = (e) => { e.stopPropagation(); setGlobalLang('en'); };
  langWrap.append(btnCz, btnEn);

  bar.append(titleEl, langWrap, btnFit, btnGear, btnHide);

  const canvas = document.createElement('canvas');
  canvas.id = 'bart-minimap-canvas';
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');

  // Settings drawer
  const settingsPanel = document.createElement('div');
  settingsPanel.id = 'bart-minimap-settings';

  const guardRow = document.createElement('label');
  guardRow.className = 'bmm-row';
  guardRow.style.cursor = 'pointer';
  guardRow.title = 'Uspí kostky mimo obrazovku a při oddálení zobrazí lehkou kartu proti blikání';
  const guardSpan = document.createElement('span');
  guardSpan.textContent = '🛡 Render Guard (proti blikání)';
  guardSpan.style.fontWeight = '700';
  const guardChk = document.createElement('input');
  guardChk.type = 'checkbox';
  guardChk.checked = guardEnabled();
  guardChk.onchange = () => setGuardEnabled(guardChk.checked);
  guardRow.append(guardSpan, guardChk);

  const SCALE_KEY = 'bart_render_guard_scale_v1';
  function getGuardScalePct() {
    try {
      const v = Number(localStorage.getItem(SCALE_KEY));
      if (Number.isFinite(v) && v >= 0.05 && v <= 0.60) return Math.round(v * 100);
    } catch {}
    return 14;
  }
  const scaleRow = document.createElement('label');
  scaleRow.className = 'bmm-row';
  scaleRow.style.gap = '6px';
  const scaleSpan = document.createElement('span');
  scaleSpan.textContent = 'Práh skrytí: ' + getGuardScalePct() + ' %';
  scaleSpan.style.fontSize = '10.5px';
  scaleSpan.style.color = '#b9cde3';
  const scaleInp = document.createElement('input');
  scaleInp.type = 'range';
  scaleInp.min = '8';
  scaleInp.max = '40';
  scaleInp.step = '1';
  scaleInp.value = String(getGuardScalePct());
  scaleInp.style.width = '95px';
  scaleInp.oninput = () => {
    const pct = Number(scaleInp.value);
    scaleSpan.textContent = 'Práh skrytí: ' + pct + ' %';
    try { localStorage.setItem(SCALE_KEY, String(pct / 100)); } catch {}
    window.dispatchEvent(new CustomEvent('bart-render-guard-change'));
  };
  scaleRow.append(scaleSpan, scaleInp);

  const colorGrid = document.createElement('div');
  colorGrid.className = 'bmm-colors';
  const colorInputs = {};
  for (const [key, label] of COLOR_LABELS) {
    const item = document.createElement('label');
    item.className = 'bmm-color-item';
    const sp = document.createElement('span');
    sp.textContent = label;
    const inp = document.createElement('input');
    inp.type = 'color';
    inp.value = customColors[key] || DEFAULT_COLORS[key];
    inp.oninput = () => {
      customColors[key] = inp.value;
      saveColors();
    };
    colorInputs[key] = inp;
    item.append(sp, inp);
    colorGrid.append(item);
  }

  const resetBtn = document.createElement('button');
  resetBtn.type = 'button';
  resetBtn.className = 'bmm-btn-reset';
  resetBtn.textContent = '↺ Výchozí barvy';
  resetBtn.onclick = () => {
    customColors = { ...DEFAULT_COLORS };
    for (const [key] of COLOR_LABELS) {
      if (colorInputs[key]) colorInputs[key].value = DEFAULT_COLORS[key];
    }
    saveColors();
  };

  settingsPanel.append(guardRow, scaleRow, colorGrid, resetBtn);
  box.append(bar, canvas, settingsPanel);

  const fab = document.createElement('button');
  fab.id = 'bart-minimap-fab';
  fab.type = 'button';
  fab.textContent = '🗺 Mapa';
  fab.title = 'Zobrazit BART minimapu (Alt+M)';

  wrap.append(box, fab);

  // Restore saved screen position
  function applyPosition(left, top) {
    const bw = isOpen ? W : 84;
    const bh = isOpen ? Math.max(H + 34, box.offsetHeight || (H + 34)) : 34;
    const maxL = Math.max(8, window.innerWidth - bw - 8);
    const maxT = Math.max(8, window.innerHeight - bh - 8);
    const cl = Math.max(8, Math.min(maxL, Math.round(left)));
    const ct = Math.max(8, Math.min(maxT, Math.round(top)));
    wrap.style.left = cl + 'px';
    wrap.style.top = ct + 'px';
    wrap.style.right = 'auto';
    wrap.style.bottom = 'auto';
    return { left: cl, top: ct };
  }

  function restorePosition() {
    try {
      const saved = JSON.parse(localStorage.getItem(POS_KEY) || 'null');
      if (saved && Number.isFinite(saved.left) && Number.isFinite(saved.top)) {
        applyPosition(saved.left, saved.top);
      }
    } catch {}
  }

  // Dragging the minimap by its title bar
  let movingBox = false, startX = 0, startY = 0, origL = 0, origT = 0;
  bar.addEventListener('pointerdown', (e) => {
    if (e.target.closest('button')) return;
    e.preventDefault();
    e.stopPropagation();
    const rect = wrap.getBoundingClientRect();
    movingBox = true;
    startX = e.clientX;
    startY = e.clientY;
    origL = rect.left;
    origT = rect.top;
    bar.setPointerCapture?.(e.pointerId);
  });
  bar.addEventListener('pointermove', (e) => {
    if (!movingBox) return;
    e.preventDefault();
    applyPosition(origL + (e.clientX - startX), origT + (e.clientY - startY));
  });
  const stopMoveBox = () => {
    if (!movingBox) return;
    movingBox = false;
    const rect = wrap.getBoundingClientRect();
    try {
      localStorage.setItem(POS_KEY, JSON.stringify({ left: Math.round(rect.left), top: Math.round(rect.top) }));
    } catch {}
  };
  bar.addEventListener('pointerup', stopMoveBox);
  bar.addEventListener('pointercancel', stopMoveBox);

  btnGear.onclick = () => {
    const next = settingsPanel.dataset.open !== '1';
    settingsPanel.dataset.open = next ? '1' : '0';
    btnGear.dataset.active = next ? '1' : '0';
    guardChk.checked = guardEnabled();
    restorePosition();
  };

  function mount() {
    if (!document.body) {
      setTimeout(mount, 200);
      return;
    }
    if (!wrap.isConnected) document.body.appendChild(wrap);
    syncVisibility();
    restorePosition();
  }

  function syncVisibility() {
    box.style.display = isOpen ? 'block' : 'none';
    fab.style.display = isOpen ? 'none' : 'inline-block';
    try { localStorage.setItem(STORAGE_KEY, isOpen ? '1' : '0'); } catch {}
    if (isOpen) draw();
  }

  btnHide.onclick = () => { isOpen = false; syncVisibility(); };
  fab.onclick = () => { isOpen = true; syncVisibility(); restorePosition(); };

  window.addEventListener('keydown', (e) => {
    if (e.altKey && (e.key === 'm' || e.key === 'M')) {
      const tag = document.activeElement?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA') return;
      e.preventDefault();
      isOpen = !isOpen;
      syncVisibility();
    }
  });

  function getNodes() {
    const g = app?.graph;
    return g?._nodes ?? g?.nodes ?? [];
  }

  function getBounds(nodes) {
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const n of nodes) {
      const x = Number(n?.pos?.[0]);
      const y = Number(n?.pos?.[1]);
      const w = Math.max(80, Number(n?.size?.[0]) || 220);
      const h = Math.max(40, Number(n?.size?.[1]) || 120);
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (x + w > maxX) maxX = x + w;
      if (y + h > maxY) maxY = y + h;
    }
    if (!Number.isFinite(minX)) {
      return { minX: 0, minY: 0, maxX: 1000, maxY: 600, gw: 1000, gh: 600 };
    }
    const padX = Math.max(120, (maxX - minX) * 0.08);
    const padY = Math.max(120, (maxY - minY) * 0.08);
    minX -= padX; minY -= padY; maxX += padX; maxY += padY;
    return { minX, minY, maxX, maxY, gw: Math.max(1, maxX - minX), gh: Math.max(1, maxY - minY) };
  }

  function nodeColor(n) {
    const t = String(n?.comfyClass ?? n?.type ?? '').toLowerCase();
    if (t.includes('integrated') || t.includes('director')) return customColors.director;
    if (t.includes('krea')) return customColors.krea;
    if (t.includes('preview')) return customColors.preview;
    if (t.includes('enhancements')) return customColors.enhancements;
    if (t.includes('prompt')) return customColors.prompt;
    if (t.includes('upscale') || t.includes('video')) return customColors.upscale;
    if (t.startsWith('bart')) return customColors.bart_other;
    return customColors.other;
  }

  let lastTransform = null;

  function draw() {
    if (!isOpen || document.hidden || !ctx) return;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = '#090e17';
    ctx.fillRect(0, 0, W, H);

    const nodes = getNodes();
    if (!nodes.length) {
      ctx.fillStyle = '#64748b';
      ctx.font = '11px system-ui';
      ctx.fillText('Žádné uzly ve workflow', 58, H / 2);
      lastTransform = null;
      return;
    }

    const b = getBounds(nodes);
    const scale = Math.min((W - PAD * 2) / b.gw, (H - PAD * 2) / b.gh);
    const ox = (W - b.gw * scale) * 0.5 - b.minX * scale;
    const oy = (H - b.gh * scale) * 0.5 - b.minY * scale;
    lastTransform = { scale, ox, oy, b };

    const groups = app?.graph?._groups ?? app?.graph?.groups ?? [];
    for (const grp of groups) {
      const gx = Number(grp?._pos?.[0] ?? grp?.pos?.[0]);
      const gy = Number(grp?._pos?.[1] ?? grp?.pos?.[1]);
      const gw = Number(grp?._size?.[0] ?? grp?.size?.[0]);
      const gh = Number(grp?._size?.[1] ?? grp?.size?.[1]);
      if (![gx, gy, gw, gh].every(Number.isFinite)) continue;
      ctx.fillStyle = 'rgba(148, 163, 184, 0.08)';
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
      ctx.lineWidth = 1;
      ctx.fillRect(gx * scale + ox, gy * scale + oy, gw * scale, gh * scale);
      ctx.strokeRect(gx * scale + ox, gy * scale + oy, gw * scale, gh * scale);
    }

    for (const n of nodes) {
      const x = Number(n?.pos?.[0]);
      const y = Number(n?.pos?.[1]);
      const w = Math.max(80, Number(n?.size?.[0]) || 220);
      const h = Math.max(40, Number(n?.size?.[1]) || 120);
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      const rx = x * scale + ox;
      const ry = y * scale + oy;
      const rw = Math.max(3, w * scale);
      const rh = Math.max(2, h * scale);
      ctx.fillStyle = nodeColor(n);
      ctx.globalAlpha = 0.85;
      ctx.fillRect(rx, ry, rw, rh);
      ctx.globalAlpha = 1.0;
    }

    const ds = app?.canvas?.ds;
    const lgCanvas = app?.canvas?.canvas;
    if (ds && lgCanvas) {
      const dpr = window.devicePixelRatio || 1;
      const viewW = (lgCanvas.clientWidth || lgCanvas.width / dpr) / ds.scale;
      const viewH = (lgCanvas.clientHeight || lgCanvas.height / dpr) / ds.scale;
      const vx = -ds.offset[0];
      const vy = -ds.offset[1];
      const rx = vx * scale + ox;
      const ry = vy * scale + oy;
      const rw = viewW * scale;
      const rh = viewH * scale;
      ctx.fillStyle = 'rgba(56, 189, 248, 0.14)';
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 1.5;
      ctx.fillRect(rx, ry, rw, rh);
      ctx.strokeRect(rx, ry, rw, rh);
    }
  }

  function clientToGraph(clientX, clientY) {
    if (!lastTransform) return null;
    const rect = canvas.getBoundingClientRect();
    const mx = (clientX - rect.left) * (W / Math.max(1, rect.width));
    const my = (clientY - rect.top) * (H / Math.max(1, rect.height));
    return {
      gx: (mx - lastTransform.ox) / lastTransform.scale,
      gy: (my - lastTransform.oy) / lastTransform.scale,
    };
  }

  function nodeAtGraphPoint(gx, gy) {
    const nodes = getNodes();
    for (let i = nodes.length - 1; i >= 0; i--) {
      const n = nodes[i];
      const x = Number(n?.pos?.[0]), y = Number(n?.pos?.[1]);
      const w = Math.max(80, Number(n?.size?.[0]) || 220);
      const h = Math.max(40, Number(n?.size?.[1]) || 120);
      if (Number.isFinite(x) && Number.isFinite(y) && gx >= x && gx <= x + w && gy >= y && gy <= y + h) {
        return n;
      }
    }
    return null;
  }

  function centerAtClientPoint(clientX, clientY) {
    const pt = clientToGraph(clientX, clientY);
    if (!pt || !app?.canvas?.ds) return;
    const ds = app.canvas.ds;
    const lgCanvas = app.canvas.canvas;
    const dpr = window.devicePixelRatio || 1;
    const viewW = (lgCanvas.clientWidth || lgCanvas.width / dpr) / ds.scale;
    const viewH = (lgCanvas.clientHeight || lgCanvas.height / dpr) / ds.scale;
    ds.offset[0] = -(pt.gx - viewW * 0.5);
    ds.offset[1] = -(pt.gy - viewH * 0.5);
    app.canvas.setDirty?.(true, true);
    draw();
    window.BART_RENDER_GUARD?.update?.();
  }

  let dragging = false;
  canvas.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    e.stopPropagation();
    dragging = true;
    canvas.setPointerCapture?.(e.pointerId);
    centerAtClientPoint(e.clientX, e.clientY);
  });
  canvas.addEventListener('pointermove', (e) => {
    if (dragging) {
      e.preventDefault();
      centerAtClientPoint(e.clientX, e.clientY);
      return;
    }
    const pt = clientToGraph(e.clientX, e.clientY);
    const hit = pt ? nodeAtGraphPoint(pt.gx, pt.gy) : null;
    titleEl.textContent = hit ? ('🗺 ' + (hit.title || hit.comfyClass || hit.type || 'Uzel')) : '🗺 BART MAPA';
  });
  canvas.addEventListener('pointerleave', () => {
    titleEl.textContent = '🗺 BART MAPA';
  });
  const stopDrag = () => { dragging = false; };
  canvas.addEventListener('pointerup', stopDrag);
  canvas.addEventListener('pointercancel', stopDrag);

  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    e.stopPropagation();
    const pt = clientToGraph(e.clientX, e.clientY);
    const ds = app?.canvas?.ds;
    const lgCanvas = app?.canvas?.canvas;
    if (!pt || !ds || !lgCanvas) return;
    const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
    const nextScale = Math.max(0.10, Math.min(2.4, Number(ds.scale || 1) * factor));
    ds.scale = nextScale;
    const dpr = window.devicePixelRatio || 1;
    const viewW = (lgCanvas.clientWidth || lgCanvas.width / dpr) / nextScale;
    const viewH = (lgCanvas.clientHeight || lgCanvas.height / dpr) / nextScale;
    ds.offset[0] = -(pt.gx - viewW * 0.5);
    ds.offset[1] = -(pt.gy - viewH * 0.5);
    app.canvas.setDirty?.(true, true);
    draw();
    window.BART_RENDER_GUARD?.update?.();
  }, { passive: false });

  canvas.addEventListener('dblclick', (e) => {
    e.preventDefault();
    e.stopPropagation();
    const pt = clientToGraph(e.clientX, e.clientY);
    const hit = pt ? nodeAtGraphPoint(pt.gx, pt.gy) : null;
    const ds = app?.canvas?.ds;
    const lgCanvas = app?.canvas?.canvas;
    if (!hit || !ds || !lgCanvas) return;
    const x = Number(hit.pos[0]), y = Number(hit.pos[1]);
    const w = Math.max(80, Number(hit.size?.[0]) || 220);
    const h = Math.max(40, Number(hit.size?.[1]) || 120);
    const dpr = window.devicePixelRatio || 1;
    const cw = lgCanvas.clientWidth || lgCanvas.width / dpr;
    const ch = lgCanvas.clientHeight || lgCanvas.height / dpr;
    const s = Math.max(0.25, Math.min(1.15, Math.min(cw / (w * 1.25), ch / (h * 1.25))));
    ds.scale = s;
    ds.offset[0] = -((x + w * 0.5) - (cw / s) * 0.5);
    ds.offset[1] = -((y + h * 0.5) - (ch / s) * 0.5);
    app.canvas.setDirty?.(true, true);
    draw();
    window.BART_RENDER_GUARD?.update?.();
  });

  btnFit.onclick = () => {
    const nodes = getNodes();
    const ds = app?.canvas?.ds;
    const lgCanvas = app?.canvas?.canvas;
    if (!nodes.length || !ds || !lgCanvas) return;
    const b = getBounds(nodes);
    const dpr = window.devicePixelRatio || 1;
    const cw = lgCanvas.clientWidth || lgCanvas.width / dpr;
    const ch = lgCanvas.clientHeight || lgCanvas.height / dpr;
    const s = Math.max(0.1, Math.min(1.2, Math.min(cw / b.gw, ch / b.gh) * 0.94));
    ds.scale = s;
    const cx = (b.minX + b.maxX) * 0.5;
    const cy = (b.minY + b.maxY) * 0.5;
    ds.offset[0] = -(cx - (cw / s) * 0.5);
    ds.offset[1] = -(cy - (ch / s) * 0.5);
    app.canvas.setDirty?.(true, true);
    draw();
    window.BART_RENDER_GUARD?.update?.();
  };

  let drawTimer = null;
  function scheduleDraw() {
    if (!isOpen || document.hidden || drawTimer !== null) return;
    drawTimer = setTimeout(() => { drawTimer = null; draw(); }, 100);
  }
  window.addEventListener('wheel', scheduleDraw, { passive: true });
  window.addEventListener('pointerup', scheduleDraw, { passive: true });
  window.addEventListener('resize', () => { restorePosition(); scheduleDraw(); }, { passive: true });
  setInterval(() => { if (isOpen && !document.hidden) draw(); }, 900);

  function applyMinimapLang(lang) {
    const en = lang === 'en';
    btnCz.dataset.active = en ? '0' : '1';
    btnEn.dataset.active = en ? '1' : '0';
    titleEl.textContent = en ? '🗺 BART MAP' : '🗺 BART MAPA';
    fab.textContent = en ? '🗺 Map' : '🗺 Mapa';
    bar.title = en ? 'Drag to move map' : 'Táhni myší pro přesunutí mapy';
    btnFit.title = en ? 'Fit entire workflow' : 'Zobrazit celé workflow';
    btnGear.title = en ? 'Color & Render Guard settings' : 'Nastavení barev a Render Guardu';
    btnHide.title = en ? 'Hide map (Alt+M)' : 'Skrýt mapu (Alt+M)';
    guardSpan.textContent = en ? '🛡 Render Guard (anti-flicker)' : '🛡 Render Guard (proti blikání)';
    scaleSpan.textContent = (en ? 'Hide threshold: ' : 'Práh skrytí: ') + getGuardScalePct() + ' %';
    resetBtn.textContent = en ? '↺ Default colors' : '↺ Výchozí barvy';
  }
  window.addEventListener('bart-language-change', (e) => applyMinimapLang(e?.detail?.lang));
  try {
    const savedLang = localStorage.getItem('bart_ui_language_global');
    applyMinimapLang(savedLang === 'en' ? 'en' : 'cz');
  } catch { applyMinimapLang('cz'); }

  app.registerExtension({
    name: 'BART.Minimap.V2',
    setup() {
      mount();
      setTimeout(draw, 800);
    },
  });
})();
