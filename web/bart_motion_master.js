/**
 * BART Motion Master v3.0 (All-Studios Shadow DOM + Hard Kill-Switch)
 * Centrální řídicí vrstva pro všechny komety (.emerald-comet, .ruby-comet, .amethyst-comet, .amber-comet)
 * a světelné lišty (.emerald-outline, .ruby-outline, .amethyst-outline, .amber-outline, header accent)
 * napříč všemi kostkami ComfyUI-BART.
 */
(function () {
  if (window.__BART_MOTION_MASTER_V3__) return;
  window.__BART_MOTION_MASTER_V3__ = true;

  const EFFECTS_KEY = 'bart_effects_enabled';
  const KILL_STYLE_ATTR = 'data-bart-effects-kill';
  const COMET_SEL = '.emerald-comet, .ruby-comet, .amethyst-comet, .amber-comet';
  const OUTLINE_SEL = '.emerald-outline, .ruby-outline, .amethyst-outline, .amber-outline';
  const STATE_ATTRS = ['data-emerald-state', 'data-ruby-state', 'data-amethyst-state', 'data-amber-state', 'data-quality-state'];

  function effectsEnabled() {
    try { return localStorage.getItem(EFFECTS_KEY) !== '0'; } catch (_) { return true; }
  }

  function walkRoots(root, cb) {
    cb(root);
    const els = root.querySelectorAll ? root.querySelectorAll('*') : [];
    for (let i = 0; i < els.length; i++) {
      if (els[i].shadowRoot) walkRoots(els[i].shadowRoot, cb);
    }
  }

  function hasWorkFlag(el) {
    if (!el || !el.getAttribute) return false;
    if (el.getAttribute('data-bart-v3-executing') === '1') return true;
    if (el.getAttribute('data-bart-running-v137') === '1') return true;
    for (let i = 0; i < STATE_ATTRS.length; i++) {
      if (el.getAttribute(STATE_ATTRS[i]) === 'work') return true;
    }
    return false;
  }

  function isWorking(main) {
    if (!main) return false;
    let cur = main;
    while (cur) {
      if (hasWorkFlag(cur)) return true;
      cur = cur.parentElement;
    }
    const root = main.getRootNode && main.getRootNode();
    const host = root && root.host;
    if (host && hasWorkFlag(host)) return true;
    return false;
  }

  function setKillStyle(root, kill) {
    const container = root === document ? (document.head || document.documentElement) : root;
    if (!container || !container.querySelector) return;
    let st = container.querySelector('style[' + KILL_STYLE_ATTR + ']');
    if (kill) {
      if (!st) {
        st = document.createElement('style');
        st.setAttribute(KILL_STYLE_ATTR, '1');
        st.textContent =
          COMET_SEL + ',' + OUTLINE_SEL +
          '{visibility:hidden!important;opacity:0!important;animation-play-state:paused!important}' +
          OUTLINE_SEL + ' path,' + OUTLINE_SEL + ' circle' +
          '{animation-play-state:paused!important;opacity:0!important}' +
          '[data-bart-header-accent]::before,[data-bart-header-accent]::after' +
          '{opacity:0!important;animation:none!important}';
        container.appendChild(st);
      }
    } else if (st) {
      st.remove();
    }
  }

  function syncAll() {
    if (document.hidden) return;
    const enabled = effectsEnabled();
    walkRoots(document, (root) => {
      setKillStyle(root, !enabled);
      const mains = root.querySelectorAll ? root.querySelectorAll('main') : [];
      for (let i = 0; i < mains.length; i++) {
        const main = mains[i];
        const work = enabled && isWorking(main);
        main.querySelectorAll(COMET_SEL).forEach(cg => {
          cg.style.visibility = work ? 'visible' : 'hidden';
          cg.style.animationPlayState = work ? 'running' : 'paused';
          if (!work) cg.setAttribute('opacity', '0');
        });
        main.querySelectorAll(OUTLINE_SEL).forEach(orbit => {
          orbit.style.visibility = work ? 'visible' : 'hidden';
          orbit.querySelectorAll('path, circle').forEach(el => {
            el.style.animationPlayState = work ? 'running' : 'paused';
          });
        });
      }
    });
  }

  window.addEventListener('bart:studio-activity', () => setTimeout(syncAll, 60));
  setTimeout(syncAll, 1200);
  document.addEventListener('visibilitychange', syncAll);
  window.addEventListener('bart-effects-change', syncAll);
  window.addEventListener('bart:studio-activity', syncAll);
  window.addEventListener('storage', e => { if (e.key === EFFECTS_KEY) syncAll(); });
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', syncAll);
  } else {
    syncAll();
  }

  console.log('[BART Motion Master] v3.0 aktivní (všechny kostky + Shadow DOM + hard kill-switch).');
})();
