import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const EFFECTS_KEY = "bart_effects_enabled";
const STATE_ATTRS = ["data-emerald-state", "data-ruby-state", "data-amethyst-state", "data-amber-state", "data-quality-state"];
const activeNodes = new Map();
let hooked = false;

function effectsEnabled() {
  try { return localStorage.getItem(EFFECTS_KEY) !== "0"; } catch { return true; }
}

function resolveRootNodeId(raw) {
  if (raw == null) return null;
  const s = String(raw);
  return s.includes(":") ? s.split(":")[0] : s;
}

function resolveSubNodeHint(raw) {
  if (raw == null) return "";
  const s = String(raw);
  return s.includes(":") ? s.split(":").slice(1).join(":").toLowerCase() : "";
}

function findCompanionNodeIds(subHint) {
  const out = [];
  if (!subHint) return out;
  const nodes = app?.graph?._nodes || app?.graph?.nodes || [];
  const wantTypes = [];
  if (subHint.includes("condition") || subHint.includes("prompt") || subHint.includes("script")) {
    wantTypes.push("BartNativeScriptStudioV3", "BartCzechPromptStudio");
  }
  if (subHint.includes("refiner") || subHint.includes("unified") || subHint.includes("l05") || subHint.includes("quality")) {
    wantTypes.push("BartV31RefinerSettings", "BartH3QualityMasterV05", "BartV31EnhancementsPanel");
  }
  if (subHint.includes("preview")) {
    wantTypes.push("BartV31LivePreviewSettings");
  }
  if (subHint.includes("upscale") || subHint.includes("rife") || subHint.includes("hdr")) {
    wantTypes.push("BartCinemaUpscale");
  }
  if (subHint.includes("join") || subHint.includes("mux")) {
    wantTypes.push("BartVideoJoin");
  }
  if (subHint.includes("character") || subHint.includes("memory")) {
    wantTypes.push("BartCharacterMemoryGallery");
  }
  if (subHint.includes("krea")) {
    wantTypes.push("BartKreaImageStudio");
  }
  if (subHint.includes("reference") || subHint.includes("ref2va")) {
    wantTypes.push("BartH3ReferenceStudio");
  }
  for (const nd of nodes) {
    const t = String(nd?.comfyClass ?? nd?.type ?? "");
    if (wantTypes.includes(t)) out.push(String(nd.id));
  }
  return out;
}

function setNodeDomActivity(nodeId, active) {
  const on = active && effectsEnabled();
  try {
    window.dispatchEvent(new CustomEvent("bart:studio-activity", { detail: { nodeId, active: on } }));
  } catch {}
  try {
    const nodes = app?.graph?._nodes || app?.graph?.nodes || [];
    for (const nd of nodes) {
      if (String(nd?.id) !== String(nodeId)) continue;
      const widgets = nd.widgets || [];
      for (const w of widgets) {
        const el = w?.element;
        if (!el) continue;
        if (el.dataset) {
          el.dataset.bartV3Executing = on ? "1" : "0";
          el.dataset.bartRunningV137 = on ? "1" : "0";
        }
        const roots = [el];
        if (el.shadowRoot) roots.push(el.shadowRoot);
        for (const r of roots) {
          const targets = r.querySelectorAll?.("main, [data-emerald-state], [data-ruby-state], [data-amethyst-state], [data-amber-state], [data-quality-state], [data-running]") || [];
          for (const t of targets) {
            for (const attr of STATE_ATTRS) {
              if (t.hasAttribute(attr)) {
                t.setAttribute(attr, on ? "work" : "ready");
              }
            }
            if (t.hasAttribute("data-running")) {
              t.setAttribute("data-running", on ? "1" : "0");
            }
            if (t.tagName === "MAIN" && t.dataset) {
              t.dataset.bartV3Executing = on ? "1" : "0";
              t.dataset.bartRunningV137 = on ? "1" : "0";
            }
          }
        }
      }
    }
  } catch {}
}

function clearActiveNodes() {
  for (const id of activeNodes.keys()) setNodeDomActivity(id, false);
  activeNodes.clear();
  if (app?.canvas) app.canvas.setDirty(true, true);
}

function installUniversalGlow() {
  if (hooked) return;
  const lg = window.LiteGraph;
  if (!lg || !lg.LGraphNode) return;
  hooked = true;

  const origDrawFg = lg.LGraphNode.prototype.onDrawForeground;
  lg.LGraphNode.prototype.onDrawForeground = function (ctx) {
    if (origDrawFg) origDrawFg.apply(this, arguments);
    if (!effectsEnabled()) return;
    const id = String(this.id ?? "");
    const started = activeNodes.get(id);
    if (started == null) return;

    const pulse = 0.55 + 0.45 * Math.sin((performance.now() - started) * 0.008);
    const w = this.size ? this.size[0] : 200;
    const h = this.size ? this.size[1] : 100;
    const pad = 4;
    const r = 10;

    ctx.save();
    ctx.lineWidth = 3.5;
    ctx.shadowColor = `rgba(56, 189, 248, ${0.85 * pulse})`;
    ctx.shadowBlur = 18 + 10 * pulse;
    const grad = ctx.createLinearGradient(0, 0, w, h);
    grad.addColorStop(0, "#38bdf8");
    grad.addColorStop(0.5, "#f59e0b");
    grad.addColorStop(1, "#34d399");
    ctx.strokeStyle = grad;

    ctx.beginPath();
    ctx.moveTo(-pad + r, -pad);
    ctx.lineTo(w + pad - r, -pad);
    ctx.quadraticCurveTo(w + pad, -pad, w + pad, -pad + r);
    ctx.lineTo(w + pad, h + pad - r);
    ctx.quadraticCurveTo(w + pad, h + pad, w + pad - r, h + pad);
    ctx.lineTo(-pad + r, h + pad);
    ctx.quadraticCurveTo(-pad, h + pad, -pad, h + pad - r);
    ctx.lineTo(-pad, -pad + r);
    ctx.quadraticCurveTo(-pad, -pad, -pad + r, -pad);
    ctx.closePath();
    ctx.stroke();
    ctx.restore();
  };

  const repaint = () => {
    if (effectsEnabled() && activeNodes.size > 0 && app?.canvas) {
      app.canvas.setDirty(true, true);
    }
    requestAnimationFrame(repaint);
  };
  requestAnimationFrame(repaint);
}

app.registerExtension({
  name: "ComfyUI.BART.v5.UnifiedGlow",
  async setup() {
    installUniversalGlow();
    const resyncEffects = () => {
      const on = effectsEnabled();
      for (const id of activeNodes.keys()) setNodeDomActivity(id, on);
      if (app?.canvas) app.canvas.setDirty(true, true);
    };
    window.addEventListener("bart-effects-change", resyncEffects);
    window.addEventListener("storage", (e) => { if (e.key === EFFECTS_KEY) resyncEffects(); });

    api.addEventListener("execution_start", () => {
      installUniversalGlow();
      clearActiveNodes();
    });
    api.addEventListener("executing", (evt) => {
      installUniversalGlow();
      const d = evt?.detail;
      const raw = typeof d === "object" && d !== null ? (d.node ?? d.display_node) : d;
      clearActiveNodes();
      if (raw != null) {
        const now = performance.now();
        const rootId = resolveRootNodeId(raw);
        const ids = new Set();
        if (rootId) ids.add(rootId);
        for (const cid of findCompanionNodeIds(resolveSubNodeHint(raw))) ids.add(cid);
        for (const id of ids) {
          activeNodes.set(id, now);
          setNodeDomActivity(id, true);
        }
      }
      if (app?.canvas) app.canvas.setDirty(true, true);
    });
    api.addEventListener("executed", (evt) => {
      const raw = evt?.detail?.node ?? evt?.detail?.display_node;
      const rootId = resolveRootNodeId(raw);
      if (rootId != null && activeNodes.has(rootId)) {
        activeNodes.delete(rootId);
        setNodeDomActivity(rootId, false);
      }
    });
    api.addEventListener("execution_end", clearActiveNodes);
    api.addEventListener("execution_success", clearActiveNodes);
    api.addEventListener("execution_error", clearActiveNodes);
    api.addEventListener("execution_interrupted", clearActiveNodes);
  },
});
