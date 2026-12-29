import { app } from '../../scripts/app.js';
import { protectBartWidget, resetBartPanelScroll } from './bart_ui_core_v13.js';

// One shared, non-destructive geometry pass for every BART DOM widget.
// Registered studios are mounted if missing. Studios which mount themselves
// (monitors, Quality Master, preview) are protected by the same scan.
const entries = new Map();
const busy = new WeakSet();

export function registerStudio(types, widget, mount) {
  for (const type of [].concat(types)) entries.set(type, { widget, mount });
}

function isBart(node) {
  return [node?.comfyClass, node?.type].some(t => typeof t === 'string' && t.startsWith('Bart'));
}

function protectExisting(node) {
  if (!isBart(node)) return;
  for (const widget of node.widgets ?? []) protectBartWidget(node, widget);
}

function mountMissing(node, entry) {
  if (!entry || busy.has(node) || typeof node.addDOMWidget !== 'function') return;
  if (node.widgets?.some(w => w.name === entry.widget)) return;
  busy.add(node);
  const original = node.addDOMWidget;
  try {
    // Protect the widget at creation, then re-scan after studio-specific
    // computeSize assignments in the remainder of the studio's mount().
    node.addDOMWidget = function(name, type, element, ...args) {
      const widget = original.call(this, name, type, element, ...args);
      if (widget && name === entry.widget) {
        widget.__bartRoot = element;
        protectBartWidget(node, widget);
      }
      return widget;
    };
    entry.mount(node);
    const widget = node.widgets?.find(w => w.name === entry.widget);
    if (!widget) console.warn('[BART UI V13] panel not yet ready:', node.id, node.type);
  } catch (error) {
    console.error('[BART UI V13] mount error:', node.id, node.type, error);
  } finally {
    node.addDOMWidget = original;
    busy.delete(node);
  }
}

function scan() {
  for (const node of app.graph?._nodes ?? app.graph?.nodes ?? []) {
    if (!isBart(node)) continue;
    const entry = entries.get(node.comfyClass) ?? entries.get(node.type);
    protectExisting(node);
    mountMissing(node, entry);
    protectExisting(node);
  }
}
// Coalesce repeated nodeCreated/graph-loaded events instead of scheduling
// dozens of redundant full-graph rescans while opening a 30-clip project.
const pending = new Map();
let shouldResetScroll = false;
function schedule(resetScroll = false) {
  shouldResetScroll ||= resetScroll;
  for (const t of [0, 100, 350, 1000, 2500]) {
    if (pending.has(t)) continue;
    pending.set(t, setTimeout(() => {
      pending.delete(t);
      scan();
      if (t === 350 && shouldResetScroll) {
        for (const node of app.graph?._nodes ?? app.graph?.nodes ?? []) resetBartPanelScroll(node);
        shouldResetScroll = false;
      }
    }, t));
  }
}
app.registerExtension({
  name: 'BART.UI.V13.Lifecycle',
  setup: () => schedule(false),
  afterConfigureGraph: () => schedule(true),
  afterLoadGraph: () => schedule(true),
  nodeCreated: () => schedule(false),
});
