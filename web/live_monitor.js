import { bartViewportSettling, setBartText } from './zoom_stability.js';
import {latestBartVisual} from './zoom_stability.js';
import {installLanguage} from './language.js';
import { app } from "../../scripts/app.js";
import { createBartFooter } from "./bart_brand.js";

const updaters = new Set();
let pollingStarted = false;
const renderStats = latestBartVisual(stats=>{for(const fn of updaters) fn(stats);});

function getSelectedDrive() {
    if (!app.graph || !app.graph._nodes) return "C:";
    const combined = app.graph._nodes.find(n=>n.type==='BartV31EnhancementsPanel' && n.properties?.bart_control_studio);
    if(combined) return String(combined.properties.bart_control_disk || "C:");
    const allNode = app.graph._nodes.find((n) => n.type === "BartSystemMonitorAll");
    if (allNode && allNode.widgets) {
        const w = allNode.widgets.find((x) => x.name === "disk_letter");
        if (w && w.value) return String(w.value);
    }
    return "C:";
}

async function triggerClean(target, feedbackEl, btnEl) {
    if (!btnEl) return;
    const origText = btnEl.textContent;
    btnEl.disabled = true;
    btnEl.textContent = "⏳ Čistím...";
    try {
        const res = await fetch("/bart/live_monitor/clean", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ target, drive: getSelectedDrive() }),
        });
        if (res.ok) {
            const data = await res.json();
            if (data.stats) {
                for (const fn of updaters) fn(data.stats);
            }
            if (feedbackEl) {
                feedbackEl.textContent = data.message || "Hotovo";
                feedbackEl.style.color = "#4ade80";
            }
        }
    } catch (e) {
        if (feedbackEl) {
            feedbackEl.textContent = "Chyba při čištění";
            feedbackEl.style.color = "#f87171";
        }
    } finally {
        btnEl.disabled = false;
        btnEl.textContent = origText;
    }
}

function createCleanBar(showVram, showRam, showBoth) {
    const box = document.createElement("div");
    box.style.cssText = `
        margin-top: 8px;
        padding-top: 7px;
        border-top: 1px solid #222736;
        display: flex;
        flex-direction: column;
        gap: 5px;
        font-family: Inter, Segoe UI, sans-serif;
    `;

    const btnRow = document.createElement("div");
    btnRow.style.cssText = "display: flex; gap: 6px; flex-wrap: wrap;";

    const makeBtn = (label, accent) => {
        const b = document.createElement("button");
        b.type = "button";
        b.textContent = label;
        b.style.cssText = `
            flex: 1;
            min-width: 82px;
            background: #171c28;
            color: #e2e8f0;
            border: 1px solid ${accent};
            border-radius: 5px;
            padding: 4px 7px;
            font-size: 11px;
            font-weight: 600;
            cursor: pointer;
            transition: background 0.15s, transform 0.1s;
        `;
        b.onmouseenter = () => { b.style.background = "#22293b"; };
        b.onmouseleave = () => { b.style.background = "#171c28"; };
        return b;
    };

    const fb = document.createElement("div");
    fb.style.cssText = "font-size: 10.5px; color: #94a3b8; min-height: 14px;";

    if (showVram) {
        const bVram = makeBtn("🧹 VRAM", "#38bdf8");
        bVram.onclick = () => triggerClean("vram", fb, bVram);
        btnRow.appendChild(bVram);
    }
    if (showRam) {
        const bRam = makeBtn("🧹 RAM", "#818cf8");
        bRam.onclick = () => triggerClean("ram", fb, bRam);
        btnRow.appendChild(bRam);
    }
    if (showBoth) {
        const bAll = makeBtn("⚡ Vše", "#f43f5e");
        bAll.onclick = () => triggerClean("both", fb, bAll);
        btnRow.appendChild(bAll);
    }

    box.appendChild(btnRow);
    box.appendChild(fb);
    return box;
}

function startPolling() {
    if (pollingStarted) return;
    pollingStarted = true;

    let inFlight = false;
    const poll = async () => {
        if (updaters.size === 0 || inFlight || document.hidden) return;
        inFlight = true;
        try {
            const drv = encodeURIComponent(getSelectedDrive());
            const res = await fetch(`/bart/live_monitor/stats?drive=${drv}`);
            if (res.ok) {
                const stats = await res.json();
                renderStats(stats);
            }
        } catch (e) {} finally {
            inFlight = false;
        }
    };

    poll();
    setInterval(() => { if (!document.hidden && !bartViewportSettling()) poll(); }, 2000);
}

function getSegmentColor(ratio) {
    const hue = Math.max(0, Math.min(220, 220 * (1 - ratio)));
    return `hsl(${hue}, 92%, 54%)`;
}

function createBarBlock(titleText, barHeight = 15, compact = false) {
    const wrap = document.createElement("div");
    wrap.style.cssText = `
        margin-bottom: ${compact ? "8px" : "10px"};
        font-family: Inter, Segoe UI, sans-serif;
    `;

    const barBg = document.createElement("div");
    barBg.style.cssText = `
        display: flex; gap: 3px; background: #0f1117;
        padding: 4px; border-radius: 6px; border: 1px solid #262b38;
    `;

    const segments = [];
    const totalSegs = 24;
    for (let i = 0; i < totalSegs; i++) {
        const seg = document.createElement("div");
        seg.style.cssText = `
            flex: 1; height: ${barHeight}px; border-radius: 2px;
            background: #232733; transition: background 0.25s, box-shadow 0.25s;
        `;
        barBg.appendChild(seg);
        segments.push(seg);
    }

    const row = document.createElement("div");
    row.style.cssText = `
        display: flex; justify-content: space-between; align-items: center;
        margin-top: 4px; font-size: 11.5px; font-weight: 600; gap: 6px;
    `;

    const left = document.createElement("span");
    left.style.cssText = "color: #d4d8e2; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;";
    left.textContent = titleText;

    const right = document.createElement("span");
    right.style.cssText = "font-size: 12.5px; font-weight: 700; color: #38bdf8; white-space: nowrap;";
    right.textContent = "0%";

    row.appendChild(left);
    row.appendChild(right);
    wrap.appendChild(barBg);
    wrap.appendChild(row);

    function update(percent, leftText, rightText = null) {
        const p = Math.min(100, Math.max(0, Number(percent) || 0));
        const activeCount = Math.round((p / 100) * totalSegs);
        for (let i = 0; i < totalSegs; i++) {
            if (i < activeCount) {
                const col = getSegmentColor(i / (totalSegs - 1));
                segments[i].style.background = col;
                segments[i].style.boxShadow = `0 0 6px ${col}`;
            } else {
                segments[i].style.background = "#232733";
                segments[i].style.boxShadow = "none";
            }
        }
        setBartText(left, leftText);
        setBartText(right, rightText !== null ? rightText : `${p.toFixed(0)}%`);
        right.style.color = getSegmentColor(p / 100);
    }

    return { wrap, update };
}

function createSectionHeader(title, badgeText = "") {
    const h = document.createElement("div");
    h.style.cssText = `
        display: flex; justify-content: space-between; align-items: center;
        font-size: 11px; font-weight: 700; letter-spacing: 0.4px;
        color: #94a3b8; margin: 6px 0 4px 0; padding-bottom: 2px;
        border-bottom: 1px solid #222736;
    `;
    const l = document.createElement("span");
    l.textContent = title;
    const r = document.createElement("span");
    r.style.color = "#cbd5e1";
    r.textContent = badgeText;
    h.appendChild(l);
    h.appendChild(r);
    return { header: h, badge: r };
}

export function mountControlMonitor(node,target){
                const container = document.createElement("div");
                container.style.cssText = "padding: 4px 4px 2px 4px; width: 100%; box-sizing: border-box; font-family: Inter, Segoe UI, sans-serif;";

                const cpuSec = createSectionHeader("PROCESOR (CPU)", "-- GHz • --°C");
                const cpuBar = createBarBlock("Vytížení CPU", 13, true);

                const ramSec = createSectionHeader("OPERAČNÍ PAMĚŤ (RAM)", "0.0 GB celkem");
                const ramUsedBar = createBarBlock("Využito RAM", 13, true);
                const ramFreeBar = createBarBlock("Zbývá / Volno RAM", 11, true);

                const gpuSec = createSectionHeader("GRAFIKA (GPU & VRAM)", "--°C");
                const vramBar = createBarBlock("VRAM", 13, true);
                const gpuBar = createBarBlock("GPU Výkon", 11, true);

                const diskSec = createSectionHeader("DISK (C:)", "0.0 GB");
                const diskBar = createBarBlock("Využití disku", 13, true);
                diskBar.wrap.style.marginBottom = "0";

                container.appendChild(cpuSec.header);
                container.appendChild(cpuBar.wrap);

                container.appendChild(ramSec.header);
                container.appendChild(ramUsedBar.wrap);
                container.appendChild(ramFreeBar.wrap);

                container.appendChild(gpuSec.header);
                container.appendChild(vramBar.wrap);
                container.appendChild(gpuBar.wrap);

                container.appendChild(diskSec.header);
                container.appendChild(diskBar.wrap);

                container.appendChild(createCleanBar(true, true, true));

    const drive=document.createElement('select');drive.setAttribute('aria-label','Disk');
    const legacy=app.graph?._nodes?.find(n=>n.type==='BartSystemMonitorAll')?.widgets?.find(w=>w.name==='disk_letter');
    const choices=legacy?.options?.values;const current=node.properties?.bart_control_disk||'C:';
    for(const v of [...new Set([current,...(Array.isArray(choices)?choices:Array.from({length:26},(_,i)=>String.fromCharCode(65+i)+':'))])]){const opt=document.createElement('option');opt.value=opt.textContent=v;drive.append(opt);}
    drive.value=current;drive.onchange=()=>{node.properties??={};node.properties.bart_control_disk=drive.value;node.graph?.change?.();};
    const row=document.createElement('label');row.textContent='Disk • ';row.append(drive);container.insertBefore(row,diskSec.header);target.append(container);
                const updater = (s) => {
                    const freqStr = s.cpu_freq_ghz ? `${s.cpu_freq_ghz.toFixed(2)} GHz` : "-- GHz";
                    const cpuTempStr = s.cpu_temp !== null && s.cpu_temp !== undefined ? `${s.cpu_temp.toFixed(0)}°C` : "teplota N/A";
                    setBartText(cpuSec.badge, `${freqStr} • ${cpuTempStr}`);
                    cpuBar.update(s.cpu_percent, `Rychlost / vytížení jádra`);

                    setBartText(ramSec.badge, `Celkem ${s.ram_total.toFixed(1)} GB`);
                    ramUsedBar.update(
                        s.ram_used_percent,
                        `Použito: ${s.ram_used.toFixed(1)} / ${s.ram_total.toFixed(1)} GB`
                    );
                    ramFreeBar.update(
                        s.ram_free_percent,
                        `Volné: ${s.ram_free.toFixed(1)} / ${s.ram_total.toFixed(1)} GB`,
                        `${s.ram_free_percent.toFixed(0)}% volno`
                    );

                    const gpuTempStr = s.gpu_temp !== null && s.gpu_temp !== undefined ? `${s.gpu_temp.toFixed(0)}°C` : "teplota N/A";
                    setBartText(gpuSec.badge, `${gpuTempStr}`);
                    vramBar.update(
                        s.vram_percent,
                        `VRAM: ${s.vram_used.toFixed(1)} / ${s.vram_total.toFixed(1)} GB`
                    );
                    gpuBar.update(s.gpu_util, `GPU Výkon`);

                    const d = s.disk || {};
                    setBartText(diskSec.header.firstChild, `DISK (${d.drive || "C:"})`);
                    setBartText(diskSec.badge, `Celkem ${(d.total_gb || 0).toFixed(0)} GB`);
                    diskBar.update(
                        d.percent || 0,
                        `Využito: ${(d.used_gb || 0).toFixed(1)} GB • Volno: ${(d.free_gb || 0).toFixed(1)} GB`
                    );
                };


    updaters.add(updater);startPolling();return ()=>{updaters.delete(updater);container.remove();};
}

app.registerExtension({
    name: "BART.LiveMonitor",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name === "BartLiveMonitorGPU") {
            const onNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                onNodeCreated?.apply(this, arguments);
                this.color = "#1b1f2a";
                this.bgcolor = "#151821";

                const container = document.createElement("div");
                container.style.cssText = "padding: 6px 4px 2px 4px; width: 100%; box-sizing: border-box;";

                const vramBar = createBarBlock("VRAM: 0.0 / 0.0 GB", 16);
                const gpuBar = createBarBlock("GPU Výkon", 12);
                gpuBar.wrap.style.marginBottom = "0";

                container.appendChild(vramBar.wrap);
                container.appendChild(gpuBar.wrap);
                container.appendChild(createCleanBar(true, false, false));
                container.appendChild(createBartFooter());

                this.addDOMWidget("bart_gpu_monitor_ui", "div", (installLanguage(this,container),container), {
                    serialize: false,
                    hideOnZoom: false,
                });
                this.setSize([330, 224]);

                const updater = (s) => {
                    const tempStr = s.gpu_temp !== null && s.gpu_temp !== undefined ? ` • ${s.gpu_temp.toFixed(0)}°C` : "";
                    vramBar.update(
                        s.vram_percent,
                        `VRAM: ${s.vram_used.toFixed(1)} / ${s.vram_total.toFixed(1)} GB`
                    );
                    gpuBar.update(s.gpu_util, `GPU Výkon${tempStr}`);
                };
                updaters.add(updater);
                startPolling();

                const origOnRemoved = this.onRemoved;
                this.onRemoved = function () {
                    updaters.delete(updater);
                    origOnRemoved?.apply(this, arguments);
                };
            };
        }

        if (nodeData.name === "BartLiveMonitorRAM") {
            const onNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                onNodeCreated?.apply(this, arguments);
                this.color = "#1b1f2a";
                this.bgcolor = "#151821";

                const container = document.createElement("div");
                container.style.cssText = "padding: 6px 4px 2px 4px; width: 100%; box-sizing: border-box;";

                const ramBar = createBarBlock("RAM: 0.0 / 0.0 GB", 16);
                ramBar.wrap.style.marginBottom = "0";

                container.appendChild(ramBar.wrap);
                container.appendChild(createCleanBar(false, true, false));
                container.appendChild(createBartFooter());

                this.addDOMWidget("bart_ram_monitor_ui", "div", (installLanguage(this,container),container), {
                    serialize: false,
                    hideOnZoom: false,
                });
                this.setSize([330, 170]);

                const updater = (s) => {
                    ramBar.update(
                        s.ram_used_percent,
                        `Využito ${s.ram_used.toFixed(1)} / ${s.ram_total.toFixed(1)} GB • Volno ${s.ram_free.toFixed(1)} GB (${s.ram_free_percent.toFixed(0)}%)`
                    );
                };
                updaters.add(updater);
                startPolling();

                const origOnRemoved = this.onRemoved;
                this.onRemoved = function () {
                    updaters.delete(updater);
                    origOnRemoved?.apply(this, arguments);
                };
            };
        }

        if (nodeData.name === "BartSystemMonitorAll") {
            const onNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                onNodeCreated?.apply(this, arguments);
                this.color = "#1b1f2a";
                this.bgcolor = "#151821";

                const container = document.createElement("div");
                container.style.cssText = "padding: 4px 4px 2px 4px; width: 100%; box-sizing: border-box; font-family: Inter, Segoe UI, sans-serif;";

                const cpuSec = createSectionHeader("PROCESOR (CPU)", "-- GHz • --°C");
                const cpuBar = createBarBlock("Vytížení CPU", 13, true);

                const ramSec = createSectionHeader("OPERAČNÍ PAMĚŤ (RAM)", "0.0 GB celkem");
                const ramUsedBar = createBarBlock("Využito RAM", 13, true);
                const ramFreeBar = createBarBlock("Zbývá / Volno RAM", 11, true);

                const gpuSec = createSectionHeader("GRAFIKA (GPU & VRAM)", "--°C");
                const vramBar = createBarBlock("VRAM", 13, true);
                const gpuBar = createBarBlock("GPU Výkon", 11, true);

                const diskSec = createSectionHeader("DISK (C:)", "0.0 GB");
                const diskBar = createBarBlock("Využití disku", 13, true);
                diskBar.wrap.style.marginBottom = "0";

                container.appendChild(cpuSec.header);
                container.appendChild(cpuBar.wrap);

                container.appendChild(ramSec.header);
                container.appendChild(ramUsedBar.wrap);
                container.appendChild(ramFreeBar.wrap);

                container.appendChild(gpuSec.header);
                container.appendChild(vramBar.wrap);
                container.appendChild(gpuBar.wrap);

                container.appendChild(diskSec.header);
                container.appendChild(diskBar.wrap);

                container.appendChild(createCleanBar(true, true, true));
                container.appendChild(createBartFooter());

                this.addDOMWidget("bart_system_monitor_all_ui", "div", (installLanguage(this,container),container), {
                    serialize: false,
                    hideOnZoom: false,
                });
                this.setSize([360, 490]);

                const updater = (s) => {
                    const freqStr = s.cpu_freq_ghz ? `${s.cpu_freq_ghz.toFixed(2)} GHz` : "-- GHz";
                    const cpuTempStr = s.cpu_temp !== null && s.cpu_temp !== undefined ? `${s.cpu_temp.toFixed(0)}°C` : "teplota N/A";
                    setBartText(cpuSec.badge, `${freqStr} • ${cpuTempStr}`);
                    cpuBar.update(s.cpu_percent, `Rychlost / vytížení jádra`);

                    setBartText(ramSec.badge, `Celkem ${s.ram_total.toFixed(1)} GB`);
                    ramUsedBar.update(
                        s.ram_used_percent,
                        `Použito: ${s.ram_used.toFixed(1)} / ${s.ram_total.toFixed(1)} GB`
                    );
                    ramFreeBar.update(
                        s.ram_free_percent,
                        `Volné: ${s.ram_free.toFixed(1)} / ${s.ram_total.toFixed(1)} GB`,
                        `${s.ram_free_percent.toFixed(0)}% volno`
                    );

                    const gpuTempStr = s.gpu_temp !== null && s.gpu_temp !== undefined ? `${s.gpu_temp.toFixed(0)}°C` : "teplota N/A";
                    setBartText(gpuSec.badge, `${gpuTempStr}`);
                    vramBar.update(
                        s.vram_percent,
                        `VRAM: ${s.vram_used.toFixed(1)} / ${s.vram_total.toFixed(1)} GB`
                    );
                    gpuBar.update(s.gpu_util, `GPU Výkon`);

                    const d = s.disk || {};
                    setBartText(diskSec.header.firstChild, `DISK (${d.drive || "C:"})`);
                    setBartText(diskSec.badge, `Celkem ${(d.total_gb || 0).toFixed(0)} GB`);
                    diskBar.update(
                        d.percent || 0,
                        `Využito: ${(d.used_gb || 0).toFixed(1)} GB • Volno: ${(d.free_gb || 0).toFixed(1)} GB`
                    );
                };

                updaters.add(updater);
                startPolling();

                const origOnRemoved = this.onRemoved;
                this.onRemoved = function () {
                    updaters.delete(updater);
                    origOnRemoved?.apply(this, arguments);
                };
            };
        }
    },
});
