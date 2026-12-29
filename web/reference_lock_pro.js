import {bartViewportSettling} from './zoom_stability.js';
import {installLanguage} from './language.js';
import { app } from '../../scripts/app.js';
import { api } from '../../scripts/api.js';
import { createBartFooter } from './bart_brand.js';

const handlers = new Map();
console.info('[BART] Quality MASTER UI X-RAY V1 loaded');
const marks = [25,50,75,100];
api.addEventListener('bart_h3_reference_lock', e => {
    const d=e.detail;
    if(d) handlers.get(String(d.node_id))?.(d);
});
function el(tag,css='',text='') { const x=document.createElement(tag); x.style.cssText=css; x.textContent=text; return x; }
const control='background:#1e2433;color:#e2e8f0;border:1px solid #334155;border-radius:4px;padding:4px;box-sizing:border-box;';
function setWidget(w,v,node){ if(!w)return; w.value=v; w.callback?.(v,app.canvas,node); node?.setDirtyCanvas?.(true,true); }
const policies=['native','finish','imprint','xray','memory36','legacy','native37','native38','native39','native40'];
const validPolicy=v=>policies.includes(v);
// Stable backend parameter order. UI-only widgets are never part of migration.
const masterKeys=['reference_source','reference_file','enabled','color_strength','detail_strength','spatial_strength','tail_boost','reference_max_edge','debug_log','triple_memory','project_id','persistent_memory','memory_mix','protect_latent_slices','temporal_smoothing','optimization_enabled','optimization_strength','ram_cleanup','vram_cleanup','clip_index','context_mode','context_clip','latent_prefix','reference_policy'];
const masterBooleans=new Set(['enabled','debug_log','triple_memory','persistent_memory','temporal_smoothing','optimization_enabled','ram_cleanup','vram_cleanup']);
const masterNumbers=new Set(['color_strength','detail_strength','spatial_strength','tail_boost','reference_max_edge','memory_mix','protect_latent_slices','optimization_strength','clip_index','context_clip']);
function validMasterValue(k,v){
    if(k==='reference_policy')return validPolicy(v);
    if(k==='context_mode')return ['auto','manual','off'].includes(v);
    if(k==='reference_source')return ['connected','file'].includes(v);
    if(masterBooleans.has(k))return typeof v==='boolean';
    if(masterNumbers.has(k))return typeof v==='number'&&Number.isFinite(v)&&(!['reference_max_edge','protect_latent_slices','optimization_strength','clip_index','context_clip'].includes(k)||Number.isInteger(v))&&(!['clip_index','context_clip'].includes(k)||(v>=1&&v<=30));
    return typeof v==='string';
}
function restoreMasterWidgets(node,data){
    const named=data?.widgets_values_named??{}, positional=data?.widgets_values;
    const arr=Array.isArray(positional)?positional:[];
    // Older UI-first saves may contain one leading empty DOM placeholder.
    const offset=(arr[0]===''||arr[0]==null)&&['connected','file'].includes(arr[1])?1:0;
    for(const [i,k] of masterKeys.entries()){
        if(node.inputs?.some(x=>x.name===k&&x.link!=null))continue;
        const w=node.widgets?.find(x=>x.name===k);if(!w)continue;
        const v=[named[k],arr[i+offset],...(k==='reference_policy'?[data?.properties?.bart_reference_policy,'native']:[])].find(x=>validMasterValue(k,x));
        if(v!==undefined)w.value=v;
        if(k==='reference_policy'&&validPolicy(w.value)){node.properties??={};node.properties.bart_reference_policy=w.value;}
    }
}

function stopCanvasEvents(e){e.stopPropagation();}
function protectSelect(e){for(const k of ['pointerdown','mousedown','keydown','wheel'])e.addEventListener(k,stopCanvasEvents);}
// Older saved workflows may omit the last policy widget or contain an empty
// positional value. Restore the actual serializable widget, not just the DOM.
function policyWidget(node){
    let w=node.widgets?.find(x=>x.name==='reference_policy');
    if(!w&&node.addWidget&&!node.widgets?.some(x=>x.name==='bart_reference_lock_ui')&&!node.inputs?.some(i=>i.name==='reference_policy'&&i.link!=null)){
        const v=validPolicy(node.properties?.bart_reference_policy)?node.properties.bart_reference_policy:'native';
        w=node.addWidget('combo','reference_policy',v,()=>{}, {values:[...policies]});
        if(w)w.serialize=true;
    }
    if(w&&!w._bartPolicyWrapped){
        const old=w.serializeValue;
        w.serializeValue=function(...args){
            if(node.inputs?.some(i=>i.name==='reference_policy'&&i.link!=null))return old?.apply(this,args);
            return validPolicy(w.value)?w.value:validPolicy(node.properties?.bart_reference_policy)?node.properties.bart_reference_policy:'native';
        };
        w._bartPolicyWrapped=true;
    }
    return w;
}
function commitPolicy(node,v){
    const w=policyWidget(node);
    if(!w||!validPolicy(v)||node.inputs?.some(i=>i.name==='reference_policy'&&i.link!=null))return false;
    node.properties??={};node.properties.bart_reference_policy=v;
    try{setWidget(w,v,node);}catch(e){console.warn('[BART reference policy]',e);}
    // Some converted widgets' callbacks restore a stale value. Reassert the
    // exact COMBO token and serialize it, without translating the token.
    w.value=v;node.graph?.change?.();node.setDirtyCanvas?.(true,true);return true;
}
function getClipWidget(node) {
    const slot=node.inputs?.find(i=>i.name==='clip_index');
    if(slot?.link!=null){
        const source=node.getInputNode?.(node.inputs.indexOf(slot));
        const w=source?.widgets?.find(w=>w.name==='seed'||w.name==='clip_index'||w.name==='value');
        return w ? {node:source,w} : null;
    }
    const w=node.widgets?.find(w=>w.name==='clip_index');
    return w ? {node,w} : null;
}
app.registerExtension({
    name:'BART.H3ReferenceLockPRO',
    async beforeRegisterNodeDef(nodeType,nodeData){
        const v05=nodeData.name==='BartH3QualityMasterV05';
        const quality=v05||nodeData.name==='BartH3QualityMaster';
        if(!quality&&nodeData.name!=='BartH3ReferenceLockPRO')return;
        const old=nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated=function(){
            old?.apply(this,arguments);
            const node=this;
            if(node._bartMasterUIAttached)return;
            node._bartMasterUIAttached=true;
            if(v05){
                const panel=el('div','width:100%;height:100%;box-sizing:border-box;display:flex;flex-direction:column;gap:8px;padding:12px;background:#12151e;color:#dce4ff;font:14px Segoe UI,sans-serif;');
                panel.append(el('div','font-weight:750;color:#a5b4fc;','ENGINE LABORATORY V16 • 𝘽𝘼𝙍𝙏'));
                panel.append(el('div','color:#94a3b8;','Pasivní diagnostika H3 • klip 1 • bez korekcí'));
                const log=el('textarea','flex:1;min-height:180px;width:100%;background:#0d1017;color:#dce4ff;resize:none;font:12px monospace;');log.readOnly=true;panel.append(log);
                const copy=el('button','padding:10px;cursor:pointer;','Kopírovat');copy.type='button';copy.onclick=async()=>{try{await navigator.clipboard.writeText(log.value);copy.textContent='Zkopírováno';}catch{log.focus();log.select();copy.textContent='Ctrl+C';}};panel.append(copy);
                const status=el('div','color:#94a3b8;','Čekám');panel.append(status);
                let busy=false, removed=false;
                const poll=async()=>{if(busy||removed)return;busy=true;try{const r=await api.fetchApi('/bart/engine_lab/latest');if(!r.ok)throw Error('HTTP '+r.status);const d=await r.json();if(!removed&&log.value!==d.text){log.value=d.text;log.scrollTop=log.scrollHeight;copy.textContent='Kopírovat';}status.textContent='Záznam na disku • BART_DIAG_TEST_A3';}catch(e){status.textContent=String(e);}finally{busy=false;}};
                node.addDOMWidget('bart_engine_lab','div',panel,{serialize:false,hideOnZoom:false});
                node.title='Engine Laboratory V16 𝘽𝘼𝙍𝙏';const timer=setInterval(()=>{if(!document.hidden&&!bartViewportSettling())poll();},1500);poll();const oldRemoved=node.onRemoved;node.onRemoved=function(){removed=true;clearInterval(timer);return oldRemoved?.apply(this,arguments);};return;
            }

            const fixTitle=()=>{if(v05&&['BART H3 Reference Lock PRO v0.5 • Quality MASTER','BART • H3 Reference Lock PRO v0.5 | QUALITY MASTER'].includes(node.title))node.title='H3 Reference Lock PRO v0.5 • Quality MASTER 𝘽𝘼𝙍𝙏';};
            fixTitle();
            node.color='#1b1f2a'; node.bgcolor='#12151e';
            const root=el('div','width:100%;height:100%;box-sizing:border-box;background:#0d1017;border:1px solid #252b3b;border-radius:8px;padding:8px;display:flex;flex-direction:column;gap:7px;overflow:auto;color:#e2e8f0;font:12px Inter,Segoe UI,sans-serif;');
            const headline=el('div','font-weight:700;color:#38bdf8;letter-spacing:.5px;',quality?'H3 • QUALITY MASTER / BART LONG MOVIE 30':'H3 • REFERENCE MEMORY / BART LONG MOVIE 30'); root.append(headline);
            const clipRow=el('div','display:flex;align-items:center;gap:8px;'); clipRow.append(el('span','flex:1;','Vybrat klip')); const clip=el('select',control+'width:125px;');
            for(let i=1;i<=30;i++){const o=el('option','',`Klip ${String(i).padStart(2,'0')} / 30`);o.value=String(i);clip.append(o);} clipRow.append(clip);root.append(clipRow);
            const linkText=el('div','color:#94a3b8;font-size:10px;','');root.append(linkText);
            protectSelect(clip);clip.onchange=()=>{const t=getClipWidget(node);if(t&&(!v05||getW('context_mode')?.value!=='auto')){setWidget(t.w,Number(clip.value),t.node);node.graph?.change?.();linkText.textContent='Číslo klipu nastaveno: '+clip.value;}};
            const getW=name=>node.widgets?.find(w=>w.name===name);
            let syncTriple=()=>{}, topPanel=null;
            if(v05){
                const panel=el('div','box-sizing:border-box;width:100%;flex:0 0 auto;padding:12px;font:12px Inter,Segoe UI,sans-serif;color:#e2e8f0;border:1px solid transparent;border-radius:10px;background:linear-gradient(145deg,#172135,#201b31) padding-box,linear-gradient(110deg,#38bdf8,#818cf8,#f43f5e) border-box;display:flex;flex-direction:column;gap:8px;');
                const title=el('div','font-size:17px;font-weight:850;letter-spacing:.6px;background:linear-gradient(90deg,#67d6ff,#a5a9ff,#ff8298);background-clip:text;-webkit-background-clip:text;color:transparent;','TROJITÁ LATENTNÍ PAMĚŤ');
                const toggle=el('button','width:100%;padding:9px;border-radius:7px;border:1px solid #697bc3;color:#fff;font-weight:750;cursor:pointer;');toggle.type='button';toggle.setAttribute('aria-label','Trojitá latentní paměť – Quality MASTER');
                const layers=el('div','display:grid;grid-template-columns:repeat(3,1fr);gap:5px;');
                const cards=['MASTER','QUALITY','MOTION'].map((name,i)=>{const a=el('span',`text-align:center;padding:5px 2px;border-radius:4px;border:1px solid ${['#38bdf8','#818cf8','#f43f5e'][i]};color:${['#67d6ff','#a5a9ff','#ff8298'][i]};font-weight:700;`,name);layers.append(a);return a;});
                const detail=el('div','font-size:11px;color:#b8c5dd;');
                const linked=name=>node.inputs?.some(i=>i.name===name&&i.link!=null);
                // Values remain native; the main panel only mirrors their state.
                syncTriple=()=>{
                    const enabled=getW('enabled'),triple=getW('triple_memory');
                    const on=enabled?.value===true,mem=triple?.value===true,full=on&&mem;
                    const locked=linked('enabled')||linked('triple_memory');
                    toggle.disabled=!enabled||!triple||locked;
                    toggle.textContent=locked?'MASTER • ŘÍZEN KABELEM':full?'MASTER ZAPNUT':on?'MASTER • PAMĚŤ VYPNUTA':'MASTER VYPNUT';
                    toggle.setAttribute('aria-pressed',locked?'false':on&&!mem?'mixed':String(full));
                    toggle.style.background=full?'linear-gradient(100deg,#235f88,#5b4ba4,#91435f)':'#292e3c';
                    cards.forEach((c,i)=>c.style.opacity=on&&(i===0||mem)?'1':'.42');
                    detail.textContent=locked?'Nastavení je řízeno připojeným vstupem.':full?'Kontinuita klipů • reference, kvalita a pohyb':on?'Kliknutím zapneš i trojitou paměť.':'Načítání kontextu má vlastní nastavení.';
                };
                toggle.onclick=()=>{
                    const enabled=getW('enabled'),triple=getW('triple_memory');
                    if(!enabled||!triple||linked('enabled')||linked('triple_memory'))return;
                    const next=!(enabled.value===true&&triple.value===true);
                    setWidget(enabled,next,node);setWidget(triple,next,node);
                    node.graph?.change?.();syncTriple();
                };
                panel.append(title,toggle,layers,detail);topPanel=panel;syncTriple();
            }
            let contextStatus,modeSelect,contextClip,contextInfo;
            let autoState=null,autoError='',autoPending=false,autoStamp=0,autoKey='',autoGeneration=0,autoRunning=false;
            const linkedInput=name=>node.inputs?.some(i=>i.name===name&&i.link!=null);
            function invalidateAuto(){autoGeneration++;autoState=null;autoError='';autoKey='';autoStamp=0;}
            async function refreshAuto(force=false){
                if(!v05||getW('context_mode')?.value!=='auto'||autoRunning)return;
                const prefix=getW('latent_prefix')?.value;
                if(linkedInput('latent_prefix')||linkedInput('context_mode')||!prefix){autoState=null;autoError='Prefix nebo režim řídí kabel.';return;}
                if(prefix!==autoKey){invalidateAuto();autoKey=prefix;}
                if(autoPending||(!force&&Date.now()-autoStamp<2000))return;
                autoPending=true;autoStamp=Date.now();const generation=autoGeneration;
                try{
                    const r=await api.fetchApi('/bart/quality-master/next?'+new URLSearchParams({prefix}),{cache:'no-store'});
                    const d=await r.json();if(!r.ok||d.error)throw Error(d.error||'HTTP '+r.status);
                    if(generation!==autoGeneration||autoRunning||getW('context_mode')?.value!=='auto'||getW('latent_prefix')?.value!==prefix)return;
                    autoState=d;autoError='';
                    const w=getW('clip_index');if(w&&!linkedInput('clip_index')&&Number.isInteger(d.next)&&w.value!==d.next){setWidget(w,d.next,node);node.setDirtyCanvas?.(true,true);}
                }catch(e){if(generation===autoGeneration){autoState=null;autoError=String(e.message||e);}}
                finally{autoPending=false;}
            }
            const afterExecution=()=>{if(autoRunning){autoRunning=false;invalidateAuto();refreshAuto(true);}};
            if(v05)for(const e of ['execution_success','execution_error','execution_interrupted'])api.addEventListener(e,afterExecution);

            if(v05){
                const modeRow=el('div','display:flex;align-items:center;gap:6px;');modeRow.append(el('span','flex:1;','Načítání latentu'));
                modeSelect=el('select',control+'width:155px;');for(const [v,t] of [['auto','AUTO · další klip'],['manual','RUČNĚ · vybrat'],['off','OFF · čistý start']]){const o=el('option','',t);o.value=v;modeSelect.append(o);}modeRow.append(modeSelect);root.append(modeRow);
                const manualRow=el('div','display:flex;align-items:center;gap:6px;');manualRow.append(el('span','flex:1;','Zdrojový latent'));contextClip=el('select',control+'width:125px;');for(let i=1;i<=30;i++){const o=el('option','',`Latent ${String(i).padStart(2,'0')}`);o.value=String(i);contextClip.append(o);}manualRow.append(contextClip);root.append(manualRow);
                contextInfo=el('div','font-size:10px;color:#94a3b8;','');root.append(contextInfo);
                contextStatus=el('div','font-size:11px;color:#fbbf24;overflow-wrap:anywhere;','Latent: čeká na spuštění');root.append(contextStatus);
                protectSelect(modeSelect);protectSelect(contextClip);modeSelect.onchange=()=>{if(linkedInput('context_mode'))return;const v=modeSelect.value;setWidget(getW('context_mode'),v,node);node.graph?.change?.();invalidateAuto();contextStatus.textContent='Latent: čeká na spuštění';if(v==='auto')refreshAuto(true);};
                contextClip.onchange=()=>{if(linkedInput('context_clip'))return;setWidget(getW('context_clip'),Number(contextClip.value),node);node.graph?.change?.();contextStatus.textContent='Latent: čeká na spuštění';};
            }
            let policySelect, policyInfo, cubeButton, xrayButton;
            const syncPolicy=()=>{
                if(!v05)return;
                const w=policyWidget(node), locked=linkedInput('reference_policy');
                const v=validPolicy(w?.value)?w.value:validPolicy(node.properties?.bart_reference_policy)?node.properties.bart_reference_policy:'native';
                if(w&&!locked&&!validPolicy(w.value))w.value=v;
                if(policySelect){policySelect.disabled=!w||locked;if(policySelect.value!==v)policySelect.value=v;}
                if(cubeButton){cubeButton.disabled=!w||locked;cubeButton.textContent=v==='imprint'?'CUBE V1 • AKTIVNÍ':'AKTIVOVAT LATENT IMPRINT CUBE V1';cubeButton.style.background=v==='imprint'?'#285b48':'#494477';cubeButton.setAttribute('aria-pressed',String(v==='imprint'));}
                if(xrayButton){xrayButton.disabled=!w||locked;xrayButton.textContent=v==='xray'?'X-RAY V1 • AKTIVNÍ':'AKTIVOVAT X-RAY V1';xrayButton.style.background=v==='xray'?'#285b48':'#494477';}
                if(policyInfo)policyInfo.textContent=locked?'Ochrana reference je řízena kabelem.':!w?'Ochrana reference: widget nedostupný. Restartuj ComfyUI.':({native:'Nativní H3 beze změny • paměť pouze ukládá, návaznost řeší Motion Context.',finish:'Nativní H3 + jemná statistická korekce MASTER / QUALITY / MOTION po samplingu.',imprint:'CUBE V1: otisk MASTER/QUALITY/TAIL do počátečního šumu. Míchání paměti = síla otisku.',xray:'X-RAY V1: spektrální otisk do šumu. Míchání paměti 0.00–0.10; doporučeno 0.10.',memory36:'TLM36: omezená korekce x0 v 50/75 %; míchání 0.10; šum beze změny.',native40:'TLM40: dlouhodobý QUALITY + čerstvá odlišná reference; bez korekcí šumu.',native39:'TLM39: poslední schválený QUALITY z historie; Motion Context z aktuálního zdroje; bez schváleného otisku jen MASTER.',native38:'TLM38: adaptivní výběr jedné reference; bez korekce šumu nebo x0.',native37:'TLM37: jedna nativní reference DiT; míchání 0 = OFF, nad 0 = ON; bez korekcí šumu.',legacy:'Experimentální zásahy během samplingu – mohou narušit referenci.'})[v];
            };
            if(v05){
                const r=el('div','display:flex;align-items:center;gap:6px;');r.append(el('span','flex:1;','Ochrana reference'));
                policySelect=el('select',control+'width:170px;');
                for(const [v,t] of [['native','Nativní H3'],['finish','Jemná finální korekce'],['imprint','Latent Imprint Cube V1'],['xray','Latent X-Ray Projection V1'],['memory36','TLM36 • Adaptive Memory'],['native37','TLM37 • Native Reference'],['native38','TLM38 • Native Adaptive Memory'],['native39','TLM39 • Anchored Memory'],['native40','TLM40 • Hybrid Anchored Memory'],['legacy','Původní (experiment)']]){const o=el('option','',t);o.value=v;policySelect.append(o);}
                r.append(policySelect);root.append(r);policyInfo=el('div','font-size:10px;color:#94a3b8;','');root.append(policyInfo);
                cubeButton=el('button',control+'width:100%;padding:8px;font-weight:700;cursor:pointer;','AKTIVOVAT LATENT IMPRINT CUBE V1');cubeButton.type='button';cubeButton.onclick=()=>{commitPolicy(node,'imprint');syncPolicy();};root.append(cubeButton);
                xrayButton=el('button',control+'width:100%;padding:8px;font-weight:700;cursor:pointer;','AKTIVOVAT X-RAY V1');xrayButton.type='button';xrayButton.onclick=()=>{commitPolicy(node,'xray');syncPolicy();};root.append(xrayButton);
                protectSelect(policySelect);policySelect.onchange=()=>{const v=policySelect.value;commitPolicy(node,v);syncPolicy();};syncPolicy();
            }
            const source=getW('reference_source'), file=getW('reference_file');
            const sourceRow=el('div','display:flex;align-items:center;gap:6px;'); sourceRow.append(el('span','flex:1;','Reference'));
            const pick=el('select',control+'width:150px;');for(const [v,t] of [['connected','Vstup IMAGE'],['file','Fotografie z disku']]){const o=el('option','',t);o.value=v;pick.append(o);}sourceRow.append(pick);root.append(sourceRow);
            const sourceHint=el('div','font-size:10px;color:#fbbf24;','');if(quality)root.append(sourceHint);
            const fileRow=el('div','display:flex;gap:4px;');const files=el('select',control+'flex:1;min-width:0;');const upload=el('button',control+'cursor:pointer;','Nahrát');upload.type='button'; fileRow.append(files,upload);root.append(fileRow);
            const hidden=el('input','display:none;');hidden.type='file';hidden.accept='image/png,image/jpeg,image/webp,image/bmp,image/tiff';root.append(hidden);
            const preview=el('div','background:#07090d;border:1px solid #1e2433;border-radius:5px;height:118px;min-height:118px;display:flex;align-items:center;justify-content:center;overflow:hidden;');
            const image=el('img','max-width:100%;max-height:100%;object-fit:contain;display:none;');const placeholder=el('span','color:#94a3b8;text-align:center;padding:5px;','Náhled se zobrazí po výběru / spuštění.');preview.append(image,placeholder);root.append(preview);
            const refLabel=el('div','font-size:10px;color:#94a3b8;overflow-wrap:anywhere;','Referenční paměť: čeká');root.append(refLabel);
            function showImage(src){image.src=src;image.style.display='block';placeholder.style.display='none';}
            image.onerror=()=>{image.style.display='none';placeholder.style.display='block';};
            function showFile(){const f=file?.value;if(pick.value==='file'&&f&&f!=='none'){const url=new URLSearchParams({filename:f,type:'input',subfolder:''});showImage(api.apiURL('/view?'+url));refLabel.textContent=f;}else{image.removeAttribute('src');image.style.display='none';placeholder.style.display='block';refLabel.textContent='Vstup IMAGE • náhled po spuštění';}}
            let known=''; function refreshFiles(){const list=Array.isArray(file?.options?.values)?file.options.values:[];const values=[...new Set(['none',...list,...(file?.value?[file.value]:[])])];const sig=JSON.stringify(values);if(sig!==known){known=sig;files.replaceChildren(...values.map(v=>{const o=el('option','',v==='none'?'Vyber fotografii':v);o.value=v;return o;}));}files.value=file?.value||'none';}
            function kreaLinked(){try{const i=node.inputs?.findIndex(x=>x.name==='image')??-1;if(i<0)return false;const l=node.inputs[i]?.link;const graph=node.graph;const link=graph?.links?.get?.(l)??graph?.links?.[l]??graph?._links?.get?.(l)??graph?._links?.[l];const origin=node.getInputNode?.(i)??(link?graph?.getNodeById?.(link.origin_id):null);return origin?.type==='BartKreaImageStudio'||origin?.comfyClass==='BartKreaImageStudio';}catch{return false;}}
            function refreshSource(){const shared=kreaLinked();if(shared&&source?.value!=='connected')setWidget(source,'connected',node);if(shared&&file?.value!=='none')setWidget(file,'none',node);pick.value=source?.value||'connected';pick.disabled=shared;sourceRow.style.display=shared?'none':'flex';fileRow.style.display=!shared&&pick.value==='file'?'flex':'none';sourceHint.textContent=shared?'Picture 1 • automaticky z Krea Image Studia':pick.value==='file'?'Vlastní soubor MASTERu nemění obrázek v generátoru H3. Pro shodnou referenci vyber Vstup IMAGE.':'';refreshFiles();}
            pick.onchange=()=>{setWidget(source,pick.value,node);refreshSource();showFile();};
            files.onchange=()=>{setWidget(file,files.value,node);showFile();};
            upload.onclick=()=>hidden.click();
            hidden.onchange=async()=>{const f=hidden.files?.[0];if(!f)return;upload.disabled=true;try{const form=new FormData();form.append('image',f);form.append('type','input');form.append('overwrite','false');const r=await api.fetchApi('/upload/image',{method:'POST',body:form});if(!r.ok)throw Error('HTTP '+r.status);const data=await r.json();if(data.subfolder)throw Error('Neočekávaná podsložka');const name=data.name;if(!name)throw Error('Chybí název');if(file?.options){const vals=Array.isArray(file.options.values)?file.options.values:[];file.options.values=[...new Set([...vals,name])];}setWidget(source,'file',node);setWidget(file,name,node);refreshSource();showFile();}catch(e){refLabel.textContent='Nahrání selhalo: '+e.message;}finally{hidden.value='';upload.disabled=false;}};
            const status=el('div','font-weight:700;color:#38bdf8;','ČEKÁ NA GENEROVÁNÍ');root.append(status);
            const track=el('div','background:#232733;border-radius:4px;height:8px;min-height:8px;overflow:hidden;');const fill=el('div','height:100%;width:0;background:linear-gradient(90deg,#38bdf8,#818cf8,#f43f5e);transition:width .15s;');track.append(fill);root.append(track);
            const grid=el('div','display:grid;grid-template-columns:repeat(4,1fr);gap:4px;');const tiles=marks.map(p=>{const t=el('div','border:1px solid #334155;background:#1a1f2e;border-radius:4px;text-align:center;padding:5px 0;color:#94a3b8;',p+' % · čeká');grid.append(t);return t;});root.append(grid);
            const info=el('div','color:#94a3b8;','Krok – / – • korekce 0 / 4');root.append(info);
            const warn=el('div','color:#fbbf24;font-size:10px;overflow-wrap:anywhere;','');root.append(warn);
            let memoryPanel=null, memLabels={}, memState, memScore, memActions, memorySaved;
            if(quality){
                memoryPanel=el('div','display:flex;flex-direction:column;gap:6px;border-top:1px solid #252b3b;padding-top:8px;');
                memoryPanel.append(el('div','font-weight:700;color:#38bdf8;','TRIPLE LATENT MEMORY'));
                memState=el('div','font-size:11px;color:#94a3b8;','MASTER • QUALITY • MOTION — čeká');memoryPanel.append(memState);
                memorySaved=el('div','font-size:10px;color:#94a3b8;','Paměť nového klipu: čeká');memoryPanel.append(memorySaved);
                memScore=el('div','font-size:10px;color:#94a3b8;','Poměr jemných frekvencí: —');memoryPanel.append(memScore);
                memoryPanel.append(el('div','font-weight:700;color:#38bdf8;border-top:1px solid #252b3b;padding-top:6px;','OPTIONAL MEMORY OPTIMIZATION'));
                for(const [key,label] of [['vram','VRAM'],['ram','RAM']]){
                    const line=el('div','display:flex;justify-content:space-between;font-size:11px;');line.append(el('span','',label));const val=el('span','color:#94a3b8;','—');line.append(val);memoryPanel.append(line);
                    const bar=el('div','background:#272d3b;height:7px;min-height:7px;border-radius:4px;overflow:hidden;');const used=el('div','height:100%;width:0;background:#38bdf8;');bar.append(used);memoryPanel.append(bar);memLabels[key]={val,used};
                }
                memActions=el('div','font-size:10px;color:#94a3b8;','Čištění vypnuto');memoryPanel.append(memActions);
                root.append(memoryPanel);
            }
            // Use one DOM widget. Do not move it in node.widgets or modify the
            // order of serialized backend values. Mirror native controls in the
            // panel and collapse only their presentation; native fallback is
            // available from the right-click menu.
            const advancedFields=[];
            const nativePresentation=new Map();
            let nativeVisible=false;
            let advanced;
            function setNativePresentation(show){
                for(const k of masterKeys){
                    const w=getW(k);if(!w)continue;
                    // Never change a converted input widget managed by ComfyUI.
                    if(node.inputs?.some(i=>i.name===k&&(i.link!=null||i.widget==null)))continue;
                    if(!nativePresentation.has(w)){
                        if(w.hidden||w.type==='hidden'||String(w.type).startsWith('converted-widget'))continue;
                        nativePresentation.set(w,{type:w.type,hidden:w.hidden,computeSize:w.computeSize});
                    }
                    const old=nativePresentation.get(w);
                    if(show){w.type=old.type;w.hidden=old.hidden;w.computeSize=old.computeSize;}
                    else{w.hidden=true;w.type='hidden';w.computeSize=()=>[0,-4];}
                }
            }
            function syncAdvanced(){
                for(const {k,input} of advancedFields){
                    const w=getW(k);input.disabled=!w||linkedInput(k);
                    if(!w||document.activeElement===input)continue;
                    if(input.type==='checkbox')input.checked=w.value===true;
                    else if(input.value!==String(w.value??''))input.value=String(w.value??'');
                }
            }
            if(v05){
                advanced=el('details','border:1px solid #334155;border-radius:6px;padding:6px;flex:none;');
                advanced.append(el('summary','cursor:pointer;font-weight:700;color:#a5b4fc;','Pokročilé nastavení / Advanced settings'));
                const labels={enabled:'Zapnuto',triple_memory:'Trojitá paměť',color_strength:'Síla barev',detail_strength:'Síla detailů',spatial_strength:'Prostorová síla',tail_boost:'Zesílení konce',reference_max_edge:'Max. hrana reference',debug_log:'Diagnostický log',project_id:'Projekt',persistent_memory:'Trvalá paměť',memory_mix:'Míchání paměti',protect_latent_slices:'Chránit latentní vrstvy',temporal_smoothing:'Časové vyhlazení',optimization_enabled:'Optimalizace',optimization_strength:'Síla optimalizace',ram_cleanup:'Čištění RAM',vram_cleanup:'Čištění VRAM',latent_prefix:'Prefix latentů'};
                for(const [k,label] of Object.entries(labels)){
                    const row=el('label','display:flex;align-items:center;gap:6px;min-height:26px;');row.append(el('span','flex:1;',label));
                    const input=el('input',control+'max-width:60%;');const w=getW(k);
                    input.type=masterBooleans.has(k)?'checkbox':masterNumbers.has(k)?'number':'text';
                    if(input.type==='number'){
                        for(const a of ['min','max'])if(Number.isFinite(w?.options?.[a]))input[a]=String(w.options[a]);
                        input.step=String(w?.options?.step2??(Number.isInteger(w?.value)&&['reference_max_edge','protect_latent_slices','optimization_strength'].includes(k)?1:'any'));
                    }
                    protectSelect(input);input.onchange=()=>{
                        const current=getW(k);if(!current||linkedInput(k))return syncAdvanced();
                        const value=input.type==='checkbox'?input.checked:input.type==='number'?Number(input.value):input.value;
                        if((input.type==='number'&&(!input.value.trim()||!input.checkValidity()))||!validMasterValue(k,value)){input.value=String(current.value??'');return;}
                        setWidget(current,value,node);node.graph?.change?.();syncTriple();syncAdvanced();
                    };
                    row.append(input);advanced.append(row);advancedFields.push({k,input});
                }
                root.append(advanced);
            }
            root.append(createBartFooter());
            if(topPanel){
                root.prepend(topPanel);
                // The panel stays at the top of its own scroll area, including
                // when the advanced settings below it are open.
                topPanel.style.position='sticky';topPanel.style.top='0';topPanel.style.zIndex='2';
                topPanel.append(el('div','font-size:9px;color:#8591a7;text-align:right;','TLM35 • izolace paměti podle modelu a projektu'));
            }
            const ui=node.addDOMWidget('bart_reference_lock_ui','div',(installLanguage(node,root),root),{serialize:false,hideOnZoom:false,...(v05?{getMinHeight:()=>720,getMaxHeight:()=>1450}:{})});
            let ensureLayout=()=>{};
            if(v05&&ui){
                ui.serialize=false;
                const originalSerialize=node.serialize;
                if(typeof originalSerialize==='function')node.serialize=function(...args){
                    const result=originalSerialize.apply(this,args);
                    if(result){result.widgets_values_named??={};for(const k of masterKeys){const w=getW(k);if(w&&validMasterValue(k,w.value)&&!linkedInput(k))result.widgets_values_named[k]=w.value;}}
                    return result;
                };
                ensureLayout=()=>{
                    syncTriple();syncAdvanced();
                    const min=node.computeSize?.();
                    const width=Math.max(510,Number(node.size?.[0])||0,Number(min?.[0])||0);
                    const height=Math.max(1580,Number(node.size?.[1])||0,Number(min?.[1])||0);
                    if(width!==node.size?.[0]||height!==node.size?.[1])node.setSize?.([width,height]);
                    node.setDirtyCanvas?.(true,true);
                };
                const oldMenu=node.getExtraMenuOptions;
                node.getExtraMenuOptions=function(canvas,options){
                    const result=oldMenu?.apply(this,arguments);
                    const menu=Array.isArray(options)?options:Array.isArray(result)?result:null;
                    menu?.push({content:nativeVisible?'BART: Skrýt nativní ovladače':'BART: Zobrazit nativní ovladače (záloha)',callback:()=>{nativeVisible=!nativeVisible;setNativePresentation(nativeVisible);ensureLayout();}});
                    return result;
                };
                // Only hide native presentation after the DOM widget was added.
                setNativePresentation(false);
            }
            node.setSize(v05?[510,1580]:quality?[460,1100]:[430,740]);
            if(v05)ensureLayout();
            let step=0,total=0,lastSource='',activeClip=null;
            const handle=d=>{
                if(d.status==='context'&&contextStatus){
                    activeClip=d.clip;autoRunning=d.context_mode==='auto';invalidateAuto();
                    if(autoRunning&&Number.isInteger(d.clip)&&!linkedInput('clip_index')){const w=getW('clip_index');if(w&&w.value!==d.clip)setWidget(w,d.clip,node);}
                    contextStatus.textContent=d.context_message;contextStatus.style.color=d.context_loaded?'#4ade80':'#fbbf24';return;
                }
                if(d.status==='preparing'||(d.status==='running'&&d.step===0)){step=0;total=0;warn.textContent='';if(memorySaved)memorySaved.textContent='Paměť nového klipu: čeká';}
                activeClip=d.clip; if(Number.isFinite(d.step))step=Math.max(step,d.step);if(d.total>0)total=d.total;
                const safe=['native','finish','imprint','xray','native37','native38','native39','native40'].includes(d.reference_policy);const applied=new Set(safe?(d.checked||[]):(d.applied||[]));let text={preparing:'PŘÍPRAVA REFERENCE',ready:'REFERENCE PŘIPRAVENA',running:'GENEROVÁNÍ',memory_saved:'PAMĚŤ ULOŽENA',native_done:d.reference_policy==='native40'?'NATIVE40':d.reference_policy==='native39'?'NATIVE39':d.reference_policy==='native38'?'HOTOVO • NATIVE38':d.reference_policy==='native37'?'HOTOVO • NATIVE37':d.reference_policy==='memory36'?'HOTOVO • TLM36':d.finish_applied?'HOTOVO • FINÁLNÍ KOREKCE':'HOTOVO • NATIVNÍ H3',pulse:'KOREKCE PROVEDENA',done:'HOTOVO • 4/4',partial:'HOTOVO • NEÚPLNÉ KOREKCE',disabled:'HOTOVO • LOCK VYPNUT',error:'CHYBA',unsupported:'NEPODPOROVANÝ LATENT'}[d.status]||d.status;
                status.textContent=`KLIP ${String(d.clip).padStart(2,'0')} • ${text}`;
                status.style.color=['done','native_done'].includes(d.status)?'#22c55e':['partial','unsupported','error'].includes(d.status)?'#fbbf24':'#38bdf8';
                if(d.enabled===false&&d.status==='running')status.textContent+=' • LOCK OFF';
                fill.style.width=(total?Math.min(100,step/total*100):0)+'%';
                marks.forEach((p,i)=>{const yes=applied.has(p);tiles[i].textContent=p+' % · '+(d.reference_policy==='memory36'&&(p===25||p===100)?'—':yes?(safe?'krok':'OK'):d.enabled===false?'OFF':'čeká');tiles[i].style.background=yes?'#16382b':'#1a1f2e';tiles[i].style.color=yes?'#4ade80':'#94a3b8';tiles[i].style.borderColor=yes?'#22c55e':'#334155';});
                info.textContent=safe?`Krok ${step} / ${total||'–'} • ${d.reference_policy==='native40'?'NATIVE40':d.reference_policy==='native39'?'NATIVE39':d.reference_policy==='native38'?'NATIVE38':d.reference_policy==='native37'?'NATIVE37':d.reference_policy==='xray'?'X-RAY V1':d.reference_policy==='imprint'?'CUBE V1':'bez zásahu do samplingu'}${d.finish_applied?' • finální korekce OK':''}`:`Krok ${step} / ${total||'–'} • korekce ${applied.size} / ${d.reference_policy==='memory36'?2:4}`;
                if(d.warning)warn.textContent=d.warning;
                if(d.status==='partial'&&!warn.textContent)warn.textContent='Sampler neprovedl všechny plánované korekce.';
                if(quality&&d.memory){
                    memState.textContent=`MASTER ${d.master?'OK':'OFF'} • QUALITY ${d.quality?'OK':'—'} • MOTION ${d.motion?'OK':'—'}${d.previous_clip?' (klip '+d.previous_clip+')':''}`;
                    if(d.saved_clip)memorySaved.textContent=`Paměť klipu ${d.saved_clip} uložena • QUALITY ${d.saved_quality?'OK':'nepřijata'}`;
                    memScore.textContent='Poměr jemných frekvencí: '+(Number.isFinite(d.detail_ratio)?d.detail_ratio.toFixed(2)+'× reference':'—')+' (nikoli skóre kvality)';
                    for(const k of ['vram','ram']){const u=d.memory[k+'_used'],t=d.memory[k+'_total'];const g=n=>(n/1073741824).toFixed(2);memLabels[k].val.textContent=t>0?g(u)+' / '+g(t)+' GiB':'nedostupné';memLabels[k].used.style.width=t>0?Math.min(100,u/t*100)+'%':'0%';}
                    memActions.textContent=d.optimization?'Čisticí cykly: '+(d.clean_count||0)+' • pokles rezervované cache: '+((d.released_total||0)/1048576).toFixed(0)+' MiB':'Optimalizace OFF • pouze monitoring';
                }
                if(d.image)showImage('data:image/jpeg;base64,'+d.image);if(d.reference)refLabel.textContent='MASTER • '+d.reference;
            };
            const sync=()=>{
                if(node.id!=null)handlers.set(String(node.id),handle);
                const t=getClipWidget(node);clip.disabled=!t;if(t){const v=Number(t.w.value);if(v>=1&&v<=30)clip.value=String(v);linkText.textContent=(t.node===node?'Lokální číslo':'Synchronizováno s ČÍSLO KLIPU')+(activeClip==null?'':` • běžící/poslední: ${activeClip}`);}else linkText.textContent='Připoj číselný uzel clip_index pro ovládání scén.';
                if(v05){syncTriple();syncAdvanced();syncPolicy();modeSelect.value=getW('context_mode')?.value||'auto';modeSelect.disabled=linkedInput('context_mode');contextClip.value=String(getW('context_clip')?.value||1);contextClip.disabled=modeSelect.value!=='manual'||linkedInput('context_clip');const c=Number(clip.value);
                    if(modeSelect.value==='auto'){
                        clip.disabled=true;refreshAuto();
                        contextInfo.textContent=autoRunning?`AUTO • generuje se klip ${String(activeClip).padStart(2,'0')}`:autoError?`AUTO • ${autoError}`:!autoState?'AUTO • kontrola uložených latentů…':autoState.complete?'AUTO • klip 30 již uložen. Pro nový film změň prefix.':autoState.latest?`AUTO • latent ${String(autoState.latest).padStart(2,'0')} → klip ${String(autoState.next).padStart(2,'0')}`:'AUTO • klip 01: čistý start';
                    }else{contextInfo.textContent=modeSelect.value==='off'?'Bez načítání předchozího klipu':'Ruční výběr zdroje';}
                }
                const key=(source?.value||'connected')+'|'+(file?.value||'none')+'|'+kreaLinked();if(key!==lastSource){lastSource=key;refreshSource();showFile();}
            };
            const timer=setInterval(()=>{if(!document.hidden&&!bartViewportSettling())sync();},750);sync();
            let removed=false;const oldRemoved=node.onRemoved;node.onRemoved=function(){removed=true;clearInterval(timer);if(handlers.get(String(node.id))===handle)handlers.delete(String(node.id));if(v05)for(const e of ['execution_success','execution_error','execution_interrupted'])api.removeEventListener(e,afterExecution);oldRemoved?.apply(this,arguments);};
            const oldConfigure=node.onConfigure;node.onConfigure=function(data){
                oldConfigure?.apply(this,arguments);
                if(v05){policyWidget(node);restoreMasterWidgets(node,data);invalidateAuto();if(ui)setNativePresentation(nativeVisible);root.scrollTop=0;}
                fixTitle();node.color='#1b1f2a';node.bgcolor='#12151e';sync();
                if(v05){ensureLayout();queueMicrotask(()=>{if(!removed){if(ui)setNativePresentation(nativeVisible);sync();ensureLayout();}});}
            };
        };
    }
});
