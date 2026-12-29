import {installBartButtonTheme} from './button_theme_v13.js';
import {brandBartPanel} from './bart_brand.js';
import {app} from '../../scripts/app.js';
import {api} from '../../scripts/api.js';
import {registerStudio} from './ui_v31_lifecycle.js';
function reportBartActivity(node, active) {
  if (!node?.id) return;
  window.dispatchEvent(new CustomEvent('bart:studio-activity', {
    detail: {nodeId: node.id, active: !!active}
  }));
}

function mount(n){
 n.__bartBrandPanel=true;
 let en=n.properties?.bart_ui_language==='en';
 const tr=(cz,eng)=>en?eng:cz;
 const root=document.createElement('div'), sh=root.attachShadow({mode:'open'});queueMicrotask(()=>installBartButtonTheme(sh));
 root.style.cssText='width:100%;height:100%;overflow:auto;min-width:0';
 sh.innerHTML=`<style>:host{display:block;color:#dce4ff;font:15px system-ui}#loop[aria-pressed=true]::before{content:'✓ ';color:#4ade80;font-weight:900}main{background:#12151e;padding:12px;border-radius:12px;display:grid;grid-template-columns:minmax(0,1fr);gap:12px;box-sizing:border-box;min-width:0}*{box-sizing:border-box}header{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:12px;background:linear-gradient(115deg,#182637,#252641 58%,#342431);border:1px solid #46516d;border-radius:9px;font-size:20px;font-weight:850}.lang{display:flex;gap:2px;background:#111725;border:1px solid #46516d;border-radius:8px;padding:3px}.lang button{font:700 11px system-ui;padding:5px 8px;border:0;background:transparent}.lang button[aria-pressed=true]{background:#34365a;color:#fff}.line{height:3px;background:linear-gradient(90deg,#38bdf8,#818cf8,#f43f5e)}video{display:block;width:100%;height:auto;aspect-ratio:auto;object-fit:contain;background:#000;border-radius:8px;min-width:0;max-width:100%}button,select,input{background:#242a3d;color:#dce4ff;border:1px solid #46516d;border-radius:9px;padding:10px;font:inherit}button{cursor:pointer}button:disabled{opacity:.45;cursor:default}button[aria-pressed=true],.done{background:#23483b;color:#86efac}.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.row>*{flex:1;min-width:0}.row input{width:100%}.grid{display:grid;grid-template-columns:repeat(10,minmax(0,1fr));gap:5px}.grid button{padding:7px}.action{background:linear-gradient(110deg,#234b70,#44356b);font-weight:700}footer{display:flex;justify-content:flex-end;border-top:1px solid #343d53;padding-top:4px}footer img{width:90px;height:30px;object-fit:contain}small{overflow-wrap:anywhere}</style><main><header><span>CINEMA PLAYBACK</span><div class="lang"><button id="cz">CZ</button><button id="en">English</button></div></header><div class="line"></div><select id="director"></select><video controls preload="metadata"></video><div class="row"><button id="play">▶ Přehrát</button><button id="stop">■ Zastavit</button><button id="loop" aria-pressed="false">↻ Smyčka</button></div><div class="grid"></div><div class="row"><label><span id="fromLabel">Od</span> <input id="start" type="number" min="1" value="1"></label><label><span id="toLabel">Do</span> <input id="end" type="number" min="1" value="1"></label><button id="all">Celý film</button></div><small id="status">Načítám projekt…</small><div class="row"><button class="action" id="build">▶ PŘIPRAVIT A PŘEHRÁT</button><button id="save" disabled>↓ Export MP4</button></div><footer><img alt="BART"></footer></main>`;
 const $=id=>sh.getElementById(id), v=sh.querySelector('video');
 let playbackBusy = false;
 const updatePlaybackActivity = () => reportBartActivity(n, playbackBusy || (!v.paused && !v.ended && !!v.currentSrc));
 for (const eventName of ['play','playing','pause','ended','emptied','error','abort']) v.addEventListener(eventName, updatePlaybackActivity);
 sh.querySelector('img').src=new URL('./assets/bart_logo.svg',import.meta.url).href;
 // Show the existing Full Film / From–To range controls BEFORE the player,
 // so the controls are not lost below a tall video element in a 950px node.
 // No source of truth or backend field is modified.
 const rangeRow=$('all')?.closest('.row');
 if(rangeRow && v){
   rangeRow.dataset.bartClipRangeRescue='2';
   rangeRow.style.position='sticky';
   rangeRow.style.top='53px';
   rangeRow.style.zIndex='10';
   rangeRow.style.padding='9px';
   rangeRow.style.border='1px solid #46516d';
   rangeRow.style.borderRadius='8px';
   rangeRow.style.background='#182235';
   v.before(rangeRow);
   $('all').style.fontWeight='800';
   $('all').style.borderColor='#818cf8';
   // Align Entire Film with the two number inputs, not with their labels.
   rangeRow.style.alignItems='end';
   $('all').style.alignSelf='end';
   $('all').style.minHeight='37px';
   $('all').style.marginBottom='0';
 }
 v.addEventListener('loadedmetadata',()=>{if(v.videoWidth&&v.videoHeight)v.style.setProperty('--video-ratio',`${v.videoWidth}/${v.videoHeight}`);});
 let project='',approved=0,revision=null,busy=false,url='',follow=true,seq=0;
 const labels={play:['▶ Přehrát','▶ Play'],stop:['■ Zastavit','■ Stop'],loop:['↻ Smyčka','↻ Loop'],fromLabel:['Od','From'],toLabel:['Do','To'],all:['Celý film','Entire film'],build:['▶ PŘIPRAVIT A PŘEHRÁT','▶ PREPARE AND PLAY'],save:['↓ Uložit MP4 jako…','↓ Save MP4 as…']};
 function language(){for(const [id,pair] of Object.entries(labels))$(id).textContent=tr(...pair);$('cz').setAttribute('aria-pressed',String(!en));$('en').setAttribute('aria-pressed',String(en));n.properties??={};n.properties.bart_ui_language=en?'en':'cz';if(!busy&&!url){$('status').textContent=tr(`${approved} schválených klipů`,`${approved} approved clips`);refresh();}}
 $('cz').onclick=()=>{en=false;language();};$('en').onclick=()=>{en=true;language();};
 const invalidate=()=>{url='';$('save').disabled=true;};const onProjectChange=()=>{++seq;project='';revision=null;approved=0;follow=true;v.pause();v.removeAttribute('src');v.load();invalidate();$('status').textContent='Čekám na stav nového projektu…';void refresh();};window.addEventListener('bart:project-changed',onProjectChange);
 const nodes=()=> (app.graph?._nodes??[]).filter(x=>(x.comfyClass??x.type)==='BartNativeCinemaIntegratedV3');
 const current=()=>nodes().find(x=>String(x.id)===$('director').value)?.widgets?.find(w=>w.name==='project')?.value??'';
 async function refresh(){if(busy)return;const ns=nodes(),old=$('director').value;const key=ns.map(x=>x.id+':'+(x.widgets?.find(w=>w.name==='project')?.value??'')).join('|');if($('director').dataset.key!==key){$('director').dataset.key=key;$('director').replaceChildren(...ns.map(x=>new Option(x.widgets?.find(w=>w.name==='project')?.value??'Director',x.id)));if(ns.some(x=>String(x.id)===old))$('director').value=old;}const p=String(current()),s=++seq;if(!p){$('status').textContent=tr('Director nenalezen.','Director not found.');return;}try{const r=await api.fetchApi('/bart/v31/project-status?'+new URLSearchParams({project:p})),d=await r.json();if(!r.ok)throw Error(d.error);if(s!==seq||busy)return;const changed=p!==project||revision!==d.revision;if(!changed)return;if(p!==project){follow=true;$('start').value=1;v.removeAttribute('src');v.load();}project=p;revision=d.revision;approved=d.approved??0;invalidate();for(const id of ['start','end'])$(id).max=Math.max(1,approved);if(follow)$('end').value=Math.max(1,approved);else $('end').value=Math.min(Number($('end').value),Math.max(1,approved));$('start').value=Math.min(Number($('start').value),Number($('end').value));const grid=sh.querySelector('.grid');grid.replaceChildren();for(let i=1;i<=(d.total??30);i++){const b=document.createElement('button');b.textContent=String(i).padStart(2,'0');b.disabled=i>approved;b.className=i<=approved?'done':'';b.onclick=()=>{follow=false;$('start').value=$('end').value=i;invalidate();};grid.append(b);}$('status').textContent=tr(`${approved} schválených klipů · připrav film pro aktuální stav`,`${approved} approved clips · prepare current film`);$('build').disabled=!approved;}catch(e){$('status').textContent=String(e);}}
 $('director').onchange=()=>{revision=null;refresh();};for(const id of ['start','end'])$(id).onchange=()=>{follow=false;invalidate();};$('all').onclick=()=>{follow=true;$('start').value=1;$('end').value=Math.max(1,approved);invalidate();};$('play').onclick=()=>v.play().catch(()=>{});$('stop').onclick=()=>{v.pause();v.currentTime=0;};$('loop').onclick=()=>{$('loop').setAttribute('aria-pressed',String(v.loop=!v.loop));};
 $('build').onclick=async()=>{if(busy||!approved)return;busy=true;playbackBusy=true;updatePlaybackActivity();invalidate();$('build').disabled=true;$('status').textContent=tr('Připravuji MP4…','Preparing MP4…');try{const r=await api.fetchApi('/bart/v33/playback',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({project,start:Number($('start').value),end:Number($('end').value)})}),d=await r.json();if(!r.ok)throw Error(d.error);url=api.apiURL('/view?'+new URLSearchParams({filename:d.filename,subfolder:d.subfolder,type:d.type}));v.src=url;$('save').disabled=false;$('status').textContent=`${d.duration.toFixed(2)} s · ${d.copy?tr('Bez rekomprese','Stream copy'):tr('Sjednocený formát','Normalized format')} · ${d.filename}`;v.play().catch(()=>{});}catch(e){$('status').textContent=String(e);}finally{busy=false;playbackBusy=false;updatePlaybackActivity();$('build').disabled=false;}};
 $('save').onclick=async()=>{if(!url)return;const source=url,filename=new URL(source,location.href).searchParams.get('filename')||'film.mp4';if(typeof window.showSaveFilePicker!=='function'){const a=document.createElement('a');a.href=source;a.download=filename;a.click();$('status').textContent=tr('Stažení MP4: cílovou složku řídí prohlížeč.','MP4 download: destination is controlled by the browser.');return;}let writer;try{const handle=await window.showSaveFilePicker({suggestedName:filename,types:[{description:'MP4 video',accept:{'video/mp4':['.mp4']}}]});$('save').disabled=true;const response=await fetch(source);if(!response.ok)throw Error('HTTP '+response.status);writer=await handle.createWritable();if(response.body)await response.body.pipeTo(writer);else{await writer.write(await response.blob());await writer.close();}writer=null;$('status').textContent=tr('Uloženo: ','Saved: ')+handle.name;}catch(e){if(writer)try{await writer.abort();}catch{}if(e.name!=='AbortError')$('status').textContent=String(e);}finally{$('save').disabled=!url;}};
 brandBartPanel(n,root);n.addDOMWidget('bart_playback_ui','div',root,{serialize:false,hideOnZoom:false,getMinHeight:()=>400});const timer=setInterval(()=>{if(!n.graph){clearInterval(timer);window.removeEventListener('bart:project-changed',onProjectChange);v.pause();playbackBusy=false;reportBartActivity(n,false);return;}refresh();},2000);language();
}
registerStudio('BartCinemaPlayback','bart_playback_ui',mount);
