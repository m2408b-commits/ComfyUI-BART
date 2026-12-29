// Shared BART execution monitor. UI only: never changes a prompt or graph.
const names={idle:'Čeká',active:'Probíhá',done:'Dokončeno',cached:'Z cache',skipped:'Přeskočeno / neprovedeno',error:'Chyba',stopped:'Přerušeno'};
const marks={idle:'',active:'●',done:'✓',cached:'↺',skipped:'—',error:'×',stopped:'‖'};
export const stageStyle=`
[data-stage][data-state="skipped"]{color:#8790a3;border-color:#46516d;border-style:dashed;box-shadow:none}
[data-stage][data-state="active"]{animation:bart-stage-pulse 1.15s ease-in-out infinite alternate}
@keyframes bart-stage-pulse{from{filter:brightness(.93)}to{filter:brightness(1.16)}}
@media(prefers-reduced-motion:reduce){[data-stage][data-state="active"]{animation:none}}
`;
export function monitorStages({api,app,node,stages,resolve,chips,status,onStart,onFinish,onOutput,finishMessage,disabled}){
 const ids=[...new Set(stages.flatMap(s=>s.ids))];
 const graphNodes=g=>Array.from(g?.nodes??g?._nodes??[]);
 const inGraph=()=>!!node.graph&&[app.rootGraph,app.graph].some(g=>g&&(g===node.graph||graphNodes(g).includes(node)));
 let states=new Map(),disabledIds=new Set(),prompt=null,running=false,active=null,last=null,seen=false,disposed=false;
 const normalize=d=>d==null?{node:null}:typeof d==='object'?d:{node:d};
 const match=d=>running&&inGraph()&&(prompt==null||d.prompt_id==null||String(prompt)===String(d.prompt_id));
 function idFor(d){
  d=normalize(d);
  const paths=[d.node,d.node_id,d.display_node,d.display_node_id,d.real_node_id!=null&&d.parent_node!=null?`${d.parent_node}:${d.real_node_id}`:null].filter(x=>x!=null).map(String);
  for(const id of ids){const t=resolve(id);if(t&&paths.includes(`${node.id}:${t.id}`))return id;}
  return null;
 }
 function mark(id,state){if(id==null)return;seen=true;const old=states.get(id);if(state==='done'&&['cached','skipped','error','stopped'].includes(old))return;if(state==='active'&&old==='skipped')return;if((state==='done'||state==='cached')&&disabledIds.has(id))state='skipped';states.set(id,state);}
 function render(message){
  for(let i=0;i<stages.length;i++){const c=chips[i];if(!c)continue;const a=stages[i].ids.map(id=>states.get(id)??'idle');const s=a.includes('error')?'error':a.includes('stopped')?'stopped':a.includes('active')?'active':a.every(v=>v==='skipped')?'skipped':a.every(v=>['done','cached','skipped'].includes(v))?(a.includes('done')?'done':a.includes('cached')?'cached':'skipped'):'idle';
   c.dataset.state=s;c.title=`${names[s]}${a.includes('skipped')&&s!=='skipped'?' • část přeskočena':''}`;c.setAttribute('aria-current',s==='active'?'step':'false');c.setAttribute('aria-label',`${stages[i].name}: ${c.title}`);const icon=c.querySelector('i');if(icon)icon.textContent=marks[s];
  }
  status.textContent=message;
 }
 const label=id=>stages.find(s=>s.ids.includes(id))?.name??'';
 function start(e){if(!inGraph())return;const d=normalize(e.detail);prompt=d.prompt_id??null;running=true;states=new Map();active=last=null;seen=false;disabledIds=new Set(ids.filter(id=>disabled?.(id)));for(const id of disabledIds)states.set(id,'skipped');try{onStart?.();}catch(e){console.warn('[BART Stage preview reset]',e);}render('Čeká na výpočet…');}
 function cached(e){const d=normalize(e.detail);if(!match(d))return;for(const raw of d.nodes??[]){const id=idFor(raw);if(id!=null&&!['active','done','error'].includes(states.get(id)))mark(id,'cached');}render(active!=null?`${label(active)} • probíhá`:'Čeká na výpočet');}
 function executing(e){const d=normalize(e.detail);if(!match(d))return;const id=idFor(d);if(d.node===null&&id===null){last=active??last;active=null;render('Čeká na potvrzení dokončení');return;}
  // Some frontend releases send only a scalar display ID, sometimes the outer subgraph itself.
  // The outer ID cannot identify an inner step; wait for progress_state instead.
  if(id==null&&[d.node,d.node_id,d.display_node,d.display_node_id].some(v=>v!=null&&String(v)===String(node.id)))return;
  if(active!=null&&active!==id)mark(active,'done');active=id;last=id;
  if(id!=null){mark(id,'active');render(`${label(id)} • probíhá`);}else render(seen?'Další část workflow':'Čeká na výpočet…');
 }
 function progress(e){const d=normalize(e.detail);if(!match(d))return;const id=idFor(d);if(id==null)return;mark(id,'active');active=id;last=id;render(`${label(id)} • probíhá`);}
 function progressState(e){const d=normalize(e.detail);if(!match(d)||!d.nodes||typeof d.nodes!=='object')return;let touched=false;for(const [key,value] of Object.entries(d.nodes)){if(!value||typeof value!=='object')continue;const id=idFor({...value,node:key});if(id==null)continue;const st=value.state; if(st==='running'){mark(id,'active');active=last=id;touched=true;}else if(st==='finished'){mark(id,'done');if(active===id)active=null;touched=true;}else if(st==='error'){mark(id,'error');if(active===id)active=null;touched=true;}}
  if(touched)render(active!=null?`${label(active)} • probíhá`:'Zpracování • stav potvrzen');
 }
 function executed(e){const d=normalize(e.detail);if(!match(d))return;const id=idFor(d);if(id==null)return;mark(id,'done');if(active===id)active=null;try{onOutput?.(id,d);}catch(e){console.warn('[BART Stage output]',e);}render(active!=null?`${label(active)} • probíhá`:`${label(id)} • potvrzeno`);}
 function finish(e){const d=normalize(e.detail);if(!match(d))return;const ok=e.type==='execution_success',error=e.type==='execution_error';const explicit=idFor(d);if(error&&explicit!=null)mark(explicit,'error');else if(error&&d.node_id==null&&d.node==null&&states.get(active??last)==='active')mark(active??last,'error');
  for(const id of ids)if(states.get(id)==='active')mark(id,ok?'done':!error?'stopped':explicit===id?'error':'stopped');
  if(ok&&seen)for(const id of ids)if(!states.has(id))states.set(id,'skipped');
  active=last=null;running=false;try{onFinish?.({ok,error,seen});}catch(err){console.warn('[BART Stage finish]',err);}
  render(finishMessage?.(ok,error,seen)??(ok?(seen?'Běh dokončen':'Běh dokončen • bez údajů o tomto studiu'):error?'Běh skončil chybou':'Běh přerušen'));
 }
 const events=[['execution_start',start],['execution_cached',cached],['executing',executing],['progress',progress],['progress_state',progressState],['executed',executed],['execution_success',finish],['execution_error',finish],['execution_interrupted',finish]];
 for(const [event,fn] of events)api.addEventListener(event,fn);
 render('Připraveno • UI 2.4.2');return ()=>{if(disposed)return;disposed=true;for(const [event,fn] of events)api.removeEventListener(event,fn);};
}
