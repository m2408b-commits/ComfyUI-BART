import {app} from '../../scripts/app.js';
// One load-scoped repair, only for the explicitly marked V3.1 workflow.
let pending=null;
const nodes=g=>Array.from(g?.nodes??g?._nodes??[]);
export function restore(graph, records){
 const map=new Map(nodes(graph).map(n=>[String(n.id),n]));
 const errors=[];
 for(const [id,r] of records){const n=map.get(id);if(!n||n.type!==r.type)continue;
  for(const edge of r.incoming??[]){const s=map.get(String(edge.source));const a=s?.outputs?.findIndex(o=>o.name===edge.sourceName)??-1;const b=n.inputs?.findIndex(i=>i.name===edge.targetName)??-1;
   if(a<0||b<0){errors.push(`${id}.${edge.targetName}: missing port`);continue;}
   const input=n.inputs[b], link=input.link==null?null:(graph.getLink?.(input.link)??graph.links?.[input.link]??graph.links?.get?.(input.link));
   if(link&&String(link.origin_id)===String(s.id)&&link.origin_slot===a&&String(link.target_id)===id&&link.target_slot===b&&(s.outputs[a].links??[]).includes(input.link))continue;
   try{if(input.link!=null)n.disconnectInput(b);s.connect(a,n,b);if(n.inputs[b].link==null)throw Error('connection rejected');}catch(e){errors.push(`${id}.${edge.targetName}: ${e.message}`);}
  }
  if(Array.isArray(r.pos)&&r.pos.length===2)n.pos=[...r.pos];
  if(Array.isArray(r.size)&&r.size.length===2){n.setSize?.([...r.size]);if(!n.setSize)n.size=[...r.size];}
  if(n.properties)delete n.properties.bart_v31_restore;
 }
 graph.setDirtyCanvas?.(true,true);return errors;
}
function finish(){if(!pending)return;const records=pending;pending=null;const errors=restore(app.graph,records);if(errors.length)console.error('[BART V3.1 restore]',errors);else console.info('[BART V3.1 restore] named links and layout checked');}
app.registerExtension({name:'BART.V31.LoadRestore',beforeConfigureGraph(data){pending=null;const list=data?.nodes;if(!Array.isArray(list))return;const records=list.filter(n=>n.properties?.bart_v31_restore).map(n=>[String(n.id),{...n.properties.bart_v31_restore,pos:[...n.pos],size:[...n.size]}]);if(records.length)pending=records;},afterConfigureGraph(){finish();},afterLoadGraph(){finish();}});
