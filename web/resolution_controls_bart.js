export function resolutionControls(parent, a, b, read, commit, blocked=()=>false, props={}, key='ratio') {
 const box=document.createElement('div');box.style.cssText='grid-column:1/-1;display:flex;gap:8px;align-items:center';
 const lock=document.createElement('button'),swap=document.createElement('button');lock.type=swap.type='button';swap.textContent='↔ Šířka / výška';box.append(lock,swap);parent.append(box);
 let ratio=Number(props[key])||0;const paint=()=>{lock.textContent=ratio?'🔒 Poměr stran':'🔓 Volný poměr';lock.setAttribute('aria-pressed',String(!!ratio));};paint();
 lock.onclick=()=>{if(blocked()||a.disabled||b.disabled)return;const [w,h]=read();ratio=ratio?0:w/h;props[key]=ratio;paint();};
 swap.onclick=()=>{if(blocked()||a.disabled||b.disabled)return;const [w,h]=read();if(commit(h,w)!==false&&ratio){ratio=1/ratio;props[key]=ratio;}paint();};
 return (axis,v)=>{if(!ratio)return false;const other=axis===0?b:a;const step=Number(other.step)||1;const raw=axis===0?v/ratio:v*ratio;const q=Math.round(raw/step)*step;if(q<Number(other.min)||q>Number(other.max))return true;commit(axis===0?v:q,axis===0?q:v);return true;};
}
