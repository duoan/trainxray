"""JavaScript module for the Zymtrace-style multi-flamegraph, straggler strip, and Perfetto bridge.

Injected into the offline HTML workbench by ``trainxray.timeline``. Uses DOM APIs
exclusively (no innerHTML) and degrades gracefully in headless JS runtimes.
"""

FLAMEGRAPH_JS = r"""
// --- Straggler detection, Multi-Flamegraph workbench & 1-click Perfetto bridge ---
const centerStage=$('center-stage'),flameTooltip=$('flame-tooltip');
const flameState={
 viewMode:'flamegraphs',
 layout:'dual',
 orientation:'icicle',
 palette:'semantic',
 scopeMode:'all',
 scopeStepKey:null,
 activePane:'a',
 lastFocus:'flame',
 panes:{
  a:{id:'a',mode:'gpu',zoomPath:[],viewStart:0,viewEnd:1,selectedPath:null,selectedPathArr:null,selectedU0:0,selectedU1:1,cpuGapOnly:false,diffKind:'gpu',diffBase:null,diffTarget:null,hits:[],tree:null,treeDirty:true,rootTotal:0,unit:'us'},
  b:{id:'b',mode:'cpu',zoomPath:[],viewStart:0,viewEnd:1,selectedPath:null,selectedPathArr:null,selectedU0:0,selectedU1:1,cpuGapOnly:false,diffKind:'gpu',diffBase:null,diffTarget:null,hits:[],tree:null,treeDirty:true,rootTotal:0,unit:'us'}
 }
};

function activeFlamePane(){
 if(flameState.layout==='single')return flameState.panes.a;
 return flameState.panes[flameState.activePane]||flameState.panes.a;
}

function setActivePane(id){
 if(flameState.layout==='single')id='a';
 flameState.activePane=id;
 flameState.lastFocus='flame';
 for(const pid of ['a','b']){
  const el=$('flame-pane-'+pid);
  if(el)el.classList.toggle('is-active-pane',pid===id);
 }
}

function invalidateFlameTrees(){
 flameState.panes.a.treeDirty=true;
 flameState.panes.b.treeDirty=true;
}

function resetPaneView(pane,clearZoom){
 pane.viewStart=0;pane.viewEnd=1;
 if(clearZoom)pane.zoomPath=[];
}

function setFlameViewport(pane,a,b){
 const span=Math.max(1e-5,Math.min(1,b-a));
 const vs=Math.max(0,Math.min(1-span,a));
 pane.viewStart=vs;
 pane.viewEnd=vs+span;
 renderFlamePane(pane,true);
}

function zoomFlame(pane,factor,anchorFrac){
 const span=pane.viewEnd-pane.viewStart;
 let anchor=anchorFrac;
 if(anchor===undefined||anchor===null){
  const selMid=(pane.selectedU0+pane.selectedU1)*0.5;
  if(pane.selectedPath&&selMid>=pane.viewStart&&selMid<=pane.viewEnd){
   anchor=(selMid-pane.viewStart)/Math.max(1e-9,span);
  }else anchor=0.5;
 }
 const uAnchor=pane.viewStart+span*anchor;
 const nextSpan=Math.max(1e-5,Math.min(1,span*factor));
 setFlameViewport(pane,uAnchor-nextSpan*anchor,uAnchor+nextSpan*(1-anchor));
}

function panFlame(pane,deltaFrac){
 const span=pane.viewEnd-pane.viewStart;
 const delta=span*deltaFrac;
 setFlameViewport(pane,pane.viewStart+delta,pane.viewEnd+delta);
}

function fitFlameSelected(pane){
 if(!pane||!pane.selectedPath)return false;
 const hit=pane.hits.find(h=>h.path.join('\u0000')===pane.selectedPath);
 const u0=hit?hit.u0:pane.selectedU0,u1=hit?hit.u1:pane.selectedU1;
 if(!(u1>u0))return false;
 const pad=Math.min(0.02,(u1-u0)*0.04);
 setFlameViewport(pane,u0-pad,u1+pad);
 return true;
}

function mergeIntervals(list){
 if(!list.length)return [];
 const sorted=list.slice().sort((a,b)=>a[0]-b[0]||a[1]-b[1]);
 const out=[[sorted[0][0],sorted[0][1]]];
 for(let i=1;i<sorted.length;i++){
  const prev=out[out.length-1],cur=sorted[i];
  if(cur[0]<=prev[1])prev[1]=Math.max(prev[1],cur[1]);
  else out.push([cur[0],cur[1]]);
 }
 return out;
}

function intervalUnionInRange(merged,lo,hi){
 if(!merged.length||hi<=lo)return 0;
 let idx=0,right=merged.length;
 while(idx<right){const m=(idx+right)>>1;if(merged[m][1]<lo)idx=m+1;else right=m;}
 let total=0;
 for(let i=idx;i<merged.length&&merged[i][0]<hi;i++){
  const a=Math.max(lo,merged[i][0]),b=Math.min(hi,merged[i][1]);
  if(b>a)total+=b-a;
 }
 return total;
}

function isInsideMerged(merged,ts){
 if(!merged.length)return false;
 let lo=0,hi=merged.length-1;
 while(lo<=hi){
  const m=(lo+hi)>>1;
  if(ts<merged[m][0])hi=m-1;
  else if(ts>merged[m][1])lo=m+1;
  else return true;
 }
 return false;
}

const gpuEvents=events.filter(e=>e.ph==='X'&&['kernel','memcpy','memset'].includes(String(e.cat||'')));
const cpuStackEvents=events.filter(e=>e.level==='CPU stack samples'&&Array.isArray(e.args?.frames)&&e.args.frames.length);
const hostEvents=events.filter(e=>e.ph==='X'&&(e.level==='ATen operator'||e.level==='CPU API'));
const phaseEvents=events.filter(e=>e.ph==='X'&&(e.cat==='gpu_phase'||e.cat==='phase')).sort((a,b)=>a.ts-b.ts);
const mergedGpuBusy=mergeIntervals(gpuEvents.map(e=>[e.ts,e.end]));

// Pre-index GPU phases by PID for fast binary-search phase lookup
const gpuPhasesByPid=new Map(),cpuPhasesByPid=new Map();
for(const p of phaseEvents){
 const pid=originalPid(p);
 const target=p.cat==='gpu_phase'?gpuPhasesByPid:cpuPhasesByPid;
 if(!target.has(pid))target.set(pid,[]);
 target.get(pid).push(p);
}
function findPhaseFor(ev,preferGpu){
 const pid=originalPid(ev);
 const list=(preferGpu?gpuPhasesByPid.get(pid):cpuPhasesByPid.get(pid))||gpuPhasesByPid.get(pid)||cpuPhasesByPid.get(pid)||[];
 if(!list.length)return 'Outside recorded phase';
 const mid=(ev.ts+ev.end)*0.5;
 let lo=0,hi=list.length-1,best=null;
 while(lo<=hi){
  const m=(lo+hi)>>1;
  if(list[m].ts<=mid){best=list[m];lo=m+1;}else hi=m-1;
 }
 if(best&&mid<=best.end)return eventTitle(best);
 // Linear fallback if overlapping phases exist nearby
 for(let i=Math.max(0,lo-3);i<Math.min(list.length,lo+3);i++){
  if(mid>=list[i].ts&&mid<=list[i].end)return eventTitle(list[i]);
 }
 return 'Outside recorded phase';
}

function trueMedian(sorted){
 if(!sorted.length)return 0;
 const m=sorted.length>>1;
 return sorted.length%2?sorted[m]:(sorted[m-1]+sorted[m])*0.5;
}

// Compute Step Straggler Metrics (true median + MAD on steady-state baseline)
const stepAnalytics=(()=>{
 const items=groupedSteps.map(group=>{
  const target=stepTarget(group);
  const cpu=group.ranges.find(e=>e.level==='CPU semantic');
  const gpu=group.ranges.find(e=>e.level==='GPU semantic range');
  const durUs=Math.max(0,target.end-target.ts);
  const busyUs=intervalUnionInRange(mergedGpuBusy,target.ts,target.end);
  const gapUs=Math.max(0,durUs-busyUs);
  return {
   key:group.key,
   identity:group.identity,
   pid:group.pid,
   target,cpu,gpu,
   ts:target.ts,end:target.end,
   durUs,busyUs,gapUs,
   cpuUs:cpu?Math.max(0,cpu.end-cpu.ts):0,
   gpuUs:gpu?Math.max(0,gpu.end-gpu.ts):0,
   busyPct:durUs>0?100*busyUs/durUs:0,
   ratio:1,isStraggler:false,isCompileOutlier:false
  };
 });
 if(!items.length)return {items,medianUs:0,madUs:0,thresholdUs:0,medianStep:null,worstStraggler:null,hasSteadyToggle:false};
 const allSorted=items.map(s=>s.durUs).sort((a,b)=>a-b);
 const p25=allSorted[Math.floor((allSorted.length-1)*0.25)];
 // Exclude obvious Step 0 compilation spike from baseline statistics when >= 3 steps exist
 const baselineItems=items.length>=3?items.filter(s=>!(String(s.identity)==='0'&&p25>0&&s.durUs>=p25*3)):items;
 const sortedDurs=(baselineItems.length?baselineItems:items).map(s=>s.durUs).sort((a,b)=>a-b);
 const medianUs=trueMedian(sortedDurs);
 const absDevs=sortedDurs.map(v=>Math.abs(v-medianUs)).sort((a,b)=>a-b);
 const madUs=trueMedian(absDevs);
 const thresholdUs=medianUs+Math.max(3.5*1.4826*madUs,medianUs*0.35,100);
 let medianStep=items[0],bestMedDist=Infinity,worstStraggler=null;
 for(const item of items){
  item.ratio=medianUs>0?item.durUs/medianUs:1;
  item.isStraggler=items.length>=3&&item.durUs>thresholdUs;
  item.isCompileOutlier=String(item.identity)==='0'&&item.ratio>=3;
  const dist=Math.abs(item.durUs-medianUs);
  if(!item.isCompileOutlier&&dist<bestMedDist){bestMedDist=dist;medianStep=item;}
  if(item.isStraggler&&!item.isCompileOutlier&&(!worstStraggler||item.durUs>worstStraggler.durUs)){
   worstStraggler=item;
  }
 }
 if(!worstStraggler){
  const nonZero=items.filter(s=>!s.isCompileOutlier);
  worstStraggler=(nonZero.length?nonZero:items).slice().sort((a,b)=>b.durUs-a.durUs)[0]||null;
 }
 const hasSteadyToggle=items.length>=2&&items.some(s=>s.isCompileOutlier);
 return {items,medianUs,madUs,thresholdUs,medianStep,worstStraggler,hasSteadyToggle};
})();

// Initialize smart defaults for Pane B & Diff selectors
if(!cpuStackEvents.length){
 flameState.panes.b.mode=stepAnalytics.items.length>=2?'diff':'host';
}
if(stepAnalytics.medianStep){
 flameState.panes.a.diffBase=stepAnalytics.medianStep.key;
 flameState.panes.b.diffBase=stepAnalytics.medianStep.key;
}
if(stepAnalytics.worstStraggler){
 flameState.panes.a.diffTarget=stepAnalytics.worstStraggler.key;
 flameState.panes.b.diffTarget=stepAnalytics.worstStraggler.key;
}
if(stepAnalytics.hasSteadyToggle){
 flameState.scopeMode='steady';
}

function activeScopeRanges(){
 if(flameState.scopeMode==='step'&&flameState.scopeStepKey){
  const item=stepAnalytics.items.find(s=>s.key===flameState.scopeStepKey);
  if(item)return [[item.ts,item.end]];
 }
 if(flameState.scopeMode==='steady'&&stepAnalytics.hasSteadyToggle){
  const steady=stepAnalytics.items.filter(s=>!s.isCompileOutlier);
  if(steady.length)return steady.map(s=>[s.ts,s.end]);
 }
 return [[origin,origin+extent]];
}

function inScope(ev,ranges){
 const mid=(ev.ts+ev.end)*0.5;
 for(const r of ranges){if(mid>=r[0]&&mid<=r[1])return true;}
 return false;
}

function scopeDescription(){
 if(flameState.scopeMode==='step'&&flameState.scopeStepKey){
  const item=stepAnalytics.items.find(s=>s.key===flameState.scopeStepKey);
  if(item)return 'Step '+item.identity+' · '+timeLabel(item.durUs);
 }
 if(flameState.scopeMode==='steady'&&stepAnalytics.hasSteadyToggle){
  const cnt=stepAnalytics.items.filter(s=>!s.isCompileOutlier).length;
  return 'Steady-state ('+cnt+' steps, excl. Step 0)';
 }
 return groupedSteps.length?'All '+groupedSteps.length+' steps':'Full capture';
}

function makeNode(name,kind,meta){
 return {name,kind:kind||'other',total:0,self:0,count:0,maxDur:0,children:new Map(),sample:null,samples:[],meta:meta||null,baseTotal:0,targetTotal:0};
}

function addPathToTree(root,segments,weight,eventObj){
 root.total+=weight;
 root.count+=1;
 let cur=root;
 for(let i=0;i<segments.length;i++){
  const seg=segments[i];
  const key=seg.label;
  let child=cur.children.get(key);
  if(!child){
   child=makeNode(seg.label,seg.kind,seg.meta);
   cur.children.set(key,child);
  }
  child.total+=weight;
  child.count+=1;
  if(weight>child.maxDur){child.maxDur=weight;child.sample=eventObj;}
  if(child.samples.length<8)child.samples.push(eventObj);
  else if(eventObj&&weight>(child.samples[child.samples.length-1]?.end-child.samples[child.samples.length-1]?.ts||0)){
   child.samples[child.samples.length-1]=eventObj;
  }
  cur=child;
 }
 cur.self+=weight;
}

function semanticKindFor(label,cat){
 const s=String(label||'').toLowerCase(),c=String(cat||'').toLowerCase();
 if(c==='memcpy'||c==='memset'||s.includes('memcpy')||s.includes('memset'))return 'memory';
 if(s.includes('flash')||s.includes('attn')||s.includes('sdpa')||s.includes('attention'))return 'attention';
 if(s.includes('gemm')||s.includes('mm')||s.includes('cutlass')||s.includes('cublas')||s.includes('linear')||s.includes('proj'))return 'gemm';
 if(s.includes('triton')||s.includes('inductor')||s.includes('fused'))return 'triton';
 if(s.includes('adam')||s.includes('optim')||s.includes('grad'))return 'optimizer';
 if(s.includes('norm')||s.includes('softmax')||s.includes('silu')||s.includes('gelu')||s.includes('rotary')||s.includes('embed'))return 'norm';
 if(s.includes('sync')||s.includes('wait'))return 'sync';
 if(s.includes('unassigned')||s.includes('unknown'))return 'unassigned';
 if(c==='cpu'||c==='python')return 'python';
 if(c==='runtime'||c==='driver')return 'api';
 return 'other';
}

function moduleSegmentsFromOp(op,args){
 if(!op){
  const comp=args?.compiler_provenance||args?.source_provenance;
  if(comp)return [{label:'Compiler provenance only',kind:'triton'}];
  return [{label:'Unassigned source',kind:'unassigned'}];
 }
 const rawPath=modulePath(op.module_path||op.module_stack||op.module);
 if(rawPath){
  const parts=String(rawPath).split('.').filter(Boolean);
  return parts.map((part,idx)=>({
   label:idx===parts.length-1&&op.module_type?part+' ['+op.module_type+']':part,
   kind:semanticKindFor(part,'module')
  }));
 }
 if(op.module_path===''&&op.module_type){
  return [{label:'model ['+op.module_type+']',kind:'other'}];
 }
 // For compiled fused launches without exclusive module ownership, check origin_nodes
 const origins=Array.isArray(op.origin_nodes)?op.origin_nodes:[];
 if(origins.length){
  const modPaths=[];
  for(const o of origins){
   const m=o.modules||o.fwd_nn_module_stack;
   if(m&&typeof m==='object'){
    const vals=Object.values(m).map(v=>Array.isArray(v)?v[0]:v).filter(v=>typeof v==='string'&&v);
    if(vals.length)modPaths.push(vals[vals.length-1]);
   }
  }
  const uniq=[...new Set(modPaths)];
  if(uniq.length===1){
   const parts=uniq[0].split('.').filter(Boolean);
   return parts.map((p,i)=>({label:i===parts.length-1?p+' [fused]':p,kind:'triton'}));
  }
  if(uniq.length>1){
   return [{label:'Fused ('+uniq.length+' modules)',kind:'triton'}];
  }
 }
 return [{label:'Host / non-module op',kind:'other'}];
}

function buildGpuTree(ranges){
 const root=makeNode('All GPU Activity','root');
 for(const e of gpuEvents){
  if(!inScope(e,ranges))continue;
  const dur=Math.max(0,e.end-e.ts);
  if(dur<=0)continue;
  const args=e.args||{},op=operatorOf(e),desc=args.kernel_description||{};
  const phase=findPhaseFor(e,true);
  const segs=[{label:phase,kind:semanticKindFor(phase,'phase')}];
  if(e.cat==='memcpy'||e.cat==='memset'){
   segs.push({label:e.cat.toUpperCase(),kind:'memory'});
   segs.push({label:e.name||e.cat,kind:'memory'});
  }else{
   for(const m of moduleSegmentsFromOp(op,args))segs.push(m);
   if(op&&(op.name||op.operator_name)){
    const opName=String(op.name||op.operator_name);
    segs.push({label:opName,kind:semanticKindFor(opName,'op')});
   }
   const kName=desc.display_name||e.name||'(kernel)';
   segs.push({label:kName,kind:semanticKindFor(kName+' '+(desc.family||''),'kernel')});
  }
  addPathToTree(root,segs,dur,e);
 }
 return root;
}

function buildCpuTree(ranges,gapOnly){
 const root=makeNode(gapOnly?'CPU Stacks (GPU Idle Gaps Only)':'All CPU Python Stacks','root');
 for(const e of cpuStackEvents){
  if(!inScope(e,ranges))continue;
  if(gapOnly&&isInsideMerged(mergedGpuBusy,e.ts))continue;
  const frames=e.args.frames;
  const tidLabel='Thread '+(e.args.os_thread_id||e.args.tid||e.tid);
  const segs=[{label:tidLabel,kind:'python'}];
  // py-spy frames are leaf-first; reverse to root-first for top-down flamegraph
  for(let i=frames.length-1;i>=0;i--){
   const f=frames[i];
   const fn=String(f.name||f.function||'<frame>');
   const file=String(f.filename||f.file||'');
   const shortFile=file.includes('/')?file.slice(file.lastIndexOf('/')+1):file;
   const label=shortFile?(fn+' ('+shortFile+(f.line?':'+f.line:'')+')'):fn;
   segs.push({label,kind:file.includes('/torch/')||file.includes('/triton/')?'triton':file.includes('/profile/')||file.includes('train')||file.includes('model')?'attention':'python'});
  }
  addPathToTree(root,segs,1,e);
 }
 return root;
}

function buildHostTree(ranges){
 const root=makeNode('All Host Dispatch & CUDA API','root');
 for(const e of hostEvents){
  if(!inScope(e,ranges))continue;
  const dur=Math.max(0,e.end-e.ts);
  if(dur<=0)continue;
  const cat=String(e.cat||'');
  const group=cat==='operator'?'Framework Ops':cat==='synchronization'?'CUDA Sync':cat==='driver'?'CUDA Driver':'CUDA Runtime';
  const phase=findPhaseFor(e,false);
  const segs=[{label:group,kind:semanticKindFor(group,cat)},{label:phase,kind:semanticKindFor(phase,'phase')}];
  const op=operatorOf(e);
  if(op&&op.module_path){
   const parts=String(op.module_path).split('.').filter(Boolean);
   for(const p of parts)segs.push({label:p,kind:semanticKindFor(p,'module')});
  }
  segs.push({label:e.name||'(api)',kind:semanticKindFor(e.name,cat)});
  addPathToTree(root,segs,dur,e);
 }
 return root;
}

function mergeDiffNodes(baseNode,targetNode,name,kind){
 const out=makeNode(name,kind);
 out.baseTotal=baseNode?baseNode.total:0;
 out.targetTotal=targetNode?targetNode.total:0;
 out.total=Math.max(out.baseTotal,out.targetTotal);
 out.self=Math.max(baseNode?baseNode.self:0,targetNode?targetNode.self:0);
 out.count=(targetNode?targetNode.count:0);
 out.sample=(targetNode&&targetNode.sample)||(baseNode&&baseNode.sample)||null;
 out.samples=targetNode?targetNode.samples.slice():(baseNode?baseNode.samples.slice():[]);
 const keys=new Set();
 if(baseNode)for(const k of baseNode.children.keys())keys.add(k);
 if(targetNode)for(const k of targetNode.children.keys())keys.add(k);
 for(const k of keys){
  const bc=baseNode?baseNode.children.get(k):null;
  const tc=targetNode?targetNode.children.get(k):null;
  const child=mergeDiffNodes(bc,tc,k,(tc||bc).kind);
  out.children.set(k,child);
 }
 return out;
}

function buildDiffTree(pane){
 const baseStep=stepAnalytics.items.find(s=>s.key===pane.diffBase)||stepAnalytics.medianStep;
 const targetStep=stepAnalytics.items.find(s=>s.key===pane.diffTarget)||stepAnalytics.worstStraggler;
 if(!baseStep||!targetStep)return {tree:makeNode('Select two steps to compare','root'),unit:'us'};
 const bRanges=[[baseStep.ts,baseStep.end]],tRanges=[[targetStep.ts,targetStep.end]];
 const baseTree=pane.diffKind==='cpu'?buildCpuTree(bRanges,false):buildGpuTree(bRanges);
 const targetTree=pane.diffKind==='cpu'?buildCpuTree(tRanges,false):buildGpuTree(tRanges);
 const merged=mergeDiffNodes(baseTree,targetTree,'Diff: Step '+baseStep.identity+' → Step '+targetStep.identity,'root');
 return {tree:merged,unit:pane.diffKind==='cpu'?'samples':'us'};
}

function formatFlameVal(val,unit){
 if(unit==='samples')return Math.round(val)+' samples';
 return timeLabel(val);
}

function hashHue(str){
 let h=2166136261;
 for(let i=0;i<str.length;i++){h^=str.charCodeAt(i);h=Math.imul(h,16777619);}
 return (h>>>0)%360;
}

function frameColor(node,isDiff){
 if(node.kind==='root')return '#243140';
 if(isDiff){
  const base=node.baseTotal||0,target=node.targetTotal||0,delta=target-base;
  const denom=Math.max(base,target,1e-9),rel=delta/denom;
  if(Math.abs(rel)<0.03)return '#334155';
  const intensity=Math.min(1,Math.abs(rel));
  if(delta>0){
   const r=Math.round(150+intensity*90),g=Math.round(58-intensity*22),b=Math.round(58-intensity*20);
   return 'rgb('+r+','+g+','+b+')';
  }
  const r=Math.round(35-intensity*12),g=Math.round(110+intensity*60),b=Math.round(165+intensity*65);
  return 'rgb('+r+','+g+','+b+')';
 }
 if(flameState.palette==='thermal'){
  const h=hashHue(node.name);
  const hue=12+(h%34),sat=66+(h%18),light=38+(h%16);
  return 'hsl('+hue+','+sat+'%,'+light+'%)';
 }
 const map={
  attention:[174,56,37],
  gemm:[350,58,45],
  triton:[268,46,47],
  norm:[36,64,42],
  memory:[210,50,43],
  optimizer:[148,46,37],
  sync:[12,68,44],
  python:[200,42,40],
  api:[192,38,38],
  unassigned:[215,16,38],
  other:[216,28,39]
 };
 const base=map[node.kind]||map.other;
 const jitter=(hashHue(node.name)%13)-6;
 return 'hsl('+(base[0]+jitter)+','+base[1]+'%,'+Math.max(28,Math.min(54,base[2]+(jitter>>1)))+'%)';
}

function resolveZoomNode(tree,zoomPath){
 let cur=tree;
 const actualPath=[];
 for(const name of zoomPath){
  const next=cur.children.get(name);
  if(!next)break;
  cur=next;
  actualPath.push(name);
 }
 return {node:cur,path:actualPath};
}

function searchMatchStats(node,query){
 if(!query)return {matched:0,any:false};
 const selfMatch=node.name.toLowerCase().includes(query);
 if(selfMatch)return {matched:node.total,any:true};
 let sum=0,any=false;
 for(const child of node.children.values()){
  const res=searchMatchStats(child,query);
  sum+=res.matched;
  if(res.any)any=true;
 }
 return {matched:sum,any};
}

function renderFlamePane(pane,reuseTree){
 const canvas=$('flame-canvas-'+pane.id),wrap=$('flame-wrap-'+pane.id),empty=$('flame-empty-'+pane.id);
 const statEl=$('flame-stat-'+pane.id),matchEl=$('flame-match-'+pane.id),crumbEl=$('flame-crumb-'+pane.id);
 const zoomEl=$('flame-zoom-'+pane.id),controlsEl=$('flame-extra-'+pane.id);
 if(!canvas||!wrap)return;
 let tree=pane.tree,unit=pane.unit;
 if(!reuseTree||pane.treeDirty||!tree){
  const ranges=activeScopeRanges();
  if(pane.mode==='gpu'){tree=buildGpuTree(ranges);unit='us';}
  else if(pane.mode==='cpu'){tree=buildCpuTree(ranges,pane.cpuGapOnly);unit='samples';}
  else if(pane.mode==='host'){tree=buildHostTree(ranges);unit='us';}
  else {const res=buildDiffTree(pane);tree=res.tree;unit=res.unit;}
  pane.tree=tree;pane.treeDirty=false;pane.rootTotal=tree.total;pane.unit=unit;
 }

 // Update zoom level badge
 if(zoomEl){
  const z=1/Math.max(1e-5,pane.viewEnd-pane.viewStart);
  zoomEl.textContent=(z>=100?Math.round(z):z.toFixed(1))+'×';
 }

 // Update pane tabs active state
 const tabsEl=$('flame-tabs-'+pane.id);
 if(tabsEl){
  for(const btn of tabsEl.children){
   btn.classList.toggle('is-active',btn.getAttribute('data-mode')===pane.mode);
  }
 }

 // Pane-specific extra controls (GPU gap toggle for CPU, step pickers for Diff)
 if(controlsEl&&!reuseTree){
  controlsEl.replaceChildren();
  if(pane.mode==='cpu'){
   const lbl=document.createElement('label');lbl.className='flame-toggle';
   const cb=document.createElement('input');cb.type='checkbox';cb.checked=pane.cpuGapOnly;
   cb.onchange=()=>{pane.cpuGapOnly=cb.checked;pane.treeDirty=true;resetPaneView(pane,true);renderFlamePane(pane);};
   lbl.append(cb,document.createTextNode('GPU idle gaps only'));
   controlsEl.append(lbl);
  }else if(pane.mode==='diff'){
   const mkSel=(val,onChange)=>{
    const sel=document.createElement('select');
    for(const st of stepAnalytics.items){
     const opt=document.createElement('option');opt.value=st.key;
     opt.textContent='Step '+st.identity+' ('+timeLabel(st.durUs)+')';
     if(st.key===val)opt.selected=true;
     sel.append(opt);
    }
    sel.onchange=()=>onChange(sel.value);
    return sel;
   };
   const kindBtn=appendText('button',pane.diffKind==='gpu'?'GPU Diff':'CPU Diff',controlsEl);
   kindBtn.onclick=()=>{pane.diffKind=pane.diffKind==='gpu'?'cpu':'gpu';pane.treeDirty=true;resetPaneView(pane,true);renderFlamePane(pane);};
   if(stepAnalytics.items.length){
    controlsEl.append(mkSel(pane.diffBase,v=>{pane.diffBase=v;pane.treeDirty=true;resetPaneView(pane,true);renderFlamePane(pane);}));
    appendText('span','→',controlsEl);
    controlsEl.append(mkSel(pane.diffTarget,v=>{pane.diffTarget=v;pane.treeDirty=true;resetPaneView(pane,true);renderFlamePane(pane);}));
   }
  }
 }

 const {node:focusNode,path:actualPath}=resolveZoomNode(tree,pane.zoomPath);
 pane.zoomPath=actualPath;

 // Breadcrumb bar
 if(crumbEl){
  crumbEl.replaceChildren();
  const rootBtn=appendText('button',tree.name,crumbEl);
  rootBtn.onclick=()=>{resetPaneView(pane,true);renderFlamePane(pane,true);};
  for(let i=0;i<actualPath.length;i++){
   appendText('span','›',crumbEl);
   const idx=i;
   const btn=appendText('button',actualPath[i],crumbEl);
   btn.onclick=()=>{pane.zoomPath=actualPath.slice(0,idx+1);resetPaneView(pane,false);renderFlamePane(pane,true);};
  }
  if(pane.viewStart>1e-4||pane.viewEnd<1-1e-4){
   appendText('span','·',crumbEl);
   const rz=appendText('button','Reset zoom (0)',crumbEl);
   rz.onclick=()=>{resetPaneView(pane,false);renderFlamePane(pane,true);};
  }
 }

 if(statEl){
  if(pane.mode==='diff'){
   const d=focusNode.targetTotal-focusNode.baseTotal;
   const sign=d>=0?'+':'-';
   statEl.textContent=formatFlameVal(focusNode.baseTotal,unit)+' → '+formatFlameVal(focusNode.targetTotal,unit)+' (Δ '+sign+formatFlameVal(Math.abs(d),unit)+')';
  }else{
   statEl.textContent=unit==='samples'?formatFlameVal(focusNode.total,unit):formatFlameVal(focusNode.total,unit)+' · '+focusNode.count.toLocaleString()+' events';
  }
 }

 if(matchEl){
  if(needle&&focusNode.total>0){
   const stats=searchMatchStats(focusNode,needle);
   const pct=100*stats.matched/focusNode.total;
   matchEl.hidden=false;
   matchEl.textContent='Matched '+pct.toFixed(1)+'% · '+formatFlameVal(stats.matched,unit);
  }else{
   matchEl.hidden=true;
  }
 }

 if(!tree.total||!focusNode.total){
  pane.hits=[];
  if(empty){
   empty.hidden=false;
   empty.textContent=pane.mode==='cpu'?(pane.cpuGapOnly?'No CPU stack samples fell inside GPU idle gaps for this scope.':'No py-spy CPU stack samples recorded in this capture.'):pane.mode==='diff'?'Need at least two recorded steps to render a diff flamegraph.':'No events recorded in the active scope.';
  }
  const fctx=canvas.getContext('2d');
  const w=Math.max(100,wrap.clientWidth||600),h=Math.max(120,wrap.clientHeight||220);
  canvas.width=w;canvas.height=h;canvas.style.width=w+'px';canvas.style.height=h+'px';
  fctx.fillStyle=token('--canvas-bg','#0d1117');fctx.fillRect(0,0,w,h);
  return;
 }
 if(empty)empty.hidden=true;

 // Layout all visible rectangles using continuous normalized viewport [viewStart, viewEnd]
 const rowH=22,padX=8,padY=8;
 const w=Math.max(240,wrap.clientWidth||800),plotW=Math.max(40,w-padX*2);
 const vStart=pane.viewStart,vEnd=pane.viewEnd,vSpan=Math.max(1e-5,vEnd-vStart);
 const rects=[];
 let maxDepth=0;

 // Ancestor chain (dimmed context bars above focusNode)
 let anc=tree;
 for(let d=0;d<actualPath.length;d++){
  rects.push({node:anc,path:actualPath.slice(0,d),depth:d,u0:0,u1:1,x:padX,w:plotW,isAncestor:true});
  anc=anc.children.get(actualPath[d]);
 }
 const baseDepth=actualPath.length;

 function layoutSubtree(node,path,depth,u0,u1){
  if(u1<=vStart||u0>=vEnd)return;
  const rawX=padX+((u0-vStart)/vSpan)*plotW;
  const rawW=((u1-u0)/vSpan)*plotW;
  if(rawW<1.1)return;
  const clipLeft=Math.max(padX,rawX),clipRight=Math.min(padX+plotW,rawX+rawW);
  if(clipRight-clipLeft<1.0)return;
  maxDepth=Math.max(maxDepth,depth);
  rects.push({node,path,depth,u0,u1,x:clipLeft,w:clipRight-clipLeft,isAncestor:false});
  if(!node.children.size||node.total<=0)return;
  const kids=[...node.children.values()].sort((a,b)=>b.total-a.total||a.name.localeCompare(b.name));
  let cu=u0;
  const uSpan=u1-u0;
  for(const child of kids){
   const cw=uSpan*(child.total/node.total);
   if(cu+cw>vStart&&cu<vEnd&&((cw/vSpan)*plotW)>=1.1){
    layoutSubtree(child,[...path,child.name],depth+1,cu,cu+cw);
   }
   cu+=cw;
  }
 }
 layoutSubtree(focusNode,actualPath,baseDepth,0,1);

 const totalDepth=maxDepth+1;
 const contentH=Math.max(wrap.clientHeight||220,totalDepth*rowH+padY*2);
 const dpr=(typeof window!=='undefined'&&window.devicePixelRatio)||1;
 canvas.style.width=w+'px';canvas.style.height=contentH+'px';
 canvas.width=Math.round(w*dpr);canvas.height=Math.round(contentH*dpr);
 const fctx=canvas.getContext('2d');
 fctx.setTransform(dpr,0,0,dpr,0,0);
 fctx.fillStyle=token('--canvas-bg','#0d1117');
 fctx.fillRect(0,0,w,contentH);

 const isIcicle=flameState.orientation==='icicle';
 const isDiff=pane.mode==='diff';
 pane.hits=[];
 fctx.font='11px Inter, system-ui, sans-serif';
 fctx.textBaseline='middle';

 for(const r of rects){
  const y=isIcicle?(padY+r.depth*rowH):(contentH-padY-(r.depth+1)*rowH);
  const rw=Math.max(1,r.w-1),rh=rowH-2;
  const matched=!needle||r.node.name.toLowerCase().includes(needle);
  const pathKey=r.path.join('\u0000');
  const isSel=pane.selectedPath===pathKey;
  if(isSel){pane.selectedU0=r.u0;pane.selectedU1=r.u1;}

  fctx.fillStyle=frameColor(r.node,isDiff);
  fctx.globalAlpha=r.isAncestor?0.42:(needle?(matched?1:0.25):0.92);
  fctx.fillRect(r.x,y,rw,rh);
  fctx.globalAlpha=1;

  if(needle&&matched&&!r.isAncestor){
   fctx.strokeStyle='#fde047';
   fctx.lineWidth=1.2;
   fctx.strokeRect(r.x+0.5,y+0.5,Math.max(0,rw-1),rh-1);
   fctx.lineWidth=1;
  }else if(isSel){
   fctx.strokeStyle='#f8fafc';
   fctx.lineWidth=1.6;
   fctx.strokeRect(r.x+0.5,y+0.5,Math.max(0,rw-1),rh-1);
   fctx.lineWidth=1;
  }

  if(rw>32){
   fctx.save();
   fctx.beginPath();fctx.rect(r.x+3,y,rw-6,rh);fctx.clip();
   fctx.fillStyle=r.isAncestor?'#cbd5e1':'#f8fafc';
   let suffix='';
   if(rw>135){
    if(isDiff){
     const d=r.node.targetTotal-r.node.baseTotal;
     suffix='  ('+(d>=0?'+':'-')+formatFlameVal(Math.abs(d),unit)+')';
    }else{
     const pct=pane.rootTotal>0?(100*r.node.total/pane.rootTotal).toFixed(1)+'%':'';
     suffix='  ·  '+formatFlameVal(r.node.total,unit)+(pct?' ('+pct+')':'');
    }
   }
   fctx.fillText(canvasText(r.node.name+suffix,rw-6),r.x+4,y+rh/2);
   fctx.restore();
  }
  pane.hits.push({x:r.x,y,w:rw,h:rh,u0:r.u0,u1:r.u1,node:r.node,path:r.path});
 }
}

function renderAllFlamegraphs(reuseTree){
 if(flameState.viewMode==='timeline')return;
 renderFlamePane(flameState.panes.a,reuseTree);
 if(flameState.layout!=='single')renderFlamePane(flameState.panes.b,reuseTree);
}

function inspectFlameNode(pane,node,path,u0,u1){
 setActivePane(pane.id);
 pane.selectedPath=path.join('\u0000');
 pane.selectedPathArr=path.slice();
 if(u0!==undefined&&u1!==undefined){pane.selectedU0=u0;pane.selectedU1=u1;}
 renderFlamePane(pane,true);
 const box=$('details');box.replaceChildren();
 const hero=appendText('div','',box);hero.className='event-hero';
 const badge=pane.mode==='gpu'?'GPU Flamegraph Frame':pane.mode==='cpu'?'CPU Stack Frame':pane.mode==='host'?'Host API Frame':'Diff Flamegraph Frame';
 appendText('span',badge,hero).className='event-kind';
 appendText('h2',node.name,hero);
 if(pane.mode==='diff'){
  const d=node.targetTotal-node.baseTotal;
  const pct=node.baseTotal>0?(100*d/node.baseTotal):null;
  appendText('strong',(d>=0?'+':'-')+formatFlameVal(Math.abs(d),pane.unit),hero).className='event-duration';
  appendText('p','Baseline: '+formatFlameVal(node.baseTotal,pane.unit)+' → Target: '+formatFlameVal(node.targetTotal,pane.unit)+(pct!==null?' ('+(d>=0?'+':'')+pct.toFixed(1)+'%)':''),hero);
 }else{
  const pct=pane.rootTotal>0?(100*node.total/pane.rootTotal).toFixed(2)+'%':'0%';
  appendText('strong',formatFlameVal(node.total,pane.unit),hero).className='event-duration';
  appendText('p',pct+' of active scope · Self: '+formatFlameVal(node.self,pane.unit)+' · '+node.count.toLocaleString()+(pane.unit==='samples'?' samples':' occurrences'),hero);
 }

 const actions=appendText('div','',box);actions.className='inspector-actions';
 const fitBtn=appendText('button','Fit frame (F)',actions);
 fitBtn.onclick=()=>{fitFlameSelected(pane);};
 const zoomBtn=appendText('button','Isolate subtree',actions);
 zoomBtn.onclick=()=>{pane.zoomPath=path.slice();resetPaneView(pane,false);renderFlamePane(pane,true);};
 if(pane.zoomPath.length||pane.viewStart>1e-4||pane.viewEnd<1-1e-4){
  const resetBtn=appendText('button','Reset zoom (0)',actions);
  resetBtn.onclick=()=>{resetPaneView(pane,true);renderFlamePane(pane,true);};
 }
 const filtBtn=appendText('button','Filter search',actions);
 filtBtn.onclick=()=>filterBy(node.name.replace(/\s+\[[^\]]+\]$/,''));
 if(node.sample){
  const jumpBtn=appendText('button','Show slowest in Timeline ↗',actions);
  jumpBtn.onclick=()=>{
   setViewMode('split');
   const ev=node.sample,pad=Math.max(1,(ev.end-ev.ts)*0.25);
   setRange(ev.ts-pad,ev.end+pad);
   inspect(ev);
  };
 }

 if(path.length){
  appendText('h3','Call / Hierarchy Path',box);
  appendText('pre',path.join(' → '),box);
 }

 if(node.children.size){
  const kids=[...node.children.values()].sort((a,b)=>b.total-a.total).slice(0,12);
  appendText('h3','Top child frames ('+node.children.size+')',box);
  for(const child of kids){
   const pct=node.total>0?(100*child.total/node.total).toFixed(1)+'%':'0%';
   const b=appendText('button',child.name+' · '+formatFlameVal(child.total,pane.unit)+' ('+pct+')',box);
   b.style.display='block';b.style.width='100%';
   b.onclick=()=>{
    const nextPath=[...path,child.name];
    pane.zoomPath=nextPath;
    resetPaneView(pane,false);
    inspectFlameNode(pane,child,nextPath,0,1);
   };
  }
 }

 if(node.sample){
  appendText('h3','Representative slowest occurrence ('+timeLabel(node.sample.end-node.sample.ts)+')',box);
  if(Array.isArray(node.sample.args?.frames))stackFrames(node.sample.args.frames,box);
  attributionDetails(node.sample,box);
  distribution(node.sample,box);
 }
}

function navigateFlameSelection(pane,dir){
 if(!pane||!pane.tree)return false;
 const {node:focusNode}=resolveZoomNode(pane.tree,pane.zoomPath);
 if(!pane.selectedPathArr){
  inspectFlameNode(pane,focusNode,pane.zoomPath.slice(),0,1);
  return true;
 }
 const curPath=pane.selectedPathArr;
 const {node:curNode}=resolveZoomNode(pane.tree,curPath);
 let nextPath=null,nextNode=null;
 if(dir==='parent'){
  if(!curPath.length)return false;
  nextPath=curPath.slice(0,-1);
  nextNode=resolveZoomNode(pane.tree,nextPath).node;
 }else if(dir==='child'){
  if(!curNode.children.size)return false;
  const kids=[...curNode.children.values()].sort((a,b)=>b.total-a.total||a.name.localeCompare(b.name));
  nextNode=kids[0];
  nextPath=[...curPath,nextNode.name];
 }else if(dir==='prev'||dir==='next'){
  if(!curPath.length)return false;
  const parentPath=curPath.slice(0,-1);
  const parent=resolveZoomNode(pane.tree,parentPath).node;
  const sibs=[...parent.children.values()].sort((a,b)=>b.total-a.total||a.name.localeCompare(b.name));
  const idx=sibs.indexOf(curNode);
  const nextIdx=idx+(dir==='next'?1:-1);
  if(idx<0||nextIdx<0||nextIdx>=sibs.length)return false;
  nextNode=sibs[nextIdx];
  nextPath=[...parentPath,nextNode.name];
 }
 if(!nextNode)return false;
 if(nextPath.length<pane.zoomPath.length){pane.zoomPath=nextPath.slice();resetPaneView(pane,false);}
 inspectFlameNode(pane,nextNode,nextPath);
 // Reveal horizontally if outside current viewport
 const hit=pane.hits.find(h=>h.path.join('\u0000')===pane.selectedPath);
 if(!hit){
  // Center viewport around newly selected node if clipped out
  const span=pane.viewEnd-pane.viewStart;
  if(pane.selectedU1<pane.viewStart||pane.selectedU0>pane.viewEnd){
   const mid=(pane.selectedU0+pane.selectedU1)*0.5;
   setFlameViewport(pane,mid-span*0.5,mid+span*0.5);
  }
 }
 return true;
}

function bindFlameCanvas(pane){
 const canvas=$('flame-canvas-'+pane.id),wrap=$('flame-wrap-'+pane.id),paneEl=$('flame-pane-'+pane.id);
 if(!canvas)return;
 let fDrag=null,fMoved=false;
 if(paneEl)paneEl.onpointerdown=()=>{setActivePane(pane.id);};
 canvas.onpointerdown=e=>{
  if(e.button!==undefined&&e.button!==0)return;
  setActivePane(pane.id);
  fDrag={x:e.clientX,vs:pane.viewStart,ve:pane.viewEnd};
  fMoved=false;
  canvas.setPointerCapture?.(e.pointerId);
 };
 canvas.onpointermove=e=>{
  const rect=canvas.getBoundingClientRect();
  if(fDrag){
   const dx=e.clientX-fDrag.x;
   if(Math.abs(dx)>4)fMoved=true;
   if(fMoved){
    if(flameTooltip)flameTooltip.hidden=true;
    const plotW=Math.max(40,(wrap?.clientWidth||800)-16);
    const delta=dx*(fDrag.ve-fDrag.vs)/plotW;
    setFlameViewport(pane,fDrag.vs-delta,fDrag.ve-delta);
    return;
   }
  }
  if(!flameTooltip)return;
  const x=e.clientX-rect.left,y=e.clientY-rect.top;
  const hit=pane.hits.find(h=>x>=h.x&&x<=h.x+h.w&&y>=h.y&&y<=h.y+h.h);
  if(!hit){flameTooltip.hidden=true;return;}
  flameTooltip.hidden=false;
  flameTooltip.replaceChildren();
  appendText('div',hit.node.name,flameTooltip).className='tt-title';
  if(pane.mode==='diff'){
   const d=hit.node.targetTotal-hit.node.baseTotal;
   const pct=hit.node.baseTotal>0?(100*d/hit.node.baseTotal):null;
   appendText('div','Base: '+formatFlameVal(hit.node.baseTotal,pane.unit)+' → Target: '+formatFlameVal(hit.node.targetTotal,pane.unit),flameTooltip).className='tt-row';
   const dRow=appendText('div','Delta: '+(d>=0?'+':'-')+formatFlameVal(Math.abs(d),pane.unit)+(pct!==null?' ('+(d>=0?'+':'')+pct.toFixed(1)+'%)':''),flameTooltip);
   dRow.className='tt-row '+(d>0?'tt-diff-pos':d<0?'tt-diff-neg':'');
  }else{
   const pct=pane.rootTotal>0?(100*hit.node.total/pane.rootTotal).toFixed(2)+'%':'0%';
   appendText('div','Total: '+formatFlameVal(hit.node.total,pane.unit)+' ('+pct+') · Self: '+formatFlameVal(hit.node.self,pane.unit),flameTooltip).className='tt-row';
   appendText('div','Count: '+hit.node.count.toLocaleString()+(hit.node.count&&pane.unit==='us'?' · Avg: '+timeLabel(hit.node.total/hit.node.count):''),flameTooltip).className='tt-row';
  }
  const left=Math.min(((typeof window!=='undefined'&&window.innerWidth)||1200)-430,e.clientX+14);
  const top=Math.min(((typeof window!=='undefined'&&window.innerHeight)||800)-110,e.clientY+14);
  flameTooltip.style.left=Math.max(8,left)+'px';
  flameTooltip.style.top=Math.max(8,top)+'px';
 };
 canvas.onpointerup=e=>{
  if(fDrag&&!fMoved){
   const rect=canvas.getBoundingClientRect();
   const x=e.clientX-rect.left,y=e.clientY-rect.top;
   const hit=pane.hits.find(h=>x>=h.x&&x<=h.x+h.w&&y>=h.y&&y<=h.y+h.h);
   if(hit)inspectFlameNode(pane,hit.node,hit.path,hit.u0,hit.u1);
  }
  fDrag=null;
 };
 canvas.onpointercancel=()=>{fDrag=null;};
 canvas.onpointerleave=()=>{if(flameTooltip)flameTooltip.hidden=true;};
 canvas.ondblclick=e=>{
  const rect=canvas.getBoundingClientRect();
  const x=e.clientX-rect.left,y=e.clientY-rect.top;
  const hit=pane.hits.find(h=>x>=h.x&&x<=h.x+h.w&&y>=h.y&&y<=h.y+h.h);
  if(!hit)return;
  inspectFlameNode(pane,hit.node,hit.path,hit.u0,hit.u1);
  fitFlameSelected(pane);
 };
 canvas.addEventListener('wheel',e=>{
  setActivePane(pane.id);
  const rect=canvas.getBoundingClientRect();
  const plotW=Math.max(40,(wrap?.clientWidth||800)-16);
  const frac=Math.max(0,Math.min(1,(e.clientX-rect.left-8)/plotW));
  const noVScroll=!wrap||(wrap.scrollHeight<=wrap.clientHeight+2);
  if(e.ctrlKey||e.metaKey||(!e.shiftKey&&noVScroll&&Math.abs(e.deltaY)>=Math.abs(e.deltaX))){
   e.preventDefault();
   zoomFlame(pane,Math.exp(e.deltaY*0.0025),frac);
  }else if(e.shiftKey||Math.abs(e.deltaX)>Math.abs(e.deltaY)){
   e.preventDefault();
   const d=Math.abs(e.deltaX)>Math.abs(e.deltaY)?e.deltaX:e.deltaY;
   panFlame(pane,d/plotW);
  }
 },{passive:false});
}

// Render Step Straggler Bar Strip
function renderStragglerStrip(){
 const strip=$('straggler-strip');
 if(!strip)return;
 strip.replaceChildren();
 if(!stepAnalytics.items.length){
  appendText('span','No step boundaries recorded.',strip).className='section-caption';
  return;
 }
 const outlierCount=stepAnalytics.items.filter(s=>s.isStraggler).length;
 const lbl=appendText('div','',strip);lbl.className='straggler-label';
 appendText('span','STEPS · STRAGGLERS',lbl);
 appendText('strong',outlierCount?outlierCount+' slow · med '+timeLabel(stepAnalytics.medianUs):'med '+timeLabel(stepAnalytics.medianUs),lbl);

 const bars=appendText('div','',strip);bars.className='straggler-bars';
 const capUs=Math.max(1,stepAnalytics.medianUs*2.2);
 for(const st of stepAnalytics.items.slice(0,40)){
  const btn=document.createElement('button');
  btn.className='step-bar-btn'+(st.isStraggler?' is-straggler':'')+(flameState.scopeMode==='step'&&flameState.scopeStepKey===st.key?' is-selected':'');
  btn.title='Step '+st.identity+' · '+timeLabel(st.durUs)+' (GPU busy '+st.busyPct.toFixed(1)+'%, '+st.ratio.toFixed(1)+'× median)';
  const totalPct=Math.max(16,Math.min(100,100*st.durUs/capUs));
  const fill=appendText('div','',btn);fill.className='step-bar-fill';fill.style.height=totalPct.toFixed(1)+'%';
  const busyPart=Math.max(4,st.busyPct),gapPart=Math.max(0,100-busyPart);
  if(gapPart>1){const g=appendText('div','',fill);g.className='step-bar-gap';g.style.height=gapPart.toFixed(1)+'%';}
  const b=appendText('div','',fill);b.className='step-bar-busy';b.style.height=busyPart.toFixed(1)+'%';
  const cap=appendText('div','',btn);cap.className='step-bar-caption';
  const top=appendText('div','',cap);top.className='step-bar-top';
  appendText('span','S'+st.identity,top);
  if(st.isStraggler&&st.ratio>=1.35)appendText('span',(st.ratio>=10?Math.round(st.ratio):st.ratio.toFixed(1))+'×',top).className='step-bar-mult';
  appendText('span',timeLabel(st.durUs),cap).className='step-bar-dur';
  btn.onclick=()=>{
   selectStepScope(st);
   if(st.isStraggler&&stepAnalytics.medianStep&&st.key!==stepAnalytics.medianStep.key){
    flameState.panes.b.diffBase=stepAnalytics.medianStep.key;
    flameState.panes.b.diffTarget=st.key;
   }
   renderAllFlamegraphs();
  };
  bars.append(btn);
 }
}

function selectStepScope(st){
 flameState.scopeMode='step';
 flameState.scopeStepKey=st.key;
 invalidateFlameTrees();
 resetPaneView(flameState.panes.a,true);
 resetPaneView(flameState.panes.b,true);
 const pad=Math.max(1,(st.end-st.ts)*0.05);
 setRange(st.ts-pad,st.end+pad);
 inspect(st.target);
 updateScopeUI();
 renderStragglerStrip();
 renderAllFlamegraphs();
}

function updateScopeUI(){
 const allBtn=$('scope-all'),steadyBtn=$('scope-steady'),badge=$('scope-badge');
 if(allBtn)allBtn.classList.toggle('is-active',flameState.scopeMode==='all');
 if(steadyBtn){
  steadyBtn.hidden=!stepAnalytics.hasSteadyToggle;
  steadyBtn.classList.toggle('is-active',flameState.scopeMode==='steady');
 }
 if(badge)badge.textContent=scopeDescription();
}

function setViewMode(mode){
 flameState.viewMode=mode;
 if(centerStage)centerStage.setAttribute('data-view',mode);
 for(const id of ['view-flamegraphs','view-split','view-timeline']){
  const b=$(id);
  if(b)b.classList.toggle('is-active',id==='view-'+mode);
 }
 if(mode!=='timeline')renderAllFlamegraphs();
 if(mode!=='flamegraphs')schedule();
}

// Build enhanced Perfetto-ready Chrome trace (with track sorting + CPU->GPU flow arrows) for offline file:// fallback or scoped step export
function buildScopedPerfettoJsonBuffer(scopeOnly){
 const ranges=scopeOnly?activeScopeRanges():null;
 const out=[];
 const seenPids=new Set(),seenTids=new Set();
 const corrLaunch=new Map();
 const kept=[];
 for(const e of all){
  if(e.ph==='M'){out.push(e);continue;}
  if(ranges&&Number.isFinite(e.ts)){
   const endTs=e.ts+(e.dur||0);
   if(!inScope({ts:e.ts,end:endTs},ranges))continue;
  }
  kept.push(e);
  if(e.ph==='X'&&(e.cat==='runtime'||e.cat==='driver')&&e.args?.correlation){
   const k=originalPid(e)+':'+e.args.correlation;
   if(!corrLaunch.has(k))corrLaunch.set(k,e);
  }
 }
 // Add explicit sort_index metadata so tracks appear in logical order inside Perfetto
 for(const e of kept){
  const pid=e.pid,tid=e.tid;
  if(!seenPids.has(pid)){
   seenPids.add(pid);
   const pname=String(processes.get(String(pid))||'');
   const sortIdx=pname.includes('aligned')?1:pname.includes('GPU')?3:2;
   out.push({ph:'M',name:'process_sort_index',pid,args:{sort_index:sortIdx}});
  }
  const tk=pid+':'+tid;
  if(tid!==undefined&&!seenTids.has(tk)){
   seenTids.add(tk);
   const lv=level(e);
   const tRank={'CPU semantic':10,'GPU semantic range':20,'Model/module':30,'ATen operator':40,'GPU activity':50,'CPU API':70,'CPU stack samples':80}[lv]||90;
   out.push({ph:'M',name:'thread_sort_index',pid,tid,args:{sort_index:tRank}});
  }
  out.push(e);
  if(e.ph==='X'&&(e.cat==='kernel'||e.cat==='memcpy'||e.cat==='memset')&&e.args?.correlation){
   const k=originalPid(e)+':'+e.args.correlation;
   const src=corrLaunch.get(k);
   if(src){
    const fid='cuda_'+k;
    out.push({ph:'s',cat:'cuda_flow',name:'cuda_launch',id:fid,pid:src.pid,tid:src.tid,ts:src.ts});
    out.push({ph:'f',cat:'cuda_flow',name:'cuda_launch',id:fid,bp:'e',pid:e.pid,tid:e.tid,ts:e.ts});
   }
  }
 }
 const text=JSON.stringify({traceEvents:out,displayTimeUnit:'ms'});
 return new TextEncoder().encode(text).buffer;
}

async function openInPerfetto(){
 const originUrl='https://ui.perfetto.dev';
 const scopeSel=$('perfetto-scope');
 const wantScope=scopeSel&&scopeSel.value==='scope';
 const statusEl=$('status');
 const prevStatus=statusEl?statusEl.textContent:'';
 if(statusEl)statusEl.textContent='Preparing trace for Perfetto…';
 let buffer=null,title='Alchemy Trace ('+(wantScope?scopeDescription():'Full')+')';
 try{
  if(!wantScope&&typeof fetch==='function'&&typeof location!=='undefined'&&/^https?:/.test(location.protocol)){
   const resp=await fetch('trace.pftrace.gz');
   if(resp.ok)buffer=await resp.arrayBuffer();
  }
 }catch(_err){}
 if(!buffer){
  buffer=buildScopedPerfettoJsonBuffer(wantScope);
 }
 if(typeof window==='undefined'||typeof window.open!=='function'){
  if(statusEl)statusEl.textContent=prevStatus;
  return;
 }
 const win=window.open(originUrl);
 if(!win){
  if(statusEl)statusEl.textContent='Popup blocked — allow popups or download trace.pftrace.gz below.';
  return;
 }
 if(statusEl)statusEl.textContent='Connecting to Perfetto UI…';
 const timer=setInterval(()=>{try{win.postMessage('PING',originUrl);}catch(_e){}},50);
 const timeout=setTimeout(()=>{
  clearInterval(timer);
  window.removeEventListener('message',onMsg);
  if(statusEl)statusEl.textContent=prevStatus;
 },15000);
 function onMsg(evt){
  if(evt.origin!==originUrl||evt.data!=='PONG')return;
  clearInterval(timer);clearTimeout(timeout);
  window.removeEventListener('message',onMsg);
  win.postMessage({perfetto:{buffer,title,fileName:wantScope?'alchemy-step.json':'trace.pftrace.gz'}},originUrl);
  if(statusEl)statusEl.textContent='Opened in Perfetto ('+(buffer.byteLength/1e6).toFixed(2)+' MB)';
  setTimeout(()=>{if(statusEl)statusEl.textContent=prevStatus;},4000);
 }
 window.addEventListener('message',onMsg);
}

// Wire controls
for(const [id,mode] of [['view-flamegraphs','flamegraphs'],['view-split','split'],['view-timeline','timeline']]){
 const b=$(id);if(b)b.onclick=()=>setViewMode(mode);
}
if($('open-perfetto'))$('open-perfetto').onclick=()=>{openInPerfetto();};
if($('scope-all'))$('scope-all').onclick=()=>{flameState.scopeMode='all';flameState.scopeStepKey=null;invalidateFlameTrees();resetPaneView(flameState.panes.a,true);resetPaneView(flameState.panes.b,true);updateScopeUI();renderStragglerStrip();renderAllFlamegraphs();};
if($('scope-steady'))$('scope-steady').onclick=()=>{flameState.scopeMode='steady';flameState.scopeStepKey=null;invalidateFlameTrees();resetPaneView(flameState.panes.a,true);resetPaneView(flameState.panes.b,true);updateScopeUI();renderStragglerStrip();renderAllFlamegraphs();};

for(const [id,val] of [['layout-dual','dual'],['layout-side','side'],['layout-single','single']]){
 const b=$(id);
 if(b)b.onclick=()=>{
  flameState.layout=val;
  const grid=$('flame-panes');
  if(grid){grid.classList.toggle('is-single',val==='single');grid.classList.toggle('is-side',val==='side');}
  for(const oid of ['layout-dual','layout-side','layout-single']){if($(oid))$(oid).classList.toggle('is-active',oid===id);}
  if(val==='single')setActivePane('a');
  renderAllFlamegraphs(true);
 };
}
for(const [id,val] of [['orient-icicle','icicle'],['orient-flame','flame']]){
 const b=$(id);
 if(b)b.onclick=()=>{
  flameState.orientation=val;
  for(const oid of ['orient-icicle','orient-flame']){if($(oid))$(oid).classList.toggle('is-active',oid===id);}
  renderAllFlamegraphs(true);
 };
}
for(const [id,val] of [['palette-semantic','semantic'],['palette-thermal','thermal']]){
 const b=$(id);
 if(b)b.onclick=()=>{
  flameState.palette=val;
  for(const oid of ['palette-semantic','palette-thermal']){if($(oid))$(oid).classList.toggle('is-active',oid===id);}
  renderAllFlamegraphs(true);
 };
}

for(const pane of [flameState.panes.a,flameState.panes.b]){
 const tabs=$('flame-tabs-'+pane.id);
 if(tabs){
  for(const btn of tabs.children){
   btn.onclick=()=>{
    setActivePane(pane.id);
    pane.mode=btn.getAttribute('data-mode');
    pane.treeDirty=true;pane.selectedPath=null;pane.selectedPathArr=null;
    resetPaneView(pane,true);
    renderFlamePane(pane);
   };
  }
 }
 bindFlameCanvas(pane);
}

// Enhance sidebar step list with straggler indicators & scope sync
function syncSidebarStragglers(){
 for(const btn of $('steps').children){
  const key=btn.getAttribute?.('data-step-key');
  if(!key)continue;
  const st=stepAnalytics.items.find(s=>s.key===key);
  if(!st)continue;
  btn.classList.toggle('is-straggler',st.isStraggler);
  const origClick=btn.onclick;
  btn.onclick=()=>{
   flameState.scopeMode='step';
   flameState.scopeStepKey=st.key;
   invalidateFlameTrees();
   resetPaneView(flameState.panes.a,true);
   resetPaneView(flameState.panes.b,true);
   if(origClick)origClick();
   updateScopeUI();
   renderStragglerStrip();
   renderAllFlamegraphs();
  };
 }
}
syncSidebarStragglers();

// Unified navigation: wire toolbar buttons & keyboard shortcuts to active flamegraph AND timeline
const _tlIn=$('in').onclick,_tlOut=$('out').onclick,_tlLeft=$('left').onclick,_tlRight=$('right').onclick,_tlReset=$('reset').onclick,_tlFit=$('fit').onclick;
const _origInspect=inspect,_origClear=clearSelection;
inspect=e=>{flameState.lastFocus='timeline';return _origInspect(e);};
clearSelection=()=>{
 flameState.panes.a.selectedPath=null;flameState.panes.a.selectedPathArr=null;
 flameState.panes.b.selectedPath=null;flameState.panes.b.selectedPathArr=null;
 renderAllFlamegraphs(true);
 return _origClear();
};
if(viewport)viewport.addEventListener('pointerdown',()=>{flameState.lastFocus='timeline';});

function flameNavActive(){
 return flameState.viewMode==='flamegraphs'||(flameState.viewMode==='split'&&flameState.lastFocus==='flame');
}

$('in').onclick=()=>{
 if(flameNavActive())zoomFlame(activeFlamePane(),0.65);
 _tlIn();
};
$('out').onclick=()=>{
 if(flameNavActive())zoomFlame(activeFlamePane(),1/0.65);
 _tlOut();
};
$('left').onclick=()=>{
 if(flameNavActive())panFlame(activeFlamePane(),-0.22);
 _tlLeft();
};
$('right').onclick=()=>{
 if(flameNavActive())panFlame(activeFlamePane(),0.22);
 _tlRight();
};
$('reset').onclick=()=>{
 if(flameState.viewMode!=='timeline'){
  resetPaneView(activeFlamePane(),true);
  renderFlamePane(activeFlamePane(),true);
 }
 _tlReset();
};
$('fit').onclick=()=>{
 if(flameState.lastFocus==='flame'&&flameState.viewMode!=='timeline'&&fitFlameSelected(activeFlamePane()))return;
 _tlFit();
};

const _origKeydown=document.onkeydown;
document.onkeydown=e=>{
 if(e.defaultPrevented||e.isComposing||e.ctrlKey||e.metaKey||e.altKey)return;
 const target=e.target;
 if(target?.isContentEditable||target?.closest?.('input,textarea,select,[contenteditable]:not([contenteditable="false"]),[role="textbox"]'))return;
 const rawKey=e.key,key=rawKey.toLowerCase();
 let handled=false;
 if(key==='w'||key==='='||key==='+'){$('in').onclick();handled=true;}
 else if(key==='s'||key==='-'){$('out').onclick();handled=true;}
 else if(key==='a'||rawKey==='ArrowLeft'){$('left').onclick();handled=true;}
 else if(key==='d'||rawKey==='ArrowRight'){$('right').onclick();handled=true;}
 else if(key==='f'){$('fit').onclick();handled=true;}
 else if(key==='0'||key==='r'){$('reset').onclick();handled=true;}
 else if(rawKey==='ArrowUp'&&flameNavActive()){navigateFlameSelection(activeFlamePane(),'parent');handled=true;}
 else if(rawKey==='ArrowDown'&&flameNavActive()){navigateFlameSelection(activeFlamePane(),'child');handled=true;}
 else if(key===','){if(flameState.lastFocus==='flame'&&flameState.viewMode!=='timeline'&&activeFlamePane().selectedPathArr){navigateFlameSelection(activeFlamePane(),'prev');}else adjacentSelection(-1);handled=true;}
 else if(key==='.'){if(flameState.lastFocus==='flame'&&flameState.viewMode!=='timeline'&&activeFlamePane().selectedPathArr){navigateFlameSelection(activeFlamePane(),'next');}else adjacentSelection(1);handled=true;}
 else if(key==='1'&&!e.repeat){setViewMode('flamegraphs');handled=true;}
 else if(key==='2'&&!e.repeat){setViewMode('split');handled=true;}
 else if(key==='3'&&!e.repeat){setViewMode('timeline');handled=true;}
 else if((key==='['||key===']')&&!e.repeat&&flameState.layout!=='single'){setActivePane(flameState.activePane==='a'?'b':'a');handled=true;}
 else if(key==='/'&&!e.repeat){const inp=$('search');if(inp&&typeof inp.focus==='function'){inp.focus();inp.select?.();}handled=true;}
 else if(key==='escape'){$('shortcuts').hidden=true;$('help').setAttribute('aria-expanded','false');clearSelection();handled=true;}
 else if(key==='q'&&!e.repeat){$('workspace').classList.toggle('details-hidden');schedule();renderAllFlamegraphs(true);handled=true;}
 else if(key==='?'&&!e.repeat){toggleHelp();handled=true;}
 if(handled){e.preventDefault();return;}
 if(_origKeydown)_origKeydown(e);
};

// Keep flamegraphs synchronized on search & resize
const _origSearchInput=$('search').oninput;
$('search').oninput=e=>{
 if(_origSearchInput)_origSearchInput(e);
 renderAllFlamegraphs(true);
};
const _origFilterBy=filterBy;
filterBy=value=>{
 _origFilterBy(value);
 renderAllFlamegraphs(true);
};
if(typeof ResizeObserver==='function'&&$('flame-workspace')){
 new ResizeObserver(()=>{renderAllFlamegraphs(true);}).observe($('flame-workspace'));
}
setActivePane('a');
updateScopeUI();
renderStragglerStrip();
setViewMode('flamegraphs');
"""
