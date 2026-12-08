"""Generate a portable, offline canvas viewer from a Chrome trace capture."""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path

from trainxray.flamegraph_ui import FLAMEGRAPH_JS
from trainxray.timeline_theme import STYLES
from trainxray.trace_format import expand_operator_references


def _encode_payload(value: dict) -> dict:
    """Intern repeated JSON subtrees without reserving keys in original objects.

    Every original composite becomes a reference. Tagged table entries distinguish
    objects, arrays and long strings, so even an original {"r": 0} stays literal
    user data after hydration. JSON signatures preserve primitive types as well.
    """
    table: list = []
    indexes: dict[str, int] = {}
    identities: dict[int, dict[str, int]] = {}

    def encode(item):
        cached = identities.get(id(item))
        if cached is not None:
            return cached
        if isinstance(item, dict):
            entry = ["o", [[key, encode(child)] for key, child in item.items()]]
        elif isinstance(item, list):
            entry = ["a", [encode(child) for child in item]]
        elif isinstance(item, str) and len(item) >= 80:
            entry = ["s", item]
        else:
            return item
        signature = json.dumps(entry, ensure_ascii=True, separators=(",", ":"))
        index = indexes.get(signature)
        if index is None:
            index = len(table)
            indexes[signature] = index
            table.append(entry)
        reference = {"r": index}
        identities[id(item)] = reference
        return reference

    root = encode(value)
    return {"encoding": "timeline-intern-v1", "root": root, "table": table}


def write_timeline(capture_dir: Path) -> None:
    """Write ``timeline.html`` beside trace.json, with all data/assets embedded.

    Chrome trace timestamps and durations are microseconds. Both trace object and
    bare event-array inputs are accepted; summary.json is optional for old traces.
    No trace string is interpreted as HTML or executable JavaScript.
    """
    capture_dir = Path(capture_dir)
    trace = json.loads((capture_dir / "trace.json").read_text(encoding="utf-8"))
    events = trace if isinstance(trace, list) else trace.get("traceEvents", [])
    expand_operator_references(events)
    summary_path = capture_dir / "summary.json"
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else {}
    )
    contents = {"traceEvents": events, "summary": summary}
    # Stop after a bounded prefix; flattening the expanded shared source graph
    # first would recreate gigabytes of repeated metadata just to check its size.
    chunks = []
    size = 0
    for chunk in json.JSONEncoder(ensure_ascii=True).iterencode(contents):
        size += len(chunk)
        if size > 1_000_000:
            break
        chunks.append(chunk)
    payload = "".join(chunks) if size <= 1_000_000 else ""
    if size > 1_000_000:
        interned = json.dumps(
            _encode_payload(contents), ensure_ascii=True, separators=(",", ":")
        )
        compressed = gzip.compress(interned.encode("utf-8"), compresslevel=6, mtime=0)
        payload = json.dumps(
            {
                "encoding": "timeline-gzip-base64-v1",
                "data": base64.b64encode(compressed).decode("ascii"),
            }
        )
    payload = (
        payload.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    )
    (capture_dir / "timeline.html").write_text(
        _HTML.replace("__TRACE_DATA__", payload), encoding="utf-8"
    )


_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Alchemy Flamegraph &amp; Trace Workbench</title>
<style>__THEME_CSS__</style></head><body>
<header>
<div class="appbar">
 <div class="brand">
  <svg class="brand-mark" viewBox="0 0 32 32" aria-hidden="true"><path d="M5 22V10m7 16V6m8 18V8m7 12v-8" stroke="currentColor" stroke-width="3" stroke-linecap="round"/></svg>
  <div class="brand-copy"><span class="eyebrow">ALCHEMY · PROFILING</span><h1>GPU &amp; CPU Flamegraph Workbench</h1></div>
 </div>
 <div class="view-switcher" role="group" aria-label="Workspace view">
  <button id="view-flamegraphs" class="is-active" title="Multi-flamegraph analysis workspace">Flamegraphs</button>
  <button id="view-split" title="Synchronized flamegraphs + timeline">Split</button>
  <button id="view-timeline" title="Full interactive timeline">Timeline</button>
 </div>
 <div class="app-actions">
  <span class="session-tag">LOCAL CAPTURE</span>
  <div class="perfetto-group" title="Open trace directly in ui.perfetto.dev">
   <select id="perfetto-scope" aria-label="Perfetto export scope"><option value="full">Full trace</option><option value="scope">Active scope</option></select>
   <button id="open-perfetto" class="perfetto-btn">Open in Perfetto ↗</button>
  </div>
  <div id="status" class="status-strip" role="status">Loading capture data…</div>
  <button id="help" class="icon-button" aria-label="Keyboard shortcuts" title="Keyboard shortcuts (?)" aria-controls="shortcuts" aria-expanded="false">?</button>
 </div>
</div>
<div class="toolbar">
 <div class="search-field"><svg class="icon" viewBox="0 0 20 20" aria-hidden="true"><circle cx="8.5" cy="8.5" r="5.5" fill="none" stroke="currentColor" stroke-width="1.5"/><path d="m13 13 4 4" stroke="currentColor" stroke-width="1.5"/></svg><input id="search" aria-label="Search events" placeholder="Search kernels, modules, ops, Python frames…" autocomplete="off" spellcheck="false"></div>
 <div class="scope-pills" role="group" aria-label="Step scope">
  <button id="scope-all" class="is-active">All steps</button>
  <button id="scope-steady" hidden title="Exclude Step 0 compilation outlier">Steady-state</button>
 </div>
 <span id="scope-badge" class="scope-badge">Full capture</span>
 <div class="timeline-controls">
  <div class="navigation" role="group" aria-label="Timeline navigation"><button id="left" class="icon-button" aria-label="Pan left" title="Pan left (A)">←</button><button id="right" class="icon-button" aria-label="Pan right" title="Pan right (D)">→</button><button id="in" class="icon-button" aria-label="Zoom in" title="Zoom in (W)">+</button><button id="out" class="icon-button" aria-label="Zoom out" title="Zoom out (S)">−</button></div>
  <button id="fit" title="Fit selected event (F)">Fit <kbd>F</kbd></button>
  <button id="reset" class="quiet-button">Reset</button>
  <details id="track-controls"><summary>Tracks <span aria-hidden="true">⌄</span></summary><div class="track-menu"><div class="menu-caption">VISIBLE TRACKS</div><div id="filters"></div><div class="menu-caption">CPU SEMANTICS</div><div id="levels"></div></div></details>
 </div>
 <span id="range" class="range-badge" title="Visible time range"></span>
</div>
<div class="capture-summary">
 <div id="coverage"></div>
 <div id="straggler-strip" aria-label="Step duration and straggler overview"></div>
 <div class="summary-actions">
  <details id="health-details"><summary id="health-label">Capture health</summary><pre id="health-info"></pre></details>
  <details id="attribution-help"><summary>Source evidence</summary><div class="disclosure-body"><p>Direct runtime correlation links a recorded CPU invocation. CUDA graph node source identifies captured operator lineage, not a new CPU invocation on replay. Compiler origins provide source context. Time overlap does not establish ownership.</p><pre id="attribution-issues"></pre></div></details>
 </div>
</div>
<div id="shortcuts" hidden><strong>Keyboard &amp; Mouse Shortcuts (Flamegraphs &amp; Timeline)</strong><p><kbd>W</kbd>/<kbd>S</kbd> or <kbd>+</kbd>/<kbd>-</kbd> zoom in/out · <kbd>A</kbd>/<kbd>D</kbd> pan left/right · <kbd>F</kbd> fit selected frame/slice · <kbd>0</kbd>/<kbd>R</kbd> reset view</p><p><kbd>↑</kbd>/<kbd>↓</kbd> parent/child frame · <kbd>,</kbd>/<kbd>.</kbd> sibling frame / adjacent slice · <kbd>[</kbd>/<kbd>]</kbd> switch pane · <kbd>1</kbd>/<kbd>2</kbd>/<kbd>3</kbd> Flamegraphs / Split / Timeline</p><p><kbd>/</kbd> search · <kbd>Q</kbd> toggle inspector · <kbd>Esc</kbd> clear · <kbd>?</kbd> help · Drag to pan · Double-click frame to fit · Ctrl+Wheel (or Wheel when unclipped) to zoom · Shift+Wheel to pan</p></div>
</header>
<main id="workspace">
 <aside class="sidebar" aria-label="Capture navigation">
  <div class="panel-heading"><span class="eyebrow">NAVIGATE</span><h2>Step overview</h2><p class="section-caption">Aligned CPU &amp; GPU boundaries</p></div>
  <div id="steps"></div>
  <details id="hotspot-panel"><summary>GPU kernel hotspots</summary><div id="kernel-hotspots"></div></details>
  <details id="operator-panel"><summary>Operator bottlenecks</summary><div id="bottlenecks"></div></details>
 </aside>
 <section id="center-stage" data-view="flamegraphs" aria-label="Analysis workspace">
  <div id="flame-workspace">
   <div class="flame-global-bar">
    <div class="flame-global-left">
     <span class="eyebrow">MULTI-FLAMEGRAPH</span>
     <div class="pill-group" role="group" aria-label="Pane layout">
      <button id="layout-dual" class="is-active" title="Stacked dual flamegraphs">Dual</button>
      <button id="layout-side" title="Side-by-side dual flamegraphs">Side-by-side</button>
      <button id="layout-single" title="Single focused flamegraph">Single</button>
     </div>
     <div class="pill-group" role="group" aria-label="Orientation">
      <button id="orient-icicle" class="is-active" title="Root at top">Icicle ↓</button>
      <button id="orient-flame" title="Root at bottom">Flame ↑</button>
     </div>
     <div class="pill-group" role="group" aria-label="Color palette">
      <button id="palette-semantic" class="is-active" title="Color by kernel/operator family">Semantic</button>
      <button id="palette-thermal" title="Classic flame palette">Thermal</button>
     </div>
    </div>
    <div class="flame-global-right">
     <span class="section-caption">WASD / Drag / Ctrl+Wheel zoom &amp; pan · Click inspect · Dbl-click / F fit · 0 reset · ? keys</span>
    </div>
   </div>
   <div id="flame-panes" class="flame-panes">
    <div id="flame-pane-a" class="flame-pane is-active-pane">
     <div class="flame-pane-head">
      <div id="flame-tabs-a" class="flame-pane-tabs">
       <button data-mode="gpu" class="is-active">GPU Model → Kernel</button>
       <button data-mode="cpu">CPU Python Stacks</button>
       <button data-mode="host">Host &amp; CUDA API</button>
       <button data-mode="diff">Diff (Step A → B)</button>
      </div>
      <div class="flame-pane-meta">
       <div id="flame-extra-a" class="flame-pane-meta"></div>
       <span id="flame-match-a" class="flame-match" hidden></span>
       <span id="flame-zoom-a" class="flame-zoom-badge">1.0×</span>
       <span id="flame-stat-a" class="flame-stat"></span>
      </div>
     </div>
     <div id="flame-crumb-a" class="flame-crumb-bar"></div>
     <div id="flame-wrap-a" class="flame-canvas-wrap">
      <canvas id="flame-canvas-a" aria-label="Primary flamegraph"></canvas>
      <div id="flame-empty-a" class="flame-empty" hidden></div>
     </div>
    </div>
    <div id="flame-pane-b" class="flame-pane">
     <div class="flame-pane-head">
      <div id="flame-tabs-b" class="flame-pane-tabs">
       <button data-mode="gpu">GPU Model → Kernel</button>
       <button data-mode="cpu" class="is-active">CPU Python Stacks</button>
       <button data-mode="host">Host &amp; CUDA API</button>
       <button data-mode="diff">Diff (Step A → B)</button>
      </div>
      <div class="flame-pane-meta">
       <div id="flame-extra-b" class="flame-pane-meta"></div>
       <span id="flame-match-b" class="flame-match" hidden></span>
       <span id="flame-zoom-b" class="flame-zoom-badge">1.0×</span>
       <span id="flame-stat-b" class="flame-stat"></span>
      </div>
     </div>
     <div id="flame-crumb-b" class="flame-crumb-bar"></div>
     <div id="flame-wrap-b" class="flame-canvas-wrap">
      <canvas id="flame-canvas-b" aria-label="Secondary flamegraph"></canvas>
      <div id="flame-empty-b" class="flame-empty" hidden></div>
     </div>
    </div>
   </div>
  </div>
  <div id="viewport" tabindex="0" aria-label="Interactive timeline"><canvas id="timeline" aria-label="Time-aligned event lanes"></canvas><div id="spacer"></div></div>
 </section>
 <aside id="details" class="inspector" aria-label="Selection inspector"><div class="inspector-empty"><div class="empty-icon" aria-hidden="true">⌖</div><h2 class="empty-title">Inspect a frame or slice</h2><p class="empty-description">Click any flamegraph frame, step bar, or timeline slice to explore its model path, shapes, stacks and GPU kernels.</p><span class="empty-hint">Click to inspect · Open in Perfetto ↗ for deep trace</span></div></aside>
</main>
<div id="flame-tooltip" hidden></div>
<footer class="statusbar"><span class="statusbar-brand">ALCHEMY TRACE</span><a href="trace.pftrace.gz" download>Download Perfetto (.pftrace.gz) ↗</a><a href="trace.json" download>Export trace.json ↗</a><details><summary>Legend &amp; interpretation</summary><div id="legend"></div><p>CPU ranges describe submission; GPU ranges describe device execution. Overlap alone does not imply ownership. CPU stacks are sampled observations with timing uncertainty. GPU busy time is not utilization or occupancy.</p></details><details id="compiler-explorer"><summary>Compiled graph</summary><p id="compiler-status"></p><input id="compiler-search" aria-label="Search compiled model graph" placeholder="Filter by module, source, operator or shape"><div id="compiler-nodes"></div></details><details><summary>Capture metadata</summary><pre id="summary"></pre></details><span id="view-status" class="view-status">WASD to navigate timeline · ? for shortcuts</span></footer>
<script id="trace-data" type="application/json">__TRACE_DATA__</script>
<script>
'use strict';
function hydratePayload(payload){
 if(payload.encoding!=='timeline-intern-v1')return payload;
 const table=payload.table,memo=new Map();
 function decode(value){if(value===null||typeof value!=='object')return value;const index=value.r;if(memo.has(index))return memo.get(index);const [tag,entry]=table[index];if(tag==='s'){memo.set(index,entry);return entry;}const result=tag==='a'?[]:Object.create(null);memo.set(index,result);if(tag==='a'){for(const child of entry)result.push(decode(child));}else{for(const [key,child] of entry)result[key]=decode(child);}return result;}
 return decode(payload.root);
}
async function loadPayload(payload){
 if(payload.encoding!=='timeline-gzip-base64-v1')return payload;
 if(typeof DecompressionStream!=='function')throw new Error('This browser cannot decompress this capture: native gzip DecompressionStream support is required. Open this offline HTML in a current browser, or download the original trace.json using the link below.');
 const binary=atob(payload.data),bytes=Uint8Array.from(binary,character=>character.charCodeAt(0));
 const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
 return new Response(stream).json();
}
async function renderTimeline(){
const data=hydratePayload(await loadPayload(JSON.parse(document.getElementById('trace-data').textContent)));
const $=id=>document.getElementById(id), all=data.traceEvents||[], summary=data.summary||{};
$('summary').textContent=JSON.stringify(summary,null,2);
const layerHealth=summary.layers||{},cpuHealth=layerHealth.cpu_sampling||[];
const healthLines=[...(summary.health_issues||[]),...(layerHealth.health_issues||[]).map(issue=>'Aligned layers: '+issue),...cpuHealth.map(cpu=>'CPU sampling PID '+(cpu.pid??'?')+': '+(cpu.state||'unknown')+' · '+(cpu.sample_count??0)+' samples · '+(cpu.error_count??0)+' errors'+((cpu.errors||[]).length?' · '+cpu.errors.join('; '):''))];
const healthIssueCount=(summary.health_issues||[]).length+(layerHealth.health_issues||[]).length,cpuSamples=cpuHealth.reduce((sum,cpu)=>sum+(cpu.sample_count||0),0),cpuErrors=cpuHealth.reduce((sum,cpu)=>sum+(cpu.error_count||0),0);
$('status').textContent=(summary.capture_state==='complete'?'Capture complete':summary.capture_state||'Unverified capture')+(cpuHealth.some(cpu=>cpu.state!=='complete')?' · CPU sampling partial':'');
$('status').className='status-strip '+(summary.capture_state==='complete'&&!cpuErrors&&!healthIssueCount?'is-healthy':'is-warning');
$('health-label').textContent='Health · '+(healthIssueCount+cpuErrors?healthIssueCount+cpuErrors+' notices':'clear');$('health-info').textContent=healthLines.join('\n')||'No health issues reported.';
const colors={'Model/module':'#76bba9','ATen operator':'#ad9bc3','CPU semantic':'#8caccb','CPU stack samples':'#bda26e','CPU API':'#6ba9ad','GPU semantic range':'#acbda0','GPU activity':'#c291aa','Other':'#8d9aad'};
const enabled=new Set(Object.keys(colors));
const tiers={step:'#9bb9cf',phase:'#7d9fbf',layer:'#76bba9',other:'#8195ab'},enabledTiers=new Set(Object.keys(tiers));
function tier(e){const value=String(e.cat||'')+' '+String(e.args?.level||'')+' '+String(e.name||'');for(const k of ['step','layer','phase'])if(new RegExp('(^|[,_ :/])'+k+'([,_ :/]|$)','i').test(value))return k;return 'other';}
function level(e){const c=String(e.cat||'').toLowerCase(),n=String(e.name||'').toLowerCase();
 if(c.includes('cpu_stack')||c.includes('sample')||Array.isArray((e.args||{}).frames))return 'CPU stack samples';
 if(/gpu[_ ,:/](step|phase|layer)/.test(c))return 'GPU semantic range';
 if(/kernel|memcpy|memset|gpu/.test(c))return 'GPU activity';
 if(/operator|aten/.test(c)||n.startsWith('aten::'))return 'ATen operator';
 if(/module|model_layer/.test(c))return 'Model/module';
 if(/runtime|driver|synchronization/.test(c))return 'CPU API';
 if(/step|layer|phase|semantic|python|module|forward|backward|optimizer/.test(c+' '+n))return 'CPU semantic';return 'Other';}
const processes=new Map(),threads=new Map();
for(const e of all){if(e.ph==='M'&&e.name==='process_name')processes.set(String(e.pid),e.args?.name);if(e.ph==='M'&&e.name==='thread_name')threads.set(JSON.stringify([e.pid,e.tid]),e.args?.name);}
const events=all.filter(e=>(e.ph==='X'||((e.ph==='i'||e.ph==='I')&&level(e)==='CPU stack samples'))&&Number.isFinite(e.ts)&&Number.isFinite(e.dur??0)&&(e.dur??0)>=0).map(e=>({...e,end:e.ts+(e.dur||0),level:level(e),tier:tier(e)}));
let origin=Infinity,finish=-Infinity;for(const e of events){origin=Math.min(origin,e.ts);finish=Math.max(finish,e.end);}if(!events.length){origin=0;finish=1;}
const extent=Math.max(1,finish-origin);let start=origin,end=origin+extent,needle='',hits=[],selected=null;
const groups=new Map();
for(const e of events){const k=JSON.stringify([e.pid,e.tid,e.level]);if(!groups.has(k))groups.set(k,{pid:e.pid,tid:e.tid,level:e.level,events:[]});groups.get(k).events.push(e);}
function lanePriority(lane){const event=lane.events[0];if(lane.level==='CPU semantic')return event.tier==='step'?0:event.tier==='phase'?2:event.tier==='layer'?4:9;if(lane.level==='GPU semantic range'){const category=String(event.cat||'');return category.includes('gpu_step')?1:category.includes('gpu_phase')?3:7;}return {'Model/module':4,'ATen operator':5,'CPU API':6,'GPU activity':7,'CPU stack samples':8,'Other':9}[lane.level]??9;}
const lanes=[...groups.values()].sort((a,b)=>lanePriority(a)-lanePriority(b)||String(a.pid).localeCompare(String(b.pid),undefined,{numeric:true})||String(a.tid).localeCompare(String(b.tid),undefined,{numeric:true})||a.level.localeCompare(b.level));
for(const lane of lanes){lane.events.sort((a,b)=>a.ts-b.ts||b.end-a.end);let max=-Infinity;lane.prefixEnds=[];const rows=[];
 for(const e of lane.events){let row=rows.findIndex(t=>t<=e.ts);if(row<0)row=rows.length;rows[row]=e.end;e.row=row;max=Math.max(max,e.end);lane.prefixEnds.push(max);}
 lane.rows=Math.max(1,rows.length);lane.label=(processes.get(String(lane.pid))||'Process '+lane.pid)+' / '+(threads.get(JSON.stringify([lane.pid,lane.tid]))||'Thread '+lane.tid);}
function lower(a,value,field){let lo=0,hi=a.length;while(lo<hi){let m=(lo+hi)>>1;if((field?a[m][field]:a[m])<value)lo=m+1;else hi=m;}return lo;}
function visible(lane){const lo=lower(lane.prefixEnds,start),hi=lower(lane.events,end,'ts');return lane.events.slice(lo,hi+1).filter(e=>e.end>=start&&e.ts<=end);}
function levelLabel(value){return value==='ATen operator'?'ATen / compiled operation':value;}
for(const [name,color] of Object.entries(colors)){const label=document.createElement('label'),box=document.createElement('input');box.type='checkbox';box.checked=true;box.onchange=()=>{box.checked?enabled.add(name):enabled.delete(name);draw();};label.append(box,document.createTextNode(levelLabel(name)));$('filters').append(label);const chip=document.createElement('span');chip.className='chip';const dot=document.createElement('span');dot.className='dot';dot.style.background=color;chip.append(dot,document.createTextNode(levelLabel(name)));$('legend').append(chip);}
for(const [name,color] of Object.entries(tiers)){const label=document.createElement('label'),box=document.createElement('input');box.type='checkbox';box.checked=true;box.onchange=()=>{box.checked?enabledTiers.add(name):enabledTiers.delete(name);schedule();};label.style.color=color;label.append(box,document.createTextNode('CPU semantic '+name));$('levels').append(label);}
const steps=events.filter(e=>e.ph==='X'&&(/(^|[, _])step([, _]|$)/i.test(String(e.cat||''))||/^step\b/i.test(e.name||'')||e.args?.level==='step'||e.args?.kind==='step'));
const stepGroups=new Map();
for(const event of steps){const identity=event.args?.step??event.name,key=JSON.stringify([originalPid(event),String(identity)]);if(!stepGroups.has(key))stepGroups.set(key,{key,identity,pid:originalPid(event),ranges:[]});stepGroups.get(key).ranges.push(event);}
const groupedSteps=[...stepGroups.values()],stepPageSize=100;let stepPage=0,activeStepKey=null;
function stepTarget(group){return group.ranges.find(e=>e.level==='GPU semantic range')||group.ranges[0];}
function timeLabel(us){const value=Math.abs(us);return value>=1e6?(us/1e6).toFixed(2)+' s':value>=1e3?(us/1e3).toFixed(value>=1e4?1:2)+' ms':value>=1?us.toFixed(value>=100?0:1)+' µs':(us*1000).toFixed(0)+' ns';}
function renderSteps(){const box=$('steps');box.replaceChildren();if(!groupedSteps.length){box.textContent='No step boundaries recorded.';return;}
 const count=appendText('p',groupedSteps.length+' training steps',box);count.className='section-caption';
 for(const group of groupedSteps.slice(stepPage*stepPageSize,(stepPage+1)*stepPageSize)){const target=stepTarget(group),cpu=group.ranges.find(e=>e.level==='CPU semantic'),gpu=group.ranges.find(e=>e.level==='GPU semantic range');const button=document.createElement('button');button.className='step-item';button.setAttribute('data-step',String(group.identity));button.setAttribute('data-step-key',group.key);button.setAttribute('aria-pressed',String(group.key===activeStepKey));button.classList.toggle('is-selected',group.key===activeStepKey);button.title=(cpu?'CPU '+timeLabel(cpu.end-cpu.ts):'')+(cpu&&gpu?' · ':'')+(gpu?'GPU '+timeLabel(gpu.end-gpu.ts):'');button.setAttribute('aria-label','Step '+group.identity+', '+(gpu?'GPU':'CPU')+' range, '+timeLabel(target.end-target.ts));
 const number=appendText('span',String(group.identity).padStart(2,'0'),button);number.className='step-number';const copy=appendText('span','',button);copy.className='step-copy';appendText('span','Step '+group.identity,copy).className='step-title';appendText('span',(cpu?'CPU '+timeLabel(cpu.end-cpu.ts):'GPU range'),copy).className='step-meta';appendText('span',timeLabel(target.end-target.ts),button).className='step-duration';button.onclick=()=>{const pad=Math.max(1,(target.end-target.ts)*.05);setRange(target.ts-pad,target.end+pad);inspect(target);};box.append(button);}
 if(groupedSteps.length>stepPageSize){for(const [label,delta] of [['Previous',-1],['Next',1]]){const button=appendText('button',label,box);button.disabled=stepPage+delta<0||(stepPage+delta)*stepPageSize>=groupedSteps.length;button.onclick=()=>{stepPage+=delta;renderSteps();};}}}renderSteps();
const viewport=$('viewport'),canvas=$('timeline'),ctx=canvas.getContext('2d'),labelWidth=220,rowHeight=22,ruler=30;
let width=0,height=0,pending=false;
function setRange(a,b){const span=Math.min(extent,Math.max(extent/1e7,b-a));start=Math.max(origin,Math.min(a,origin+extent-span));end=start+span;schedule();}
function schedule(){if(!pending){pending=true;requestAnimationFrame(()=>{pending=false;draw();});}}
function laneCaption(lane){const e=lane.events[0],pid=originalPid(e),thread=e.args?.tid??lane.tid;if(lane.level==='CPU semantic')return [e.tier==='step'?'Training steps · CPU':'Training phases · CPU','PID '+pid+' · submission'];if(lane.level==='GPU semantic range')return [e.tier==='step'?'Training steps · GPU':'Training phases · GPU','Device '+(e.args?.device??0)+' · stream '+(e.args?.stream??'?')];if(lane.level==='GPU activity')return ['GPU '+(e.args?.device??0)+' · stream '+(e.args?.stream??'?'),'Kernels & memory · context '+(e.args?.context??'?')];if(lane.level==='Model/module')return ['Model modules','PID '+pid+' · thread '+thread];if(lane.level==='ATen operator')return ['Framework operations','PID '+pid+' · thread '+thread];if(lane.level==='CPU stack samples')return ['CPU stack samples','PID '+pid+' · thread '+(e.args?.tid??thread)];if(lane.label.toLowerCase().includes('synchronization'))return ['CUDA synchronization','PID '+pid+' · thread unavailable'];return ['CUDA API calls','PID '+pid+' · thread '+thread];}
const styleTokens=typeof getComputedStyle==='function'?getComputedStyle(document.documentElement):null;
function token(name,fallback){return styleTokens?.getPropertyValue(name)?.trim()||fallback;}
function canvasText(value,maxWidth){const text=String(value),max=Math.max(0,Math.floor(maxWidth/6.1));return text.length>max?text.slice(0,Math.max(0,max-1))+'…':text;}
function eventTitle(e){const names={data_to_device:'Data transfer',forward_loss:'Forward & loss',loss_accumulation:'Loss accumulation',backward:'Backward',gradient_processing:'Gradient processing',optimizer:'Optimizer',logging_eval_checkpoint:'Logging, evaluation & checkpoint'};return names[e.name]||e.name||'(unnamed)';}
const eventSearchCache=new WeakMap(),sourceSearchCache=new WeakMap();
// Query shared source subtrees once without flattening the expanded source DAG.
function sourceMatches(value,query){if(!value||typeof value!=='object')return false;const cached=sourceSearchCache.get(value);if(cached?.query===query)return cached.matches;const primitive=child=>child===null||typeof child!=='object';const matches=Array.isArray(value)&&value.every(primitive)?JSON.stringify(value).toLowerCase().includes(query):Object.entries(value).some(([key,child])=>key.toLowerCase().includes(query)||(primitive(child)?String(JSON.stringify(child)).toLowerCase().includes(query):sourceMatches(child,query)));sourceSearchCache.set(value,{query,matches});return matches;}
function matchesSearch(event,query){if(!query)return true;if(!eventSearchCache.has(event)){const args=event.args||{},fields=[event.name,event.cat];for(const [key,value] of Object.entries(args)){fields.push(key);if(value===null||typeof value!=='object'||Array.isArray(value)&&value.every(v=>v===null||typeof v!=='object'))fields.push(value);}eventSearchCache.set(event,JSON.stringify(fields).toLowerCase());}if(eventSearchCache.get(event).includes(query))return true;return Object.values(event.args||{}).some(value=>sourceMatches(value,query));}
function draw(){width=viewport.clientWidth;height=viewport.clientHeight;const dpr=window.devicePixelRatio||1;canvas.style.width=width+'px';canvas.style.height=height+'px';canvas.width=Math.round(width*dpr);canvas.height=Math.round(height*dpr);ctx.setTransform(dpr,0,0,dpr,0,0);ctx.fillStyle=token('--canvas-bg','#101318');ctx.fillRect(0,0,width,height);hits=[];
 const plot=Math.max(1,width-labelWidth),scale=plot/(end-start),scroll=viewport.scrollTop,ticks=Math.max(2,Math.min(5,Math.floor(plot/130)));let y=ruler,index=0;ctx.textAlign='left';
 for(const lane of lanes){if(!enabled.has(lane.level))continue;const h=32+lane.rows*rowHeight,top=y-scroll;y+=h;index++;if(top+h<ruler||top>height)continue;
 ctx.fillStyle=token(index%2?'--lane-bg':'--lane-alternate',index%2?'#14191f':'#12171d');ctx.fillRect(labelWidth,Math.max(ruler,top),plot,h-1);ctx.fillStyle=token('--gutter-bg','#171c23');ctx.fillRect(0,Math.max(ruler,top),labelWidth,h-1);ctx.fillStyle=token('--grid','#252c35');ctx.fillRect(0,top+h-1,width,1);for(let i=0;i<=ticks;i++)ctx.fillRect(labelWidth+plot*i/ticks,Math.max(ruler,top),1,h-1);
 const caption=laneCaption(lane);ctx.font='11px system-ui';ctx.fillStyle=colors[lane.level];ctx.fillRect(10,top+12,3,20);ctx.fillStyle=token('--canvas-text','#dce3eb');ctx.fillText(canvasText(caption[0],labelWidth-28),20,top+18);ctx.fillStyle=token('--canvas-muted','#7f8b9b');ctx.font='10px system-ui';ctx.fillText(canvasText(caption[1],labelWidth-28),20,top+33);
 for(const e of visible(lane)){if(e.level==='CPU semantic'&&!enabledTiers.has(e.tier))continue;if(!matchesSearch(e,needle))continue;const x=labelWidth+(e.ts-start)*scale,w=Math.max(e.ph==='X'?2:4,(e.end-e.ts)*scale),ey=top+34+e.row*rowHeight;if(ey<ruler||ey>height)continue;const left=Math.max(labelWidth,x),right=Math.min(width,x+w);if(right<left)continue;ctx.fillStyle=e.level==='CPU semantic'?tiers[e.tier]:colors[e.level];ctx.globalAlpha=selected===e?1:.78;ctx.fillRect(left,ey,right-left,15);ctx.globalAlpha=1;if(selected===e){ctx.strokeStyle=token('--selection','#b6e9dc');ctx.strokeRect(left,ey,right-left,15);}if(right-left>38){ctx.save();ctx.beginPath();ctx.rect(left,ey,right-left,15);ctx.clip();ctx.fillStyle='#10151b';ctx.font='10px system-ui';const title=eventTitle(e).replace(/^aten::/,'');ctx.fillText(title+(right-left>200?'  ·  '+timeLabel(e.end-e.ts):''),left+5,ey+11);ctx.restore();}hits.push({x:left,y:ey,w:right-left,h:15,e});}}
 $('spacer').style.height=Math.max(0,y-height)+'px';ctx.fillStyle=token('--ruler-bg','#1a2028');ctx.fillRect(0,0,width,ruler);ctx.font='10px ui-monospace,monospace';ctx.fillStyle=token('--canvas-muted','#8794a5');const precision=end-start<1000?4:end-start<10000?3:1;for(let i=0;i<=ticks;i++){const x=labelWidth+plot*i/ticks;ctx.textAlign=i===ticks?'right':'left';ctx.fillText(((start-origin+(end-start)*i/ticks)/1000).toFixed(precision),i===ticks?width-8:x+5,18);}ctx.textAlign='left';ctx.fillText('TRACK / ms',12,18);const rangePrecision=end-start<1000?5:2;$('range').textContent=((start-origin)/1000).toFixed(rangePrecision)+' – '+((end-origin)/1000).toFixed(rangePrecision)+' ms';$('view-status').textContent=lanes.filter(l=>enabled.has(l.level)).length+' tracks · '+events.length.toLocaleString()+' events · WASD to navigate';if(!events.length){ctx.fillStyle=token('--canvas-text','#dce3eb');ctx.fillText('No recorded intervals or CPU samples.',labelWidth+24,70);}}
function appendText(tag,text,parent){const node=document.createElement(tag);node.textContent=text;parent.append(node);return node;}
function stackFrames(frames,parent){let target=parent;for(const frame of frames){const item=document.createElement('div');item.className='frame';item.textContent=typeof frame==='string'?frame:((frame.file||frame.filename)?(frame.function||frame.name||'(frame)')+' · '+(frame.file||frame.filename)+(frame.line?':'+frame.line:''):JSON.stringify(frame));target.append(item);target=item;}}
function originalPid(e){const match=String(processes.get(String(e.pid))||'').match(/^PID\s+(\d+)/);return String(e.args?.pid??(match?match[1]:e.pid));}
const relationshipIndexes={kernelsByOperator:new Map(),kernelsByModule:new Map(),operatorsByModule:new Map(),modulesByModule:new Map()};
function relationshipKey(e,id){return JSON.stringify([originalPid(e),String(id)]);}
function indexRelationship(index,e,id){if(id===null||id===undefined)return;const key=relationshipKey(e,id);if(!index.has(key))index.set(key,[]);index.get(key).push(e);}
for(const event of events){if(isKernel(event)){indexRelationship(relationshipIndexes.kernelsByOperator,event,operatorOf(event)?.id);indexRelationship(relationshipIndexes.kernelsByModule,event,operatorOf(event)?.parent_module_id);}else if(event.level==='ATen operator')indexRelationship(relationshipIndexes.operatorsByModule,event,event.args?.parent_module_id);else if(event.level==='Model/module')indexRelationship(relationshipIndexes.modulesByModule,event,event.args?.parent_module_id);}
function related(index,e,id){return id===null||id===undefined?[]:index.get(relationshipKey(e,id))||[];}
function eventList(title,items,parent){appendText('h3',title+' ('+items.length+')',parent);appendText('p','Showing up to 100 events. Times reflect recorded boundaries.',parent);for(const item of items.slice(0,100)){const button=appendText('button',item.name+' · '+levelLabel(item.level)+' · '+((item.ts-origin)/1000).toFixed(3)+'–'+((item.end-origin)/1000).toFixed(3)+' ms',parent);button.style.display='block';button.style.margin='6px 0';button.onclick=()=>{const pad=Math.max(1,(item.end-item.ts)*.05);setRange(item.ts-pad,item.end+pad);inspect(item);};}}
function drilldown(e,parent){if(!['step','phase'].includes(e.tier))return;const samePid=events.filter(item=>originalPid(item)===originalPid(e));const contained=samePid.filter(item=>item!==e&&item.ts>=e.ts&&item.end<=e.end);appendText('p','Temporal containment only; this is not causal ownership. Contained intervals from original PID '+originalPid(e)+'. GPU stream boundaries can differ from CPU submission ranges.',parent);eventList('Contained phases',contained.filter(item=>item.tier==='phase'),parent);eventList('Contained GPU kernels',contained.filter(item=>String(item.cat||'').split(',').includes('kernel')),parent);if(e.level==='CPU semantic')eventList('Matching GPU stream ranges',samePid.filter(item=>item.level==='GPU semantic range'&&item.name===e.name&&item.args?.step===e.args?.step&&item.args?.kind===e.args?.kind),parent);}
function distribution(e,parent){if(!String(e.cat||'').split(',').includes('kernel'))return;const row=(summary.kernel_distributions||[]).find(item=>String(item.pid)===originalPid(e)&&String(item.device)===String(e.args?.device)&&String(item.stream)===String(e.args?.stream)&&item.name===(e.args?.raw_name||e.name));if(!row)return;appendText('h3','Kernel duration distribution',parent);appendText('p',row.full_count+' kernels · '+row.sampled_count+' KDE observations · p50 '+Number(row.p50_ms).toPrecision(4)+' ms · p99 '+Number(row.p99_ms).toPrecision(4)+' ms',parent);const kde=row.kde||{},points=(kde.duration_ms||[]).map((x,i)=>[Math.log(x),kde.density?.[i]]).filter(point=>Number.isFinite(point[0])&&Number.isFinite(point[1])&&point[1]>=0);if(points.length>1){const ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox','0 0 280 110');svg.setAttribute('role','img');svg.setAttribute('aria-label','Kernel duration density on a logarithmic millisecond axis');svg.style.width='100%';const low=points[0][0],span=Math.max(1e-12,points[points.length-1][0]-low),peak=Math.max(1e-12,...points.map(point=>point[1]));const line=document.createElementNS(ns,'polyline');line.setAttribute('points',points.map(point=>(10+(point[0]-low)/span*260).toFixed(2)+','+(95-point[1]/peak*85).toFixed(2)).join(' '));line.setAttribute('fill','none');line.setAttribute('stroke','#e477a9');line.setAttribute('stroke-width','2');svg.append(line);parent.append(svg);appendText('p','Log duration axis: '+Math.exp(low).toPrecision(3)+'–'+Math.exp(low+span).toPrecision(3)+' ms. Density is per log-duration unit.',parent);}appendText('p','Temporal drift: '+(row.drift?.score==null?'insufficient observations':Number(row.drift.score).toPrecision(4))+' · '+(row.drift?.method||''),parent);appendText('p','Compares temporal halves within this PID/device/stream/kernel; no cross-rank inference.',parent);}
function isKernel(e){return String(e.cat||'').split(',').includes('kernel');}
function operatorOf(e){return e.args?.operator||(e.level==='ATen operator'?e.args:null)||null;}
function modulePath(value){if(Array.isArray(value))return value.join(' → ');if(value&&typeof value==='object')return value.path||value.name||JSON.stringify(value);return value||'';}
function filterBy(value){$('search').value=String(value);needle=String(value).toLowerCase();schedule();}
function filterButton(label,value,parent){const button=appendText('button',label,parent);button.onclick=()=>filterBy(value);return button;}
function tensors(title,values,parent){if(!values||!Object.keys(values).length)return;appendText('h3',title,parent);const list=appendText('div','',parent);list.className='shape-list';for(const value of Array.isArray(values)?values:[values]){const row=appendText('div','',list);row.className='tensor-row';if(typeof value==='object'&&value!==null){const shape=value.shape??value.sizes;appendText('code',shape!==undefined?JSON.stringify(shape):'—',row).className='tensor-shape';appendText('span',(value.name?value.name+' · ':'')+(value.dtype||value.type||'dtype unavailable').replace('torch.','')+(value.device?' · '+value.device:''),row).className='tensor-meta';}else appendText('span',String(value),row);}}
function renderOriginNodes(origins,parent){if(!Array.isArray(origins)||!origins.length)return;appendText('h3','Model source origins ('+origins.length+')',parent);appendText('p','Origin roles describe source evidence: exact identifies the recorded creation node; contributor identifies contributing source, without assigning exclusive module ownership. Creation invocation and sequence refer to forward source provenance.',parent);for(const origin of origins.slice(0,100)){const section=appendText('div','',parent);section.className='provenance';appendText('h4','Role: '+(origin.role||'unspecified')+' · '+(origin.node||'')+(origin.target?' · '+origin.target:''),section);const modules=origin.modules||origin.fwd_nn_module_stack;if(modules)appendText('p','Source modules: '+JSON.stringify(modules),section);if(origin.seq_nr!==undefined&&origin.seq_nr!==null)appendText('p','Forward creation sequence: '+origin.seq_nr,section);if(origin.source_module_invocation!==undefined&&origin.source_module_invocation!==null)appendText('p','Forward creation module invocation: '+(typeof origin.source_module_invocation==='object'?JSON.stringify(origin.source_module_invocation):origin.source_module_invocation),section);if(origin.source_stack){appendText('h4','Model source stack',section);stackFrames(Array.isArray(origin.source_stack)?origin.source_stack:[typeof origin.source_stack==='string'?origin.source_stack:JSON.stringify(origin.source_stack)],section);}}if(origins.length>100)appendText('p','Showing the first 100 source origins; full metadata remains in recorded event arguments.',parent);}
function attributionDetails(e,parent){const args=e.args||{},op=operatorOf(e),description=args.kernel_description||{};let implementation=null,evidence=null;
 if(isKernel(e)){implementation=document.createElement('details');appendText('summary','Kernel implementation and symbols',implementation);appendText('p',description.display_name||e.name,implementation);const facts=[description.family,description.precision,...(Array.isArray(description.details)?description.details:description.details?[description.details]:[])].filter(Boolean);if(facts.length)appendText('p',facts.map(value=>typeof value==='object'?JSON.stringify(value):value).join(' · '),implementation);if(args.demangled_name)appendText('p','Demangled symbol: '+args.demangled_name,implementation);appendText('pre','Raw symbol: '+(args.raw_name||e.name),implementation);
 const label=args.confidence==='graph_node_source'?'Graph capture source':args.confidence==='exact'?'Direct runtime correlation':(args.compiler_provenance||args.source_provenance)?'Compiler source only':'Source unassigned';appendText('span',label,parent).className='evidence-tag';
 evidence=document.createElement('details');appendText('summary','Source evidence',evidence);
 if(args.confidence==='graph_node_source'||args.operator?.execution==='graph_node_source')appendText('p','CUDA graph node source: recorded graph-node lineage identifies the captured source operator; this is distinct from a direct CPU runtime invocation correlation.',evidence);if(args.operator?.captured_in_cuda_graph)appendText('p','Operator was captured in a CUDA graph'+(args.operator.execution?' · execution: '+args.operator.execution:''),evidence);
 appendText('p','Attribution: '+(args.attribution_method||'unmapped — no recorded operator correlation')+' · confidence: '+(args.confidence??'not reported'),evidence);
 }
 if(op){const fused=op.execution==='compiled fused launch'||String(op.name||'').startsWith('inductor::triton_');appendText('h3','Model / module → recorded operation',parent);const path=modulePath(op.module_path||op.module_stack||op.module);if(path)filterButton(path+(op.module_type?' · '+op.module_type:''),path,parent);else appendText('p',op.module_path===''&&op.module_type?'Root model · '+op.module_type:'Model/module ownership unavailable',parent);filterButton(op.name||op.operator_name||'Recorded operator',op.name||op.operator_name||op.id,parent);if(op.id!==undefined)appendText('p','Operator ID: '+op.id,parent);if(op.parent_module_id!==undefined&&op.parent_module_id!==null)appendText('p','Parent module invocation ID: '+op.parent_module_id,parent);if(op.autograd_node)appendText('p','Autograd node: '+op.autograd_node,parent);tensors(fused?'Observed launch tensor arguments':'Input tensors',op.input_tensors||op.inputs,parent);if(fused)appendText('p','Input/output roles: unknown. '+(op.kernel_argument_roles||'Compiler launch arguments; input/output roles not inferred')+'.',parent);else tensors('Output tensors',op.output_tensors||op.outputs,parent);const stack=op.stack||op.stack_trace||op.source_stack;if(stack){const source=document.createElement('details');source.className='source-section';appendText('summary','Recorded CPU source stack',source);stackFrames(Array.isArray(stack)?stack:String(stack).split('\n'),source);parent.append(source);}const metrics=op.gemm||op.estimates||{};if(op.estimated_flops!==undefined&&op.estimated_flops!==null)appendText('p','Estimated operator FLOPs: '+op.estimated_flops,parent);if(op.estimated_tensor_bytes!==undefined&&op.estimated_tensor_bytes!==null)appendText('p',(fused?'Logical argument footprint: ':'Logical input/output tensor bytes: ')+op.estimated_tensor_bytes+' (estimate, not measured memory traffic)',parent);for(const [label,key] of [['Estimated GEMM FLOPs','flops'],['Estimated GEMM bytes','bytes']])if(metrics[key]!==undefined&&metrics[key]!==null)appendText('p',label+': '+metrics[key],parent);if(Array.isArray(op.origin_nodes)&&op.origin_nodes.length){const origins=document.createElement('details');origins.className='source-section';appendText('summary','Model source origins · '+op.origin_nodes.length,origins);renderOriginNodes(op.origin_nodes,origins);parent.append(origins);}}
 if(implementation)parent.append(implementation);if(evidence)parent.append(evidence);
 const compiler=args.compiler_provenance||args.source_provenance;if(compiler){appendText('h3','Compiled source provenance',parent);appendText('p',(compiler.method||'Compiler metadata')+' · '+(compiler.confidence||'Source candidates; runtime call site not identified'),parent);appendText('p','Compiler origins can include fused operations and reused call sites. This does not establish an exact runtime operator invocation.',parent);for(const candidate of (compiler.candidates||[compiler]).slice(0,100)){const section=appendText('div','',parent);section.className='provenance';const stacks=candidate.stack_traces||candidate.stack||[];stackFrames(Array.isArray(stacks)?stacks:[stacks],section);const detail=document.createElement('details');appendText('summary','Compiler nodes, shapes and metadata',detail);appendText('pre',JSON.stringify(candidate,null,2),detail);section.append(detail);}}
 const id=op?.id??((e.level==='ATen operator')?args.id:undefined);if(id!==undefined&&id!==null){const kernels=related(relationshipIndexes.kernelsByOperator,e,id);eventList('GPU kernels with the same recorded operator ID',kernels,parent);}
 if(e.level==='Model/module'){appendText('h3','Recorded module invocation',parent);appendText('p','Relationships below use the original PID and recorded parent module ID. They can include backward kernels outside the CPU forward range; reused module paths do not establish ownership.',parent);eventList('Recorded child module invocations',related(relationshipIndexes.modulesByModule,e,args.id),parent);eventList('Recorded child CPU operators',related(relationshipIndexes.operatorsByModule,e,args.id),parent);eventList('GPU kernels with this recorded parent module ID',related(relationshipIndexes.kernelsByModule,e,args.id),parent);}

}
function renderKernelHotspots(){const box=$('kernel-hotspots'),rows=[...(summary.kernel_stats||[])].sort((left,right)=>Number(right.total_ms||0)-Number(left.total_ms||0)).slice(0,20);box.replaceChildren();if(!rows.length){appendText('p','No aggregate kernel statistics recorded. All GPU events remain available in the timeline.',box);return;}appendText('p','All kernels, including unmapped and compiler-source-only work. Ranked by summed kernel duration; overlapping durations are not unioned. This does not measure occupancy.',box);for(const row of rows){const section=appendText('div','',box);section.className='analysis-row';const raw=row.raw_name||row.name,description=summary.attribution?.kernel_metadata?.[raw];filterButton(description?.display_name||row.name,raw,section);appendText('p',Number(row.total_ms||0).toFixed(3)+' ms summed GPU · '+row.count+' kernels',section);appendText('p','p50 '+Number(row.p50_ms||0).toPrecision(4)+' ms · p99 '+Number(row.p99_ms||0).toPrecision(4)+' ms · PID '+row.pid+' / device '+row.device+' / stream '+row.stream,section);}}
renderKernelHotspots();
function renderAttribution(){const report=summary.attribution||{},coverage=$('coverage');coverage.replaceChildren();const recordedMatched=report.coverage?.matched_kernel_count??report.matched_kernel_count,recordedUnmatched=report.coverage?.unmatched_kernel_count??report.unmatched_kernel_count,total=report.coverage?.kernel_count??report.kernel_count??(recordedMatched!==undefined||recordedUnmatched!==undefined?(recordedMatched??0)+(recordedUnmatched??0):events.filter(isKernel).length),matched=recordedMatched??0,unmatched=recordedUnmatched??0,sourceUnknown=report.coverage?.unknown_source_kernel_count??unmatched,anySource=report.coverage?.any_source_kernel_count??matched,percent=total?100*anySource/total:0;
 const stats=[['Source coverage',summary.attribution?percent.toFixed(2)+'%':'Not recorded'],['GPU kernels',total.toLocaleString()],['Unassigned',summary.attribution?sourceUnknown.toLocaleString():'Not recorded']];for(const [label,value] of stats){const item=appendText('div','',coverage);item.className='coverage-stat';appendText('span',label,item).className='field-label';appendText('strong',value,item).className='metric';}
 $('attribution-issues').textContent=summary.attribution?['Operator correlation: '+matched+' / '+total+' GPU kernels',unmatched+' explicitly unmapped','Model/module ownership: '+(report.coverage?.module_attributed_kernel_count??0)+' / '+total,'Direct runtime correlation: '+(report.coverage?.direct_exact_kernel_count??0),'CUDA graph node source: '+(report.coverage?.graph_node_source_kernel_count??0),'Compiler origins only: '+(report.coverage?.compiler_source_only_kernel_count??0),'Any recorded source: '+anySource+' / '+total+' kernels ('+percent.toFixed(1)+'%)','Unknown source: '+sourceUnknown,...(report.health_issues||[])].join('\n'):'Operator attribution not recorded for this capture. Temporal overlap does not establish an operator mapping.';
 const box=$('bottlenecks'),rows=report.top_bottlenecks||report.operator_stats||[];box.replaceChildren();if(!rows.length){appendText('p','No attributed bottleneck summary. Select a GPU event to inspect its recorded evidence.',box);return;}
 appendText('p','Ranked by attributed GPU busy time, unioned per device. CPU ranges can nest. Durations do not measure occupancy or prove a resource bottleneck. Click a module or operator to filter.',box);
 for(const row of rows.slice(0,20)){const section=appendText('div','',box);section.className='analysis-row';const path=modulePath(row.module_path||row.module),name=row.operator_name||row.name||row.operator?.name||row.raw_name||'Unmapped kernels';if(path)filterButton(path,path,section);filterButton(name,name,section);const duration=row.gpu_busy_ms??row.total_gpu_ms??row.gpu_time_ms??row.total_duration_ms??row.total_ms;const count=row.kernel_count??row.count;appendText('p',(duration==null?'':Number(duration).toFixed(3)+' ms GPU')+(count==null?'':' · '+count+' kernels')+(row.cpu_ms==null?'':' · '+Number(row.cpu_ms).toFixed(3)+' ms CPU, inclusive'),section);if(row.attribution_method)appendText('p','Evidence: '+row.attribution_method,section);}
}
renderAttribution();
function renderCompiler(){const report=summary.compiler_provenance||{},nodes=report.fx_nodes||[],query=String($('compiler-search').value||'').toLowerCase(),matches=nodes.filter(node=>!query||JSON.stringify(node).toLowerCase().includes(query));$('compiler-status').textContent=nodes.length+' captured FX nodes · '+(report.symbol_matched_kernel_count||0)+' GPU kernels with compiler symbol metadata. Showing '+Math.min(200,matches.length)+' / '+matches.length+' matching nodes. Compiler graph nodes are source context; vendor GEMM symbols are not assigned to FX nodes by name. '+(report.health_issues||[]).join(' ');const box=$('compiler-nodes');box.replaceChildren();for(const node of matches.slice(0,200)){const detail=document.createElement('details');appendText('summary','PID '+(node.pid??'?')+' · graph '+(node.graph??'?')+' · '+(node.node||'')+' · '+(node.target||node.op||''),detail);if(node.modules)appendText('p','Modules: '+JSON.stringify(node.modules),detail);if(node.shape)appendText('p','Shape: '+JSON.stringify(node.shape)+(node.dtype?' · '+node.dtype:''),detail);if(node.stack)stackFrames(Array.isArray(node.stack)?node.stack:[node.stack],detail);appendText('pre',JSON.stringify(node,null,2),detail);box.append(detail);}}
$('compiler-search').oninput=renderCompiler;renderCompiler();
function revealEvent(event){let y=ruler;for(const lane of lanes){if(!enabled.has(lane.level))continue;const h=32+lane.rows*rowHeight;if(lane.events.includes(event)){const top=y+34+event.row*rowHeight;if(top<viewport.scrollTop+ruler||top+18>viewport.scrollTop+viewport.clientHeight)viewport.scrollTop=Math.max(0,top-viewport.clientHeight*.5);return;}y+=h;}}
function inspect(e){selected=e;revealEvent(e);const box=$('details');box.replaceChildren();const hero=appendText('div','',box);hero.className='event-hero';appendText('span',levelLabel(e.level),hero).className='event-kind';appendText('h2',eventTitle(e),hero);appendText('strong',timeLabel(e.end-e.ts),hero).className='event-duration';const facts=appendText('div','',box);facts.className='info-grid';for(const [label,value] of [['Start',((e.ts-origin)/1000).toFixed(6)+' ms'],['Process','PID '+originalPid(e)],['Track',threads.get(JSON.stringify([e.pid,e.tid]))||'Thread '+e.tid]]){const row=appendText('div','',facts);row.className='info-row';appendText('span',label,row).className='field-label';appendText('span',value,row).className='field-value';}const explicit=JSON.stringify([originalPid(e),String(e.args?.step??e.name)]),context=groupedSteps.find(group=>group.key===explicit)||groupedSteps.find(group=>group.pid===originalPid(e)&&group.ranges.some(range=>e.ts>=range.ts&&e.end<=range.end));activeStepKey=context?.key??null;for(const button of $('steps').children){if(button.getAttribute?.('data-step-key')){const active=button.getAttribute('data-step-key')===activeStepKey;button.classList.toggle('is-selected',active);button.setAttribute('aria-pressed',String(active));}}
 if(e.level==='CPU stack samples')appendText('p','Instantaneous sampled observation; no exact execution duration is inferred.',box);
 if(Array.isArray(e.args?.frames))stackFrames(e.args.frames,box);
 attributionDetails(e,box);
 const rawDetails=document.createElement('details');appendText('summary','All recorded event arguments',rawDetails);appendText('pre',JSON.stringify(e.args||{},null,2),rawDetails);box.append(rawDetails);
 drilldown(e,box);distribution(e,box);
 if(e.level!=='CPU stack samples'){const stacks=events.filter(s=>s.level==='CPU stack samples'&&s.ts>=e.ts&&s.ts<=e.end);appendText('h3','CPU samples in this time range ('+stacks.length+')',box);appendText('p','Temporal overlap across recorded threads; this is not causal attribution. Showing up to 100 samples.',box);
 for(const s of stacks.slice(0,100)){const detail=document.createElement('details');appendText('summary',((s.ts-origin)/1000).toFixed(6)+' ms · PID '+s.pid+' / thread '+s.tid,detail);stackFrames(s.args?.frames||[],detail);appendText('pre',JSON.stringify(s.args||{},null,2),detail);box.append(detail);}}
 schedule();}
function clearSelection(){selected=null;activeStepKey=null;const box=$('details');box.replaceChildren();const empty=appendText('div','',box);empty.className='inspector-empty';appendText('div','⌖',empty).className='empty-icon';appendText('h2','Inspect an event',empty).className='empty-title';appendText('p','Select a step or a timeline slice to explore its model, operators and GPU execution.',empty).className='empty-description';for(const button of $('steps').children){button.classList.remove('is-selected');button.setAttribute?.('aria-pressed','false');}schedule();}
function fitSelected(){if(!selected)return;const pad=Math.max(extent/1e7,(selected.end-selected.ts)*.05);setRange(selected.ts-pad,selected.end+pad);}
function adjacentSelection(delta){if(!selected)return;const lane=lanes.find(lane=>lane.pid===selected.pid&&lane.tid===selected.tid&&lane.level===selected.level);if(!lane)return;const index=lane.events.indexOf(selected),next=lane.events[index+delta];if(!next)return;inspect(next);if(next.end<start||next.ts>end)fitSelected();}
function toggleHelp(){const help=$('shortcuts');help.hidden=!help.hidden;$('help').setAttribute('aria-expanded',String(!help.hidden));}
$('fit').onclick=fitSelected;$('help').onclick=toggleHelp;
document.onkeydown=e=>{
 if(e.defaultPrevented||e.isComposing||e.ctrlKey||e.metaKey||e.altKey)return;
 const target=e.target;if(target?.isContentEditable||target?.closest?.('input,textarea,select,[contenteditable]:not([contenteditable="false"]),[role="textbox"]'))return;
 const key=e.key.toLowerCase();let action=null;
 if(key==='w')action=()=>$('in').onclick();else if(key==='s')action=()=>$('out').onclick();
 else if(key==='a')action=()=>$('left').onclick();else if(key==='d')action=()=>$('right').onclick();
 else if(key==='f')action=fitSelected;else if(key===',')action=()=>adjacentSelection(-1);else if(key==='.')action=()=>adjacentSelection(1);
 else if(key==='escape')action=()=>{$('shortcuts').hidden=true;$('help').setAttribute('aria-expanded','false');clearSelection();};
 else if(key==='q'&&!e.repeat)action=()=>{$('workspace').classList.toggle('details-hidden');schedule();};
 else if(key==='?'&&!e.repeat)action=toggleHelp;
 if(action){e.preventDefault();action();}
};
$('in').onclick=()=>{const span=end-start;setRange(start+span*.25,end-span*.25);};$('out').onclick=()=>{const span=end-start;setRange(start-span*.5,end+span*.5);};$('left').onclick=()=>{const span=end-start;setRange(start-span*.25,end-span*.25);};$('right').onclick=()=>{const span=end-start;setRange(start+span*.25,end+span*.25);};$('reset').onclick=()=>setRange(origin,origin+extent);$('search').oninput=e=>{needle=e.target.value.toLowerCase();schedule();};viewport.onscroll=schedule;
let drag=null,moved=false;canvas.onpointerdown=e=>{if(e.button!==undefined&&e.button!==0)return;drag={x:e.clientX,start,end};moved=false;canvas.setPointerCapture(e.pointerId);};canvas.onpointermove=e=>{if(!drag)return;const dx=e.clientX-drag.x;if(Math.abs(dx)>3)moved=true;const delta=dx*(drag.end-drag.start)/Math.max(1,width-labelWidth);setRange(drag.start-delta,drag.end-delta);};canvas.onpointerup=e=>{if(!moved){const rect=canvas.getBoundingClientRect(),x=e.clientX-rect.left,y=e.clientY-rect.top;const hit=hits.slice().reverse().find(h=>x>=h.x&&x<=h.x+h.w&&y>=h.y&&y<=h.y+h.h);if(hit)inspect(hit.e);else clearSelection();}drag=null;};canvas.onpointercancel=()=>{drag=null;};
viewport.addEventListener('wheel',e=>{if(!e.shiftKey&&!e.ctrlKey)return;e.preventDefault();const rect=canvas.getBoundingClientRect(),fraction=Math.max(0,Math.min(1,(e.clientX-rect.left-labelWidth)/Math.max(1,width-labelWidth))),anchor=start+(end-start)*fraction,span=(end-start)*Math.exp(e.deltaY*.002);setRange(anchor-span*fraction,anchor+span*(1-fraction));},{passive:false});
new ResizeObserver(()=>{if(selected)revealEvent(selected);schedule();}).observe(viewport);schedule();
__FLAMEGRAPH_JS__
}
renderTimeline().catch(error=>{document.getElementById('status').textContent='Unable to load capture: '+error.message+' The original trace.json remains available from the download link below.';});
</script></body></html>""".replace("__THEME_CSS__", STYLES).replace(
    "__FLAMEGRAPH_JS__", FLAMEGRAPH_JS
)
