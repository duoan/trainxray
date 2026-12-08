"""The offline viewer preserves trace metadata without executable data injection."""

import json
import re
from pathlib import Path

from trainxray.timeline import write_timeline


def embedded_data(path: Path) -> dict:
    html = path.read_text()
    match = re.search(
        r'<script id="trace-data" type="application/json">(.*?)</script>', html, re.S
    )
    assert match
    return json.loads(match.group(1))


def test_self_contained_timeline_preserves_events_and_metadata(tmp_path: Path) -> None:
    events = [
        {"ph": "M", "name": "process_name", "pid": 1, "args": {"name": "PID 42 CPU"}},
        {
            "ph": "M",
            "name": "thread_name",
            "pid": 1,
            "tid": 2,
            "args": {"name": "main"},
        },
        {
            "ph": "X",
            "cat": "step",
            "name": "step 0",
            "pid": 1,
            "tid": 2,
            "ts": 0,
            "dur": 100,
        },
        {
            "ph": "i",
            "cat": "cpu_stack",
            "name": "sample",
            "pid": 1,
            "tid": 2,
            "ts": 30,
            "args": {
                "frames": [{"function": "forward", "file": "model.py", "line": 20}]
            },
        },
        {
            "ph": "X",
            "cat": "kernel",
            "name": "gemm",
            "pid": 3,
            "tid": 4,
            "ts": 10,
            "dur": 20,
        },
    ]
    (tmp_path / "trace.json").write_text(json.dumps({"traceEvents": events}))
    summary = {"capture_state": "complete", "clock_alignment": {"uncertainty_ns": 10}}
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    write_timeline(tmp_path)
    html = (tmp_path / "timeline.html").read_text()
    assert embedded_data(tmp_path / "timeline.html") == {
        "traceEvents": events,
        "summary": summary,
    }
    assert '<canvas id="timeline"' in html
    assert 'src="http' not in html and 'href="http' not in html
    assert "CPU semantic" in html and "GPU activity" in html
    assert "sampled observations" in html and "uncertainty" in html
    assert "ResizeObserver" in html and "prefixEnds" in html
    assert html.index("<h2>Step overview</h2>") < html.index('id="hotspot-panel"')
    assert '<details id="hotspot-panel">' in html
    assert '<details id="operator-panel">' in html
    assert 'aria-label="Capture navigation"' in html
    assert 'aria-label="Selection inspector"' in html
    assert 'id="track-controls"' in html


def test_payload_cannot_close_script_or_inject_html(tmp_path: Path) -> None:
    payload = "</script><img src=x onerror=alert(1)>\u2028&"
    events = [{"ph": "X", "name": payload, "pid": 1, "tid": 1, "ts": 0, "dur": 1}]
    (tmp_path / "trace.json").write_text(json.dumps(events))
    (tmp_path / "summary.json").write_text(json.dumps({"health_issues": [payload]}))
    write_timeline(tmp_path)
    html = (tmp_path / "timeline.html").read_text()
    assert payload not in html
    assert embedded_data(tmp_path / "timeline.html")["traceEvents"] == events
    assert ".innerHTML" not in html
    assert "textContent" in html


def test_empty_capture_and_missing_optional_summary(tmp_path: Path) -> None:
    (tmp_path / "trace.json").write_text('{"traceEvents": []}')
    write_timeline(tmp_path)
    assert embedded_data(tmp_path / "timeline.html") == {
        "traceEvents": [],
        "summary": {},
    }
    assert "No recorded intervals" in (tmp_path / "timeline.html").read_text()


def test_drilldown_distribution_and_partial_health_execute(tmp_path: Path) -> None:
    """Exercise DOM construction and event matching in an available JS engine."""
    import shutil
    import subprocess

    import pytest

    from trainxray.timeline import _HTML

    engine = shutil.which("gjs")
    if not engine:
        pytest.skip("gjs JavaScript runtime unavailable")
    source = _HTML.rsplit("<script>", 1)[1].split("</script>", 1)[0]
    helpers, body = source.split("async function renderTimeline(){", 1)
    body = body.rsplit("}\nrenderTimeline().catch", 1)[0]
    harness = r"""
const nodes=new Map();
const context=new Proxy({}, {get:(object,key)=>key in object?object[key]:(()=>{})});
function node(){return {classList:{values:new Set(),toggle(name,force){const next=force===undefined?!this.values.has(name):force;next?this.values.add(name):this.values.delete(name);},add(name){this.values.add(name);},remove(name){this.values.delete(name);},contains(name){return this.values.has(name);}},style:{},children:[],attributes:{},clientWidth:1000,clientHeight:500,scrollTop:0,
append(...items){this.children.push(...items);},replaceChildren(){this.children=[];this.textContent='';},
setAttribute(key,value){this.attributes[key]=value;},getAttribute(key){return this.attributes[key];},getContext(){return context;},
getBoundingClientRect(){return {left:0,top:0};},addEventListener(){},setPointerCapture(){}};}
function text(node){return (node.textContent||'')+' '+node.children.map(text).join(' ');}
function assert(value,message){if(!value)throw new Error(message);}
globalThis.document={getElementById(id){if(!nodes.has(id))nodes.set(id,node());return nodes.get(id);},createElement:node,createElementNS:node,createTextNode:value=>({...node(),textContent:value})};
const window={devicePixelRatio:1};globalThis.ResizeObserver=class{observe(){}};
globalThis.requestAnimationFrame=callback=>callback();
const raw=[{ph:'M',name:'process_name',pid:1,args:{name:'PID 42 aligned layers'}},
{ph:'X',cat:'step',name:'step 0',pid:1,tid:1,ts:0,dur:100,args:{pid:42,kind:'step',step:0}},
{ph:'X',cat:'phase',name:'forward',pid:1,tid:2,ts:5,dur:80,args:{pid:42,kind:'phase',step:0}},
{ph:'X',cat:'gpu_step',name:'step 0',pid:1,tid:3,ts:10,dur:110,args:{pid:42,kind:'step',step:0}},
{ph:'X',cat:'kernel',name:'gemm',pid:8,tid:4,ts:20,dur:10,args:{pid:42,device:0,stream:2}},
{ph:'X',cat:'kernel',name:'WRONG RANK',pid:9,tid:4,ts:20,dur:10,args:{pid:99,device:0,stream:2}}];
const op={id:'op-7',parent_module_id:'module-7',name:'aten::mm',module_path:'model.blocks.0.projection',module_type:'Linear',input_tensors:[{shape:[8,16],dtype:'float16'}],output_tensors:[{shape:[8,32],dtype:'float16'}],stack:[{file:'model.py',line:42,function:'forward'}]};
raw.push({ph:'X',cat:'operator',name:'aten::mm',pid:1,tid:5,ts:120,dur:20,args:{pid:42,...op}});
raw.push({ph:'X',cat:'module',name:'model.blocks.0.projection',pid:1,tid:6,ts:120,dur:20,args:{pid:42,id:'module-7',module_path:op.module_path}});
raw.push({ph:'X',cat:'module',name:'child module',pid:1,tid:6,ts:121,dur:5,args:{pid:42,id:'module-child',parent_module_id:'module-7',module_path:'model.child'}});
raw.push({ph:'X',cat:'module',name:'reused module',pid:1,tid:6,ts:200,dur:5,args:{pid:42,id:'module-reused',module_path:op.module_path}});
raw.push({ph:'X',cat:'kernel',name:'FP16 GEMM',pid:8,tid:7,ts:150,dur:20,args:{pid:42,device:0,stream:3,raw_name:'_ZN_raw_gemm',demangled_name:'gemm<half>',kernel_description:{display_name:'FP16 GEMM',family:'GEMM',precision:'FP16',details:['tiled']},compiler_provenance:{method:'exact compiler symbol match',confidence:'compiler source metadata; runtime call site not identified',candidates:[{stack_traces:['forward · compiler_model.py:51'],post_grad_nodes:['mm']} ]},operator:op,attribution_method:'recorded_correlation_id',confidence:'exact'}});
raw.push({ph:'X',cat:'kernel',name:'foreign correlation',pid:9,tid:7,ts:150,dur:20,args:{pid:99,operator:op}});
raw.push({ph:'X',cat:'step',name:'step 0',pid:9,tid:9,ts:0,dur:30,args:{pid:99,step:0,kind:'step'}});
const report={capture_state:'complete',layers:{health_issues:['missing GPU boundary'],cpu_sampling:[{pid:42,state:'partial',sample_count:5,error_count:1,errors:['timeout']}]},compiler_provenance:{fx_nodes:[{pid:42,graph:1,node:'mm',target:'aten.mm',modules:{projection:['model.projection','Linear']},shape:['8','32'],dtype:'torch.float16',stack:'compiler_model.py:51'}],symbol_matched_kernel_count:1},kernel_stats:[{pid:42,device:0,stream:2,name:'gemm',count:1,total_ms:1,p50_ms:1,p99_ms:1},{pid:42,device:0,stream:3,name:'_unmapped_largest',count:4,total_ms:80,p50_ms:20,p99_ms:25}],attribution:{kernel_metadata:{_unmapped_largest:{display_name:'Unmapped fused kernel'}},coverage:{matched_kernel_count:1,unmatched_kernel_count:3,module_attributed_kernel_count:1,module_unattributed_kernel_count:3,direct_exact_kernel_count:1,graph_node_source_kernel_count:2,compiler_source_only_kernel_count:1,any_source_kernel_count:4,any_source_kernel_fraction:1,unknown_source_kernel_count:0},top_bottlenecks:[{name:'aten::mm',module_path:op.module_path,gpu_busy_ms:1.25,kernel_count:1}]},kernel_distributions:[{pid:42,device:0,stream:3,name:'_ZN_raw_gemm',full_count:1,sampled_count:1,p50_ms:1,p99_ms:1},{pid:42,device:0,stream:2,name:'gemm',full_count:10,sampled_count:10,p50_ms:1,p99_ms:2,kde:{duration_ms:[.1,1,10],density:[0,1,0]},drift:{score:.3,method:'wasserstein1'}}]};
nodes.set('trace-data',{textContent:JSON.stringify({traceEvents:raw,summary:report})});
"""
    checks = r"""
const cpuStepIndex=lanes.findIndex(lane=>lane.level==='CPU semantic'&&lane.events[0].tier==='step'),gpuStepIndex=lanes.findIndex(lane=>lane.level==='GPU semantic range'),phaseIndex=lanes.findIndex(lane=>lane.level==='CPU semantic'&&lane.events[0].tier==='phase'),operatorIndex=lanes.findIndex(lane=>lane.level==='ATen operator'),kernelIndex=lanes.findIndex(lane=>lane.level==='GPU activity');
assert(cpuStepIndex<gpuStepIndex&&gpuStepIndex<phaseIndex&&phaseIndex<operatorIndex&&operatorIndex<kernelIndex,'high-level lanes did not precede GPU kernels');
assert(groupedSteps.length===2,'CPU/GPU step counterparts were not grouped or PIDs were merged');
const primary=groupedSteps.find(g=>g.pid==='42');assert(primary.ranges.length===2&&stepTarget(primary).cat==='gpu_step','step did not prefer GPU boundary');
const stepButton=$('steps').children.find(node=>node.attributes?.['data-step-key']===primary.key);stepButton.onclick();assert(selected===stepTarget(primary),'step selection did not inspect its GPU range');assert(stepButton.attributes['aria-pressed']==='true','selected step state missing');
assert(text($('status')).includes('partial'),'partial CPU status hidden');
assert(text($('health-info')).includes('missing GPU boundary'),'layer health hidden');
assert(text($('health-info')).includes('5 samples')&&text($('health-info')).includes('1 errors'),'health counts hidden');
assert(!text($('status')).includes('timeout')&&text($('health-info')).includes('timeout'),'health errors are not compact and accessible');
inspect(events.find(event=>event.cat==='step'));
let details=text($('details'));
assert(details.includes('Contained phases (1)'),'contained phases missing');
assert(details.includes('Contained GPU kernels (1)'),'kernel rank matching failed');
assert(details.includes('Matching GPU stream ranges (1)'),'GPU counterpart missing');
assert(!details.includes('WRONG RANK'),'foreign-rank kernel included');
const button=$('details').children.find(child=>String(child.textContent||'').startsWith('gemm'));
// A short viewport puts the GPU lane below the visible semantic tracks.
$('viewport').clientHeight=120;$('viewport').scrollTop=0;
assert(button,'kernel drilldown button missing');button.onclick();
assert(stepButton.attributes['aria-pressed']==='true','kernel drilldown lost its step context');
assert($('viewport').scrollTop>0,'offscreen selected GPU track was not revealed');
$('viewport').clientHeight=500;
assert(text($('details')).includes('Kernel duration distribution'),'distribution missing');
assert($('details').children.some(child=>child.attributes?.viewBox==='0 0 280 110'),'SVG density missing');
assert(text($('details')).includes('wasserstein1'),'drift method missing');
const savedAttribution=summary.attribution;delete summary.attribution;renderAttribution();
assert(text($('attribution-issues')).includes('Operator attribution not recorded'),'old capture fallback failed');
assert(text($('coverage').children[1]).includes('4'),'missing summary hid recorded GPU kernels');
assert(text($('coverage').children[2]).includes('Not recorded'),'missing attribution appeared fully assigned');
assert(text($('bottlenecks')).includes('No attributed bottleneck summary'),'old capture sidebar failed');
summary.attribution=savedAttribution;renderAttribution();
inspect(events.find(e=>e.name==='gemm'));
assert(text($('details')).includes('unmapped — no recorded operator correlation'),'unattributed event appeared mapped');
assert(text($('attribution-issues')).includes('1 / 4 GPU kernels'),'coverage hidden');
assert(text($('attribution-issues')).includes('3 explicitly unmapped'),'unmapped kernels hidden');
assert(text($('attribution-issues')).includes('Model/module ownership: 1 / 4'),'module coverage hidden');
assert(text($('attribution-issues')).includes('Direct runtime correlation: 1')&&text($('attribution-issues')).includes('CUDA graph node source: 2'),'graph source coverage hidden');
assert(text($('attribution-issues')).includes('Compiler origins only: 1')&&text($('attribution-issues')).includes('Any recorded source: 4 / 4 kernels (100.0%)')&&text($('attribution-issues')).includes('Unknown source: 0'),'compiler-only and unknown source coverage hidden');
assert(text($('bottlenecks')).includes('1.250 ms GPU'),'bottleneck duration hidden');
const hotspotRows=$('kernel-hotspots').children.filter(child=>child.className==='analysis-row');
assert(text(hotspotRows[0]).includes('Unmapped fused kernel')&&text(hotspotRows[0]).includes('80.000 ms summed GPU'),'unmapped hotspot was hidden or incorrectly ranked');
assert(text(hotspotRows[0]).includes('p99 25.00 ms'),'kernel percentile hidden');
hotspotRows[0].children.find(child=>typeof child.onclick==='function').onclick();assert(needle==='_unmapped_largest','hotspot did not filter raw kernel name');
assert(text($('filters')).includes('ATen / compiled operation')&&text($('filters')).includes('Model/module'),'attribution lane filters missing');
assert(text($('compiler-status')).includes('1 captured FX nodes'),'FX graph count hidden');
assert(text($('compiler-nodes')).includes('model.projection'),'FX module hidden');
$('compiler-search').value='missing module';$('compiler-search').oninput();assert($('compiler-nodes').children.length===0,'FX source filtering failed');
$('compiler-search').value='compiler_model.py';$('compiler-search').oninput();assert($('compiler-nodes').children.length===1,'FX source match missing');
const modern=events.find(e=>e.name==='FP16 GEMM');assert(matchesSearch(modern,'model.blocks.0.projection')&&matchesSearch(modern,'compiler_model.py')&&matchesSearch(modern,'[8,16]'),'search lost source/shape fields');assert(!matchesSearch(modern,'nonexistent_source_2390'),'search produced a false match');inspect(modern);details=text($('details'));
modern.args.source_provenance={stack:[{file:'nested_origin.py'}]};modern.args.custom_metadata={launch:{hint:'special launch marker'}};
assert(matchesSearch(modern,'nested_origin.py')&&matchesSearch(modern,'special launch marker'),'search omitted nested recorded arguments');
assert(!matchesSearch(modern,'nonexistent_source_2390'),'search cache reused results for a different query');
for(const expected of ['model.blocks.0.projection','aten::mm','float16','[8,16]','model.py','recorded_correlation_id','exact','_ZN_raw_gemm','Kernel duration distribution','compiler_model.py:51','runtime call site not identified'])assert(details.includes(expected),'missing attribution detail '+expected);
assert(!details.includes('foreign correlation'),'operator ID crossed PID boundaries');
assert(!details.includes('Estimated GEMM FLOPs'),'invented GEMM estimate');
modern.args.confidence='graph_node_source';modern.args.operator.execution='graph_node_source';modern.args.operator.captured_in_cuda_graph=true;inspect(modern);
assert(text($('details')).includes('distinct from a direct CPU runtime invocation correlation'),'graph lineage appeared direct runtime correlation');
assert(text($('details')).includes('Operator was captured in a CUDA graph'),'graph-captured operator hidden');
modern.args.confidence='exact';delete modern.args.operator.execution;delete modern.args.operator.captured_in_cuda_graph;inspect(modern);
const fused={...modern,args:{...modern.args,operator:{...op,name:'inductor::triton_fused_add_0',module_path:null,module_type:null,execution:'compiled fused launch',kernel_argument_roles:'compiler launch arguments; input/output roles not inferred',estimated_tensor_bytes:512,tensor_bytes_kind:'logical_argument_footprint_estimate_not_memory_traffic',origin_nodes:[{role:'contributor',node:'grad_add',target:'aten.add',modules:{linear:'model.projection'},source_stack:'backward_model.py:71',seq_nr:12,source_module_invocation:{id:'source-module-3',module_path:'model.projection'}}]}}};inspect(fused);const fusedDetails=text($('details'));
for(const expected of ['Model / module → recorded operation','Observed launch tensor arguments','Input/output roles: unknown','Logical argument footprint: 512','Role: contributor','Forward creation sequence: 12','Forward creation module invocation:','source-module-3','backward_model.py:71','Model/module ownership unavailable'])assert(fusedDetails.includes(expected),'fused operation/source detail missing '+expected);
assert(!fusedDetails.includes('Logical input/output tensor bytes:'),'fused arguments were assigned input/output byte roles');
inspect(modern);

const moduleButton=$('details').children.find(child=>String(child.textContent||'').startsWith(op.module_path));assert(moduleButton,'module filter missing');moduleButton.onclick();assert(needle===op.module_path.toLowerCase(),'module filter failed');
inspect(events.find(e=>e.cat==='operator'));assert(text($('details')).includes('GPU kernels with the same recorded operator ID (1)'),'operator correlation failed');
inspect(events.find(e=>e.cat==='module'));assert(text($('details')).includes('GPU kernels with this recorded parent module ID (1)'),'module correlation failed');
assert(text($('details')).includes('Recorded child module invocations (1)'),'child module missing');
assert(text($('details')).includes('Recorded child CPU operators (1)'),'child operator missing');
inspect(events.find(e=>e.name==='reused module'));assert(text($('details')).includes('GPU kernels with this recorded parent module ID (0)'),'reused module path established false ownership');
for(const id of ['in','out','left','right','reset'])$(id).onclick();
$('search').oninput({target:{value:'gemm'}});

function key(key,extra={}){let prevented=false;document.onkeydown({key,target:{},preventDefault(){prevented=true;},...extra});return prevented;}
$('reset').onclick();const initialSpan=end-start;
assert(key('w')&&end-start<initialSpan,'W did not zoom in');
const narrow=end-start;key('s');assert(end-start>narrow,'S did not zoom out');
key('w');const beforePan=start;key('d');assert(start>beforePan,'D did not pan right');
key('a');assert(Math.abs(start-beforePan)<.000001,'A did not pan left');
inspect(events.find(e=>e.cat==='kernel'));key('f');assert(start<=selected.ts&&end>=selected.end&&end-start<initialSpan,'F did not fit event');
assert($('range').textContent.split(' – ')[0]!==$('range').textContent.split(' – ')[1].replace(' ms',''),'deep zoom range bounds became indistinguishable');
const selectedBefore=selected;key('.');assert(selected===selectedBefore,'single-event track crossed into another track');
const lane=lanes.find(l=>l.pid===selected.pid&&l.tid===selected.tid&&l.level===selected.level);
const neighbor={...selected,ts:selected.end+1,end:selected.end+3};lane.events.push(neighbor);
key('.');assert(selected===neighbor,'next slice failed');key(',');assert(selected===selectedBefore,'previous slice failed');
const heldStart=start,heldEnd=end;
assert(!key('w',{target:{closest:()=>({})}}),'input key intercepted');
assert(!key('w',{target:{isContentEditable:true}}),'editable key intercepted');
assert(!key('w',{ctrlKey:true})&&!key('w',{metaKey:true})&&!key('w',{altKey:true}),'browser shortcuts intercepted');
assert(!key('w',{isComposing:true}),'IME key intercepted');
assert(start===heldStart&&end===heldEnd,'typing changed viewport');
$('shortcuts').hidden=true;key('?');assert(!$('shortcuts').hidden,'help missing');
key('q');assert($('workspace').classList.values.has('details-hidden'),'Q did not hide details');
key('q',{repeat:true});assert($('workspace').classList.values.has('details-hidden'),'held Q toggled repeatedly');
key('q');assert(!$('workspace').classList.values.has('details-hidden'),'Q did not restore details');
key('Escape');assert(selected===null&&$('shortcuts').hidden,'Escape did not clear selection/help');
assert(stepButton.attributes['aria-pressed']==='false','Escape retained step context');
print('drilldown, SVG density, health, controls passed');
"""
    script = tmp_path / "viewer-test.js"
    script.write_text(
        helpers
        + "\nasync function testViewer(){\n"
        + harness
        + "\n"
        + body
        + "\n"
        + checks
        + "\n}\ntestViewer().catch(error=>{logError(error);imports.system.exit(1);});"
    )
    result = subprocess.run([engine, str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "controls passed" in result.stdout


def test_large_payload_interning_round_trips_in_javascript(tmp_path: Path) -> None:
    """Large repetitive captures stay portable without changing trace.json."""
    import base64
    import gzip
    import shutil
    import subprocess

    import pytest

    from trainxray.timeline import _HTML

    engine = shutil.which("gjs")
    if not engine:
        pytest.skip("gjs JavaScript runtime unavailable")
    metadata = {
        "stack": [
            f"frame {index} · model.py:42 " + "source code " * 30 for index in range(20)
        ],
        "literal_reference": {"r": 0},
        "literal_encoding": {
            "encoding": "timeline-intern-v1",
            "table": [],
            "root": {"r": 0},
        },
        "__proto__": {"polluted": True},
        "constructor": "source constructor",
        "types": [None, True, 1, 1.0, False, 0, "1", [], {}],
    }
    events = [
        {
            "ph": "X",
            "cat": "kernel",
            "name": "GEMM",
            "pid": 1,
            "tid": 2,
            "ts": index,
            "dur": 1,
            "args": {"compiler_provenance": metadata},
        }
        for index in range(1000)
    ]
    trace_text = json.dumps({"traceEvents": events})
    (tmp_path / "trace.json").write_text(trace_text)
    write_timeline(tmp_path)
    encoded = embedded_data(tmp_path / "timeline.html")
    assert encoded["encoding"] == "timeline-gzip-base64-v1"
    encoded = json.loads(gzip.decompress(base64.b64decode(encoded["data"])))
    assert encoded["encoding"] == "timeline-intern-v1"
    assert (tmp_path / "trace.json").read_text() == trace_text
    assert (tmp_path / "timeline.html").stat().st_size < len(trace_text) * 0.1
    source = _HTML.rsplit("<script>", 1)[1].split("</script>", 1)[0]
    hydrator = source.split("async function renderTimeline(){", 1)[0]
    checks = r"""
const restored=hydratePayload(encoded);
if(JSON.stringify(restored)!==JSON.stringify(expected))throw new Error('payload round trip changed data');
if(restored.traceEvents[0].args!==restored.traceEvents[999].args)throw new Error('repeated objects were not shared');
const metadata=restored.traceEvents[0].args.compiler_provenance;
if(Object.getPrototypeOf(metadata)!==null||metadata.__proto__.polluted!==true||({}).polluted!==undefined)throw new Error('prototype key corruption');
if(metadata.literal_reference.r!==0||metadata.types[1]!==true||metadata.types[2]!==1)throw new Error('literal marker or type collision');
loadPayload({encoding:'timeline-gzip-base64-v1',data:''}).then(()=>{throw new Error('unsupported browser accepted compressed data');}).catch(error=>{if(!error.message.includes('DecompressionStream')||!error.message.includes('trace.json')){logError(error);imports.system.exit(1);}print('interned payload passed');});
"""
    script = tmp_path / "intern-test.js"
    script.write_text(
        hydrator
        + "\nconst encoded="
        + json.dumps(encoded)
        + ";\nconst expected=JSON.parse("
        + json.dumps(json.dumps({"traceEvents": events, "summary": {}}))
        + ");\n"
        + checks
    )
    result = subprocess.run([engine, str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "interned payload passed" in result.stdout


def test_writer_expands_operator_references_without_changing_raw_trace(
    tmp_path: Path,
) -> None:
    import copy

    from trainxray.trace_format import compact_operator_references

    op = {
        "pid": 42,
        "id": 7,
        "name": "aten::mm",
        "stack": ["model.py:42"],
        "input_tensors": [{"shape": [8, 16]}],
        "output_tensors": [],
    }
    events = [
        {
            "ph": "X",
            "cat": "operator",
            "pid": 2000042,
            "tid": 1,
            "ts": 0,
            "dur": 5,
            "args": {**op, "clock_domain": "CUPTI"},
        },
        {
            "ph": "X",
            "cat": "kernel",
            "pid": 1,
            "tid": 2,
            "ts": 10,
            "dur": 1,
            "args": {"pid": 42, "operator": op, "stack": op["stack"]},
        },
    ]
    original = copy.deepcopy(events)
    compact_operator_references(events)
    raw = json.dumps({"traceEvents": events})
    (tmp_path / "trace.json").write_text(raw)
    write_timeline(tmp_path)
    assert (tmp_path / "trace.json").read_text() == raw
    assert embedded_data(tmp_path / "timeline.html")["traceEvents"] == original


def test_shared_source_dag_is_encoded_without_repeated_traversal():
    from trainxray.timeline import _encode_payload

    class SharedSource(dict):
        visits = 0

        def items(self):
            self.visits += 1
            return super().items()

    source = SharedSource(
        stack=[{"name": "forward", "filename": "model.py", "line": 20}]
    )
    encoded = _encode_payload({"events": [{"operator": source} for _ in range(1000)]})
    assert source.visits == 1
    assert encoded["encoding"] == "timeline-intern-v1"


def test_multi_flamegraph_straggler_and_perfetto_bridge_in_javascript(
    tmp_path: Path,
) -> None:
    """Exercise GPU/CPU/Host/Diff flamegraphs, straggler detection, and Perfetto JSON export."""
    import shutil
    import subprocess

    import pytest

    from trainxray.timeline import _HTML

    engine = shutil.which("gjs")
    if not engine:
        pytest.skip("gjs JavaScript runtime unavailable")
    source = _HTML.rsplit("<script>", 1)[1].split("</script>", 1)[0]
    helpers, body = source.split("async function renderTimeline(){", 1)
    body = body.rsplit("}\nrenderTimeline().catch", 1)[0]
    harness = r"""
const nodes=new Map();
const context=new Proxy({}, {get:(object,key)=>key in object?object[key]:(()=>{})});
function node(){return {classList:{values:new Set(),toggle(name,force){const next=force===undefined?!this.values.has(name):force;next?this.values.add(name):this.values.delete(name);},add(name){this.values.add(name);},remove(name){this.values.delete(name);},contains(name){return this.values.has(name);}},style:{},children:[],attributes:{},clientWidth:1000,clientHeight:420,scrollTop:0,
append(...items){this.children.push(...items);},replaceChildren(){this.children=[];this.textContent='';},
setAttribute(key,value){this.attributes[key]=value;},getAttribute(key){return this.attributes[key];},getContext(){return context;},
getBoundingClientRect(){return {left:0,top:0};},addEventListener(){},setPointerCapture(){}};}
function text(n){return (n.textContent||'')+' '+n.children.map(text).join(' ');}
function assert(v,msg){if(!v)throw new Error(msg);}
globalThis.document={getElementById(id){if(!nodes.has(id))nodes.set(id,node());return nodes.get(id);},createElement:node,createElementNS:node,createTextNode:value=>({...node(),textContent:value})};
const window={devicePixelRatio:1,innerWidth:1280,innerHeight:800};globalThis.ResizeObserver=class{observe(){}};
globalThis.requestAnimationFrame=cb=>cb();
const opQ={id:'op-q',name:'aten::mm',module_path:'model.layers.0.self_attn.q_proj',module_type:'Linear'};
const opMlp={id:'op-m',name:'inductor::triton_fused_silu_0',module_path:null,module_type:null,origin_nodes:[{modules:{m:'model.layers.0.mlp'}}]};
const raw=[
 {ph:'M',name:'process_name',pid:1,args:{name:'PID 42 aligned layers'}},
 {ph:'M',name:'process_name',pid:2,args:{name:'PID 42 GPU 0'}},
 {ph:'M',name:'process_name',pid:3,args:{name:'PID 42 CPU'}},
 // Step 0: compile outlier (10000 us)
 {ph:'X',cat:'gpu_step',name:'step 0',pid:1,tid:1,ts:0,dur:10000,args:{pid:42,kind:'step',step:0}},
 // Step 1, 2: steady ~100 us
 {ph:'X',cat:'gpu_step',name:'step 1',pid:1,tid:1,ts:11000,dur:100,args:{pid:42,kind:'step',step:1}},
 {ph:'X',cat:'gpu_phase',name:'forward_loss',pid:1,tid:2,ts:11000,dur:100,args:{pid:42,kind:'phase',step:1}},
 {ph:'X',cat:'runtime',name:'cudaLaunchKernel',pid:3,tid:9,ts:11005,dur:5,args:{pid:42,correlation:501}},
 {ph:'X',cat:'kernel',name:'gemm_s1',pid:2,tid:4,ts:11010,dur:40,args:{pid:42,device:0,stream:7,correlation:501,kernel_description:{display_name:'BF16 GEMM'},operator:opQ}},
 {ph:'X',cat:'gpu_step',name:'step 2',pid:1,tid:1,ts:12000,dur:100,args:{pid:42,kind:'step',step:2}},
 {ph:'X',cat:'gpu_phase',name:'forward_loss',pid:1,tid:2,ts:12000,dur:100,args:{pid:42,kind:'phase',step:2}},
 {ph:'X',cat:'kernel',name:'gemm_s2',pid:2,tid:4,ts:12010,dur:40,args:{pid:42,device:0,stream:7,kernel_description:{display_name:'BF16 GEMM'},operator:opQ}},
 // Step 3: straggler (450 us)
 {ph:'X',cat:'gpu_step',name:'step 3',pid:1,tid:1,ts:13000,dur:450,args:{pid:42,kind:'step',step:3}},
 {ph:'X',cat:'gpu_phase',name:'forward_loss',pid:1,tid:2,ts:13000,dur:450,args:{pid:42,kind:'phase',step:3}},
 {ph:'X',cat:'kernel',name:'gemm_s3',pid:2,tid:4,ts:13010,dur:120,args:{pid:42,device:0,stream:7,kernel_description:{display_name:'BF16 GEMM'},operator:opQ}},
 {ph:'X',cat:'kernel',name:'triton_s3',pid:2,tid:4,ts:13140,dur:80,args:{pid:42,device:0,stream:7,kernel_description:{display_name:'Triton Fused'},operator:opMlp}},
 // CPU stacks: one inside GPU busy (11020), one inside GPU idle gap (11080)
 {ph:'i',cat:'cpu_stack',name:'busy_leaf',pid:1,tid:5,ts:11020,args:{pid:42,os_thread_id:9,frames:[{name:'busy_leaf',filename:'train.py',line:50},{name:'main',filename:'run.py',line:1}]}},
 {ph:'i',cat:'cpu_stack',name:'idle_loader',pid:1,tid:5,ts:11080,args:{pid:42,os_thread_id:9,frames:[{name:'idle_loader',filename:'data.py',line:20},{name:'main',filename:'run.py',line:1}]}}
];
nodes.set('trace-data',{textContent:JSON.stringify({traceEvents:raw,summary:{capture_state:'complete'}})});
"""
    checks = r"""
assert(stepAnalytics.items.length===4,'expected 4 steps');
const s0=stepAnalytics.items.find(s=>s.identity===0);
const s3=stepAnalytics.items.find(s=>s.identity===3);
assert(s0.isCompileOutlier,'Step 0 should be detected as compile outlier');
assert(s3.isStraggler,'Step 3 should be detected as straggler');
assert(flameState.scopeMode==='steady','steady-state should auto-activate when Step 0 is compile outlier');

// GPU flamegraph hierarchy: Forward & loss -> model -> layers -> 0 -> self_attn -> q_proj [Linear] -> aten::mm -> BF16 GEMM
const gpuTree=buildGpuTree(activeScopeRanges());
assert(gpuTree.total===280,'GPU steady total expected 280 us, got '+gpuTree.total);
const fwd=gpuTree.children.get('Forward & loss');
assert(fwd&&fwd.children.has('model'),'GPU flamegraph missing Phase -> model hierarchy');
const qProj=fwd.children.get('model').children.get('layers').children.get('0').children.get('self_attn').children.get('q_proj [Linear]');
assert(qProj&&qProj.total===200,'q_proj GPU total expected 200 us');
const mlpFused=fwd.children.get('model').children.get('layers').children.get('0').children.get('mlp [fused]');
assert(mlpFused&&mlpFused.total===80,'fused origin_nodes module fallback failed');

// CPU flamegraph reverses py-spy frames (root -> leaf) and filters GPU idle gaps
const cpuAll=buildCpuTree(activeScopeRanges(),false);
assert(cpuAll.total===2,'expected 2 CPU samples');
const thr=cpuAll.children.get('Thread 9');
assert(thr&&thr.children.has('main (run.py:1)'),'CPU frames were not reversed to root-first');
const cpuGap=buildCpuTree(activeScopeRanges(),true);
assert(cpuGap.total===1,'GPU idle gap filter should keep only sample at 11080');
const gapRoot=cpuGap.children.get('Thread 9').children.get('main (run.py:1)');
assert(gapRoot.children.has('idle_loader (data.py:20)')&&!gapRoot.children.has('busy_leaf (train.py:50)'),'GPU gap filter kept busy sample');

// Diff flamegraph compares median Step 1 (40 us) vs straggler Step 3 (200 us)
flameState.panes.b.mode='diff';
flameState.panes.b.diffBase=stepAnalytics.items.find(s=>s.identity===1).key;
flameState.panes.b.diffTarget=s3.key;
renderFlamePane(flameState.panes.b);
assert(flameState.panes.b.tree.baseTotal===40&&flameState.panes.b.tree.targetTotal===200,'diff totals mismatch');
assert(flameState.panes.b.hits.length>0,'diff flamegraph rendered no hit boxes');

// Inspecting a flamegraph frame populates #details with path & metrics
inspectFlameNode(flameState.panes.a,qProj,['Forward & loss','model','layers','0','self_attn','q_proj [Linear]']);
assert(text($('details')).includes('GPU Flamegraph Frame')&&text($('details')).includes('200'),'flamegraph inspector missing');

// Scoped Perfetto JSON builder injects sort_index and CPU->GPU flow events
const buf=buildScopedPerfettoJsonBuffer(true);
const exported=JSON.parse(new TextDecoder().decode(new Uint8Array(buf))).traceEvents;
assert(exported.some(e=>e.ph==='M'&&e.name==='process_sort_index'),'missing process_sort_index');
assert(exported.some(e=>e.ph==='s'&&e.id==='cuda_42:501')&&exported.some(e=>e.ph==='f'&&e.id==='cuda_42:501'),'missing CPU->GPU flow arrows');

// View mode switching & Flamegraph keyboard navigation (WASD, F, 0/R, arrows, [, ], 1/2/3)
function fkey(key,extra={}){let prevented=false;document.onkeydown({key,target:{},preventDefault(){prevented=true;},...extra});return prevented;}
setViewMode('flamegraphs');
const paneA=flameState.panes.a;
assert(paneA.viewStart===0&&paneA.viewEnd===1,'initial flame viewport not [0,1]');
assert(fkey('w')&&paneA.viewEnd-paneA.viewStart<0.9,'W did not zoom flamegraph in');
const zoomedSpan=paneA.viewEnd-paneA.viewStart;
const beforeStart=paneA.viewStart;
assert(fkey('d')&&paneA.viewStart>beforeStart,'D did not pan flamegraph right');
assert(fkey('a')&&Math.abs(paneA.viewStart-beforeStart)<1e-6,'A did not pan flamegraph left');
assert(fkey('s')&&paneA.viewEnd-paneA.viewStart>zoomedSpan,'S did not zoom flamegraph out');
assert(fkey('0')&&paneA.viewStart===0&&paneA.viewEnd===1,'0 did not reset flamegraph viewport');

// Fit selected flamegraph frame (F) and navigate parent/child/sibling with arrows & ,/.
const layer0=fwd.children.get('model').children.get('layers').children.get('0');
inspectFlameNode(paneA,qProj,['Forward & loss','model','layers','0','self_attn','q_proj [Linear]']);
assert(fkey('f')&&paneA.viewEnd-paneA.viewStart<0.9,'F did not fit selected flamegraph frame');
assert(fkey('ArrowUp')&&paneA.selectedPathArr[paneA.selectedPathArr.length-1]==='self_attn','ArrowUp did not move to parent frame');
assert(fkey('.')&&paneA.selectedPathArr[paneA.selectedPathArr.length-1]==='mlp [fused]','. did not move to next sibling frame');
assert(fkey(',')&&paneA.selectedPathArr[paneA.selectedPathArr.length-1]==='self_attn',', did not move to previous sibling frame');
assert(fkey('ArrowDown')&&paneA.selectedPathArr[paneA.selectedPathArr.length-1]==='q_proj [Linear]','ArrowDown did not move to child frame');
assert(fkey(']')&&flameState.activePane==='b','] did not switch active pane to b');
assert(fkey('[')&&flameState.activePane==='a','[ did not switch active pane back to a');
assert(fkey('2')&&$('center-stage').attributes['data-view']==='split','2 did not switch to split view');
assert(fkey('3')&&$('center-stage').attributes['data-view']==='timeline','3 did not switch to timeline view');
assert(fkey('1')&&$('center-stage').attributes['data-view']==='flamegraphs','1 did not switch to flamegraphs view');
print('multi-flamegraph, straggler, diff, perfetto bridge passed');
"""
    script = tmp_path / "flamegraph-test.js"
    script.write_text(
        helpers
        + "\nasync function testFlame(){\n"
        + harness
        + "\n"
        + body
        + "\n"
        + checks
        + "\n}\ntestFlame().catch(error=>{logError(error);imports.system.exit(1);});"
    )
    result = subprocess.run([engine, str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "perfetto bridge passed" in result.stdout
