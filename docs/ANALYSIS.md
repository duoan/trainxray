# Model, operator and kernel analysis

The profiler has three explicit collection levels. All implementation lives in
`src/trainxray/`; mathematical model code does not contain profiling instrumentation.

| Mode | Use | Execution |
| --- | --- | --- |
| `--layers` | Steps/phases, CUDA APIs, device activities, sampled Python stacks | Normal compiled training |
| `--operators` | Precise module/ATen/kernel attribution, tensor shapes and source frames | Eager diagnostic run; compilation explicitly disabled |
| `--provenance` | Compiled FX graph, fused kernel source origins, CUDA graph identities | Compiled diagnostic run; compiler caches disabled to retain this run's artifacts |

## Deep operator analysis

```bash
trainxray capture --operators --output trainxray_runs/my-operators -- \
  python train.py
```

Open the output `timeline.html`. Select a model/module invocation, then its recorded
child modules/operators and associated GPU kernels. These links use native PID,
external correlation IDs and module invocation IDs. A backward kernel can appear
outside its module's forward CPU range and still link to that invocation. Reusing
the same module path does not merge distinct invocations.

Kernel inspection shows:

- Readable family/precision name, original symbol and demangled C++ signature.
- Actual ATen operator and module invocation when supported by recorded evidence.
- Input/output tensor shapes, strides, dtypes and devices; Python source frames.
- Kernel grid/block dimensions, registers per thread, static/dynamic shared memory,
  stream/context, CUDA graph and graph-node identifiers.
- Kernel duration density and temporal distribution drift.
- Logical tensor-byte and dense GEMM FLOP estimates, when applicable.

The analysis panel ranks operators by attributed GPU interval-union duration.
CPU durations are inclusive and can overlap; GPU duration is unioned separately
per process/device. Estimated TFLOP/s is shown only for groups whose FLOP estimate
and kernel matching cover every invocation. Logical tensor bytes are not measured
DRAM traffic, bandwidth, cache traffic or allocated memory. Kernel resources do not
by themselves measure occupancy, SM utilization or prove a bandwidth/compute limit.

The symbol name `gemm_relu` is a name component, not proof that the model executed
a ReLU at that location. Real captures include this vendor kernel variant serving
plain `aten::mm` in attention projections. The UI qualifies symbol-derived metadata
and displays the recorded operator separately.

Module forward hooks and autograd-node ownership provide backward attribution.
Traversal stops at input graph boundaries, excludes pre-existing creation sequences,
uses the deepest recorded module owner and preserves conflicts as unknown. Hooks
and graph references are released after each completed training step. This uses
installed PyTorch autograd sequence APIs and is covered by reused-module, closure,
exception and real GPU tests. Unrelated Python threads do not inherit the dispatch
recorder; unavailable ownership remains visible.

This mode adds Python dispatch, metadata, source-stack and graph-hook overhead.
Its timing describes the instrumented eager run; it is not representative compiled
training throughput. The earlier low-overhead layered measurement does not apply.

## Compiled source analysis

```bash
trainxray capture --provenance --output trainxray_runs/my-compiled -- \
  python train.py
```

The normal compile mode options, including `reduce-overhead` CUDA graphs, are
preserved. A diagnostic backend retains FX node/module/shape/source metadata,
unique Triton symbols, generated forward/backward code and compiler source-node
mappings. The compiler graph explorer supports module/operator/source search.
Compiler artifacts are parsed as data and Python syntax; they are never imported
or executed by the offline exporter.

Exact generated-symbol matches expose all known fused origins. This is compiler
source metadata, not proof of a unique runtime operator invocation. Several source
operators can fuse into one kernel, and a generated kernel can be reused. A vendor
GEMM name alone cannot identify one particular FX extern call.

For generated `mm`/`bmm`/`addmm` and fused Triton launch calls, the compiled diagnostic also records the
actual generated caller file/line, shapes and an external ID. Opt-in CUPTI resource
callbacks associate graph nodes with that capture-time ID; explicit clone edges
preserve the source through instantiation and replay. These links are labeled
`graph_node_source`, separate from direct runtime correlations. They identify the
captured source prototype, not a fresh CPU operator invocation on every replay;
estimated TFLOP/s is suppressed for those groups.

Module ownership uses AOT-scoped provenance handles. An opt-in codegen observer
captures each exact IR origin and its compiler-provided `nn_module_stack` or
`fwd_nn_module_stack`, including backward creation sequence and reused invocation
keys. Post-to-pre mappings remain a fallback. Broad dependency comments cannot
establish ownership. Fused kernels preserve every contributing origin; shared
accumulations or kernels mixing modules do not inherit one contributor's owner.
Missing authoritative ownership stays unknown.

Fused launches are labeled `inductor::...` rather than invented ATen operators.
Their observed tensor arguments include output/in-place pointers; argument roles
are explicitly unknown and byte counts are logical argument footprints. The first
launch can include autotuning kernels, so CPU call count is not kernel execution
count. No estimated FLOPs are invented for a fused launch.

Generated flash-attention forward/backward calls are observed through proxies scoped only to AOT-generated modules; global `torch.ops` is unchanged. Their actual ATen schemas, tensor shapes and exact codegen origins are retained through CUDA graph replay.

Noncompiled data transfer, loss accumulation, gradient processing, optimizer and logging/evaluation
phases use a scoped host dispatch recorder. It is removed before entering compiled
forward/backward and at step exit, preserving CUDA graph execution. These records
share the native ID namespace/writer, have actual ATen names and phase labels, and
make no unsupported claim of model ownership for optimizer-wide operations.

Compiler caches are deliberately disabled for this diagnostic collection so the
artifacts correspond to the current run. Compilation/startup costs are expected;
use normal `--layers` collection for representative steady-state timing.

## Evidence, health and export

`operators-PID.jsonl` streams module and operator records. Each operator has a
separate external ID in the namespace starting at `2**40`. Native sidecars retain
correlations and clock calibration. `graphnodes-PID.jsonl` records graph source/clone evidence. `compiler-fx-PID.jsonl`, `compiler-PID.json`
and `compiler-artifacts/` retain compiled source evidence.

`summary.json` separates native health, CPU sampling health, operator coverage,
module coverage and compiler-origin coverage. A successful native trace does not
imply that every requested detail was collected. Missing requested analysis
metadata produces explicit health issues and CLI exit4; failed native capture
uses exit3, and workload failures retain their own exit code.

Old traces can gain readable symbols and the new UI when re-exported, but exact
module/operator attribution requires those records to have been collected:

```bash
trainxray export trainxray_runs/my-capture
```

The offline HTML interns repeated metadata, gzip-compresses the transport and
shares hydrated objects. A current browser with `DecompressionStream` support is
required for compressed captures; unsupported browsers show an explicit error and
a download link for the original trace. Full source metadata is retained once on CPU operator events in the Chrome trace;
GPU/API events carry exact PID/operator references and readable identity. The HTML
viewer resolves those references automatically. Programmatic consumers can call
`trainxray.trace_format.expand_operator_references(events)` to reconstruct complete
inline metadata. Native timing and launch fields remain unchanged. This avoids
multi-gigabyte source duplication. Shortcuts follow Perfetto; press `?`.

Validated real D8 artifacts are `results/profiling/operators-d8-backward/` (eager
forward/backward attribution) and `results/profiling/compiled-d8-analysis/`
(compiled graph source/provenance). The old `aligned-*` traces can display readable
symbols and the new UI, but do not retroactively gain unrecorded operator ownership.

A local Firefox/Marionette check verified gzip decompression, hydrated event lanes,
step selection and rendered detail panels on the compiled capture. Executed JS
tests also cover invocation-ID links, rank separation, hotkeys, interning marker
safety and unmapped-kernel hotspot visibility.

Diagnostic metadata failures do not replace model results or the model's original
exception. They appear in `compiled-operator-errors-PID.jsonl`,
`compiler-origin-errors-PID.jsonl` and final observer status. Export checks record
counts and flags truncated/missing metadata, separately from ordinary source
coverage gaps. Wrapper restoration is identity-based and forked children cannot
write the parent collector's status or acquire inherited recorder locks.

Final D8 compiled validation (6steps,batch2,sequence1024):17,531/17,588 GPU kernels
have recorded operation/source lineage (99.68%);57 remain explicitly unassigned.
Each steady-state training step has513/517 kernels assigned. Attention forward/
backward, fused launches, GEMM, optimizer and evaluation are included. These source
counts are not utilization or performance guarantees. The final compact Chrome
trace is approximately359MB instead of4.04GB; its standalone HTML is12.1MB.
