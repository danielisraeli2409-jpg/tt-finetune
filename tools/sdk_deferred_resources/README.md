# Deferred SDK resource construction

This is an isolated development change against the pinned SDK bundle
`82341c34ccb0da8276307b8d70271d9abbd2d29ff3ce45ffda1608854a8e9e8c`.
It is not imported or selected by ordinary training and is not part of a
qualified release.

The first patch separates an actual SDK `Buffer` description from storage
allocation. `create_deferred()` invokes the original descriptor validation and
retains `ALLOCATION_REQUESTED`. The unchanged address accessor rejects unbound
storage. `materialize()` uses the existing allocator and rejects repeated
materialization or allocation hooks that would manufacture address zero.
The storage changes add methods without changing Buffer/Tensor data-member or
enumeration layouts. The later descriptor-adapter staging changes its cache
payload layout; every reachable native adapter caller must be rebuilt together.
Deferred aliases, MeshBuffers, MeshTensors and TTNN tensors retain their actual
SDK metadata and ownership while their storage is unbound.

The lifecycle check uses the real SDK mock allocator. It describes live storage
larger than its capacity without reserving it, verifies safe retirement, then
materializes a small owner and verifies the original alias ownership and free
behavior. This does not establish complete factory construction, recording
fidelity, command requirements, training correctness, or physical fit.

## Reproduce the focused check

Use separate new directories for `sdk-work` and `build-work`. The original SDK,
runtime libraries, release wheelhouses and historical runs remain read-only.

```bash
python tools/sdk_deferred_resources/prepare_source.py \
  --sdk-source "$SDK_RUNTIME_ROOT/tt-metal" --output "$SDK_WORK"
python tools/sdk_deferred_resources/build_buffer_check.py \
  --sdk-source "$SDK_WORK" --runtime-root "$SDK_RUNTIME_ROOT" \
  --native-resources staged-public-source/tt_finetune/_resources/native_runtime \
  --output "$BUILD_WORK" --run
```

The build compiles the complete patched SDK translation units and links the
unchanged remaining runtime libraries. The missing private `tt_stl/enum.hpp`
comes from the exact upstream SDK commit; its source URL and SHA-256 are checked
from `private-headers/SOURCES.json` before compilation.

Add `--tensor-construction --check-source tensor_lifecycle.cpp` to verify the
complete Tensor/MeshBuffer changes. This check describes storage larger than
capacity, binds small tensors through the real allocator, checks stable object
identities and exact physical footprints, and compares ordinary allocations.
Borrowed per-device mirrors do not retain their physical mesh owner.

## Verified construction interfaces

`IResourceConstructionProcessor` opts into the existing per-thread GraphTracker
processor stack. Ordinary `Buffer::create` and TTNN tensor construction then
describe storage and report real object/owner/retirement events. It does not use
NO_DISPATCH, manufacture address zero or disable the cache. A weak, synchronized registry keeps lifetime/alias events attributed to their
original observer across scope exit, nested scopes and threads. It never owns
Buffers. The interface leaves the original processor vtable unchanged. Raw-address views and unimplemented
per-core construction reject explicitly. Physical materialization is forbidden
inside this collection scope.

The changed Metal resource declarations do not require RTTI in callers:
resource-observer discovery and the pending workload's checked device cast run
out of line in the RTTI-enabled SDK implementation.
`public_headers_no_rtti.cpp` checks these actual Metal public headers only; it
does not register an observer or establish runtime interoperability. It does
not cover the whole TTNN adapter include graph, whose existing HostBuffer
templates and graph-hook discovery require RTTI independently of this patch.
Every polymorphic processor traversed by resource discovery, including the
actual ResourceCollector bridge, must be built with SDK-compatible RTTI.
Moving the query out of the public header does not make observers derived in a
`-fno-rtti` translation unit safe for `dynamic_cast` discovery. The original
processor stack/accessor remains authoritative; no second TLS stack or observer
registration system is introduced.

`ProgramDescriptor::bind_buffers()` resolves only existing typed buffer slots.
`Program` construction and descriptor application validate those slots before
any kernel or dynamic-CB creation. Ordinary scalar words remain untouched.
The existing cache-binding resolver and alias-sensitive fallback are unchanged.
`descriptor_lifecycle.cpp` compares the real SDK unary factory before and after
binding. `construction_scope.cpp` records normal constructor lifetimes and
checks thread isolation, aliases, retained owners and duplicate retirement.

The isolated SDK patch also checks that a CB offset fits its backing allocation
before unsigned subtraction; the negative case exposed an existing underflow.
No ordinary valid CB contract or numerical implementation changed.

For repeat development builds, `--reuse-build PATH` verifies the compiler,
compilation flags, source, every compiler-recorded header (including system
headers), and object hash before reuse. Incompatible objects are recompiled.
Each fresh build/run has its own receipt and private generated output.

## Still required

- Complete selected-factory coverage for operation launch/cache construction.
- Deferred upload effects and legacy/derived-address bindings.
- Cache-owner and generation continuity across the full recording path.
- L1 selection and placement feedback using the existing SDK decisions.
- Complete binary/dispatch resources and the unchanged command encoder.
- Full control-program comparison against recorded allocation and command
  evidence before production activation.

## Compilation and ownership before placement

`PendingCompiledProgram::prepare()` invokes the original Program constructor
body, kernel compiler, static-CB packing and ELF/NoC metadata builder against
the frozen typed descriptor. Dynamic CBs retain their external ownership even
while their addresses are unbound. The opaque, move-only carrier cannot be
enqueued or expose its internal Program. `bind()` applies the original runtime
bindings and physical guards before returning an ordinary executable Program.
No numerical compilation is repeated at this boundary. The enclosing workload
still requires its original aggregate finalization. Global/Metal2 resources
remain explicitly unsupported here.

`ResourceCollector` consumes actual SDK construction, retirement, factory/cache
and upload callbacks, retaining weak Buffer identities and value-only pending
descriptors. It records the controller's supplied boundaries without inferring
frees. Its packed initialization snapshots use one cumulative explicit HOST
budget. A failed callback or interrupted scope invalidates the collected graph.
Its physical-contract comparisons reuse the same SDK helpers as pending binding,
including sharding, distribution, allocation direction and sub-devices.

`plan_collected_storage()` validates program/upload uses against those exact
live generations before invoking the existing interval planner. The result
certifies only the supplied storage domain. A production domain must account
for existing occupied intervals or be explicitly reserved; an abstract empty
range is not a reservation. Complete L1/command resources, selected-factory
coverage and the full training-body integration remain activation gates.

`pending_compiled_metadata.cpp`, `resource_collector_controls.cpp` and
`pending_operation_cache.cpp` exercise the actual compiler, static/dynamic CBs,
cross-thread retirement, cache-retained mapping and packed upload behavior.
They use SDK mock devices, not physical hardware or training. The graph-to-
planner checker archives its exact implementation alongside its evidence.

## Actual operation/cache staging

`PendingProgramDescriptor` snapshots the factory's existing descriptor as values
plus typed resource-generation references. It holds no original Tensor/Buffer
ownership or dangling original pointers. Binding callbacks lock live placed
owners, check generations, geometry and alias relationships, then invoke the
normal descriptor/Program/CB interfaces. Plain scalar words stay unchanged.

The real TTNN device-operation entry admits described inputs only during an
explicit resource phase. The same key, numerical validation, factory selector,
and program cache remain authoritative. A descriptor factory can retain its
pending descriptor and original WorkloadDescriptor owners in that cache without
exposing or enqueuing an unbound Program. Each existing cache coordinate now
retains one opaque `PendingCompiledProgram`, prepared by the original compiler.
Resource cache hits refresh its current generations and runtime values after
an exact check of compiler inputs, CBs, semaphores and runtime-argument schema.
The ordinary descriptor hash omits relevant fields and cannot authorize reuse.
Bound realization consumes this same Program and uses the existing physical
guards, alias-sensitive binding resolver and aggregate finalizer. Incompatible
refresh or partial materialization rejects the entire unpublished candidate.
Unsupported factory contracts
reject before construction. The historical NO_DISPATCH hook is not used.

`pending_operation_cache.cpp` checks this boundary using production unary and
reshape factories. Component tests are narrower than complete training-program
coverage; ordinary Fit still does not select the experimental SDK.
`pending_dropout_cache.cpp` checks seed changes through real cache hits and
verifies the original prepared Program ID and current declared scalar words.
It checks construction/binding contracts, not numerical dropout execution.
The combined collector callback records the matching typed descriptor and
compiled ELF/NoC/static-L1 metadata under one synchronized event.

Unimplemented deferred cases reject explicitly. Existing ordinary SDK paths
remain unselected by the production engine until all activation gates pass.

## TTMLIR tensor-address provenance

The separate `ttmlir-generic-bindings.patch` changes the pinned runtime argument
boundary, not mathematical lowering. Runtime tensor references now go through
the SDK's existing `RTArgList` and typed binding builders. Original scalar words
and variadic TensorAccessor expansion remain unchanged; actual compile-time
addresses still require placement. Cache refresh clears/rebuilds typed slots
through the same argument functions. The single source file matches the exact
upstream commit and the preserved original source byte for byte before patching.

`prepare_source.py --component ttmlir` applies this exact patch to a separate
copy; its source contract is independent of release activation. The focused
`build_ttmlir_binding_check.py` compiles complete original and changed translation
units side by side, compares actual words with placed tensors, and checks
description-only arguments with interleaved/padded and sharded geometries.
Missing private schema headers are produced by the original pinned FlatBuffers
compiler/options and original hash generator. Full runtime integration and
training resource completeness require separate qualification.

## Real dispatch metadata and serialization

`MeshWorkload::prepare_dispatch_metadata()` runs the original compiler/finalizer
under an explicit metadata scope. In ordinary mock mode the pinned SDK skips
kernel-text offsets and dispatch metadata even after compiling real kernels;
the explicit scope uses the existing ELF/NoC builders instead. Metadata is
published transactionally and its accessors expose read-only resource data.
The normal real-device finalization order is preserved.

`MeshWorkload::describe_binary_storage()` describes the original loader's actual
binary owner after metadata finalization, without allocation or upload. Sizing
and storage configuration are shared with `load_binaries()`. The unchanged write
and command-encoding stages materialize and consume that same owner; uploaded
storage cannot return to the construction stage. Ordinary loading remains the
default. This exposes one previously hidden SDK allocation class, not all cache
or initialization resources.

During actual descriptor-factory resource construction, the original cached
MeshWorkload also retains this binary root before its Program is bound. The
combined descriptor/compiled-program observer reports the live root identity;
the existing interval-planner bridge validates and charges its physical extent
once. Cache hits reuse it, ordinary loading materializes that same owner, and
cache eviction controls its retirement. The pending overload currently accepts
one original Program on a unit mesh; heterogeneous aggregation is not admitted.

The original HOST bypass writer now precedes mock transport short-circuits.
This retains actual assembled program commands instead of silently serializing
only an end marker. The numerical kernels and DeviceCommand encoder source are
unchanged. `dispatch_metadata.cpp` requires a nonempty real program-command
cache and more than the end marker, and saves binary bytes, trace bytes and
observed allocation events. `--check-argument=--ordinary` selects ordinary
construction for a paired HOST component differential.

`--worker-construction --check-source worker_resources.cpp` verifies propagation
through the actual SDK DeviceBoundThreadPool, including nested tasks and
exception cleanup. Uncaptured tasks retain ordinary allocation behavior.
`hybrid_materialization.cpp` compares original and deferred placement while a
real per-core allocation occupies L1, including recovery from a rejected
materialization. No new allocator is used.

## Production activation remains blocked

These are component proofs on the SDK mock, not complete-program resource
coverage or hardware acceptance. The overlay does not replace every compiled
SDK caller: old inline MeshBuffer address reads must be eliminated by rebuilding
all reachable callers before arbitrary factory coverage can be claimed.

Complete operation/cache construction, raw and derived-address bindings,
initialization/upload effects, complete cross-body resource ownership,
placement-dependent selection feedback and integration with the existing
interval planner remain open. NativeEngine.fit does not select this overlay.
The next acceptance gate is a complete existing compiled training control's
resource/command comparison; the single-operation differential is narrower.

`MeshTrace::storage_requirements()` exposes the original trace page, pool,
alignment and exact per-bank footprint without allocating storage. The existing
trace materialization uses that same sizing function. It consumes an already
encoded HOST descriptor; this alone does not solve pre-placement collection of
the entire numerical program. The component compares this contract with the
actual allocator and preserves the prior binary/command/allocation bytes.

## Existing interval planner bridge

`native_engine.deferred_resource_planning` translates actual SDK storage-root
descriptions and retirements into the original interval packer's input. It
preserves aliases and borrowed mirrors as identities, counts their physical
owner once, and never infers an earlier retirement. Allocator identities and
exact per-bank footprints are checked before planning. Unsupported pools,
sharded domains, unknown events and missing ownership information reject.
The existing independent segmented overlap verifier now also accepts a complete
trace with no failed terminal request; its existing failed-prefix contract stays
unchanged. No new placement algorithm or allocator is introduced.

After `construction_scope.cpp` emits its actual SDK evidence, run:

```bash
python -B -m tools.sdk_deferred_resources.check_resource_planning \
  --evidence "$SDK_CONSTRUCTION_CHECK" --output "$PLANNING_CHECK"
```

These are storage-domain component checks, not full-program fit/admission.
Ordinary Fit does not select this bridge. Complete operation/cache resources,
L1/CB placement feedback and command storage still need to be connected before
training admission can use it.

## Uniform initializer effects and reproducible toolchain

`PendingHostTensorUpload` snapshots already-packed HOST bytes after an explicit
budget check, preserves the original metadata transition, holds the destination
weakly and replays through the original transfer API after materialization.
Partial/nonuniform effects without a staged contract reject. Raw physical queue
transfers reject during resource collection, including before mock transport
short-circuits. The HOST snapshot budget must be connected to the engine's
existing reserve guard before production activation.

`--transfer-construction` builds the complete Tensor transfer and command-queue
units. It needs the complete pinned source/header closure; the SDK wheel's
source subset omits private Tracy headers. Reuse the pinned full native build
inputs, preserving all existing packaged sources and runtime assets. Do not
copy build-generated `runtime/sfpi` into a comparison runtime: the SDK prefers
it over the qualified system toolchain and can change real math instructions.

The critical checks observe `JitBuildEnv` directly and save the selected compiler,
build key and firmware root. Their receipts validate the declared reference
compiler SHA-256 and record its SFPI headers. Exact focused source, helper
headers, SDK patch and source contract are archived with each new build receipt.
These component proofs do not replace complete-program or hardware validation.

## Matmul scheduling and rebuilt SDK

The two changes in `matmul_program_config.{hpp,cpp}` in `deferred-buffer.patch`
restore the selector exported by the qualified `_ttnncpp.so`. The extra argument
defaults to false. Reference mode accepts interleaved inputs and uses the
original TTNN DRAM classification for blocking and reduction order. Both modes
read the real allocator's L1 limit. A reference request leaves the input and
output buffers in their requested memory.

Use the native Release build with `ENABLE_TRACY=OFF`, matching the installed
binary. A Tracy-enabled Blackhole HAL changes the profiler DRAM reservation by
4,800,000 bytes per bank even for this small control. The standalone hardware
test uses the installed Blackhole SFPI compiler and RISC-V objects as a single
hash-checked unit, while kernel sources and the rebuilt libraries come from the
candidate. The separate SDK-mock command controls use their pinned system SFPI
toolchain. Never pair one toolchain's startup objects with the other compiler.

From the development checkout, supply the pinned runtime bundle directory,
the fresh patch replay produced by `prepare_source.py`, and the directory of
the isolated native build with its assembled library manifest.

```bash
python -B tools/sdk_deferred_resources/verify_matmul_build.py \
    --bundle "$BUNDLE" --replay "$REPLAY" \
    --manifest "$NATIVE/logs/candidate-library-manifest.json"
python -B tools/sdk_deferred_resources/check_matmul_schedule.py \
    --build "$NATIVE/build" --bundle "$BUNDLE" \
    --manifest "$NATIVE/logs/candidate-library-manifest.json" \
    --output "$RESULTS" --physical
```

Omit `--physical` for SDK-mock selector checks only. The hardware driver
uses the existing Native lease, HOST reserve, health checks, supervision and
quarantine policy. Compare all output bytes, physical allocator statistics
and schedule fields before interpreting timings. Each sample covers 128
cached submissions and a queue drain. The reported time is per matmul.

### End-to-end TTMLIR and deferred matmul controls

Use the two argument-boundary receipts described in
`ttmlir-matmul-README.md` (original and no-overlay rebuilt SDKs). This execution
control calls the original runtime in one process and links the patched
operation object under its production namespace in another. Both call
the numerical library directly. The candidate uses the original TTMLIR runtime
for the other operations, layout handling, context and tensor pool.

```bash
python -B -m tools.sdk_deferred_resources.check_ttmlir_execution \
    --original "$ORIGINAL_CHECK/RESULT.json" --rebuilt "$REBUILT_CHECK/RESULT.json" \
    --output "$EXECUTION" --physical
```

The SDK-mock pass checks the operation handlers, typed tensor references,
output reuse and allocation footprints. Physical mode additionally compares
every output byte, verifies finite values and writes, checks the SFPI tuple
and requires clean device close. All inputs, biases and outputs live in L1.

`pending_matmul.cpp` runs real 1D and 2D descriptor factories with empty
storage, then materializes buffers and requires the original cache entries.
The patch defers only address slots already unconditionally replaced by
typed tensor references before descriptor publication. Legacy direct
setters still require bound addresses. The collector hex-encodes reflected
program keys at JSON export since those keys can contain arbitrary bytes.
Pass the resulting control directory to `check_collected_resources.py`
with `--matmul` alongside the normal and oversized SDK controls.

### Rechecking the selector with the planned L1 addresses

Build and run `pending_matmul.cpp` against the rebuilt SDK with its mock
allocator, first with no feedback input. In a fresh output directory run
the same executable again with `TT_FINETUNE_MATMUL_CONTROL_PLAN` pointing
to the first plan. This input is available only to the SDK-mock control.
The planner uses the original interval packer and overlap checks.

```bash
python -B -m tools.sdk_deferred_resources.check_matmul_feedback \
    --capture "$FIRST" --output "$PLACEMENT"
# Run the control again with TT_FINETUNE_MATMUL_CONTROL_PLAN=$PLACEMENT/PLAN.json
python -B -m tools.sdk_deferred_resources.check_matmul_feedback \
    --capture "$FIRST" --feedback "$REPEAT" --output "$VERIFICATION"
```

The input must describe an empty, contiguous, lockstep L1 pool and the
actual per-core static circular-buffer regions. The common high-water mark
is conservative. Failure to pack above it leaves feasibility unresolved.
Use the SDK's real allocator state override only on an empty mock, then
restore it before materialization. Compare all recorded resource events,
cache keys, owners, compiled metadata and lifetimes across passes, allowing
only relocation of process-local allocator pointers. This control establishes
selection stability for the tested descriptors. Complete command storage,
other pools, prior occupancy and full recording admission remain separate gates.
