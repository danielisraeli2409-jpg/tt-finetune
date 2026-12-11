# Qwen native training qualification

## Current scope

The active objective is the Qwen2/Qwen2.5/Qwen3 native family, as specified in
the user attachment `34ef7b12-6ad2-456b-bcb5-97edd97e103e/pasted-text-1.txt`.
Finish repeated public training, numerical qualification, resume, PEFT
export/reload and matched synchronized performance for fitting representative
configurations before returning to other families. Historical broad coverage
documents remain evidence; they do not expand this objective automatically.

The required real demo remains Qwen3-1.7B rsLoRA R32/alpha32, all-linear,
4096 context ceiling with real chat examples executing in physical buckets.
Rank, sequence and target coverage must be reported explicitly. A passing
diagnostic does not constitute family or training acceptance.

## Latest verified state

The current execution family is the bounded **streamed resident** candidate,
not the older segmented diagnostics summarized in the historical section.
Recorded public correctness/workflow acceptances as of 2026-09-13:

| Checkpoint | Adapter / R / alpha | Actual training S | Evolving exactness | Resume | PEFT reload |
| --- | --- | --- | --- | --- | --- |
| Qwen3-1.7B | rsLoRA / 32 / 32 | 256, 288, 320 | 64 steps, 392 tensors/category | exact 32→64 | 20 further updates |
| Qwen3-0.6B | rsLoRA / 32 / 32 | 256, 288, 320 | 32 steps, 392 tensors/category | exact 16→32 | 20 further updates |
| Qwen3-0.6B | LoRA / 8 / 8 | 128 | 20 steps, 392 tensors/category | exact 10→20 | 20 further updates |
| Qwen3-0.6B | rsLoRA / 128 / 128 | 128 | 20 steps, 392 tensors/category | exact 10→20 | 20 further updates |
| Qwen3-0.6B | rsLoRA / 73 / 73 | 128 | 20 steps, 392 tensors/category | exact 10→20 | 20 further updates |
| Qwen2.5-0.5B | rsLoRA / 32 / 32 | 256, 288, 320 | 48 steps, 336 tensors/category | exact 24→48 | 20 further updates |
| Qwen2-0.5B | rsLoRA / 16 / 16 | 224, 256, 288, 320 | 64 steps, 336 tensors/category | exact 32→64 | 20 further updates |

These use B1, all-linear, BF16 and a 4096 context ceiling. Authorities are
`qwen_v517_public_model_order_exactness.json`,
`qwen_v516_public_workflow/WORKFLOW.report.json`, and
`qwen_v534_biased_matched_workflow/WORKFLOW.report.json`, plus
`qwen_v537_ordinary_r8_public_workflow/WORKFLOW.report.json` under `generated/`.
Each report records its own source/runtime contract; this table does not claim
every historical configuration has been rerun on every subsequent source edit.
The public path still explicitly selects `native_experimental` and the
qualified precision-candidate PJRT binary; defaults/bundled runtime are not
promoted. No clean synchronized performance acceptance is claimed from audits.

Full-model Qwen3-0.6B S512/S1024 have two-step exact smokes, not long-run public
acceptance. Qwen2 R16 completed internal `v538` and public `v539` qualification.
Current work is wider-rank qualification and matched performance comparisons,
followed by remaining target/accumulation/long-sequence coverage. The full
family is **not complete**. Latest owned suite: **887 passed**
(`generated/qwen_v564_owned_tests.log`, 14 existing warnings).

The independent `qwen_v540_r8_public_timing_accepted.json` accepts fixed-geometry
public latency for Qwen3-0.6B ordinary LoRA R8/alpha8 B1/S128, all-linear BF16:
4 warmups + 20 synchronized measured steps, median 480.803 ms, p10–p90
475.956–639.334 ms. The outer training interval including epoch/dataloader
setup is 480.999 ms median. All 2560 measured tokens are useful physical tokens;
aggregate throughput is 246.535 tokens/s. Tensor comparisons are disabled,
XLA compile-counter deltas are zero for all measured steps, and source/runtime
match the accepted public correctness authority `v537`. The Metal JIT counter
is not independently instrumented. Loading, tokenization, callbacks and final
export are excluded. This is not a safe-baseline speedup or family acceptance.

## Historical segmented-path evidence (not the current streamed acceptance)

As of v341/v342 (2026-09-12), Qwen2.5-0.5B rsLoRA R32/alpha32, all-linear,
B1/S128 completes **20 fully bit-exact native evolving steps**, repeated
after integration, against the uninstrumented safe reference. Every step
matches loss plus all 336
raw gradients, clipped gradients, parameters, first moments and second
moments. The former step-20 raw-gradient mismatch is resolved by the explicit
compiled final-normalization derivative schedule. Fixed causes so far
include compiled RMSNorm derivative rounding, AdamW bias-correction constant
folding and the step-11 compiled clipping reduction; evidence appears below.
The run still explicitly selects the diagnostic compiled-backward and
projection schedules. This is a 20-step numerical acceptance for this
configuration, not default public-path promotion, broad Qwen geometry
qualification or Qwen3 real-demo completion. Checkpoint/resume now reproduces
steps 11–20 exactly, including serialized state. Standard PEFT export/reload
preserves the initial adapter exactly and completes three finite native
continuation steps. Ordinary LoRA R32/alpha32 also passes 20 evolving exact
steps against its independent safe reference (`v345`/`v346`).
Rank-16 rsLoRA also passes 20 steps after selecting the compiled primal SiLU
contract independently of rank, and repeats on finalized source (`v358/v359`).
Rank-8 rsLoRA passes 20 evolving steps after correcting the grouped QKV
bitwise parameter unpacker (`v364`); its candidate admission remains explicit.
Irregular rank-13 rsLoRA also passes 20 evolving exact steps (`v366/v367`)
without another numerical or packing change.
No new performance claim is made. Latest completed owned suite: **618 passed**
(`generated/qwen_v475_owned_tests.log`, 14 existing warnings). The current
Qwen3 evolving-training clipping investigation is recorded below; the old
Qwen2/2.5 results are not Qwen3 public-path acceptance.

### Historical segmented evidence matrix

All completed rows use B1/S128 and all-linear targets. They still explicitly
select the compiled segmented numerical schedule; no default promotion is
implied. The two completed checkpoints have the same hardware geometry.

| Checkpoint | Adapter | R/alpha | Evolving exactness | Resume | PEFT reload |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-0.5B | rsLoRA | 32/32 | 20 steps, repeated | exact 10→20 | exact load + 3 finite updates |
| Qwen2.5-0.5B | LoRA | 32/32 | 20 steps | not rerun | not rerun |
| Qwen2-0.5B | rsLoRA | 32/32 | 20 steps | not run | not run |
| Qwen2.5-0.5B | rsLoRA | 16/16 | 20 steps, repeated | pending | pending |
| Qwen2.5-0.5B | rsLoRA | 8/8 | 20 steps; explicit rank-reuse candidate | pending | pending |
| Qwen2.5-0.5B | rsLoRA | 13/13 | 20 steps; explicit rank-reuse candidate | pending | pending |
| Qwen3 real chat demo | rsLoRA | 32/32 | not accepted | pending | pending |

Other ranks, physical chat buckets and restored bounded S4096 full-model
execution remain open. Isolated or historical component qualification is not
substituted for those gates.

## Segmented backward investigation — 2026-09-11

- Persistent input layout staging removed the observed forward admission
  stall. Device-data leaf rebinding alone did not force tiled device storage.
  Page-copy staging now batches at most four independent tensors per graph;
  the previous per-tensor run (`v120`) exceeded its 300-second diagnostic
  budget before completing materialization. This is initialization work.
- `v121-hidden-fence-batched` completed all six forward partitions, the
  hidden-copy-only backward diagnostic in all six partitions, and gradient
  merge with actual device-to-host completion fences. It exited through
  the expected diagnostic marker. This establishes chain liveness with MLP
  omitted, not backward mathematical correctness.
- `v122-mlp-direct` omitted the preceding hidden copy, but still failed to
  complete the first backward host fence. A host stack showed
  `PjRtComputationClient::TransferFromDevice` waiting. Thus the hidden copy
  is not required to reproduce the MLP stall. The worker was terminated.
- Source audit found that `stream_full_mlp_down_product_recompute` wrote
  final H to compile-argument slot 8. The captured Qwen source reader waits
  on semantic `cb_recompute_h` at slot 46 (physical CB31). No producer was
  publishing H to that FIFO. The rewrite now obtains the H destination from
  the reader's semantic declaration. Product scratch remains separate.
- The earlier hypothesis that final H reservation exhausted product scratch
  was not established: captured slot 8 has seven pages. The speculative
  pop-before-reserve change was withdrawn in favor of repairing the proven
  producer/consumer mismatch.
- Regression coverage applies the actual rewrite to both captured Qwen and
  Smol source bundles and checks physical H FIFO agreement. The focused
  suite passed 62 tests. This does not replace numerical/silicon acceptance.
- `v123-mlp-h-fifo` completed normal hidden copy plus MLP in all six
  partitions and gradient merge, with both arena and dX host fences returning.
  The worker exited with status zero at the expected diagnostic marker.
  This proves liveness of the corrected H handoff; evolving correctness is
  still pending.
- The host rebooted before the next continuation (uptime around two minutes
  at 17:31). `v124-full-backward` has no surviving completion evidence: its
  metrics say `running`, no worker exists, and its `/tmp` log was lost.
  It is unqualified. `v125-full-backward` repeats that check with a durable
  log under `generated/` and a 300-second worker timeout.

The original v121–v123 logs were inspected in the tool session but lost from
`/tmp` at reboot. This document preserves the observed markers; fresh durable
silicon evidence remains required for acceptance. New runs use
`generated/qwen_v125.log`. No full Qwen acceptance or performance result is
claimed by this entry.

### Follow-up isolation with durable logs

| Run | Backward work included per partition | Completion evidence |
| --- | --- | --- |
| v125 | All four layers | First partition host fence did not return; host stack waited in device transfer. Terminated. |
| v126 | Only the top complete layer | Same device-transfer wait. Inter-layer reuse is not necessary to reproduce it. Terminated. |
| v127 | Top MLP plus post-RMS backward | All six partition arena/dX fences and gradient merge returned; diagnostic exit 0. |
| v128 | Above plus attention program | First partition host fence did not return; host stack waited in device transfer. Terminated. |
| v129 | Through attention input handoff, omitting attention compute | All six partition arena/dX fences and gradient merge returned; diagnostic exit 0. |

The next boundary is inside the attention program. `v130-attention-trace`
uses existing developer DPRINT probes for V/K/Q phase boundaries on logical
core (0,0). Logs are `generated/qwen_v125.log` through
`generated/qwen_v130.log`. Final composed sources are preserved in the
corresponding `generated/qwen_v*_composed_dump` directories where enabled.
No numerical kernels have been changed by these prefix diagnostics.

### Physical CB descriptors lost during composition — repaired

`v131-v-writer-trace` showed all 50 projection cores reach the V compute
completion marker and write V gradients, but some writers never observed
the completion word. The composed projection descriptor table contained
only physical CB0..24, although compute and writer source explicitly use
`CircularBuffer(25)`, `(28)` and `(29)` for phase completion. Those seven
extra projection descriptors had been appended after the attention island.

`prune_trailing_unused_cb_configs` inferred liveness only from compile-time
argument slots and deleted that appended suffix. It now conservatively keeps
the complete descriptor layout when literal physical CB references occur;
physical core-local IDs are not serialized table indices. This also preserves
raw-address scratch neighbours. No arithmetic or reduction order changed.
The layer owner version was incremented to invalidate the old composed ABI.

- Focused host regressions: **67 passed** including five physical-ID tests;
  ordinary dead-suffix pruning still passes its existing regression.
- `v132-cb-preserved`: diagnostic attention-stage run exited **0**, all six
  partition arena/dX host fences and gradient merge returned. DPRINT shows
  reader/compute/writer Q completion. The emitted manifest confirms all
  projection CB0..31 are present. Logs: `generated/qwen_v132.log`; descriptor
  evidence: `generated/qwen_v132_layer_dump/`.
- This is attention-stage liveness evidence, not evolving exactness or a
  performance result. `v133-full-backward-cb-preserved` removes the stage
  restriction and DPRINT, retaining real completion fences and diagnostic
  exit before the optimizer. Its durable log is `generated/qwen_v133.log`.
- `v133-full-backward-cb-preserved` also exited **0**, with all six full
  reverse partitions and gradient merge completing their host fences. The
  attention-stage restriction and DPRINT were absent. This closes this
  full-backward liveness reproduction, not numerical acceptance.
- `v134-evolving` starts the public trainer for three audited evolving steps,
  with optimizer materialization enabled and no diagnostic early exit.
  Completion/numerical evidence is pending; log: `generated/qwen_v134.log`.
- `v134` failed because the audit expected `clipped_gradient_output` on the
  segmented engine. A read-only property now forwards to the global update
  engine's current output; it does not cache the preceding step's tensor.
- `v135` completed step 1 (loss 11.921875) and saved a checkpoint, then failed
  at the next AdamW input boundary: a wrapper ID was absent from XLAData's
  returned ID table. XLA's installed Dynamo bridge documents that XLAData
  records its first wrapper's tensor ID; aliases can have different IDs.
  The boundary now also resolves by `_unique_id_for_ir_and_data`, the same
  identity API used by XLA's deduper, with shape/dtype checks. Unrelated
  tensors remain rejected. Tests cover both alias and non-alias cases.
- `v136-evolving` retries three public audited steps with those two interface
  repairs. This remains a correctness investigation, not a timing authority.
- `v136` still failed at the second update. `v137-leaf-trace` located the
  missing ID precisely at AdamW input slot 6: the just-written ping-pong DPS
  destination. Its IR was already a device-data root, but the authoritative
  updated state had a different wrapper ID. The attempted identity fallback
  did not resolve it and was withdrawn (the returned data wrappers and live
  XLA IR have different identity-key forms on this stack).
- The repair now keeps one authoritative wrapper: after synchronizing an
  AdamW result, rebind both optimizer state and the just-written ping-pong
  destination to that result. The unused destination and toggle are unchanged.
  Tests exercise both alternating destination indices. `v138-pingpong-rebind`
  is the fresh three-step public audit retry; no acceptance is claimed yet.
- `v138` completed all three public steps and checkpoint/PEFT export, but
  **failed numerical qualification**: loss stayed 11.921875, the raw gradient
  audit was non-finite, and final trainable finiteness identified 25 non-finite
  tensors (75 across logical parameters/m/v). Its helper report's `accepted`
  label only checked completion/executor selection and must **not** be treated
  as mathematical acceptance. Durable authoritative data is
  `generated/native-coverage-qwen25-small-rslora-r32-segmented-v138-pingpong-rebind/training_metrics.json`.
  Current focused regressions: **133 passed**. Full-family qualification and
  performance remain unaccepted. `v139-safe-reference` is a separate fresh
  public generic run with matched R32/alpha32/rsLoRA/S128/data/seed/optimizer,
  for first-divergence analysis rather than accepting the native result.
- The public qualification helper now explicitly rejects non-finite or
  missing audited gradient/parameter/optimizer state, and labels its scope
  as execution plus finiteness, not reference equality. The historical
  `v138` report is preserved unchanged. Focused suite including this gate:
  **138 passed**. No performance benchmark has been accepted or started.
- At `v139` step 1 the safe loss was 7.53125 versus native 11.921875, but
  initial aggregate parameter digests and host batch identity strings also
  differ between their metrics. Do **not** call that a matched first-forward
  divergence yet: first reconcile hashing/order conventions and the actual
  initial tensors/batch. `v139` was still live at that observation. Next
  numerical work must establish identical inputs and state before selecting
  an arithmetic kernel to change.

### Native custom-call cache identity — 2026-09-11

- `v139` safe public reference completed three finite evolving steps with
  losses 7.53125, 3.234375, 0.83984375. It is diagnostic reference evidence,
  not the final 20-step acceptance authority.
- `v140` proved small BF16/FP32 page copies and device-leaf rebinding exact.
- `v141` checked native initial device parameters against the original host
  packed tensors: 234 mismatches, starting around the first 8 MiB chunk.
  Importantly, the **host packed digest exactly matched the safe initial
  digest** (`21e3bd13...`), so logical initialization was not the discrepancy.
- `v142/v143` reproduced corrupted chunked readback using synthetic data,
  while a direct whole-tensor read remained bit-exact. Same-shaped chunks
  incorrectly returned page-zero data. Distinct destination seeds (`v144`)
  did not fix it and that speculative change was withdrawn.
- `v145` isolated three native calls with source offsets 0/1/2 and identical
  operand/output geometry. Their HLO had different `kernel_id/version_tag`
  attributes, but all had the same XLA graph hash and returned offset 0.
  The upstream XLA CustomCall constructor likewise seeds its hash only with
  `call_target`, not frontend attributes or backend configuration:
  https://github.com/pytorch/xla/blob/master/torch_xla/csrc/ops/custom_call.cpp
- Mirroring semantics into backend_config (`v146`) also did not alter the
  graph hash. That experiment was withdrawn. The owned compatibility layer
  now inserts a named exact identity computation on the first native operand;
  its name includes the complete semantic attributes/configuration. The
  native custom-call target and original lowering attributes are unchanged.
  This is a correctness repair, not a kernel or training-math optimization.
- `v147` proved three distinct graph hashes and the correct pages on silicon.
  `v148` proved bounded readback exact across multiple same-shaped chunks for
  BF16 and FP32, including 270336x32 tensors. No mismatches remained.
  Durable logs are `generated/qwen_v140_staging.log` through the named
  `generated/qwen_v148_readback_identity.log` reproductions.
- Focused owned regressions: **142 passed**. `v149-semantic-cache` now retries
  the public three-step native audit. Earlier corrupt chunked audit/export
  artifacts must not be used as evidence of actual device NaNs or valid
  checkpoints. True evolving numerical correctness remains to be established.
- `v149` now passes exact host-versus-device initial parameter audit, but
  still fails actual evolving finiteness: all 24 V-projection B tensors are
  non-finite and loss remains 11.921875. Thus the readback bug did not explain
  the entire training failure. Earlier readback-derived NaN locations were
  unreliable; the corrected readback confirms a genuine numerical problem.
- `v150-forward-probe` captured the real normalized input IDs/labels and
  embedding, first-segment checkpoint arena, and final hidden state. Device
  embedding is bit-exact to its host gather and finite. The final hidden is
  non-finite; first-layer checkpoint Q/K/V values already have pathological
  magnitudes around 1e37. `v151-forward-norm` enables the existing input-RMS
  checkpoint to locate whether corruption starts before the first projection.
  Capture paths: workspace-cache `generated/qwen_v150_forward.pt` and release
  `generated/qwen_v151_forward_norm.pt`. These diagnostic exits are intentional,
  not completed training or acceptance.
- `v151` captured its diagnostic buffer, but its advertised input-RMS offset
  overlaps the later residual region in the composed layout. That end-of-block
  snapshot cannot identify first-RMS correctness. `v152-prefix-norm` instead
  uses the existing `TT_FINETUNE_DEBUG_ATTENTION_FORWARD_PREFIX=rmsnorm` path,
  which publishes the input norm into the query checkpoint before omitting
  attention work. No numerical kernel was rewritten to obtain this probe.
- `v152` prefix probe initially failed a publication rewrite because the
  deliberately omitted residual writer was still expected by the fused
  publication diagnostic. `v154` disables that publication fusion only for
  the prefix probe and captures successfully. The first RMSNorm output is
  finite, range [-2.078125, 1.953125]; its input embedding is exact. This
  narrows the pathological values to after RMSNorm (QKV inputs/handoff or
  attention), not the embedding transfer. No full-training claim follows.
- `v153` re-ran source offsets 0/1/2 twice: each offset retained its same
  deterministic graph hash and exact output across reuse, while all three
  hashes differed. Identity naming now uses serialized shape metadata, never
  Python object addresses. Focused regressions remain **142 passed**.
- `v155-external-prefix` uses the existing grouped-prefix isolation switch
  and a forward capture to distinguish the grouped QKV input path from the
  downstream attention owner. It is diagnostic only, not a promoted fallback.
- `v155` captured successfully but did not change the pathological Q/K/V
  checkpoint values. It does not justify changing the production prefix.
- `v156-segment-inputs` compared **all six partitions' complete frozen tensors
  and initial packed optimizer states** to their host packed originals using
  corrected bounded readback: all 12 checks were bit-exact. Embedding transfer
  was also already exact. Durable full runtime log:
  `generated/qwen_v156_runtime.log`; forward snapshot:
  `generated/qwen_v156_staged_forward.pt`. No numerical kernel has been changed.
  Next: inspect first QKV projection/normalization handoff within the composed
  forward owner, using these proven initial inputs. Initial parameter upload
  and the readback cache bug are no longer hypotheses for that remaining error.

### Streamed projection CB-front addressing — 2026-09-11

- `v157` hit a diagnostic artifact-dump filename-length failure; it is not a
  production compile failure or acceptance result. `v158` captured the forward
  and emitted program descriptors without that optional dump mechanism.
- Inspection of the emitted first QKV program identified an actual addressing
  defect in the shared frozen-linear/LoRA compute template. When
  `cache_input_rows=false`, the consumer pops every K block, yet its matmul
  source tile index also included `block * block_tiles`. Thus it walked beyond
  the current FIFO front. Both LoRA H and frozen-base reductions were affected.
  Reader and compute phase sizes themselves agreed and were not changed.
- The common `input_tile_from_cb_front` helper now selects local `inner` for
  streamed inputs, retaining the full row/block offset only for cached rows.
  All four reduction sites use it. Reduction ordering, arithmetic, spill and
  BF16 pack boundaries are unchanged. Native operation versions were advanced.
- `tests/test_projection_streamed_cb_addressing.py` compiles and executes the
  actual C++ helper on the host across streamed/cached rows and block sizes
  1/2/4, including repeated phases. Focused regression suite: **143 passed**.
- `v159` real public forward capture on Qwen2.5-0.5B rsLoRA R32/B1/S128
  confirms the consequence on silicon: previously pathological Q/K/V and H
  values are now finite, first-layer H maxima are 0.182/0.309/0.287, MLP gate/up
  are finite, and the final 24-layer hidden state is finite (max abs 72.5).
  This is a diagnostic root-cause confirmation, **not** reference exactness or
  evolving-training acceptance. Artifacts: `generated/qwen_v159_forward.pt`,
  `generated/qwen_v159_sources/`, `generated/qwen_v159.log`.
- `v160-cb-front-evolving` tests three real public evolving steps with audit,
  using the same geometry and fresh state, without the forward-stop diagnostic.
- `v160` completed execution but **failed** finiteness: losses
  7.511881351470947, 11.921875, 11.921875 and non-finite raw gradients. It
  cannot qualify evolving training. Fixing the forward memory read removed
  one root cause but did not establish backward correctness.
- Canonical batch comparison resolves the earlier hash discrepancy: input IDs
  and embedding tensors are identical; safe labels have shape [1,127] and
  equal native labels[:,1:] exactly. Native labels include the prepended
  ignored position. Hashing these different representations is not evidence
  of different examples. The first RMSNorm snapshot (`v154`) is bit-identical
  to the safe boundary, not just numerically close.
- `v161` captured a fresh safe forward including actual projection inputs and
  frozen weights/biases. All shared boundaries reproduce the older safe
  snapshot exactly. `diagnose_captured_projection_forward.py` tests native
  reduction/bias schedules with those real inputs, outside a training claim.
  `v162` used an incorrect diagnostic one-row bias ABI; discard its comparisons.
  `v163` corrects the bias to the production 32-row broadcast ABI.
- `v163` (V) and `v164` (Q) reproduce the safe projection **bit-exactly** with
  two K tiles per phase and the existing FP32 bias-before-BF16 contract. The
  current one-tile owner differs; changing bias rounding alone does not fix it.
  This requires a generic reference-schedule selection repair, not a name-based
  override. The phase change is currently diagnostic-only through
  `TT_FINETUNE_DEBUG_ATTENTION_BASE_K_PHASE`; production default remains 1.
- `v165` runs that diagnostic phase through the actual full forward owner.
  First-layer V, post-attention RMSNorm, MLP gate, MLP up and layer output are
  all bit-identical to `v161`, and final hidden remains finite. Thus the
  isolated projection result carries through a complete real first layer.
  This still does not prove all-layer/evolving equivalence.
- `v166` backward capture reached a diagnostic attribute error because the
  segmented wrapper does not expose a final-input-gradient field. `v167`
  captures the actual gradient returned by backward instead. No backward math
  was changed. Its purpose is to inspect raw gradients before clipping/AdamW.
- `v167` completed that capture. The loss-edge/top gradient is finite
  (max abs 0.0155029296875), while the returned input gradient and multiple
  raw adapter gradients are non-finite **before** clipping/AdamW. The last
  layer's MLP gradients are finite, but all four attention B-gradient outputs
  are non-finite; corruption then propagates through lower layers. One further
  invariant needs inspection: last-layer down-projection A gradient is
  nonzero despite zero initial B (other last-layer A gradients are zero).
  This may indicate an output mapping/publication problem and is not yet a
  proved mathematical-kernel defect. Loss is 7.54541015625, so full-stack/loss
  equivalence remains unproved despite the exact first-layer boundaries.
  Artifact: `generated/qwen_v167_backward.pt`. The next localization boundary
  is the last layer's MLP-output/normalization/attention-backward handoff and
  gradient destination mapping, not optimizer arithmetic.
- Focused suite re-run after diagnostic changes: **143 passed**. No performance
  benchmark or 20-step native acceptance was claimed. All diagnostic jobs above
  are terminal; their intentional capture exceptions do not mean a live compile.

### Backward buffer ownership and operand collision — 2026-09-11

- `v168` dumped the real backward program after packed retargeting. Gradient
  destination offsets agree with the arena plan; that alone does not establish
  that the producing CB contains the intended gradient.
- The down-H recompute used CB8 as compute-consumed product scratch, then
  reused it as reader-consumed dH output. Compute had advanced its local FIFO
  pointer through 152 products; the reader had not. Shared counters cannot
  update another RISC's local FIFO pointer. Product scratch now uses CB11,
  whose consumers remain compute-side in both phases. Arithmetic is unchanged.
  Regression checks exercise the actual source-bundle transformation and
  require distinct physical CBs plus sufficient BF16 capacity.
- `v169` confirms the consequence on silicon: last-layer down-A gradient is
  exactly zero again. Attention gradients still fail; this is not full backward
  acceptance. `v170` isolates the last-layer MLP: incoming and returned dX are
  finite, with returned max abs 0.01165771484375. `v171` becomes invalid in the
  subsequent post-normalization backward boundary.
- Inspection found an independent tensor-ABI collision. The split layer's
  optional eighth private pre-RMS copy occupies ID46. The outer wrapper also
  hard-coded ID46 for packed frozen parameters, overwriting its mapping. The
  emitted copy's destination was indeed the packed-frozen external operand15.
  `_backward_packed_operand_ids` now allocates the packed pair after all private
  operands, in every production/diagnostic retarget branch. Eight private
  operands yield IDs47/48; seven still yield46/47. No model-name routing.
- `v172` emitted copy operands are now `[83,90]` (private destination), instead
  of `[83,15]` (frozen buffer). The last layer's attention gradients become
  finite but remain enormous (~1e31), and 151/336 full-stack gradient tensors
  are still non-finite. Thus a remaining normalization/backward issue exists.
  Focused regressions with operand-allocation coverage: **151 passed**.
- `v173` exposed a diagnostic-only declared-program-count mismatch in truncated
  prefix captures; the count included a discarded pre-RMS copy. `v174` corrects
  that metadata and proves MLP dX remains bit-identical after all four prefix
  programs. Prefix work is not clobbering that input. `v175` captures the private
  rstd to check the other normalization inputs before changing arithmetic.
- Version identities now include the allocated packed IDs. The goal remains
  evolving full-model correctness, not isolated finiteness; no new performance
  or family acceptance is claimed by these diagnostic results.
- `v175` rstd export is **not usable evidence**: its diagnostic copy attempted
  an FP32-to-BF16 view and lowering correctly rejected it. No rstd snapshot was
  produced. `v176` instead captures the BF16 post-attention residual successfully:
  it is finite (max abs138). Thus both the residual and the preserved MLP dX
  inputs to normalization are finite.
- `v177` replays those exact captured inputs with the actual last-layer gamma
  through the native rstd producer and compact RMSNorm backward in isolation.
  Both are finite (rstd max0.32421875, dX max0.013427734375). This is not a
  matched numerical acceptance; it distinguishes the arithmetic primitive from
  its composed handoffs. `v178` uses the existing private-DRAM diagnostic on
  the post-backward boundary to separate L1 placement from other composition
  effects. It is not a proposed production fallback or an accepted native win.
- `v178` completed: the private-DRAM diagnostic output is finite but has max
  abs73.5 and does **not** match the isolated dX (max abs0.013427734375).
  Moving storage therefore does not establish correctness. The remaining
  composed post-backward input/output mapping, dtype and L1 visibility need
  reconciliation; retain the normal path and do not promote the DRAM probe.
  All runs through `v178` are terminal. Focused suite remains **151 passed**.

### Named TensorAccessor base after CB pruning — 2026-09-11

- `v179` repairs the direct post-RMS diagnostic itself: optional pre-RMS copy
  adds a physical program, so the capture must retain it and redirect the
  following normalization writer, not the copy. The direct output is finite
  but wrong (max0.2109375 versus isolated0.013427734375). All incoming top
  gradients in v170/v174/v176/v178/v179 are identical.
- `v180` is a rejected diagnostic compile: the temporary probe still attempted
  an FP32-to-BF16 view. `v181` fixes that probe and snapshots raw FP32 rstd bytes
  via NoC into paired BF16 byte-container pages, without a numerical cast.
  Decode tile faces before reinterpreting FP32. One statistic tile per token
  block matches the isolated v177 rstd **bit-for-bit** for every token.
  `v182` repeats after the input-norm prefix; the captured statistic remains
  bit-identical. Unwritten snapshot pages are not numerical outputs.
- Root cause: `prune_trailing_unused_cb_configs` removes unused descriptor20
  from the 21-entry RMS backward table, but its rebasing helper only recognized
  numeric accessor bases. The native reader/writer spelled that base as
  `total_cbs` (constexpr21), so they interpreted tensor metadata one entry past
  the actual 20-entry table. The isolated kernel never undergoes this pruning.
- The generic rebaser now resolves named literal constexpr bases and emits the
  correct numeric base after pruning. Unknown symbolic bases retain the full
  descriptor table. Serialized composition cache schema is bumped to exclude
  old malformed artifacts. No reductions, rounding, or arithmetic changed.
- `v183` silicon confirms the root-cause repair: the direct composed backward
  output is **bit-identical** to isolated v177 (max0.013427734375, maxdiff0).
  Emitted descriptor count20 and all reader accessor bases20 agree. Focused
  regressions: **160 passed**. This is a boundary qualification, not evolving
  full-model or family acceptance.
- `v184` checks all raw full-stack gradients with the corrected composition,
  before clipping or AdamW. No performance measurement is being claimed.
- `v184` completed: **336/336 raw gradient tensors and final input gradient
  are finite**. The previous v172 had151 non-finite gradient tensors. Loss
  remains7.54541015625 (not the safe7.53125), so numerical equivalence is still
  outstanding. `v185` runs three evolving steps with normal clipping/AdamW
  and audit, without an intentional diagnostic stop.
- `v185` completed with exit0. The execution/finiteness-only report is
  `generated/native-coverage-qwen25-small-rslora-r32-v185-evolving-rebased/`:
  `PUBLIC_RESIDENT_BRIDGE.report.json` and `training_metrics.json` contain
  three evolving audit records. Final336 trainable tensors and1008 logical
  optimizer-state tensors are finite. Losses are7.54541015625,
  4.102132320404053,2.2309978008270264. Checkpoint and PEFT adapter files were
  produced; reload/resume equality has not been qualified on this corrected
  path. The report's `accepted` status is explicitly limited to execution and
  finiteness; do not cite it as reference equality. All jobs through v185 are
  terminal, and no timed-performance qualification was run.

### Complete decoder equality and public loss contract — 2026-09-11

- `v186` captures all24 safe decoder-layer outputs; logits remain bit-identical
  to the previous v161 safe capture. `v187` captures both parity arenas in all
  six native partitions. `compare_resident_forward_layers.py` decodes each
  layer using its allocation stride and parity: **24/24 complete layer outputs
  are bit-identical**, including all padded rows. The phase2 forward reduction
  setting remains diagnostic-only and needs generic production selection.
- `v188` replays the final native normalization/head from that identical hidden
  output. Its logits are also bit-identical to the safe capture. The loss
  discrepancy was a contract mismatch: the public worker's BF16-logit CE gives
  7.53125, while the internal HF-style FP32-upcast CE gives7.54541015625.
  Their top gradients differ by up to0.00018310546875. Changing only the
  displayed loss dtype would therefore not repair training.
- `CausalLMDeviceEdges.loss_and_top_gradient` now explicitly distinguishes the
  existing `hf_float32` default from `public_logits`. `ResidentTrainingOps`
  requests `public_logits`, preserving BF16 logits and the public S-1 loss
  reduction geometry. Internal HF-contract callers retain their previous
  default. CPU tests verify both losses and actual autograd derivatives.
- `v189` executes three evolving public native steps with the corrected loss:
  7.53125,4.125,2.21875. First-step loss hash now matches v139 safe exactly.
  After removing only the known `_orig_mod.` wrapper prefix from safe audit
  keys,168/336 first-step raw gradients/parameters/moments match (the initial
  zero A-gradient paths); B-gradient paths do not. Later steps differ. This
  is **not evolving exactness acceptance**. `v190` captures fresh safe MLP
  gradients to locate the first remaining backward discrepancy.
- `v190` fresh safe one-step execution completes and captures actual MLP
  gradients. `v191` captures the corrected public native backward. Its top
  gradient matches the v188 public-contract replay exactly, and336/336 raw
  gradients are finite. Last-layer down-B shows a large error concentrated in
  output-feature blocks0..3 (the four H-recompute cores); blocks4..27 have
  smaller differences. Up/gate B gradients are close but not exact.
- Root cause: down-H recomputation borrowed CB6 for sigmoid outputs. On this
  geometry it advances the28-page FIFO through152 tiles, leaving its pointer
  at page12. The following dH phase reserves/packs an entire28-page row from
  that pointer, overrunning adjacent buffers. An empty FIFO is not necessarily
  aligned for a subsequent whole-row indexed pack.
- The streamer now selects the existing dedicated BF16 sigmoid FIFO by its
  semantic declaration in the captured recompute program (not model identity).
  It does not borrow the later full-row dH buffer. `v192` confirms on silicon
  that down-B's large error is removed: maxdiff1.429931640625 becomes
  0.0062255859375; max magnitude now equals the safe0.30078125. Remaining
  differences still require exact numerical-boundary analysis. No approximate
  acceptance or performance claim is made. The source-bundle regression checks
  both captured ABIs; dedicated scratch capacities need not be identical.
- Focused suite after the fix:165 tests. `v193` repeats three public evolving
  steps with this corrected FIFO lifecycle.
- `v193` completes with exit0; losses7.53125,4.09375,1.8515625. All336 final
  trainable tensors and1008 logical optimizer-state tensors are finite.
  This retains evolving liveness but does not meet reference equality.
  All diagnostic/qualification processes through v193 are terminal.

### Unchanged-reference backward investigation — 2026-09-11

- `v194` captures the last MLP's inputs, parameters and output gradients with
  diagnostic hooks. The captured down-projection output gradient matches the
  native public top gradient exactly. However, adding these hooks changes all
  72 MLP B-gradient tensors compared with the unhooked reference. This capture
  is useful for local tests, **not a replacement acceptance oracle**.
- `v195` verifies that the native down-H matmul matches the local reference H
  bit-for-bit. Native dB using that reference H also matches local autograd and
  the hooked reference exactly, but differs from the unhooked full-model dB.
  The mismatch is therefore not established as a defect in that isolated
  matmul. Surrounding graph execution/rematerialization remains under audit.
- `v196` saves the actual unhooked StableHLO execution graphs. Its raw gradient
  hashes repeat the original reference exactly. The backward graph includes
  recomputed forward operations, FP32 sigmoid intermediates and explicit BF16
  boundaries. This graph is authoritative for the reference's operations;
  StableHLO alone does not establish the compiler's final fused operations.
- `v197` tests separating final normalization backward from the loss/head.
  The resulting top gradient is unchanged, ruling out that boundary alone.
- `v198` explicitly retains FP32 sigmoid while recomputing the captured MLP
  product. This changes the product (maxdiff0.125) but does **not** recover the
  unhooked dB (maxdiff0.00634765625). Native H remains exact. Do not change
  production SiLU precision on the basis of this rejected simple hypothesis.
- `v199` captures executed TTNN operations from the unhooked safe backward,
  without publishing extra tensor outputs. Its result must be checked against
  the unhooked raw gradient hashes before using it for numerical diagnosis.
- `v199` completed and its entire first-step safe evolving audit is identical
  to v190. However, the Python TTNN capture recorded only10 nodes, principally
  deallocation, not the executed backward. It is **not** an operation profile.
- `v200` extracts TTIR/TTNN text from the existing v190 serialized XLA cache,
  without deserializing or executing an executable. The actual forward has
  24 BF16 `ttnn.silu` operations; the backward has no fused SiLU and instead
  has24 FP32 `ttnn.sigmoid` operations followed by FP32 multiply and BF16
  typecast. These are in the rematerialized forward prefixes, not merely in
  the local activation derivative. The final backward normalization consumes
  the recomputed final hidden state. Therefore saved original-forward values
  and rematerialized backward values cannot be assumed identical.
  Extracted evidence: `generated/qwen_v200_reference_{forward,backward}.ttnn.mlir`.
  The whole-model numerical consequence is being tested before implementing
  any production activation/checkpoint change.
- `v201` shadow-graph diagnostic stopped safely before backward because its
  activation recognizer handled torch SiLU but not Transformers SiLUActivation.
  The recognizer now accepts both explicit SiLU dialects (never model names),
  rejects other activations, and restores original modules even on failure.
  `v202` repeats the diagnostic: original logits supply the public loss while
  a separate FP32-sigmoid shadow graph supplies backward recomputation.
  This is diagnostic-only and cannot qualify a native training path.
- `v202` completed: original logits remain exact, but the FP32 shadow logits
  differ (max12.625); only72/144 MLP gradients match, so this is not a fix.
  Extracting its lowered backward explains why it is not the intended replay:
  the retained sigmoid values become saved inputs, allowing the recomputed
  prefix to fuse back into24 BF16 SiLU operations. Do not infer numerical
  equivalence from the Python expression alone.
- `v203` reuses the existing native activation-backward kernel as a product
  probe (`dUp = up * silu(gate)`). It differs from explicit FP32 reference at
  83,638/622,592 elements. `v204` changes math approximation mode alone and
  produces the same mismatch. That hypothesis is ruled out.
- `v205` separates the SiLU result from the last multiply. `v206` enables
  full-FP32 unpack for private FP32 CBs, matching TTNN's FLOAT32 unary
  `preserve_fp32_precision` contract. **SiLU becomes bit-exact**; the remaining
  4,806 product differences are reproduced only by native BF16 multiplication,
  not by framework multiplication of the now-identical native SiLU.
- `v207` also reuses the reviewed BF16 destination-register multiply helpers
  from the resident down-forward implementation. **The entire622,592-element
  product is now bit-exact**, as is SiLU. This establishes two distinct causes:
  default unpack loses FP32 precision, and using FP32 destination behavior at
  an explicitly BF16 multiplication boundary changes results. The switches
  remain opt-in; the original path's numerical behavior is not changed.
  It does not yet qualify dGate or the composed full backward.
- `v208` uses that exact native activation as an opaque boundary in a shadow
  replay, preventing the compiler from refolding it into BF16 fused SiLU.
  Original public logits still provide the loss gradient. This remains a
  one-step diagnostic against v190, not native family acceptance.
- `v208` completed with exit0. All original logits match; the shadow logits
  are **bit-identical to v202's explicit FP32 shadow forward** across the full
  model. Thus the corrected native activation reproduces that FP32 forward
  contract, not just the isolated product. However, only168/336 gradients and
  parameters match v190 (72/144 MLP gradients). Last-layer down/up/gate B
  maximum differences are0.00439453125/0.017578125/0.013671875. No acceptance.
- The v208 diagnostic hit Dynamo's recompile limit while tracing the temporary
  custom autograd activation. Its cached backward has40 softmax operations,
  versus24 in the untouched reference, so this shadow is not yet a matched
  whole-graph replay. The next diagnostic must preserve the compiler boundary
  while keeping the exact FP32 activation opaque, and compare the actual
  lowered prefix/normalization inputs before attributing remaining errors to
  other native kernels. Head-backward matmul in both lowerings already has
  HiFi4, FP32 destination and packer-L1 accumulation enabled.
- All silicon workers through v208 are terminal. Focused regressions including
  diagnostic restoration/autograd and the BF16 shared-input lifecycle guards:
  **173 passed**. The new activation switches remain opt-in; dGate, composed
  native backward, evolving20-step exactness and broad family coverage remain
  unqualified. No performance benchmarks or release actions were performed.

### Exact backward-recomputation diagnostic

- `v209` confirmed that `allow_in_graph` alone did not remove the diagnostic
  graph breaks. `v211` uses an opaque `torch.library.custom_op` instead; the
  shadow backward now has the reference's 24 attention softmax operations.
  The last-layer gate B gradient retained one differing element, while its
  down/up B gradients became exact.
- `v210` exposed a separate implementation constraint: full-FP32 unpack feeds
  destination registers, so FPU add/sub helpers cannot consume those inputs.
  Replacing only those opt-in helpers with SFPU add/sub makes `v212` dGate and
  dUp bit-identical to the explicit reference (622,592 elements each).
- `v213` uses the corrected native activation and derivative inside the
  diagnostic shadow recomputation. The untouched original forward supplies
  the public loss. All 336 raw gradients, clipped gradients, parameters,
  first moments and second moments match the original `v190` reference.
- `v214` repeats this for three evolving steps. Against the original `v139`
  three-step reference, all five sets of 336 tensors match at **every step**,
  with exact losses **7.53125, 3.234375, 0.83984375**. Evidence is in
  `generated/native-coverage-qwen25-small-rslora-r32-v214-shadow-evolving/`.
  These are correctness runs; their timing includes compilation/auditing and
  must not be presented as performance.
- This establishes the mismatched recomputation contract as a real cause,
  not a speculative activation change. It is still a **diagnostic hybrid**,
  not accepted native family coverage. Next integrate the explicit FP32
  sigmoid/product and derivative into the resident owners, preserve the
  original forward for loss, and regenerate backward checkpoints under the
  proven contract. Working-set additions must remain sequence-independent.
  Safe defaults remain unchanged pending full native qualification.

### Resident recomputation integration

- `v215` stopped during TTL lowering: a captured Boolean in a conditional CB
  probe was not accepted as an integer predicate. `v216` uses an integer
  specialization and completes the resident SwiGLU/down projection, with
  bit-identical final output and saved rank-space H. Three FP32 depth-two
  scratch buffers add exactly 24,576 bytes/core, independent of sequence.
- `v217` repeats the resident program three times with deterministic nonzero
  LoRA B. All output/H comparisons remain bit-identical. These are isolated
  correctness checks, not evolving optimizer or performance acceptance.
- The full backward program has a tight physical CB-ID budget. `v219`
  therefore qualifies the equivalent explicit FP32 sigmoid/multiply in two
  destination-register tiles, followed by the same explicit BF16 cast and
  reviewed BF16 multiply. It needs **no additional CBs**, and also passes all
  three nonzero-LoRA repetitions. `v218` was a TTL inactive-probe scope error;
  aliases now resolve the inactive names without allocating unused CBs.
- Added an explicit checkpoint-recomputation method to the existing resident
  and segmented engines. It uses a distinct semantic/cache identity but the
  same packed parameter/state handles and alternating checkpoint storage.
  Partial replay failures invalidate the pending backward generation. It is
  not enabled in ordinary training. The causal loss edge can separately
  consume original forward logits and recomputed hidden state for backward;
  its compatibility default is unchanged.
- `v220` runs the original native forward and the corrected native replay
  across **all 24 layers/six partitions**. Original final hidden is identical
  to the earlier v187 capture. Replay logits are byte-identical to the
  **first-step v213** hybrid replay (also v202), not v214's overwritten
  third-step capture. Evidence:
  `generated/qwen_v220_native_recomputed_forward.pt`. The worker intentionally
  exits after its forward diagnostic capture; it does not train or qualify
  backward. No performance claim is made from this run.
- Remaining integration must account for the actual source-bundle consumer:
  `ResidentStackEngine` uses the split layer owner, which imports the captured
  MLP program through `build_tt_lang_resident_layer_backward_pair`. Its
  captured activation derivative is still the older BF16 arithmetic; editing
  the standalone modern `build_tt_lang_full_mlp_backward` alone does not
  update it. The next change must explicitly apply the proven FP32 derivative
  contract and recomputed product to the actual composed child, preserving
  its raw/scaled gradient banks and reader/writer lifecycle. Do not treat
  modern standalone-kernel tests as proof that this captured child changed.
- Focused regressions, including replay lifecycle, semantic mode rejection,
  fixed scratch budgeting and original-loss/recomputed-backward separation:
  **189 passed**. All silicon workers through v220 are terminal. No full
  native evolving-exactness gate, broad family gate, performance benchmark,
  release action or safe-default switch was performed.

### Captured backward integration and unhooked-reference audit

- The opt-in compiled-backward contract now patches the actual captured MLP
  child used by the split resident layer owner, rather than only its modern
  standalone counterpart. It preserves banked raw/scaled gradient outputs,
  reader/writer phase order and tensor-accessor offsets. Seven private buffers
  become FP32 and four private FP32 buffers are added on the activation cores.
  The observed v222 plan has 61 serialized CB entries, with CB storage of
  647,168 bytes on activation cores and 477,184 bytes on matmul cores. These
  numbers are CB storage, not total L1 usage including runtime/code.
- `v221` failed compilation because a retained scalar helper needed its
  explicit header. After adding that header, `v222` completed native forward,
  backward and update with finite state and the exact first loss 7.53125.
  However, only 168/336 tensors in each gradient/parameter/moment set match
  the original reference. These are the initially zero A-side gradients;
  this run is **not** an exactness acceptance.
- `v223` intentionally captures the native top/raw-gradient boundary and exits.
  `v224` captures the diagnostic shadow's final-normalizer input and gradient.
  The hidden and top gradient match the native captures, but the hooked
  shadow itself now only matches 168/336 reference tensors. In contrast,
  unhooked v214 matched all 336 sets on all three steps. Therefore this hook
  changes the compiler's numerical contract and cannot supply the reference
  oracle. Do not interpret matching hooked/native boundaries as proof that
  the native top gradient equals the unmodified reference.
- Actual lowered IR exposes a candidate difference: the unmodified compiled
  normalizer derivative uses tensor-exponent `pow(x, one_tensor)`; the local
  native edge uses scalar-exponent `pow(x, 1.0)`. `v225` runs both on the real
  recomputed FP32 hidden state: scalar power equals the input, while tensor
  power differs in 50,364 elements, maximum 0.00002288818359375, all finite.
  This proves the operation-level difference, not that it explains the full
  training discrepancy. A diagnostic replay preserves the captured 2D/3D
  normalization arithmetic and explicitly tests this contract next. All
  numerical switches remain opt-in; no default, release or performance
  acceptance has changed.

### First attention replay boundary differs before the MLP

- `v226` explicitly replays the captured 2D/3D normalizer derivative with
  tensor-exponent power. `v227` additionally materializes the original full
  logits before loss. `v229` uses the reference's existing FX/export compiler
  for the replayed normalization/head. All complete with exact first loss and
  finite state, but none restores raw-gradient equality. The last-layer MLP
  B-gradient hashes are unchanged from v222. These hypotheses do not explain
  the current decoder mismatch and remain diagnostic-only.
- `v228` replaces the backward hook by a retained-gradient request. It still
  changes reference gradient results to 168/336 and the exported graph does
  not publish the retained top gradient. Do not use this as an oracle either.
  The recorded hidden state equals the native replay hidden, but neither is
  proven to equal the **unhooked backward's** rematerialized hidden.
- A new inspection of the unmodified v200 lowered backward finds an earlier
  arithmetic difference: its rematerialized SDPA scales FP32 Q and K by
  sqrt(scale) **before** QK matmul. Original forward uses raw FP32 QK followed
  by scale. For D64 the pre-scaler is 0.353553385; the original post-scaler is
  0.125. The current native replay changed the activation contract but kept
  original-forward attention ordering. Mathematically equivalent scaling is
  not a bit-exact substitute across the device matmul input/accumulation path.
- `v230` initially decoded attention pages as token-major. Its mismatch to
  the native checkpoint invalidates that comparison. `v231` fixes the
  diagnostic to the existing head-major checkpoint ABI; captured V and head
  output also independently match the first-layer safe forward values.
- On identical first-layer native Q/K/V operands, `v231`'s post-scaled
  calculation matches **all 11,648 useful BF16 head-output elements** in the
  native checkpoint. The reference's pre-scaled calculation differs in
  **7,852/11,648**, maximum **0.008544921875**. This establishes a missing
  attention replay contract before the first MLP, not an accepted full-model
  fix. Artifact: `generated/qwen_v231_attention_scaling.pt`.
- Next integrate that exact pre-scaled input/rounding schedule into the
  existing bounded attention replay and audit the corresponding dQ/dK scale
  placement. Keep original forward unchanged for loss. Do not add per-S
  owners, full-sequence CB storage, or infer full native exactness merely
  from the earlier replay-logit equality with an instrumented shadow.
- The complete focused suite for this investigation passes **201 tests**,
  including three head-major checkpoint geometry tests. All silicon probes
  through v231 are terminal. No 20-step native exactness,
  full-suite acceptance, performance benchmark or default switch is claimed.

### Attention replay integration and last-layer MLP boundary

- `v232` implements the opt-in Q/K pre-scaling schedule with in-place FP32
  scaler children before GQA expansion and QK matmul. All raw-score FP32 bits
  match the explicit device reference on three repetitions. Original forward
  remains unchanged; recomputation bypasses the old post-matmul scaler.
  The added scalers have fixed-depth CBs and no new sequence-sized tensors.
  This does **not** make the legacy QK prefix bounded: its existing full Q/K
  and score representations still need reconciliation with the streamed
  long-sequence engine before long-sequence acceptance.
- `v233` integrates attention replay alongside activation replay. One native
  step completes with loss 7.53125 and finite state. Raw-gradient equality
  rises to 171/336, specifically adding all three last-layer MLP B gradients.
  Clipped gradients, parameters and moments remain 168/336 exact. Most of
  these matching tensors are initially zero A-side tensors; this is not a
  completion percentage or evolving-training acceptance.
- `v234` captures the actual last-layer native MLP dX after silicon completion;
  `v235` captures the corrected replay checkpoints. Both diagnostics terminate
  deliberately after capture, rather than pretending to finish training.
  `v236` independently replays the first-step MLP derivative from those same
  gate/up activations, top gradient and frozen weights. All **114,688/114,688
  BF16 dX elements** match bit-for-bit. The diagnostic explicitly rejects
  nonzero B weights: omitting LoRA dX is valid here only because this is the
  initial step. It is not a substitute for evolving-step qualification.
- New regression coverage checks replay remains opt-in, invalid scaling fails
  before runtime initialization, serialized scale/expand/matmul order and
  in-place scaling identity, and removal of the redundant post-scale. The
  focused six-file suite passes **35 tests**. Full-suite acceptance remains
  outstanding. Next compare post-attention normalization using this now
  exact local MLP gradient, without instrumenting the reference graph.

### Post-attention residual checkpoint conflict and statistic contract

- `v237` captures the last-layer post-normalization output. `v238` compares
  it with an explicit device derivative using the now-qualified local MLP
  dX: 10,751/114,688 elements differ, maximum 0.010498046875. Scalar versus
  tensor exponent does not change this result. `v239` shows the isolated
  native normalization differs from reference in only 396 elements, while
  integrated-versus-isolated still differs in 10,751. This points first to
  incorrect operands/lifetimes, not a need to rewrite the derivative kernel.
- `v240` captures the residual actually consumed after the backward prefix.
  It differs from the saved forward post-attention residual in 114,537
  elements. The saved parity arena confirms that page zero equals the full
  layer output bit-for-bit: compact forward publishes the full output there,
  but backward's old prefix interprets page zero as O-projection output and
  adds the layer input. Those checkpoint meanings are incompatible.
- The opt-in compiled-backward path now reads the explicit saved
  `post_attention_residual` region. It retains both existing prefix epochs,
  private tensor IDs and L1 lifetime boundaries, with no extra intermediate
  tensor or changed numerical kernel. Source offset and outer parity-layer
  offset compose additively. Regression tests cover both offsets, preservation
  of the original child, private IDs and default-off behavior.
- `v241` completes a full step after the checkpoint fix. 165 raw-gradient
  hashes change, but exact counts remain 171/336 raw and 168/336 for clipped
  gradients/parameters/moments. This is not full-model acceptance.
- `v242` confirms the integrated post-normalization output now equals the
  isolated native output across all 114,688 elements. The remaining 396
  differences are numerical rather than that checkpoint conflict.
- `v243` tests the already-existing `backward_rstd_expanded_fp32` statistic
  contract instead of the forward statistic contract. With the same captured
  operands, the isolated native derivative now matches the explicit reference
  **114,688/114,688 bit-for-bit**. The candidate is wired to this existing
  statistic primitive for backward only; no new normalization kernel is added.
  `v244` full-step requalification completes with exact loss and finite state.
  Raw-gradient equality is now **172/336**, adding last-layer O-projection B
  to the three exact last-layer MLP B tensors. Clipped gradients, parameters
  and both moments remain 168/336. The remaining attention-path discrepancy
  still propagates into earlier layers and the global clipping coefficient.
- The broader focused suite passed **212 tests** before the checkpoint fix;
  the subsequent checkpoint/scaling/capture subset passed **23 tests**.
  After both fixes the full focused 28-file suite passes **219 tests**. This
  is not the full owned-suite or Qwen-family acceptance claim.
- Next boundary: O-projection dHead and the SDPA derivative. The unmodified
  reference backward IR uses **FP32 probability and FP32 dHead** for dV,
  then BF16 conversion before GQA reduction. The current embedded native
  output-attention builder explicitly substitutes `@BF16@ = 1`; its dV
  branch first narrows probability to BF16. Its dQ/dK path also applies one
  post-softmax dS scale, while the reference differentiates pre-scaled Q/K.
  These are concrete contract differences to audit against captured operands,
  not grounds for approximating or broadly rewriting the proven streamed
  engine. Reuse its existing FP32/block-streamed support where applicable.
- All probes through `v244` are terminal. No performance run, default switch,
  20-step native acceptance or broader Qwen coverage is claimed.

### FP32 dV boundary and grouped-rank checkpoint root cause

- `v245` proves the existing FP32 dV primitive matches all 114,688 FP32
  reference elements; the BF16-probability control does not. `v246/v247`
  retain FP32 probability with BF16 vectors but direct BF16 matmul packing
  still differs in 683 elements. `v248/v250` reuse the existing FP32 spill
  and explicit BF16 conversion schedule and match all 114,688. The final
  implementation reuses/drains CB13 before its rowsum lifetime rather than
  changing the format of the later dK scratch buffer. No production default
  is changed. This is a numerical diagnostic, not bounded long-sequence
  acceptance of the legacy resident prefix.
- `v249/v252` integrate that schedule, and the existing fused input RMSNorm
  schedule, behind compiled-backward diagnostics. Full steps complete with
  loss 7.53125, but raw gradients remain 172/336 exact and clipped gradients,
  parameters and m/v remain 168/336. No evolving or performance acceptance.
- `v251/v253` independently prove the O dHead output (114,688 elements),
  dV and reduced GQA dV (16,384 elements) on the same supplied operands.
  Zero-adapter O probes validate this initial-step boundary only.
- New `diagnose_attention_checkpoint_handoff.py` compares the actual saved
  V-rank checkpoint with both independent and compiler-grouped matmuls.
  `v254` initially used the algebraically transposed dB matmul: this is not
  the reference's reduction contract. `v255` corrects it to
  `(H.T @ BF16(dY * scale)).T`, reproducing the integrated candidate hash
  exactly but not the untouched reference. `v256` verifies all 4,096 saved
  V-rank elements match isolated native RMSNorm plus the individual V-A
  matmul, using the A state verified against both audits.
- **`v257` identifies the V-adapter gradient discrepancy:** the untouched
  reference IR groups Q/V/K's A projections into a 896x96 matmul, whereas
  the native checkpoint uses an individual 896x32 matmul. The grouped
  result differs in 2,378/4,096 saved-rank elements. Using that grouped
  rank result makes the V-B gradient hash exactly equal the uninstrumented
  reference (`fd131aa8c09d0590a7362d1a61cce453532463c8b869ea44ab872bafaf67a21f`);
  the individual result reproduces the failing integrated hash
  (`c5a842a96463dec070ca59c09590b15fb6965414195a9d46e6173f36dea01596`).
- `v258` proves existing native one-K-tile reduction schedules (init 0 and
  init 4) reproduce all 4,096 grouped rank elements. The old two-K schedule
  reproduces the same 2,378 mismatches. This locates the correction in the
  checkpoint-producing reduction schedule, not a rewrite of dV or NoC.
- A separate checkpoint diagnostic observes 775/229,376 probability values
  differ from recomputed FP32 probabilities, including ten entries whose
  query has nonzero dO. CPU face-order decoding agrees with native unpack;
  device-to-host conversion/storage effects still need discrimination.
  Do not treat this diagnostic discrepancy as a proven runtime corruption.
- The opt-in replay now accepts explicit independent QKV/O K phases, threaded
  through every builder/cache identity. It does not infer a production rule
  from a checkpoint name or generalize the measured rank to other geometry.
  `v259` failed before execution because the tuple introduced whitespace
  into the operation ID; IDs now encode phases with hyphens. `v260` is the
  fresh full-step check of phases (1,2): it completes with exact loss 7.53125
  and **173/336 raw gradients exact**, newly including last-layer V-B.
  The three last-layer MLP B gradients and O-B remain exact. Q-B/K-B still
  differ; clipped gradients, parameters and m/v remain 168/336 exact.
  This confirms the grouped-rank root cause in the full training path,
  without implying a completion percentage or evolving-step acceptance.
- Before phase integration, the expanded focused suite passes **227 tests**.
  Seven additional phase-admission/identity/orientation tests and adjacent
  coverage pass **36 tests** after the ID fix. The full focused 30-file
  suite subsequently passes **234 tests** on the integrated source. Full
  owned-suite qualification is still outstanding. All probes through `v260`
  are terminal; no performance measurement or default switch was performed.
- Next isolate dP and softmax derivatives on the existing FP32 native path,
  preserving the newly exact V/rank contract. The reference differentiates
  pre-scaled FP32 Q/K; the legacy BF16 resident owner instead narrows dP
  and scales dS before Q/K matmuls. Preserve these as distinct numerical
  contracts until the exact reference schedule is qualified. Separately,
  the grouped-rank override needs geometry-driven admission/qualification;
  diagnostic phases (1,2) are not a universal production schedule.

### Existing FP32 attention math and final BF16/GQA contract

- `v261` begins a stage-by-stage probe using the existing FP32 native core,
  not a new attention algorithm. All checked dP elements match on three
  runs. Its initial rowsum comparison incorrectly included unused columns
  of a reduction tile, and its BF16-then-FP32 expected expression had the
  intermediate conversion removed by compilation. These are diagnostic
  errors, not evidence that the native row reduction or softmax failed.
- The diagnostic now publishes every score column through an explicitly
  admitted score-prefix writer variant and verifies its physical output
  shape. It compares only the valid rowsum column and materializes the BF16
  reference edge without a cancellable widening expression. `v262` matches
  **229,376 dP elements**, **1,792 row sums**, and **229,376 BF16 unscaled
  dS elements**, each over three runs. The dS check is a BF16-edge check,
  not an assertion that a rounded tensor equals raw FP32 dS.
- `v263` supplies pre-scaled Q/K and unit dS scaling to the same native
  implementation. Its raw FP32 dQ and dK outputs each match **114,688
  elements**, over three runs, in the reference matmul orientation. No
  transpose-based algebraic replacement is used for dK.
- A new opt-in `prescaled_qk_root_scale` contract composes the existing
  math with final root scaling and explicit per-head BF16 conversion.
  Q/K inputs must already be pre-scaled FP32 and dS scale must be one;
  incompatible dtype/scale contracts are rejected. It reuses centered and
  rowsum CBs, explicitly advances their unused tail slots between lifetimes,
  and publishes final vector CBs only after rounding to avoid writer races.
  This is still an experimental standalone core, not enabled in the full
  resident output/projection owner or selected by normal training.
- `v264/v265` show Q is exact and per-head K/V are exact, but the old FP32
  GQA schedule leaves 209 final mismatches. Reusing the BF16 contract's
  ordered whole-tile reduction in `v266` lowers this to 133 but does not
  pass: its final FP32-output-then-cast edge is still not the reference's
  direct BF16 pack. `v267` adds that pack using the otherwise inactive
  CB31 and widens only the already-rounded value, but the format-changing
  copy disrupts the next reduction's compute state (3,648 mismatches).
- `v268` explicitly rearms the binary compute state on every grouped output
  tile. **All 147,456 final dQ/dK/dV elements are bit-exact across three
  repeated runs**. The per-head K/V checks and all earlier stage checks
  also pass. This verifies the standalone native math/scaling/rounding/GQA
  contract on the captured S128 geometry. It does not qualify integrated
  layers, evolving training, throughput, or the long-sequence memory bound.
- Next integrate this verified contract into the existing resident
  projection/attention boundary: reconcile BF16 saved-vector and O dHead
  handoffs with the FP32 core, preserve Q/K pre-scale and post-scale inside
  native execution, and retain the exact V-rank replay fix from `v260`.
  Do not replace it with a safe/hybrid executor or claim the isolated result
  closes full Qwen acceptance. Long-sequence worker scheduling and remaining
  legacy sequence-sized buffers still require the streamed-engine invariant.
- The expanded 31-file focused regression suite passes **245 tests** on
  this source; `git diff --check` is clean. All probes through `v268` have
  terminated. The last full-model result remains `v260` (173/336 raw
  gradients exact); no full owned-suite, evolving or speed acceptance is
  implied by the standalone attention-core result.

### BF16 resident handoff, complete residual derivative, and evolving check

- `v269` adapts the proven FP32 attention contract to BF16 external vectors
  and BF16 final outputs. Q/K pre-scaling runs inside the native compute
  program using two fixed 32-tile FP32 windows that reuse dead transpose
  buffers. dS stays FP32 across the existing NoC transpose, with its byte
  strides explicitly doubled; Q/K/V/GQA/RoPE handoffs remain BF16. All
  **147,456 final gradient elements** match across three repeated runs.
  Admission rejects vector windows exceeding 32 tiles rather than growing
  these buffers silently. This is not yet the general streamed long-sequence
  admission; the existing legacy input windows/worker plan remain bounded
  by their previous fitting constraints.
- `v270` integrates that contract into the existing full resident attention
  owner under compiled-backward diagnostics. A full training step completes
  with exact loss and **175/336 raw gradients exact**: all seven last-layer
  B tensors now match, including Q/K. Earlier-layer discrepancies remain.
- Auditing the input-gradient handoff exposes a separate omission. The
  reference backward IR's final layer add is `%2815 + %2924`: complete
  residual gradient (top plus post-MLP RMSNorm derivative) plus input-RMSNorm
  derivative. The legacy full-layer branch selected the bare top gradient
  instead. The opt-in compiled contract now consumes the already-packed
  complete residual operand, whose private lifetime spans input RMSNorm
  backward; original compatibility routing remains unchanged.
- **`v271` passes the full first-step audit:** exact loss 7.53125 and
  **336/336 raw gradients, clipped gradients, parameters, first moments and
  second moments**, against the uninstrumented safe reference. This is the
  first complete native first-step correctness result for this Qwen workload,
  not a 20-step or Qwen-family acceptance claim.
- `v272` continues for three evolving steps. Step one reproduces the same
  all-exact result. Step two has the same BF16 loss (3.234375) but 0/336
  matching raw gradients and state sets; step three loss diverges (0.875
  versus safe 0.83984375). No acceptance is claimed. The next check is the
  forward consumption/boundaries from the identical post-step-one state,
  not another speculative backward numerical change. `v273` captures safe
  forward boundaries at step two; such hooked evidence is diagnostic and
  must not replace the uninstrumented reference audit.

### Step-two forward boundary investigation (in progress)

- `v273` safe and `v274` native forward captures both completed on silicon.
  Layer-zero input is bit-exact; the first layer output differs in 64,298
  elements and all 24 layer outputs differ. The earliest inspected internal
  boundary, V projection, differs in 1,163 of 16,384 elements (maximum
  0.000244140625). Hooked captures remain diagnostic, not acceptance evidence.
- `v275`–`v279` isolate the updated V projection using the `v271` saved
  post-step-one adapter. All 336 checkpoint parameter hashes match the
  uninstrumented safe first-step oracle. The saved native rank intermediate
  matches the individual A matmul exactly; the grouped Q/V/K A matmul differs
  in 2,411/4,096 elements. Existing one-K native scheduling reproduces the
  grouped rank intermediate exactly. Uninstrumented forward IR independently
  confirms a grouped 896x96 A matmul, as well as grouped frozen Q/K/V linear.
- These probes have not yet proven complete projection equality: early
  standalone runs used the wrong frozen-weight orientation/bias ABI, and
  subsequent probes used a BF16-before-bias contract unlike the composed
  owner's fused-bias contract. Those output comparisons are diagnostic setup
  evidence only and do not justify changing production math. The rank-space
  comparisons are unaffected by the frozen-weight/bias operands.
- Forward captures now optionally include actual consumed trainable-state
  evidence: safe trainable tensors, native logical parameter hashes and prior
  evolving audits. `v280` is the fresh safe step-two capture with this evidence.
  Next compare exact updated-state consumption and the actual frozen/base,
  rank, delta, scale and add contracts before selecting a correction.
- The 33-file focused regression suite completed again: **261 passed**.
  No production default or numerical kernel was changed in this investigation;
  no evolving acceptance or performance result is claimed.

- `v280` completed: all 336 captured safe updated adapter tensors match the
  uninstrumented post-step-one parameter oracle, and all captured forward
  boundaries repeat `v273` exactly.
- **`v281` locates an exact first-projection root cause.** With the correct
  packed ABI and fused-bias contract, two-K base plus two-K rank reproduces
  the captured native V output exactly. Keeping that same base schedule and
  changing only rank reduction to one-K reproduces the safe V output exactly
  (16,384/16,384 elements); its rank intermediate matches the grouped
  reference (4,096/4,096). This is not an optimizer-state discrepancy.
- Added an explicit `forward_projection_k_phases` opt-in throughout the
  compact resident builder/cache chain, separate from backward replay.
  Existing numerical kernels, original defaults and replay behavior remain
  unchanged. The runtime diagnostic is
  `TT_FINETUNE_DIAGNOSTIC_FORWARD_PROJECTION_PHASES=1,2` (QKV, O).
  Invalid K divisors, simultaneous replay use and noncanonical admission are
  rejected. Five focused tests cover admission and cache propagation; the
  relevant 33-test subset passes.
- `v282` completes three evolving steps. Step one remains exact in all five
  336-tensor state sets. Step two still has exact loss but only four exact raw
  gradients (last-layer down A/B and gate/up B); clipping and subsequent
  state are not exact. Step three loss is 0.85546875 versus 0.83984375.
  The rank correction is therefore necessary boundary evidence, not evolving
  acceptance. The expanded focused suite passes **266 tests**.
- `v283` corrected-forward capture was terminated by the existing safety
  guard at host temperature 90C after 16.35 seconds, not by a kernel hang.
  Archived telemetry: `generated/qwen_v283_thermal_guard.json`. The worker
  exited -15 and no capture was produced. Host temperature returned to 65C;
  `v284` retries with this job's CPU affinity restricted to cores 0,1.
  All thermal protection remains enabled. No performance comparisons use
  these correctness/diagnostic runs.
- **`v284` completes under restricted CPU affinity. All 24 step-two native
  layer outputs match the safe capture exactly.** Layer-zero V projection,
  attention-head output, post-attention norm, gate and up boundaries also
  match. The native capture contains the preceding first-step audit: all
  336 tensors in each of raw/clipped gradients, parameters and m/v agree
  with the uninstrumented safe oracle. All **336 consumed native parameter
  hashes** match the safe step-two tensors. Thus the forward consumption and
  rank-reduction mismatch is resolved for this workload; the remaining
  evolving discrepancy is downstream in backward with nonzero adapters.
  Machine-readable comparison: `generated/qwen_v284_layer_comparison.json`.
  The comparison tool now verifies optional consumed-state evidence and
  rejects missing/unexpected/stale tensors even when all layer outputs agree.
  Two new regression tests cover this distinction.
- Next inspect the last-layer backward paths with nonzero B. In `v282`,
  down A/B and gate/up B already match at step two, whereas gate/up A and
  upstream derivatives do not. Compare dH/dA and required LoRA dX rounding/
  reduction boundaries against the uninstrumented reference, using the exact
  post-step-one state. Do not reopen the now exact original forward or count
  this 24-layer diagnostic as 20-step training acceptance. All hardware jobs
  through `v284` are terminal; no job is left compiling.

## Remaining gates

### Nonzero-adapter MLP backward scaling (qualification pending)

- Added invocation-selective segmented backward capture so step one executes
  normally and step two is inspected from its exact updated state. `v285`
  completed, capturing the final partition's incoming gradient, replayed
  forward arenas, updated local parameters and returned gradient arena.
  Capture selection counts backward invocations, not optimizer steps; current
  qualification uses accumulation one.
- `v286` independently reconstructs the final MLP backward, including all
  nonzero LoRA branches, from those operands. All six reconstructed adapter
  gradients match the uninstrumented step-two reference hashes. The 56
  captured local adapter parameters match the prior reference update. Native
  down A/B and gate/up B agree, but all elements of gate/up A differ, with an
  approximately 2/5.65625 scale ratio.
- Source audit found the missing specialization: bundled activation kernels
  call `full_scale_resident_gradient_one(..., 1073741824u)` for dGate/dUp
  publication (scale 2.0). `_specialized_mlp_kernel` previously updated only
  `constexpr scale_bits` declarations, leaving these two call-site scalars
  unchanged. Thus dB/down paths were correctly parameterized while the
  pre-scaled dH inputs retained the bundle's original scalar.
- The specializer now rewrites only these semantically named scale arguments,
  preserving unrelated constants. Specialized-source cache version and child
  operation versions were advanced to prevent old scalar reuse. Seven new
  tests cover both real bundles, ordinary and rsLoRA scalars, and unrelated
  constants. Relevant regression subset: **51 passed**. Silicon qualification
  of this fix is pending; the scale-2 counterfactual probes are NOT evidence.
- `v287` failed before execution with an MMIO initialization timeout; `v288`
  then reported PCIe reads returning 0xffffffff and requested a board reset.
  Both processes terminated. No other process owned `/dev/tenstorrent/0`
  (`fuser` empty), so `v289` attempts a bounded reset of that exact device,
  with all host/card protections retained. Hardware recovery is separate from
  numerical correctness and must not be counted as a failed kernel comparison.
- `v289` reset completed with exit zero and reinitialized the board. `v290`
  then completed three evolving steps with the corrected activation scalar.
  Step one remains exact in all five 336-tensor sets. At step two **174/336
  raw gradients** now match: every gradient in layers 12–23, plus all six
  layer-11 MLP gradients. Clipped gradients and updated state are still not
  exact, and third-step loss is 0.83203125 versus reference 0.83984375.
  This establishes the missing scalar's silicon impact without claiming full
  evolving acceptance. Expanded focused regression suite: **275 passed**.
- Capture selection now also accepts an explicit partition index. `v291`
  completed at backward invocation two, partition two (layers 8–11), after
  the already-correct upper partitions ran normally. It contains the inputs
  needed to locate the first remaining layer-11 MLP-to-attention derivative
  difference. `v292` reconstructs that layer's MLP gradients against the same
  uninstrumented oracle: **all six reconstructed gradients and all six native
  gradients match**, and all 56 local captured parameters match the prior
  update. Original forward and optimizer algorithms remain unchanged.
- Next isolate the layer-11 MLP input derivative and post-attention RMSNorm
  backward/O-gradient handoff using `v291`/`v292`. Do not change the now-exact
  MLP parameter-gradient branches or return to first-step debugging. No
  hardware worker remains live after `v292`; recovery and all recorded probes
  are terminal. Twenty-step evolving correctness and all wider Qwen geometry
  gates remain open.

- `v297` isolates the layer-11 grouped gate/up input derivative from `v292`.
  All 114,688 dX elements and all four gate/up parameter gradients are exact
  against the reference reconstruction. This proves the standalone grouped
  derivative, not the integrated full-layer handoff. Intervening `v293` and
  `v295` probes failed during device initialization; `v296`'s scoped Luwen
  reset succeeded and `v297` executed under telemetry without CPU pinning.
  No numerical or timing conclusion is drawn from initialization failures.
- `v298` tried a selected-partition `mlp_dx` diagnostic from the saved step-one
  checkpoint. The checkpoint guard rejected the changed physical plan
  fingerprint before training. The guard remains unchanged; no checkpoint
  metadata was rewritten to evade it. `v299` instead runs the first update
  normally and substitutes the diagnostic consumer only for invocation two,
  partition two, after capturing its operands. The original owner is restored
  even on error, and capture terminates before any diagnostic gradients can
  update the optimizer. Focused capture/packed-state/qualification tests:
  **31 passed**.
- `v299` completed the intentional invocation-two capture. All 56 local
  parameters match the exact reference update, its incoming derivative is
  identical to `v291`, and **all 114,688 integrated MLP dX elements match**
  `v297`'s reference reconstruction. Both whole parity arenas are byte-exact
  against `v291`; ordinary floating equality initially reported differences
  because identical scratch/padding NaNs compare unequal. The comparison now
  reports raw hashes for arenas, not numerical NaN differences. See
  `generated/qwen_v299_handoff_comparison.json`.
  `v300` then captured the post-RMSNorm writer output at the same invocation
  and partition; it also completed. `v301` compares that output with the
  reference's FP32 reduction/rounding schedule and independently checks the
  resulting O-projection B gradient against the uninstrumented oracle.
  No production numerical kernel has changed during this isolation.
- `v301`/`v302`: the integrated post-RMSNorm derivative matches the isolated
  reference expression exactly. The saved O rank-space activation also equals
  its independent matmul reconstruction. However, reconstructed O-B gradients
  match the native gradient and **do not** match the uninstrumented full-step
  oracle, so these isolated checks are explicitly insufficient to accept that
  boundary. `v303` captures the safe layer-11 MLP/norm/O edges only at step two;
  its hooked graph must be checked against the uninstrumented reference before
  drawing a numerical conclusion. Expanded relevant regression subset: 77 pass.
- `v303` confirms first-step state remains exact, but hooking the second-step
  safe graph changes all raw gradient hashes. Those captures are not an oracle.
- **`v304` identifies the first remaining norm discrepancy:** the uninstrumented
  graph uses TTNN tensor power `x**1` in the RMSNorm derivative, not scalar
  power/identity. The SFPU tensor-power rounding changes one layer-11 BF16
  derivative element (absolute difference 1.1920928955078125e-7). Reproducing
  tensor power makes the independently reconstructed O-B gradient exact against
  the uninstrumented step-two oracle. Native compiled-backward norms now select
  this explicit contract; the existing default norm path remains unchanged.
- **`v305` full-model result:** first step remains exact across all sets. Step
  two now has **336/336 exact raw gradients, clipped gradients, m and v**.
  Only 212/336 parameter tensors are exact: 124 contain sparse final-update
  differences. Step-three loss is consequently not exact (0.81640625 vs
  0.83984375). The next investigation is the AdamW parameter-update boundary,
  not the now-exact step-two forward/backward/clipping/moment computation.
  Current expanded focused suite: **87 passed**. No performance claim or
  evolving acceptance is made. All probes through `v305` are terminal.
- `v306`–`v311` isolate a layer-zero Q-B parameter with one differing element,
  using reference-exact prior parameters and updated m/v. Both the staged
  native parameter kernel and independently written capturable framework
  arithmetic reproduce the native checkpoint, not the safe checkpoint. Scalar
  publication, direct `addcdiv`, literal dtype spelling, and a larger padded
  optimizer pack do not remove the discrepancy. A scheduled-optimizer formula
  was also checked and rejected; the constant-LR reference does not enable that
  schedule. These are elimination probes, not accepted fixes.
- `v312` captures the safe optimizer's actual first-pack pre-update parameter,
  gradient and m/v, plus its post-update StableHLO, at step two. It uses no
  forward/backward hooks; compare its evolving audit against `v139` before
  treating the captured optimizer graph as authoritative. No optimizer
  numerical implementation has been changed during these probes.
- `v312`'s two evolving steps match the original `v139` oracle in all five
  336-tensor sets and loss. Its captured optimizer inputs are authoritative.
  `v313`/`v314` replaying that actual first pack still differed in 14 parameter
  elements, while moments matched. Extracting the real lowered TTNN programs
  exposed the difference: the integrated step-two optimizer computes power,
  correction and division on-device from a runtime step; the isolated replay
  and native precomputed schedule constant-folded those scalar expressions.
- **`v315` root-cause proof:** retaining a genuine runtime step operand makes
  both framework and native first-pack replays bit-exact with the full safe
  update, including m/v. No AdamW tile arithmetic was changed. The native
  schedule now preserves the safe first-step constant contract and prepares
  subsequent scalar tiles from host-backed vector counter operands; it adds
  no scalar host read or compile to the training loop.
- **`v316` full-model three-step proof:** all three losses and all 336 raw
  gradients, clipped gradients, parameters, m and v match `v139` bit-for-bit
  at every step. See `generated/qwen_v316_audit_comparison.json`. This closes
  the previous step-two/three discrepancy, not the entire Qwen qualification.
  Focused regression suite: **96 passed**. Next: fresh-process 20-step safe
  and native runs on the unchanged configuration, then broader geometry and
  real-demo gates. No performance acceptance has been made.
- Configured repository regression suite (`pytest -q tests`): **394 passed**
  on the scalar-schedule fix. `generated/qwen_v317_owned_tests.log` records it.
- `v317` fresh 20-step safe reference failed before the first audited step
  with SIGBUS in UMD `write32_to_device` while returning a tensor to the host.
  The kernel logged a PCIe correctable physical-layer RxErr at 02:17:44.
  Preserved worker/telemetry evidence: `generated/qwen_v317_worker.log` and
  `generated/qwen_v317_telemetry.json`. Peak sampled card temperature was
  68.542 C, host 76 C, and power 66 W; no telemetry safety limit fired.
  This is a device-access failure, not a numerical mismatch or acceptance.
  Recovery is paused while the user's separate live tt-smi monitor holds the
  device; it must not be killed or reset underneath without coordination.
- The monitor subsequently closed. `v318` reset only `/dev/tenstorrent/0`
  successfully, and fresh `v319` completed the full 20-step safe reference
  with finite final parameter and optimizer state. Its first three steps
  match the old reference and `v316` exactly.
- `v320` completed 20 native steps without a hang, but **does not pass the
  full correctness gate**: steps 1–10 match every audited tensor; step 11
  still matches loss and all 336 raw gradients, then all clipped-gradient
  hashes diverge. Subsequent updates therefore diverge. This is a new first
  divergence at clipping, not a recurrence of the scalar-update or backward
  problems. `generated/qwen_v320_audit_comparison.json` records all 20 steps.
- `v321` captures step 11's already-fenced raw/clipped audit tensors without
  modifying any device graph. `v322` compares isolated safe and native
  per-tensor norms, global coefficient and scaled gradients, checking the
  safe replay against `v319` before treating it as a clipping oracle.
  No clipping numerical kernel has been modified during this isolation.
- `v322` was a path-only diagnostic failure: the capture was in the worker's
  workspace, not the invoking directory. It was copied without rerunning the
  workload. `v323` reproduced the old native clipping but not the reference.
  Actual safe TTNN IR (`generated/qwen_v319_sum_0.ttnn.mlir`) uses multiply,
  sum and sqrt rather than power-based norms. `v324` spells that arithmetic
  explicitly and matches all 336 reference clipped gradients at step 11.
- The compiled clipping contract is now explicit and opt-in in the native
  grouped/single norm builders; the pre-existing default remains unchanged.
  Matching multiply/sqrt alone (`v326`) was insufficient. TTNN's multi-tile
  HW sum additionally uses width reduction into FP32 row sums, then height
  reduction with a BF16 final pack. The new grouped path performs those phases
  in one program and retains row sums in L1. Square-buffer capacity is one
  tile-row, not the whole gradient matrix. Mixed-format handoffs explicitly
  restore both unpack/pack state; the first streamed probes (`v327`–`v329`)
  exposed an invalid same-format short reconfiguration after an FP32 phase.
- `v330`/`v331` reproduce all 336 final step-11 clipped gradients, including
  the reference coefficient 0.4609375 (old native 0.462890625). `v332` records
  a remaining standalone intermediate limitation: 10 squared norms / 9 norms
  differ, although the final coefficient and all clipped gradients match.
  This is not evidence of arbitrary-input exactness for the new norm owner.
- **`v333` full-model 20-step run:** every audited tensor and loss is exact
  through **step 19**. Step 20's loss remains exact but raw gradients first
  diverge (1/336 exact); therefore this is **not** 20-step acceptance. The
  previously blocking step-11 clipping mismatch is removed. Next isolate the
  step-20 forward/top-gradient/backward boundary from the reference-exact
  post-step-19 state; do not return to the repaired optimizer scalar boundary.
  Expanded configured regression suite: **402 passed**. All silicon processes
  through `v333` are terminal, and no performance gate has been run.
- `v334`/`v335` capture step 20 only, preserving the prior 19 normal updates.
  Both preceding audits match the uninstrumented `v319` reference. **All 24
  original-forward layer outputs and all 336 consumed updated parameters
  match exactly at step 20.** Thus updated-state consumption and the original
  decoder forward are excluded as the first mismatch. Captures intentionally
  terminate after saving; their nonzero process exits are not runtime hangs.
  Evidence: `generated/qwen_v335_forward_comparison.json`. Next `v336` captures
  the last reverse partition, its recomputed activations and incoming gradient.
  The comparison now rejects a mismatched/truncated preceding-state audit even
  when the captured forward values match. Configured owned suite: **411 passed**.
- `v336`/`v337`: all six final-layer MLP gradients equal an independent replay
  from the captured native inputs, but only down-A equals the uninstrumented
  step-20 oracle. The MLP is not the first divergent computation.
- `v338`–`v340` isolate the final head derivative. Original logits are exact.
  Early derivative probes recomputed an isolated forward-only SiLU product,
  which allowed a different fusion; those gradient-hash checks are not valid
  evidence. `v340` instead holds the validated MLP product/rank-space values
  fixed. The existing head derivative reproduces the native top gradient and
  fails down-B. The explicitly replayed compiled 2D/3D RMSNorm derivative
  changes **one BF16 top-gradient element by 1.1641532182693481e-10** and
  matches both down-A and down-B reference hashes. Scalar- and tensor-power
  variants agree on this input, so tensor power alone is not established as
  this discrepancy's cause. The explicit reference operation/layout order is
  the candidate correction; `v341` tests its tensor-power contract across the
  entire 20-step trajectory before any production/default change.
- **`v341`: 20/20 evolving steps exact**, each matching loss and all 336 raw
  gradients, clipped gradients, parameters, m and v against `v319`. The final
  head correction was then moved into an explicit internal arithmetic contract
  (`runtime/rmsnorm_contract.py`) and threaded from compiled resident replay.
  It no longer requires the separate diagnostic final-norm environment flag.
  The eager/default head path is unchanged. Four added CPU tests cover contract
  selection, missing replay rejection and irregular batch/token/hidden shapes.
- **`v342`: the integrated contract repeats 20/20 exact steps in a fresh
  process**, with no final-norm diagnostic flag. Reports:
  `generated/qwen_v341_audit_comparison.json` and
  `generated/qwen_v342_audit_comparison.json`. All final tensors are finite;
  the configured owned suite passes **415 tests**. Other compiled resident/
  projection diagnostic selection flags remain necessary and are not claimed
  as a normal-user native admission. `v343` resumes the exact step-10 native
  checkpoint in a fresh process and checks steps 11–20 next. No timing result
  from these fully audited runs is treated as a performance benchmark.
- **`v343` exact resume accepted:** a fresh process loads the step-10 native
  checkpoint, then reproduces steps 11–20 in every audited category. Batch
  ordering, loss observations, learning rates, final live state and serialized
  trainable/optimizer state all match the uninterrupted run. Report:
  `generated/qwen_v343_resume_comparison.json`. The generic resume verifier now
  checks every evolving suffix tensor when audits are supplied; final-state
  equality cannot conceal an intermediate mismatch or a missing audit.
- **`v344` PEFT reload/continuation accepted:** the normal saved adapter loads
  with the exact source-checkpoint trainables and completes three finite native
  updates, then saves matching final trainables. This starts a fresh optimizer;
  it is adapter continuation, not resume and not a separate 20-step reference
  equality claim. Report: `generated/qwen_v344_adapter_comparison.json`.
  Configured owned suite: **418 passed**. `v345` starts the matched ordinary
  LoRA R32/alpha32 20-step reference; the rsLoRA qualification remains distinct.
- **`v345`/`v346` ordinary LoRA control accepted:** same model, R32/alpha32,
  B1/S128 and all-linear targets, with ordinary alpha/rank scaling rather than
  rsLoRA alpha/sqrt(rank). All 20 losses and all 336 tensors in each of the five
  evolving state/gradient categories match. Evidence:
  `generated/qwen_v346_audit_comparison.json`. No new kernel changes were
  required for this control. This does not extend admission to other ranks,
  sequence lengths, Qwen checkpoints or the real chat demo by assumption.
- Broader coverage audit: the current packed resident ABI contains input/post
  RMSNorm but does **not** carry Q/K normalization parameters. Its captured
  attention families also assume square query projection in places. Cached
  Qwen3 configs demonstrate distinct requirements: 1.7B has H2048/Q2048/D128
  with Q/K norm; 0.6B has H1024/Q2048/D128; 4B has H2560/Q4096/D128. These are
  semantic/geometry gaps, not checkpoint-name admission switches. No Qwen3
  resident qualification is inferred from the small Qwen2.5 result. Reuse the
  existing Q/K-normalization and streamed-attention components when extending
  this ABI; do not revive full-sequence L1 residency.
- `v347` starts the independent Qwen2-0.5B rsLoRA R32/alpha32 B1/S128 reference
  through the same public loader. This is a second checkpoint/family weight
  distribution; its outcome remains pending until native comparison completes.
- **`v347`/`v348` Qwen2-0.5B rsLoRA R32/alpha32 accepted for 20 evolving
  steps:** all losses and all 336 raw gradients, clipped gradients, parameters,
  m/v tensors are exact at every step. No implementation or routing change was
  needed: this checkpoint resolves to canonical fingerprint
  `491a95b4f0dc7ec66c77a07a`, the same execution geometry as the already checked
  Qwen2.5 checkpoint. This is independent pretrained-weight coverage, not new
  head/hidden geometry evidence. Report: `generated/qwen_v348_audit_comparison.json`.
- The legacy packed ABI now explicitly rejects nontrivial Q/K normalization
  and expanded query widths before allocating its old frozen representation.
  This prevents a direct diagnostic/future planner from silently omitting
  those semantics. It is a guard, **not** Qwen3 support; the existing modern
  Q/K-normalization and streamed-attention components remain the intended
  integration building blocks. Three guard regressions pass; configured owned
  suite is now **421 passed**. Existing admitted geometries are unchanged.
- `v349` starts Qwen2.5-0.5B rsLoRA R16/alpha16 B1/S128 reference qualification.
  No native rank-16 equality is inferred from rank-32 results.
- **`v350`/`v351` rank-16 rejected for exactness:** both complete 20 finite
  native steps without a hang, but only 168/336 raw gradients match on step
  one. The initial loss matches; updated state diverges immediately. Explicit
  QKV/O reduction phases (1,2), instead of the existing defaults, do not fix
  the mismatch. These are failed numerical candidates, not accepted coverage.
  The accepted rank-32 runs are unchanged. Reports:
  `generated/qwen_v350_audit_comparison.json` and
  `generated/qwen_v351_audit_comparison.json`.
- `v352` captures the first rank-16 native reverse partition with its exact
  incoming gradient, recomputed checkpoints and consumed parameters. `v353`
  captures the independent initial reference parameters/forward boundaries.
  Local replay now requires an explicit initial-state anchor for first-step
  probes; the existing later-step updated-state check remains mandatory.
  Five focused anchor regressions pass. No numerical kernel was changed.
- **Rank-16 first divergence isolated (`v354`–`v357`):** initial packed
  parameters match 336/336. The layer-0 post-attention normalization and
  gate/up projections match exactly; the subsequent layer output does not.
  Independent MLP backward replay matches all six native gradients, so it is
  not evidence for rewriting that kernel. The head-derivative probe correctly
  rejects its own test because original logits are already different.
  On identical captured gate/up operands, single-op SiLU matches the reference
  product exactly; legacy BF16-decomposed SiLU differs in 138,785 elements
  (maximum 0.0625), FP32 decomposition in 52,454 (maximum 0.0078125).
- The opt-in compiled execution contract now explicitly selects single-op
  SiLU for the original forward, independently of rank. Reverse recomputation
  retains its distinct FP32 derivative schedule. The old default stays
  untouched. The new choice participates in both owner/cache identities.
  `v358` tests 20 evolving steps; its outcome remains pending. The initial
  boundary scan's Q/K/V and output scratch views are not independently valid
  retained checkpoints and are not used as corruption evidence.
- **`v358` passes all 20 evolving steps exactly; `v359` repeats this on the
  finalized source in a fresh process.** Every loss and all 336 tensors per
  raw-gradient/clipped-gradient/parameter/m/v category match the independent
  `v349` safe authority. Full configured suite: **433 passed**. `v358` began
  before the equivalent helper extraction/validation additions were finished;
  `v359` is the clean final-source repeat. Reports:
  `generated/qwen_v358_audit_comparison.json` and
  `generated/qwen_v359_audit_comparison.json`. `v360` rechecks the previously
  accepted rsLoRA R32 configuration against `v319`; no default switch or
  performance qualification is implied.
- **`v360` retains the accepted rsLoRA R32 result:** 20/20 losses and every
  audited tensor are bit-exact against `v319` after the explicit forward
  activation change. Report: `generated/qwen_v360_audit_comparison.json`.
- Rank reuse for further qualification is now a separate explicit diagnostic
  admission: `--diagnostic-resident-rank-reuse` may use the existing physical
  one-rank-tile ABI only when architecture, batch, physical sequence and
  target topology already match. It is marked unqualified and is disabled by
  default. It neither registers a new public qualification nor admits ranks
  needing more than one physical tile. Focused tests reject unrelated
  sequence/batch/architecture and larger ranks. `v361` starts the independent
  rsLoRA R8/alpha8 B1/S128 safe reference before testing that candidate.
- **`v362` rank-8 fails before backward:** initial loss 19.75 versus 7.53125,
  despite exact logical packing. `v363` captures the original forward for
  diagnosis. Source audit identifies an actual bounds error: grouped QKV
  parameter unpack always assumes rank 16, writes two A tile rows and places
  B columns at 0/16/32. Rank 8 provides only one A tile row and uses 0/8/16.
  The logical packed state was correct; its consumer representation was not.
- Replaced the hard-coded grouped LoRA copy with rank-derived, bitwise
  BF16 row/column mapping. Both A and B destination sizes are ceil(3R/32)
  tiles, every output padding tile is explicitly initialized, and scratch
  remains two fixed tiles. There are no sequence-value branches or changes
  to attention arithmetic. Host C++ tests execute the emitted loops using
  a bounds-checking NoC simulator at R1/4/8/13/16/31/32, including arbitrary
  BF16 payload bits and all padding. Physical ranks above one source tile
  remain rejected by this ABI.
- **`v364` R8/alpha8 passes 20/20 evolving steps bit-exact** against independent
  `v361`: loss and all 336 raw gradients, clipped gradients, parameters, m/v
  tensors match at every step. Report: `generated/qwen_v364_audit_comparison.json`.
  Configured suite: **450 passed**. `v365` rechecks R16 because it shares this
  unpacker. No default expansion, speed claim or Qwen3 acceptance is implied.
- **`v365` shared-unpacker R16 regression passes all 20 steps exactly**;
  its original accepted losses and all evolving state/gradient hashes remain
  unchanged. Report: `generated/qwen_v365_audit_comparison.json`.
  `v366/v367` next check rsLoRA R13/alpha13 B1/S128 as an irregular logical
  rank within the same physical one-tile representation. Results are pending;
  no R13 numerical acceptance is inferred from host copy-loop tests.
- **`v366/v367` irregular R13/alpha13 accepted numerically for 20 steps:**
  all losses and all 336 tensors in every raw-gradient/clipped-gradient/
  parameter/m/v category match the independent safe authority. No additional
  kernel, rank-specific rounding choice or parameter-copy change was needed.
  Report: `generated/qwen_v367_audit_comparison.json`. Both processes are
  terminal. This extends the current H896/B1/S128 numerical evidence to
  R8/R13/R16/R32, not to arbitrary hidden geometry or physical rank above 32.
  All new silicon runs in this tranche completed without a hardware hang;
  deliberately captured diagnostics terminate with their expected exception.

### Streamed state integration — 2026-09-12

- Added the explicitly versioned `streamed_v2` packed interface. It retains
  Q/K normalization weights and epsilons and supports query width differing
  from hidden width. The immutable representation stores one canonical
  projection matrix per role, without a mask/probability matrix; rotary
  tables are shared across partitions. Legacy owners explicitly reject this
  ABI instead of silently interpreting its different slot layout.
- Host tests cover expanded query geometry, R8/13/32/73/128 state round trips,
  partition identity and S128 through S8192 representation sizing. Frozen
  state does not grow with S; rotary tables grow linearly. These are state
  layout tests, not full-model or larger-rank silicon qualification.
- `v368` checks real Qwen3-1.7B R32/S320 packing: 392 trainable tensors and
  252 frozen projection/normalization tensors are exact, including all seven
  partitions. Original versus recovered Q/K gamma produces bit-identical
  native normalization outputs and input gradients. Report:
  `generated/qwen_v368_streamed_state.json`.
- Added `StreamedLayerOperands` to supply the existing native owners from
  current canonical device pages. Frozen matrices are copied once; LoRA
  operands are refreshed from the supplied current state, not a saved host
  snapshot. This transport is not itself a training executor.
- Source audit found that the old linear packed copier handled only one
  tile row per worker (110 rows total). It now iterates all tile jobs with
  fixed two-page input/output buffers. Tests execute its actual reader and
  writer loop bodies beyond the former limit, checking exact coverage,
  source offsets and absence of holes/duplicates.
- `v370/v371` then exposed same-shaped DPS output aliasing in the new
  transport: the returned Q weight was exactly the O weight. The interface
  now uses distinct host-backed seeded destinations, following the existing
  resident owner's identity practice. Seeds are overwritten completely.
  Failed runs remain failed diagnostic evidence.
- **`v372` transport passes on P150a:** all 14 first-layer frozen operands
  match bitwise, including 6144-row MLP matrices; all 14 LoRA operands match
  over three refreshes with deliberately changed canonical source data.
  Native Q/K normalization transport remains exact and finite. Report:
  `generated/qwen_v372_device_operands.json`. This is not an optimizer test
  or full Qwen3 evolving-training acceptance. Configured regression suite:
  **470 passed** (`generated/qwen_v372_owned_tests.log`).
- No FlashAttention arithmetic was rebuilt or changed. The next consumer
  integration must reuse the existing FlashAttention forward, streamed
  backward, Q/K normalization and inverse RoPE. **`v373` shared-copy
  regression passes all 20 evolving steps bit-exact** against the independent
  safe reference: losses and all 336 raw-gradient, clipped-gradient,
  parameter, m and v tensors match at each step. Report:
  `generated/qwen_v373_audit_comparison.json`. This preserves the existing
  H896/B1/S128 rsLoRA R32 authority; no Qwen3 training claim follows from it.

### Native streamed forward consumer

- Extended the existing native TTNN projection program sequence to accept
  rectangular canonical `[out,in]` weights and geometry-derived M/N coverage.
  The old square O-owner default/cache contract is unchanged. The explicit
  streamed variant keeps full-token intermediates in DRAM and uses native
  transpose-aware matmul, not a physical weight transpose. This is an
  integration variant, not a new public admission rule.
- **`v374` Qwen3-1.7B R32/S320 Q/K/V/O projection forward passes bitwise**,
  including the low-rank intermediate and nonzero B. **`v376` repeats this
  at S1024 with the same implementation**. Reports:
  `generated/qwen_v374_projection_forward.json` and
  `generated/qwen_v376_projection_forward.json`. Neither is training or a
  performance authority. `v375` Qwen3-0.6B could not load its weights in
  local-only mode; only its config was cached. No silicon/model conclusion
  follows from that loader failure.
- Added `StreamedLayerForward` as an experimental packed-state consumer:
  native normalization/projections, the **existing** FlashAttention forward,
  residuals, native activation and MLP projections. Native normalizer and
  activation row limits are handled by bounded geometry-derived chunks,
  not by expanding CBs with S. This is only forward integration; it is not
  a completed backward owner, public executor, or full-model qualification.
- `v377/v378` complete the whole first layer without a hang, but fail the
  forward numerical gate. Input RMSNorm is exact; the first divergence is
  the Q LoRA rank matmul. `v379` independently replays the captured identical
  normalized input and A: the ordinary isolated graph reproduces the
  two-tile native result, whereas the original full-layer graph matches
  the **one-tile K-phase** native result bitwise (0 mismatches). The two-tile
  version differs in 8192 elements; four tiles also fail. Thus changing
  FlashAttention or norm arithmetic would not address this first divergence.
  Report: `generated/qwen_v379_rank_replay.json`.
- The forward integration now explicitly requests the compiled normalized-
  input projection schedule. `v380` checks the subsequent boundaries; no
  final-layer or evolving acceptance is implied until this check passes.
- `v380` makes Q/K/V, Q/K normalization, FlashAttention, O, the residual
  and post-normalization exact. It also disproves the broader assumption
  that every normalized-input rank projection should use one K tile.
  `v381` independently shows the MLP gate rank projection needs two, not
  one; `v382` then has exact rank intermediates but different gate/up base
  outputs. The existing qualified geometry registry already specifies a
  two-tile frozen-base reduction for `(2048,6144)`. The integration now
  consumes that existing registry rather than assuming the square O path's
  one-tile base schedule for every rectangle. Unknown base schedules remain
  rejected rather than being called exact without evidence.
- **`v383` first complete Qwen3-1.7B packed-layer forward passes:** S320,
  rsLoRA R32, all 23 captured boundaries bitwise equal to the explicit
  Flash-forward reference in two invocations with changed canonical LoRA
  state and input. Report: `generated/qwen_v383_layer_forward.json`.
  Correction from the later IR audit: it calls the old Flash entry, but this
  run's compiler decomposed that entry into dense BF16 attention (see below).
  It remains a first-layer forward integration gate: no backward, optimizer,
  public training, full-model timing or family completion is inferred.
  Configured suite: **499 passed**. `v384` checks the same layer at S1024.
- `v384/v385` show the reference's Q/K/V rank schedule changes at longer
  geometry. `v386` preserves the actual compiler IR and resolves the cause:
  the compiler concatenates the three A matrices into a **96-wide** rank
  matmul. The bundled TTNN selector chooses 1D versus 2D from the padded
  height/width ratio (narrow when integer ratio exceeds eight), not from a
  particular sequence value. This explains one K tile at S320 versus two
  at S1024, while independent 32-wide MLP ranks keep two. The native
  integration now derives K phases from the same effective grouped width
  and grid; frozen projection selection also uses this geometry rule.
  That source-backed change still requires fresh silicon qualification.

### Important correction: default compiler decomposes the Flash entry

`v386` also reveals a more serious discrepancy. Although both paths call the
existing `tt.scaled_dot_product_attention` entry and TTIR retains that op,
the **current bundled compiler lowers it to full S-by-S BF16 scores, mask
addition and softmax**. Thus `v383` proves forward numerical equality only;
it does **not** prove the required streamed forward architecture. Earlier
statements here describing that run as a Flash-forward reference must be
read with this correction. No previously frozen binary acceptance is
retroactively changed, but source identity alone does not prove current
lowering still honors its contract.

Authoritative current IR:
`generated/qwen_v386_ir_123506686685488426089059545099485402293.ttnn.mlir`.
The reference's concatenated 96-wide rank matmul and its full `1x16x1024x1024`
attention intermediates are both visible there. The candidate dump also
contains the attention decomposition.

Added `qualify_sdpa_lowering.py`, which checks the existing attention entry
on silicon **and inspects lowered TTNN IR**. A finite result alone fails
its gate when a Flash op is absent or full score storage remains. `v388`
(regular decomposition disabled) and `v389` (decomposition workaround pass
disabled) each execute finitely but still fail that architecture gate.
`v387` initially failed on an unrelated device-RNG UINT32 operation; inputs
are now generated on the host to isolate attention. `v390` checks both
decomposition switches together in a fresh process. No global compiler
default has been changed and no new Flash kernel is being written.

Upstream reference for the decomposition audit:
[TT-MLIR SDPA decomposition](https://github.com/tenstorrent/tt-mlir/blob/main/lib/Dialect/TTNN/Transforms/Decomposition/SDPADecompositionPattern.cpp).
The installed binary's actual emitted IR remains the runtime authority.

### Existing Flash implementation recovered without a kernel rewrite

`v391` resolves the lowering discrepancy using the **supported PJRT compile
option `optimization_level=1`**. The isolated S320 operation executes finitely
on P150a and emitted TTNN IR retains one `scaled_dot_product_attention` op,
with no dense score-producing matmul/softmax. Raw TT-MLIR pipeline switches
used in `v388/v389/v390` are not parsed by PJRT's public compile-options API;
those historical runs did not actually disable the passes. The diagnostic
now rejects those unsupported flags rather than reporting them as applied.

`v393` independently repeats the same existing Flash entry in fresh processes
at **S128, S288, S512, S1024, and S4096**, B1/QH16/KVH8/D128/BF16. All complete
on silicon with finite outputs, one real TTNN Flash op and no dense score
producer in the emitted IR. S320 is covered by `v391`. Evidence:
`generated/qwen_v393_s*_sdpa.json` and their matching TTNN IR/telemetry.
This is lowering/execution smoke, not backward or evolving-training acceptance.

The first S128 audit (`v392`) falsely identified Q/output tensors as scores
because S equals head dimension. The corrected audit examines matmul/softmax
**result producers**, not bare shape occurrences; eleven focused tests cover
that ambiguity, dense-score detection and all sampled sequence sizes.

The setting remains diagnostic only: accepted production defaults and frozen
numerical contracts are unchanged. `v394` tests reference and native first-
layer consumers under the same optimized Flash lowering, including IR checks.
Changing the compiler optimization pipeline can also change projection/norm
numerical schedules; no acceptance is inferred until all boundaries pass.

`v394` completes the first-layer forward on silicon and verifies that **both**
reference and candidate preserve a Flash op without dense score producers.
It does not pass numerical qualification: input/input RMSNorm match, then
`q_h` is the first differing boundary (9068 values). Its reference TTNN IR
has matmuls without the explicit HiFi4/FP32 compute config present in the
older unoptimized reference. Attention is downstream of that first mismatch.

`v396` supplies supported lowercase `math_fidelity="hifi4"` plus
`fp32_dest_acc_en=True`, but the optimized reference still emits matmuls
without those fields and produces the same first mismatch. `v397` reapplies
the complete option map immediately before both graph submissions; it has
the same result, ruling out a simple caller option-lifetime mistake in this
diagnostic. `v395` was an input-option error (`HiFi4` is not the public parser's
accepted lowercase spelling), not a hardware failure.

Consequently **global optimization-level promotion is rejected**. Existing
Flash reuse through S4096 is demonstrated in isolation, but preservation of
the layer's numerical compiler contract remains open. Next inspect where
the installed optimized pipeline loses matmul compute configuration, or
isolate Flash compilation without altering adjacent accepted operations.
Do not rewrite FlashAttention, accept the mismatch, or count these first-
layer runs as evolving Qwen3 training. All jobs above are terminal; no new
performance benchmark was run.

### Explicit compiler precision plumbing fixed (isolated PJRT candidate)

`v399` reduces the problem to one real captured `320x2048 @ 96x2048.T`
matmul. The verbose pass trace shows `TTNNSetComputeKernelConfig` makes no
change despite explicit public precision options. The generic root cause is
in PJRT-to-MLIR option plumbing: C++ assignment to an LLVM `Option` does not
increment `getNumOccurrences()`. `resolveOptimizationLevelOptions()` uses
that count to recognize explicit overrides and therefore clears assigned
HiFi4/FP32 fields at optimization levels above zero.

The preserved patch `blackhole_training/patches/pjrt_explicit_precision.patch`
passes validated fidelity/FP32 values through `addOccurrence()` instead.
It preserves explicit false and maps public `ttnn_default` to MLIR
`undefined`; unset options retain their existing defaults. No kernel,
FlashAttention source, TT-MLIR library, or default optimization setting changes.

Only the matching PJRT translation unit was rebuilt and linked to a copy of
its original archive. The shipped plugin still has SHA256
`bea80c6118ca16540ef6e29aaedf745780d5144b191c4937b564a3240cff87b2`.
The isolated candidate is
`generated/qwen_v401_pjrt_candidate/pjrt_plugin_tt.so`, SHA256
`6aba98b770415aeec79753072c21d247f8d4309bf4b004d1ed80e7d0bbcaec22`.
Build inputs/commands/hashes are in its `build_evidence.json`. This is a
development candidate, not a standalone release or clean-install artifact.

`v402` proves the actual candidate is mapped into the process and the emitted
matmul now carries HiFi4/FP32 through optimization. It intentionally differs
from the captured broken-precision reference; that diagnostic is not an
exactness acceptance. `v398` was only a missing capture filename and `v400`
was missing protobuf build headers, neither a silicon failure.

`v403/v404` then requalify the **whole first-layer forward** on Qwen3-1.7B,
rsLoRA R32/alpha32, B1, at S320, S288, S1024 and S4096. Every run has **23/23
captured boundaries bit-exact in both changed-state/input invocations**.
Both reference and candidate TTNN IR retain FlashAttention with no dense
score producers. The geometry-derived projection schedule passes without
new sequence-specific branches or an attention rewrite. Reports:
`generated/qwen_v403_layer_forward.json`,
`generated/qwen_v404_s{288,1024,4096}_forward.json` and matching runtime/IR files.

The compiled C++ option-resolver probe passes **12 cases** spanning compiler
optimization settings 0/1/2, unset defaults, explicit HiFi4/FP32-on,
HiFi4/FP32-off and undefined fidelity. The actual shipped MLIR header/parser
mechanism is exercised; no hardware is needed for this unit check.
`v406` additionally runs the old 20-step Qwen2.5 resident authority with the
candidate binary selected only in the qualification worker. Production
launchers and bundled runtime stay unchanged. Full backward, evolving Qwen3
training, public admission, demo/resume/export and performance gates remain
open; first-layer forward acceptance does not replace them.

`v406` is now complete: the real candidate binary is verified in the worker's
loaded-library map, and all **20 steps match the frozen safe reference**:
loss and 336/336 raw gradients, clipped gradients, parameters, Adam first
moments and second moments at every step. This is Qwen2.5-0.5B rsLoRA
R32/alpha32 all-linear B1/S128 on the existing short deterministic fixture,
not the Qwen3 chat demo. Evidence:
`generated/qwen_v406_audit_comparison.json` and
`generated/native-coverage-qwen25-r32-v406-pjrt20/candidate_runtime.json`.
The qualification launcher has focused tests proving only the device worker
is wrapped and other subprocess commands remain untouched. The wrapper is
restored after training. The owned Python suite passes 525 tests; the separate
compiled option probe passes 12 cases. The candidate remains isolated for
the next streamed backward/full-model integration work; no release or
production runtime replacement occurred.

### Saved-state projection backward and compiled activation reference

The existing native projection backward now has an opt-in saved-rank input
ABI. It consumes H from forward instead of recomputing it: ten existing
native child programs instead of eleven, without a new matmul algorithm.
The old eight-operand ABI remains the default. Focused tests cover argument
remapping, static registration arity, logical rank tails and private buffers.
`generated/qwen_v409_saved_backward.json` proves exact dX/dA/dB on captured
Q, gate and down geometries at S320/R32 with two changed top gradients each.
This isolated probe uses synthetic frozen weights; it is not training proof.

The experimental complete layer backward now executes through the existing
streamed attention backward, inverse RoPE, Q/K normalization, all seven
projection gradients, MLP derivative and residual paths. No FlashAttention
implementation was replaced. The first integration accidentally supplied a
single output bank to the two-bank SwiGLU derivative. That allocation is
fixed, with a builder-level shape guard and focused tests. Earlier v411/v412
comparisons are invalid evidence because of this integration error. Corrected
v413/v414 run finitely but disagree with their eager activation derivative
reference. The owned suite at this point passes 559 tests (14 warnings).

`generated/qwen_v415_activation.json` resolves the first mismatch using the
actual public TT frontend (`torch.compile`, legacy compile, non-AOT mode),
on the exact captured gate/up/dProduct inputs. Native product, dGate and dUp
are all bit-exact to that compiled reference. The eager reference differs
at 883,418 dGate and 151,160 dUp elements. Calling the decomposition directly
matches the derivatives but changes the forward product, so it must not
replace the full compiled activation reference. This is a reference-boundary
bug, not evidence for rewriting the native numerical kernel. The layer
qualifier now uses the actual compiled activation, leaving the other
explicit layer reference operations and existing native SDPA contract intact.
Whole-layer and full-model evolving correctness remain unaccepted until
their independent gates pass.

The corrected reference in `v416` exposes a genuine integration-order bug:
the owner computed `(upBase+upLoRA)+(gateBase+gateLoRA)`, but the recorded
reference computes `((upBase+upLoRA)+gateBase)+gateLoRA`, rounding to BF16
after each addition. Q/K/V has the same branch-arrival requirement. A new
opt-in projection input accumulator preserves `(prior+base)+LoRA` inside
the existing native program sequence; it does not alter matmul reductions.
The default ABI is unchanged. `v417` validates all three projection gradient
outputs twice for Q/gate/down; unit tests verify shifted input/private IDs
and exhibit BF16 non-associativity directly.

`v418` passes the complete first-layer forward/backward at S320. `v419`
extends this to **two changed-state/input invocations at S320 and S4096**:
all 23 forward boundaries and 29 backward outputs (including 14 adapter
gradients) are bit-exact and finite. Reports:
`generated/qwen_v419_s{320,4096}_layer.json`, with matching runtime and
telemetry evidence. This is genuine complete-layer derivative evidence,
not full-model evolving training or a speed measurement. The old streamed
FlashAttention implementation remains unchanged. The owned suite after
the accumulation integration passes **567 tests**, 14 warnings.

S288 and S1024 subsequently pass the same two-invocation layer gate in
`v419`; S512 passes in `v420`. Before composing layers, the destination seed
regression was expanded from 48 to 160 per-layer buffers. This exposed 96
collisions between adjacent layer identity ranges. Destination identities
now encode disjoint layer/local counters rather than reserving only 64 IDs
per layer. `generated/qwen_v420_seed_regression_before.log` retains the
failing test; the expanded test passes after the fix. These markers are
fully overwritten destinations, not training data.

`v421` repeats the old complete Qwen2.5-0.5B rsLoRA R32/S128 authority after
the shared projection changes: all 20 steps still match the frozen safe
loss, 336 raw/clipped gradients, parameters and both Adam moments.
`generated/qwen_v421_comparison.json` is the comparison authority. No
performance claim is inferred from audit timings.

The experimental `StreamedLayerChain` reuses the segmented scheduler's
device-data boundaries and the tested layer owners. Pending forward state,
saved rotated attention operands and output destinations are rebound
together; gradients are packed with the existing canonical ABI. It is not
publicly admitted and does not yet connect clipping, AdamW or model edges.
`v422/v423` exposed XLAData/TensorID alias metadata, not a device hang:
reference `clone()` can share XLAData with the native operands. Independent
host-created oracle copies remove that contamination (`v424`), but native
cross-layer aliases can also have a different recorded TensorID. The
streamed chain now permits a missing-ID wrapper only when its entire runtime
IR proves it is exactly one `xla::device_data` root. Computed/unresolved
roots still fail closed; legacy boundary behavior remains unchanged by
default. Tests exercise both rejection and materialized-alias acceptance.

`v425/v426` execute the two-layer chain. Every captured forward boundary in
both layers is exact, but backward is **not accepted**: layer1 dInput differs
at 19 elements and qB at four elements, with propagated layer0 differences.
Keeping all forward checkpoints visible does not remove the discrepancy.
`v427` captures the already-existing layer1 backward outputs to locate the
first derivative edge; this diagnostic does not substitute for the ordinary
uncaptured chain qualification. Latest owned suite: 574 tests, 14 warnings.

`v427` passes with backward-edge capture, which by itself is **not** an
acceptance result. `v428/v429` save post-fence tensor evidence and lowered
IR to compare uncaptured and captured execution. All native gradients are
identical between the runs; only the reference changes. The uncaptured
reference uses `ttnn.pow_tensor(x,1)` in Q/K normalization derivatives,
whereas capturing those derivatives changes lowering to `pow_scalar(x,1)`.
Tensor-valued exponent one has observable FP32 rounding; treating it as an
identity caused the rare differences. The existing RMSNorm kernel already
has a qualified `tensor_power_derivative` contract, so the chain now selects
that mode for head-normalization derivatives. No kernel math was rewritten.
The standalone layer qualifier retains its explicit captured scalar contract;
the chain records its unobserved tensor-power contract separately.

`generated/qwen_v430_chain.json` now passes **two changed-state/input runs**
of the two-layer S320/R32 chain without backward-edge capture: both forward
outputs, both input gradients and all 28 adapter gradients are bit-exact.
The owned suite passes **579 tests**, 14 warnings. `v431` extends the same
uncaptured chain gate to all 28 Qwen3-1.7B decoder layers; until its result
is recorded this is pending, not accepted full-model evidence. Clipping,
optimizer evolution, token/loss edges and public trainer integration still
require their own qualification even if the full decoder derivative passes.

`v431` completed within the watchdog (208.169 seconds total qualification
wall time, including compilation and oracle work; **not a step benchmark**).
All **28/28 real Qwen3-1.7B decoder layers** have exact final forward outputs
and exact input gradients; **392/392 adapter gradients** are bit-exact at
S320/R32/alpha32 rsLoRA. `generated/qwen_v431_chain.json` and matching
telemetry/runtime evidence are authoritative for this one-invocation full
decoder check. `v432` repeats the full chain with changed canonical adapter
state and changed input in the same native executor. This still does not
include token/loss edges, clipping, AdamW evolution or public trainer
acceptance, which remain the immediate integration work.

`v432` completes the two-invocation full-decoder repetition: each invocation
has exact 28 layer outputs, 28 input gradients and 392 adapter gradients,
after changing the actual canonical adapter pages and input. This verifies
the native chain consumes updated state and can reuse its buffers. The
updates here are deterministic test perturbations, **not AdamW steps**.
`generated/qwen_v432_chain.json` and matching runtime/telemetry reports
retain that distinction. The next training integration must reuse the
existing packed clip/AdamW engine and causal-LM edges, then qualify real
evolving updates, resume/export and the actual bucketed chat workload.

`v433` also passes the first-layer S320 gate at **R128/alpha128 rsLoRA**,
twice with changed inputs and adapter state: all 23 forward boundaries and
29 backward outputs are exact. This extends layer-level rank evidence only;
the repeated full 28-layer chain above remains R32, not R128 training.
Evidence: `generated/qwen_v433_r128_layer.json` and matching runtime report.
All device jobs through v433 are terminal. No timed training-speed claim,
new release, default-backend promotion or FlashAttention rewrite occurred.

### Evolving-training integration (in qualification)

`StreamedTrainingEngine` now composes the already-qualified streamed decoder
with the existing packed clipping/AdamW engines and causal-LM loss interface.
It refreshes decoder parameters from the current canonical optimizer state,
retains the optimizer's ping-pong destinations, and rejects overlapping steps
or incompatible state/input replacements. It is not automatically admitted
through the public trainer yet.

The descriptor exporter referenced by the existing geometry cache was missing
from the packaged source. It has been restored using the existing exact AdamW
builder. `v434` successfully generated and strictly loaded descriptors for the
full 28-layer R32/S320 geometry (1,089,536 state rows, 640 scratch-prefix pages,
34,048 gradient pages). This is compile-only descriptor evidence, not proof
of an optimizer update on silicon.

`qualify_streamed_training.py` adds an internal token-to-loss qualifier with
the existing JSONL tokenizer/collator, assistant-only labels, no packing or
truncation, and explicit physical-bucket checks. Its reference mode compares
loss, raw/clipped gradients, parameters and both moments after real updates.
Candidate-only mode is explicitly smoke evidence, not numerical acceptance.
The initial `v435` smoke caught a missing host-embedding-to-device transfer in
the qualifier before forward submission. That transfer is corrected; the
engine now rejects wrong-device/dtype hidden inputs before XLA submission.
`v436` completed with exit zero and the candidate plugin recorded as loaded.
It executes two real token-to-loss/clip/AdamW steps through all 28 layers at
R32/alpha32 rsLoRA, physical S320, context ceiling 4096. Losses are 7.0625 and
4.375; optimizer state remains finite. The fixture contains 21 useful tokens
and five supervised tokens, so this is explicitly not the user's real chat
demo and does not establish natural bucket selection for that dataset.
`v437` completed its first-step comparison, then correctly rejected the run:
loss, all 392 raw gradients, all 392 clipped gradients, all 392 parameters and
all 392 first moments are bit-exact. Second moments are exact for 390/392
tensors. The final layer's gate/up LoRA-B second moments differ at 59/137
elements, respectively, with maximum absolute difference
1.1754943508222875e-38. This is an optimizer underflow-edge investigation,
not a remaining decoder-gradient failure, and is not accepted evolving
training. `v438` captures those mismatched tensors for an isolated AdamW
probe before any numerical implementation is changed.

The first divergent edge is now isolated. `v439` (direct moments program)
and `v440` (full-size serialized moments descriptor with device-layout
staging) reproduce the correct tiny second moments. `v441` then forwards
those exact tensors through the parameter-update phase and reproduces all
196 original mismatches. The error is in the mixed-precision compute
identity copy of already-rounded BF16 moments, not their calculation.
Changing DST mode (`v442`) or unpack flags (`v443`) does not fix it; those
trial changes were removed.

The parameter reader now forwards m/v directly from its already-loaded L1
buffers to their final state regions, completing both transfers before
publishing those buffers to compute. The writer only publishes parameters;
it no longer overwrites the moments with the mixed-precision copy. This
adds no DRAM reads, changes no AdamW arithmetic, and retains the existing
CB drain schedule. `v444` passes all captured values exactly, and `v445`
passes a 4,096-value BF16 exponent/mantissa sweep including underflow edges.
These are isolated gates, not full training acceptance. A focused owned
regression guards the reader/write ownership and transfer-completion order.
The operation identity advances to invalidate old direct-program cache
entries. `v446` exports a fresh full-size descriptor; `v434` remains unchanged.

The first full-size handoff run (`v447`) rejects at step one: loss, raw and
clipped gradients and parameters remain exact, but nonzero moment tiles are
repeated. Generated reader inspection proves TT-Lang lowered a copy from a
still-reserved producer buffer using `get_read_ptr()`, not `get_write_ptr()`.
The one-tile-per-core underflow probe could not expose that double-buffer
addressing error. A checked, local reader adaptation now uses the producer's
reserved back address and verifies read/write completion precedes publication;
unknown generated ABI fails closed. The original compute/register trials
remain removed. Operation identity is now v13.

`v449` exercises 128 varied tiles (two blocks per core) and passes both the
moment arithmetic and exact parameter-phase moment forwarding. An intervening
small `v448` diagnostic reported unexpected pre-handoff moment values despite
identity forwarding; it is retained as failed evidence, not silently accepted.
Repeatability and full-size evolving validation are still required. `v450`
exports the corrected full-size descriptor for the next complete check.

`v451` proves **four complete evolving Qwen3-1.7B training steps** exact at
R32/alpha32 rsLoRA, B1/S320: loss and all 392 tensors in each of raw gradients,
clipped gradients, parameters, m and v match independently maintained
reference state. The corrected descriptor is `v450`. The 20-step gate is
still **not accepted**: step 5 has exact loss and 392/392 raw gradients but
diverges first at gradient clipping, propagating to the update. No decoder
or attention rewrite follows from that evidence. `v452` repeats through step
5 with raw/native-clipped/reference-clipped tensors captured for the isolated
clipping boundary probe. Owned suite is 593/593, 14 warnings.

#### Captured clipping contract reconciliation

`v453`–`v457` isolate step-five clipping without recompiling the decoder.
The old multiply/sqrt and power variants do not reproduce every reference
per-parameter norm. An equal final coefficient alone is not sufficient:
several rejected variants happen to round to that coefficient.

`v458` separately captures pre-root sums and replays the reference root on
those exact sums. Only 294/392 roots match. TTNN source and lowered IR show
that scalar power dispatch is not interchangeable with the native FP32
power spelling: BF16 floating powers select the BF16 polynomial; scalar
exponents 0 through 3 dispatch to iterative multiplication. `v459` selects
the BF16 root polynomial with the FP32 register layout retained and matches
392/392 replayed roots. Pre-root sums still differ; this is not accepted
clipping yet. `v460`–`v463` isolate the square and reject both uncorrected
FP32-destination alternatives.

`v464` proves the reference square with a BF16-destination unary program.
Its packing truncates the square before the reduction, unlike the FP32
program's pack. `v465` explicitly reproduces that boundary locally while
retaining the FP32 register layout. Every positive finite BF16 input is
covered (the 32,768-slot sweep replaces nonfinite inputs with zero), and
all output bits match, including expected overflow outputs. This is a
power-boundary test, not a claim that all those squared values are finite.

`v466` then matches **392/392 pre-root sums, 392/392 individual norms and
the final coefficient** on the actual captured step-five gradients. The
explicit scalar-power contract combines a locally truncated square,
W → FP32 row sums → H reduction, and the BF16 fractional-power polynomial.
All older arithmetic contracts and public defaults remain unchanged.
`StreamedTrainingEngine` explicitly selects the new contract for its
experimental evolving qualification. `v467` starts a new 20-step run with
the unchanged `v450` AdamW descriptor and rejects at step one: loss/raw
gradients are exact, but only 196/392 clipped tensors match. This is not
accepted training. `v468` reproduces all observed per-tensor norms, but the
instrumented reference itself matches only 196/392 training clipped tensors.
`v469` reconstructs `clip_grad_norm_` without retaining intermediate norms
and matches all 392. Its lowered graph uses multiply/sum/sqrt, whereas the
observed-norm diagnostic uses scalar powers. The latter is not the training
reference contract. The BF16 sqrt additionally rounds locally before pack;
the native FP32 form had omitted that rounding. An independent opt-in
BF16-rounding contract is under qualification (`v470` onward). The existing
safe defaults remain unchanged. No performance gate has run.

`v471` and `v472` now reproduce **all 392 actual clipped training tensors**
for the independent step-one and step-five captures, respectively. The
unobserved `clip_grad_norm_` replay also matches 392/392 in both cases.
The opt-in multiply/sqrt contract explicitly rounds both square and sqrt
to BF16 nearest-even before the FP32-program pack, matching TTNN's BF16
operator boundaries. This is distinct from scalar-power's truncated square
contract, which remains diagnostic only. `StreamedTrainingEngine` now selects
the unobserved training contract; old engines retain their existing defaults.
`v473` **passes 20 actual evolving steps with exact tensor-value equality** on all 28 Qwen3-1.7B layers,
rsLoRA R32/alpha32, B1/S320. Loss and every one of 392 tensors in each raw
gradient, clipped gradient, parameter, first-moment and second-moment category
are finite and value-exact at every step. The silicon wrapper terminates with
exit zero. The initial `summarize_streamed_training` verifies the complete artifact and
explicitly labels it internal, not public API acceptance. The tiny fixture
has five supervised tokens and frequently reaches BF16 zero loss; it must
not substitute for the real chat data. `v474` repeats the unchanged full
qualification in a fresh process and fresh model/optimizer state and also
passes all 20 steps. The former `v467` failure remains failed evidence.
No performance measurement is claimed.

Audit correction: these comparators used `torch.equal`, which cannot
distinguish signed zeros. The initial bit-exact wording was therefore too
strong. Neither historical artifact is retroactively rewritten. A strict
byte comparator now verifies metadata, signed-zero distinctions and finite
values; regression tests reject value-only evidence as byte acceptance.
`v475` begins 20 evolving steps on the actual 64-row demo training JSONL with
this strict comparator. It keeps physical S320 explicitly; automatic
256/288/320 switching and the public API are still separate pending gates.
Train data SHA256: `76cb2fe5d25ede136b40462e40a905d494dd9f437e5b308a1300d71a2bd3d3ad`.

`v475` **passes all 20 real-chat evolving steps with strict byte identity**,
including signed zeros, on Qwen3-1.7B rsLoRA R32/alpha32 all-linear, B1/S320.
All 392 tensors in each of raw gradients, clipped gradients, parameters,
Adam m and Adam v match at every step, as does loss. The checked runtime
loads the `v401` PJRT candidate and terminates successfully on silicon.
The 20 selected examples contain 4,950 useful tokens (227–276 per example),
199 supervised tokens and 6,400 physical tokens. Loss starts at 5.625 and
ends at 0.004669189453125, with varying examples and non-monotonic losses.
This is internal native training evidence, not a claim of generalization
quality, public API acceptance or bucket switching. The strict evidence
summarizer accepts the complete report. Public validation, resume, PEFT
export/reload, automatic physical buckets and performance remain pending.

The current real demo inputs were located at
`/home/dniel_israli/model_zoo/demo/data/demo_train.jsonl` and `demo_eval.jsonl`.
The current train file has 64 accepted rows, 15,960 useful tokens, current
tokenized lengths 227–296 (median 244.5), and selects 256/288/320 physical
buckets with a 4096 ceiling. All rows remain separate and untruncated. These
current-file counts differ from the earlier user-provided length summary;
the audit is `generated/qwen_v447_real_data_audit.json`. This is host pipeline
evidence only, not actual demo native training or speed acceptance.

The earlier full owned regression was **588 passed**, 14 warnings,
`generated/qwen_v436_owned_tests.log`; newer counts are recorded above. No production attention kernels were
rewritten, no public native-coverage claim was widened, and no performance
measurement has been substituted for the evolving correctness gate.

### Ordinary-LoRA control: forward-contract investigation

`v476` rejects ordinary LoRA R32/alpha32 on the same real Qwen3-1.7B
S320 workload at step one: loss is byte-identical, 196 A gradients match
(initial zero B), but all 196 B gradients differ. This is not an accepted
ordinary-LoRA run and does not invalidate the accepted rsLoRA `v475` run.
`v477` reproduces the rejection while capturing the last down projection's
already-materialized native product, saved H and actual incoming gradient.
`v478` replays those operands independently: native dX/dA/dB are all strictly
byte-identical to the isolated framework formula, and dB also reproduces the
original native training gradient exactly. Both replays differ from the
full-training reference dB. Thus the isolated unity-scale backward arithmetic
is not the source of this discrepancy.

`v479` compares the existing synchronized layer outputs without retaining
additional reference intermediates. The first divergence is **layer zero
forward**, not backward; all subsequent layer outputs differ. Equal rounded
loss alone had hidden this difference. The lowered `v477` ordinary-LoRA
forward graph concatenates Q/K/V base and A matrices into width 4192, and
gate/up base and A into width 12352. The native planner currently selects
separate base widths and a 3R QKV rank width. This changes TTNN's geometry-
selected K-reduction phases. First-projection boundary qualification is in
progress before changing that planning contract; no attention or backward
math has been replaced. `v480` records the focused first-layer control.

The diagnostic training script now optionally captures last-projection
operands and existing forward outputs, and can save a fresh lowering cache.
These are not timing runs or public API qualification. The isolated saved-H
replay now uses the strict byte comparator and can consume real captured dY.

`v480` locates the first mismatch at Q's saved rank activation; input RMSNorm
is exact, while Q/K/V projection outputs differ. The compiler source explains
the scale-dependent grouping: MatmulWithBiasFusion requires exactly one
matmul branch of an add. At unity scale both branches are matmuls, so this
fusion is rejected and SharedLHSMatmulFusion can combine base and A paths.
That pass requires at least three members and caps concatenated width at
262144. Non-unity scale retains the prior rank-only QKV grouping.

The native forward planner now derives effective base/A reduction widths
from shared-input geometry and the actual BF16 scalar, not LoRA method,
checkpoint identity or sequence special cases. It changes only the existing
K-phase parameters, not any math kernel, attention implementation or storage
growth. The old standalone projection defaults remain unchanged.
`v481` passes every captured first-layer forward boundary with the corrected
schedule and initial ordinary-LoRA state. This historical first-layer report
used value equality; the diagnostic now uses strict byte comparison as well.
`v482` starts the uninstrumented 20-step strict real-data ordinary-LoRA gate.
Focused schedule/projection/saved-rank regressions: **126 passed**.

`v482` **passes all 20 evolving real-chat ordinary-LoRA steps** on
Qwen3-1.7B R32/alpha32, all-linear, B1/S320. Strict bytes (including signed
zeros), finite loss and all 392 raw-gradient, clipped-gradient, parameter,
Adam m and Adam v tensors match on every step. The strict summarizer accepts
the complete terminal-zero artifact. This closes the `v476` control failure;
the failed pre-fix reports remain separate historical evidence. Full owned
regressions including actual forward-builder wiring: **673 passed**, 14
warnings (`generated/qwen_v482_owned_tests_final.log`). `v483` repeats the
20-step rsLoRA qualification in a fresh process on this same runtime source.

Runtime files for this correction (SHA256):

- `runtime/streamed_layer.py`: `be58339e08ddc324f5b1a41f3a5e1bcebe22b4c95042d29018fdda4f5418b2b7`
- `kernels/interleaved_matmul_contract.py`: `9f75a3d59ad168d232f632f106e09ce642d00a7426c2357a0cfac20999d8420e`
- `kernels/tt_lang_native_lora_o_path.py`: `0ef5477d6ba8f229badd3a6ff2de6567a01cad79b4e63cc6d782399812371bb4`

Both acceptance runs remain internal fixed-S320 training, not public bucket
switching, validation, checkpoint/resume/export or performance acceptance.

`v483` terminates successfully and passes the strict 20-step rsLoRA repeat
on the corrected source. All 392 tensors in all five categories and loss
match at every step; the loss sequence also exactly repeats `v475`.
There are now independent ordinary-LoRA and rsLoRA real-chat 20-step gates
on the same forward contract. No hardware jobs remain live after this gate.

### Actual physical buckets over one canonical optimizer

The next integration reuses the accepted `StreamedTrainingEngine` and
`StreamedLayerChain`; it does not add attention mathematics. A bucket view
changes activation geometry and supplies exact per-geometry rotary tables.
Frozen host pages, trainable layout and gradient plan remain shared. The
streamed decoder does not use the legacy gradient arena's scratch prefix for
activations, so its original accepted fixed gradient ABI can feed one
`PackedUpdateEngine` across every bucket. No moment handoff, parameter reload
from an initial snapshot or per-bucket Adam step counter is introduced.

`BucketedStreamedTrainingEngine` selects from the actual input tensor's S,
keeps the context ceiling separate, and rejects shapes outside the selected
plan. New chains share immutable frozen device operands; their trainable
destinations and activations have independent ownership/seed namespaces.
Switching is rejected while backward/update is pending. An inference-only
forward consumes current parameters without leaving saved backward state.
CPU tests cover 128 through 8192 views, unchanged gradient bytes, shared
frozen storage, private destinations, bucket reuse after updates, validation
state and rejection of unplanned shapes. The initial owned suite passes
686 tests (14 warnings); additional evidence-verifier tests follow.

`v485` starts 64 evolving real-chat rsLoRA steps using selected physical
buckets 256/288/320 (4096 remains the allowed ceiling). It keeps the real
dataset's deterministic order, rather than reordering examples to force
desired buckets. It compares the actual worker/native sequence against the
selected bucket and checks strict loss/gradient/parameter/moment bytes on
each step. Sixty-four steps were requested to include the longer real rows
absent from the first twenty. This remains internal silicon qualification;
the normal public trainer bridge, validation/resume/export and performance
are not claimed complete by this run.

The full owned suite after worker-shape evidence guards passes **691 tests**,
14 warnings (`generated/qwen_v485_owned_tests.log`). The first real S256
update in `v485` is strict-byte-exact in all five categories (392 each) and
loss. Its actual input is `[1,256]`, with 236 useful / 256 physical tokens;
this is actual worker execution, not a data-plan-only assertion. Later
bucket transitions and the complete run are still pending at this entry.

`v485` is **not accepted as a completed 64-step run**. It completes 61
strict-byte-exact updates across S256/S288/S320, then rejects clipping at
step 62 (S256, loss 0.625). Loss and all 392 raw gradients still match;
all clipped tensors differ and the consequent optimizer updates differ.
The failing tensors are saved in `generated/qwen_v485_failure.pt` for
isolated replay. This is not a bucket hang, a stale-parameter/raw-backward
failure or a reason to rebuild attention. The 61-step prefix is diagnostic
evidence and is not rewritten as successful completion of the requested run.

`v486` reproduces the clipping discrepancy without running the model.
Unobserved `clip_grad_norm_` reproduces all 392 training-reference clipped
tensors; native clipping does not. Its coefficient is 0.15234375, while the
training-reference gradient ratios indicate the neighboring BF16 coefficient
near 0.1513671875. The retained vector-norm diagnostic follows scalar-power
arithmetic and is not authoritative for the unobserved multiply/sqrt path.
`v487` explicitly compares multiply/sqrt boundaries, including the total
norm reconstructed from the native per-parameter norms, to locate the first
remaining reduction discrepancy. No native clipping math changed yet.

`v487` localizes the first discrepancy to the global norm. All 392
per-parameter sums and roots are exact. Reconstructing the compact global
norm from those native norms gives the reference 6.59375, whereas the
native total is 6.5625 (clipping coefficients 0.1513671875 versus
0.15234375). Explicit multiply/sqrt and unobserved `clip_grad_norm_` each
reconstruct all 392 training-reference clipped gradients. No evidence
implicates attention, bucket reuse, or the raw backward.

`v488` tests host-compacted first-row norm tiles with the unchanged HW
reducer. It still returns 6.5625. Compaction alone is therefore **not** a
proven fix; the reference vector-reduction dimension/packing boundary must
also be checked. Host compaction exists only in this isolation diagnostic,
not in training. `v489` tests the W-only reduction with the same BF16 input
bits and separately captures the pre-root sum. Production selection is
unchanged pending silicon evidence.

`v489` proves the missing reduction dimension: a width-only reduction of
the compact norm vector produces the exact pre-root sum **43.5** and exact
total **6.59375**. The HW reducer over the same compact BF16 input is still
wrong. `v490` moves the scalar compaction into the existing global norm
reader: full source tiles are read into one private scratch tile, their
first BF16 words are copied (no floating-point math) into zero-padded vector
tiles with correct 16x16 face addressing, and the W reducer consumes these
tiles directly. Its total is strict-byte-exact to the compact framework
reference. No intermediate vector is written to DRAM or exposed to PJRT.
The scratch reservation is explicitly balanced per invocation. Input
tensor address bindings are retained from the generated reader; unexpected
reader/CB contracts fail closed rather than guessing addresses.

The existing BF16 multiply/sqrt clipping contract now selects this global
reduction. Other arithmetic contracts retain their prior path. `v491`
qualifies the complete clipping owner against the captured step-62 failure,
including all clipped tensors and an independent unobserved framework
reconstruction. Evolving training still requires a fresh complete rerun;
none of these isolated tests accepts the failed `v485` run retroactively.

The final pre-reduction-experiment owned suite was **693 passed**, 14
warnings (`generated/qwen_v485_owned_tests_final.log`). This count does not
qualify subsequently edited diagnostic/reduction source.

`v491` completes successfully: coefficient, all 392 individual norms and all
392 clipped gradients are strict-byte-exact against the captured step-62
reference. The independent unobserved framework reconstruction also matches
392/392. The full owned suite on the corrected source passes **710 tests**,
14 warnings (`generated/qwen_v491_owned_tests.log`). New host regressions
cover generated-binding preservation, fail-closed reader changes, scalar
counts with tile tails, scratch lifecycle and opt-in arithmetic selection;
they do not substitute for numerical silicon qualification.

`v492` starts a fresh 64-step evolving real-chat run with physical buckets
256/288/320 and a 4096 context ceiling. Its source and arithmetic remain
fixed throughout the run. Outputs are `generated/qwen_v492_buckets.json`,
`generated/qwen_v492_buckets_runtime.json` and
`generated/qwen_v492_buckets_telemetry.json`, with stage markers in
`generated/qwen_v492_launcher.log`. No performance timing is claimed from
this oracle-heavy run. Public trainer integration, validation, resume/export
and broader Qwen geometry gates remain open.

The corrected norm source hashes for this run are:

- `tt_lang_gradient_l2_norm.py`: `2c82f956f1ed6f278422f3b8300a9ca9cd97b381bab609203c8dabb9917a2256`
- `gradient_l2_norm_compute.cpp`: `02077b3c0c600323981e99157825f9bb307ec975972c7966c345275dc3944fda`
- `compact_norm_reader_body.cpp`: `cb52b96db6dd95bfbfa1081cbfa55eb0e593a2702f5217130f5338845f84c119`
- `tt_lang_packed_gradient_clip_owner.py`: `5a6069a205862625500cf0feca4f2d8879a8c54833d924e576801c834f91b27a`

### Remaining acceptance gates

**`v492` completes and passes all 64 evolving real-chat updates.** The
validator was run with `--minimum-steps 64`; loss and all 392 tensors in each
of raw gradients, clipped gradients, parameters, AdamW first moment and
second moment are byte-identical and finite at every step. Actual worker
and native execution use S256/S288/S320. The former step-62 clipping
failure is fixed in the evolving trajectory, not just isolated replay.
The dataset consumed 15,960 useful tokens and 17,024 physical tokens:
45 S256 steps, 18 S288 steps and one S320 step. The PJRT candidate was
verified loaded, its launcher completed, and the
silicon job exited zero. The corrected norm source hashes listed above
were unchanged. This is internal training acceptance, explicitly **not**
public TTTrainer, validation, resume/export or performance acceptance.

While `v492` uses its explicitly qualified `v450` optimizer descriptions,
the automatic descriptor resolver was audited before public integration.
Previously it matched only geometry and could select a pre-fix AdamW
description. It now requires the current owned AdamW source fingerprint
and verifies all four serialized phase payload hashes. New cache directory
keys use physical optimizer geometry plus that fingerprint, not model
identity; old bundles remain untouched and are not relabeled as fresh.
The compile-only exporter records provenance and rejects source changes
during export. This does not prove runtime portability or numerical
qualification, which remain separate gates. `v450` stays an explicit
historical silicon authority; it has not been retroactively given metadata.

The post-cache-guard owned suite passes **721 tests**, 14 warnings
(`generated/qwen_v493_owned_tests_final.log`). An earlier local test run
had three test-fixture placement errors; its failed log is retained in
`generated/qwen_v493_owned_tests.log`, and the corrected complete rerun is
the test authority. No engine/kernel source used by `v492` changed.

After `v492` terminated, `ResidentTrainingOps.forward_loss` was connected
to the bucket-selection interface: it chooses the actual input bucket,
normalizes against that physical shape (not the 4096 ceiling), and records
physical shapes separately without mutating the persistent plan. Legacy
fixed-shape engines retain their existing normalization behavior. The public
loop adapter's CPU tests exercise forward/backward/clipping/update across
256/288/320/256/288 with one evolving canonical state; labels, including
assistant-loss masks, are unchanged. Unplanned buckets and mid-step bucket
switches fail rather than silently repadding. These are plumbing tests with
fake numerical operators, not public silicon acceptance. The full suite
passes **726 tests**, 14 warnings (`generated/qwen_v494_owned_tests.log`).

Next public integration work is still explicit: create the streamed executor
from the dataset's physical plan (the current worker builds its fixed
executor before preparing data), use fresh provenance-checked optimizer
descriptions, report actual execution family/call evidence without labeling
the chain monolithic, connect validation/resume/export, and qualify the
normal public API on silicon before broadening default admission.

### Public streamed construction and descriptor provenance — 2026-09-13

The public worker already owns a PJRT device before constructing its
executor. Automatically spawning the older TTNN descriptor exporter there
would open a second device session. The existing TT-Torch bridge already
supports device-less TT-Lang compilation, so the packaged
`runtime/descriptor_builder.py` reuses that bridge with Blackhole metadata
and the existing four AdamW phase owners. It allocates no state tensors and
opens no device. This is program-description construction, not model
executable caching or a compiler/startup optimization project.

`v495` and the resolver-driven `v496` generate all four phase payloads
**byte-for-byte identical** to the `v450` descriptions used in the accepted
64-step run. Both commands made `ttnn.open_device` raise if called and
completed successfully. The four canonical payload hashes remain those in
the original `v450` manifest. `v496` is in
`generated/qwen_v496_public_cache/generated/descriptor_cache/f6b772171b9b60cf6259ed1c51764a28bf1843d45415902401ae87e88c726f77/`;
its log is `generated/qwen_v496_builder.log`. The resolver now generates
through package code, without a development exporter path, subprocess,
PYTHONPATH modification or a second device session. The owned-source cache
key also covers the metadata builder and provenance implementation.
Historical descriptions are not retroactively rewritten or relabeled.

`runtime/streamed_executor.py` now constructs the existing streamed engine
behind the public loop-compatible executor interface. The dataset report
exposes the actual planned physical bucket set; the factory chooses its
stable optimizer ABI from the largest **used** bucket, not the unused 4096
ceiling. Packing uses `streamed_v2` and no dense mask, verifies all adapter
bytes, resolves fresh descriptors, and keeps exact per-bucket host RoPE
tables and one canonical optimizer. Projection bias, non-square query
clipping and target subsets remain explicitly unqualified in this
integration. No default admission has been widened.

Reports identify this engine as `streamed_resident` with a host layer
scheduler. Custom-call/program counts are **unknown**, not guessed from
wrapper counts and not reported as one monolithic call. Physical checkpoint
identity includes the bucket set and optimizer gradient prefix. The source
hash must be supplied explicitly; the public qualification contract is
still marked pending. Factory tests use real small PEFT models and CPU
packing, with fake numerical engine construction; they are not silicon
acceptance. The full suite passes **742 tests**, 14 warnings
(`generated/qwen_v498_owned_tests.log`).

The next wiring steps are now localized:

- The existing `native_experimental` model-loading branch selects older
  per-projection owners. Add a semantics-driven experimental route to this
  factory; retain default admission until the public workflow is qualified.
- Prepare the dataset before constructing this executor, and consume its
  actual physical plan. Keep the existing fixed-owner path unchanged.
- Make worker metrics reflect multiple physical buckets rather than the
  last active bucket, and exclude late bucket compilation from performance
  evidence. Reuse the existing per-bucket measurement helper.
- Add resident validation using inference-only forward, then qualify the
  normal TTTrainer train/checkpoint/resume/export/reload workflow against
  the precision-corrected PJRT candidate. That candidate remains separate
  from the bundled plugin; no release or default runtime replacement has
  occurred in this tranche.

1. Retain R8/R13/R16/R32 as regression authorities rather than restarting
   their now-passing numerical work. Extend resume/export and normal public
   admission only with their explicit qualification evidence.
2. Preserve the now-proven full streamed layer chain, packed clipping/AdamW
   and causal-LM edges (20 real-data steps for both methods at S320, plus
   64 exact rsLoRA bucketed steps). Connect the public resident
   training interface. Extend non-square query clipping and projection
   bias semantically where needed; existing guards must not simply disappear.
3. Restore full-model sequence coverage with bounded streamed attention.
   S256/S288/S320/S512/S1024/S4096 are qualification points, not separate
   kernels. The legacy packed owner remains a one-rank-tile ABI; ranks above
   32 also require genuine owner support, not a widened planner allowlist.
4. Qualify the actual Qwen3-1.7B chat/assistant-loss workload through public
   physical buckets, validation, repeated training, exact resume and PEFT
   export/reload. The tiny single-text fixture is not that demo.
5. Consolidate proven numerical/execution choices into normal semantic
   planning, extend target/checkpoint coverage, then measure synchronized
   full-step performance after correctness gates. Preserve the safe default
   until acceptance; never label safe/hybrid or diagnostic-only coverage a
   completed native Qwen family.

### Public streamed smoke completed — 2026-09-13

`generated/qwen_v502_public/PUBLIC_NATIVE_DEMO.report.json` records a
completed **normal FastTTModel/TTTrainer two-step run** on the real Qwen3
chat train/evaluation files, rsLoRA R32/alpha32/all-linear, context 4096.
The two actual training batches used S256. Losses were 4.96875 and 3.75;
validation completed before, during and after training (final 0.43218994140625).
The run wrote two step checkpoints and a PEFT adapter with tokenizer resources.
This proves creation, not yet exact resume or adapter-reload continuation.
The separately selected precision-corrected PJRT plugin was actually loaded
and completed, as recorded in `worker_pjrt_runtime.json`. Some dependencies
still resolve to the development environment: this is not clean-wheel proof.

The new public route is explicitly `native_experimental`, selected by
canonical architecture/geometry and adapter semantics. Default auto admission
is unchanged. The worker now prepares physical data geometry before building
the streamed executor, admits validation buckets too, and uses inference-only
validation without replacing canonical optimizer state. The factory receives
a full source SHA256 in addition to the existing shortened cache identifier.
Reported execution is a streamed chain with a host layer scheduler, not a
monolithic full-model program. Late first-use bucket steps are excluded from
steady-step summaries; this smoke is not a performance authority.

The public qualification driver now accepts evolving-state audits, explicit
checkpoint resume, an interruption boundary and PEFT reload using the existing
public APIs. The post-change full owned suite passed **755 tests**, 14 warnings
(`generated/qwen_v503_owned_tests.log`). Legacy fixed-owner timing metadata is
preserved. The next run, `v504`, exercises all 64 real examples with public
state audits and periodic validation. Its result must be checked separately;
the completed two-step smoke does not stand in for that acceptance.

`v504` has now completed all **64 public evolving steps** through the same
native streamed path. All 64 loss observations and physical bucket choices
match `v492`; 15,960 useful tokens occupied 17,024 physical token slots.
All 64 steps captured 392 hashes in each gradient/parameter/moment category.
Final parameters and optimizer sections are finite. Validation ran initially,
every 16 updates and finally; final validation loss is 0.075439453125. The
public run wrote step-32/step-64/final checkpoints and a normal PEFT export.
Evidence: `generated/qwen_v504_public64/training_metrics.json` and
`PUBLIC_NATIVE_DEMO.report.json`; launcher exited zero and candidate-runtime
evidence records completion. The native run's hashes are now an uninterrupted
resume authority. This does **not** retroactively turn the loss-only comparison
to the historical internal report into a full tensor-hash comparison.

Final trainable digest:
`a172ee0983663ba7bdef3759f53cebc890770d36920344221489eb9c41a173f4`.
Final logical optimizer digest (parameters/m/v):
`e1322ce169bb76238bb1765181d9d86106e09f9797f9a595245833c174054ff0`.
No audited timing is accepted as performance evidence. `v505` is the separate
fresh-process public resume from the saved step-32 checkpoint to step 64;
its acceptance requires the suffix state comparison, not merely completion.

**Fresh-process public resume is accepted for this workload.** `v505`
completed steps 33–64 from `v504`'s step-32 checkpoint. The existing general
resume verifier accepted all checks, including dataset order, LR, loss,
every evolving raw/clipped gradient, parameter and m/v hash, final live
state digests and the independently read serialized final checkpoints.
There were 32 compared continuation steps, with 392 tensors per category.
Evidence: `generated/qwen_v505_resume_comparison.json`, both runs' metrics
and final checkpoints, and `generated/qwen_v505_comparison.log` (exit zero).
This proves restart continuation at that physical-data boundary, not all
ranks, target subsets or long sequences. The full owned suite now passes
**759 tests**, 14 warnings (`generated/qwen_v505_owned_tests.log`), including
four qualification-driver tests that only check public argument forwarding.

The next independent public run, `v506`, reloads the PEFT export and trains
20 steps with a fresh optimizer. Adapter-only reload is intentionally not
optimizer resume. Its initial adapter hash must match the exported state;
do not infer this solely from successful model construction.

The `v506` driver stopped **before device compilation** because it supplied
both an already-loaded adapter and `adapter_config`; the public API correctly
rejected this. The corrected qualification driver leaves the imported PEFT
topology/scaling untouched, passes no replacement adapter to TTTrainer, and
explicitly selects the experimental execution flags on the imported model
plan. Automatic reload admission remains unchanged. The failed log is retained.

`v507` completed **20 public native updates after PEFT reload**, validation,
checkpoints and re-export. The initial device trainable hash exactly equals
`v504`'s exported final hash, and initial validation equals the prior final
validation (0.075439453125). Continued training changed the parameters; final
state is finite and its serialized checkpoint matches the live audit.
`generated/qwen_v507_reload_verification.json` is accepted by the existing
reload verifier (all checks true). This is fresh-optimizer adapter continuation,
not optimizer resume; the separate `v505` evidence covers exact resume.

The full owned suite remains **759 passed**, 14 warnings after the driver
fix and audit export addition (`generated/qwen_v508_owned_tests.log`).
`qualify_streamed_training` now emits CPU tensor hashes only after each
existing full native/reference byte-exact comparison passes; this adds no
device captures or numerical changes. `v508` replays 64 evolving reference
comparisons with these hashes so the completed public `v504` run can be
compared tensor-for-tensor, not just loss-for-loss. Its active result is in
`generated/qwen_v508_reference_hashes64.json`, with distinct launcher/runtime/
telemetry evidence. It is not accepted until all 64 comparisons and the
public hash comparison pass. No performance or whole-family closure is claimed.

### Remaining geometry wiring audit — 2026-09-13

Read-only inspection during the frozen `v508` replay identifies concrete
reuse opportunities rather than a need to rebuild attention:

- Cached Qwen3-0.6B configuration has hidden width 1024 and query width
  16 x 128 = 2048; Qwen3-4B has hidden 2560 and query width 32 x 128 = 4096.
  The generic packed gradient arena already accepts `query_features` and
  correctly gives O-A and Q-B their distinct shapes. However,
  `PackedUpdateEngine` explicitly rejects non-square queries and its clipping
  builder/grouped norm plumbing still assumes query width equals hidden.
  This is a specific missing optimizer-layout connection, not proof that
  the attention algorithm needs replacement. Norm order and physical offsets
  must be independently qualified after connecting it.
- `build_tt_lang_native_lora_projection_forward` already admits logical ranks
  through 128 and selects a shape-aware wider-rank matmul schedule. The native
  frozen-LoRA backward builder accepts tiled physical rank and independent
  logical rank; the packed state and optimizer arena are rank-scalable too.
  The public streamed route's rank-32 ceiling is an explicit qualification
  guard, not evidence of a fundamental one-tile limit in all these components.
  Wider-rank full-chain correctness remains unproved and the guard stays.
- Q/K/V bias tensors are already present in streamed packing. The older
  native frozen-linear owner contains an explicit BF16-base, bias-add,
  LoRA-add rounding contract. The newer streamed layer rejects bias and its
  projection composition does not consume those operands. Reuse and test
  those established boundaries; do not merely remove the guard or assume a
  fused FP32 bias epilogue is bit-identical.
- Full streamed backward still requires all seven projection roles. A target
  subset needs frozen input-gradient propagation for inactive projections,
  correct active-only norm semantics and canonical inactive slots; forward's
  existing `lora_active` switch alone does not establish this capability.

These findings are source/configuration evidence, not new silicon acceptance.
The original source remains unchanged during the evolving replay.

### Full public evolving numerical comparison accepted — 2026-09-13

`v508` completed all 64 native/reference steps with strict finite byte
equality. The public evidence join in
`generated/qwen_v509_public_exactness.json` accepts **all 64 public `v504`
steps**, loss and 392 tensors in each of the five state/gradient categories,
with matching actual S256/S288/S320 order and useful/physical token counts.
The reference input SHA256 is
`bc7e2bd9dcf6357200721062ebb44686c42afc7dc5666c29ff3dd2fc312dadea`;
the public metrics SHA256 is
`93a0f5ced70949b6aa23ef376cd670bf70b0c59cc572bfdb592340af86421fb8`.
The replay process exited zero and the explicitly selected PJRT candidate
records actual loading and completion. This closes the earlier loss-only
evidence gap without relabeling the historical report.

The verifier rejects incomplete reference or public runs, omitted tensor
categories, state mismatches, reported fallback and mismatched actual data
geometry. Its scope remains one configuration's public evolving numerical
contract; it explicitly does not accept performance, physical call ownership
or the entire model family. Twelve focused verifier tests pass; the full
owned suite is **771 passed**, 14 warnings (`qwen_v509_owned_tests.log`).
Runtime source stayed frozen throughout this replay. Subsequent geometry
extensions must retain these artifacts and independently qualify their paths.

### Query-width-aware clipping candidate — 2026-09-13

After the frozen replay completed, `query_features` was connected from
`PackedUpdateEngine` through the packed clipping owner and grouped norm
builder to the existing gradient arena planner. Thus Q-B and O-A use query
width while Q-A/O-B retain hidden width. No C++ arithmetic, norm ordering,
global compaction or AdamW phase changed. Non-square geometry enters operation
identity; omitted/explicit square geometry preserves existing identifiers.
The public streamed admission and executor factory still reject non-square
queries until this internal candidate has silicon evidence.

Six new host tests exercise actual parent/child planners, their offsets and
identities, ranks 32/64/128, and the update-engine argument handoff, with inert
runtime decorators. An older test expecting the removed square-only update
guard was corrected: the legacy Transformer ABI still rejects streamed
packing, and the query-aware update engine still requires valid AdamW
descriptors. The initial failing suite is retained in
`generated/qwen_v510_owned_tests.log`; the full corrected suite passes
**778 tests**, 14 warnings (`qwen_v510_owned_tests_final.log`).

The existing device-less descriptor builder generated the non-square geometry
bundle `generated/qwen_v510_nonsquare_adamw`: rows 630784, prefix 320 pages,
19712 gradient pages, no device opened. `v511` is the initial two-step
Qwen3-0.6B rsLoRA R32 reference comparison on real physical chat buckets,
testing this different hidden/query width. It is a smoke/diagnostic gate,
not public or family acceptance; evolving and public qualification follow
only if the first numerical comparisons pass.

`v511` stopped during local-only model loading: the cached Qwen3-0.6B
snapshot contained configuration/tokenizer files but no weights. Transformers
raised `NoneType ... endswith` before engine construction or training; this
is not a clipping failure. The failed launcher/runtime evidence is retained.
The HF CLI fetched the missing files at the existing pinned revision
`c1899de289a04d12100db370d81485cdf75e47ca` (`qwen_v512_download.log`).
The downloaded safetensors SHA256 was independently checked:
`f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`.
`v513` reruns the unchanged two-step non-square numerical smoke with those
weights. No native/default admission changed because of the loading failure.

`v513` completed both non-square smoke updates with strict finite byte
equality: loss and all 392 raw gradients, clipped gradients, parameters,
first moments and second moments at both steps. Losses were 5.59375 and
4.59375. These first two real batches both used S256, so this is not yet
evidence for non-square S288/S320 or public integration. The process exited
zero and `summarize_streamed_training --minimum-steps 2` validates the result.

`v514` is a fresh 32-step replay of the same candidate/reference geometry.
The deterministic dataset reaches S288 and S320 within these 32 updates.
Its evidence is `generated/qwen_v514_nonsquare32.json` with distinct
launcher/runtime/telemetry files. The non-square public guard stays in place
until this evolving gate passes; no engine source is being changed under
the replay.

`v514` completed **32 exact evolving non-square updates** covering actual
S256/S288/S320, with all 392 tensors in each category exact and finite.
The process exited zero and the internal evidence verifier accepts all 32.
The explicitly experimental public route/factory can now construct this
query-aware candidate; automatic defaults, bias/rank/batch/target guards and
the `public_qualification_pending` label remain unchanged. Host factory tests
now exercise both square and non-square real PEFT packing.

A read-only reference audit identified an additional contract distinction:
the internal qualifier constructs its reference optimizer from packed logical
state order (O first), whereas ordinary framework parameter enumeration starts
with Q/K/V. Global norm reduction order can matter, so historical packed-order
comparisons are not relabeled as proof of model-order equivalence. No numerical
mismatch has yet been demonstrated from this distinction.

The qualifier now exposes `--reference-parameter-order packed|model`, retaining
the historical default, validating identical trainable sets and recording the
chosen order and names. `v515` runs a fresh 32-step non-square control with
`model` order before public promotion. Native arithmetic is unchanged.
Evidence: `generated/qwen_v515_model_order32.json` and separate launcher/runtime/
telemetry files. The full owned suite passes **783 tests**, 14 warnings
(`generated/qwen_v515_owned_tests.log`), including explicit reference-order and
topology guards. The remaining public comparison must identify which reference
order it actually proves.

### Model-order reference accepted; fresh public workflow — 2026-09-13

`v515` completed all **32 model-order reference updates** for Qwen3-0.6B,
rsLoRA R32/alpha32, with actual S256/S288/S320. Loss and all 392 tensors in
each raw-gradient, clipped-gradient, parameter, first-moment and second-moment
category are finite and byte-exact. The internal summary verifier accepts the
run; this does not retroactively change older packed-order reference evidence.
Reference report SHA256:
`2b366b57a966315156250e73399de6225ab42bed8784202d1fb574fa7a8f0d2d`.

The new bounded `qualify_public_streamed_workflow` orchestrates the existing
public driver in separate sequential processes: train 32, compare every evolving
state against that reference, resume the midpoint checkpoint to step 32, then
reload the exported PEFT adapter and train 20 further steps with a fresh
optimizer. Any failed gate stops the sequence. Each process must report actual
streamed native execution without fallback and completion with the selected
PJRT binary. It does not accept performance or whole-family completion.

The full owned suite passes **795 tests**, 14 warnings
(`generated/qwen_v516_owned_tests.log`). The fresh silicon workflow was launched
at `generated/qwen_v516_public_workflow`; its `WORKFLOW.report.json` is the
authority for current progress, not this launch record. Runtime source remains
frozen while it executes. No default native admission or bundled plugin was
promoted by these checks.

Read-only follow-on bias audit: streamed packing and `StreamedLayerOperands`
already transport Q/K/V bias slots, but `StreamedLayerForward._projection`
does not consume them and explicit admission currently rejects bias. The
artifact-v4 composition layer already accepts `ttnn.linear`; the existing
resident attention forward owner uses `bias_rank1` and
`reference_dram_schedule` for separate biased Q/K/V projections. Historical
`v163/v164` silicon evidence specifically requires bias before the final BF16
base pack, not adding bias after an already rounded base matmul. Therefore a
plain post-matmul `ttnn.add` is not an established exact implementation.
The next bias extension should reuse that linear composition contract, retain
the bounded streamed destinations and independently qualify the resulting
forward and evolving gradients. No new attention algorithm is needed and no
bias capability has been admitted based on this source audit alone.

### Qwen3-0.6B public correctness workflow accepted — 2026-09-13

`v516` completed with process exit zero. The workflow report accepts all three
gates: 32 public evolving steps versus the model-order reference (392 exact
tensors per category), exact checkpoint resume from step 16 through 32,
and standard PEFT export/reload followed by 20 finite updates that change the
imported parameters. Resume includes every evolving suffix state and final
serialized parameters/optimizer; reload verifies imported bytes and serialized
final state. Validation ran through the public trainer during these stages.

All three independent processes record the identical runtime source SHA256
`2c5b376fcfd8111cd0865324b4d285989cb29df531534807c78ac5b3ba653d85`
and actual completion with PJRT candidate
`6aba98b770415aeec79753072c21d247f8d4309bf4b004d1ed80e7d0bbcaec22`.
Authoritative reports are under `generated/qwen_v516_public_workflow/`:
`WORKFLOW.report.json`, `evolving.json`, `resume.json`, and `reload.json`.
No source change was made to the execution path during the workflow.

This accepts the explicit experimental public correctness workflow for one
additional query geometry, not automatic/default admission, arbitrary ranks,
performance, emitted call ownership, or whole-family closure. Timing includes
audits and must not be reused as a clean performance authority.

Next is `v517`, a fresh 64-step model-order reference control for the original
Qwen3-1.7B rsLoRA R32/alpha32 chat workload. It preserves the current numerical
source and existing descriptor bundle and will be joined to the existing public
64-step evidence only if all strict evolving comparisons pass. This does not
rewrite the earlier packed-order reference contract.

### Long-sequence input preparation — 2026-09-13

While `v517` runs against frozen numerical source, a new CPU-only fixture
preparer reuses the actual chat tokenizer and public dataset collator to build
deterministic synthetic chat inputs at S128/S256/S288/S320/S512/S1024/S4096.
`generated/qwen_v518_long_chat_inputs/manifest.json` records byte hashes,
supervised/useful/physical token counts and observed worker input shapes.
For the cached Qwen3-0.6B tokenizer each input fills its requested sequence
exactly, without truncation or independent-example packing. The helper rejects
invalid tiled lengths, unsuitable tokenizer length jumps and all-ignored loss.
Twelve focused host tests pass. These are input-geometry tests, not native
execution, memory, performance or model-quality acceptance; the manifest says
`silicon_qualified=false`. They will allow the next longer-sequence runs to
exercise genuinely long content rather than merely repadding short chats.

The bias audit additionally found that the internal layer reference itself
currently calls biasless `F.linear`. Before qualifying biased models, both
the reference and native consumer must consume the packed Q/K/V bias. Existing
Qwen3 references are biasless and unaffected; no live reference code was
modified during `v517`.

After the fixture helper/tests were added, the complete owned host regression
suite passes **807 tests**, 14 warnings (`generated/qwen_v518_owned_tests.log`).
The actual tokenizer/collator preparation also exited zero for all seven
requested lengths. No device process was started by input preparation.

Capacity audit for later fitting-checkpoint qualification: the streamed chain
uploads the full frozen page arena into a constructor-local device tensor,
then copies each layer into individual materialized operands. The original
device arena is not retained as an engine attribute after construction, but
its lifetime overlaps all layer copies during construction. Thus peak upload
memory can exceed steady-state frozen storage. This is a source-level lifetime
finding, not a measured OOM; a future failure at this boundary must not be
classified as genuine single-card model capacity without checking this
avoidable overlap. Compatible sequence buckets already share the materialized
layer operands rather than uploading another frozen model.

### Original demo model-order contract accepted — 2026-09-13

`v517` completed **64 exact evolving updates** for Qwen3-1.7B rsLoRA
R32/alpha32, all-linear, actual S256/S288/S320 chat buckets. The model-order
reference, including the formerly problematic step-62 clipping, matches loss
and all 392 tensors per gradient/clipped-gradient/parameter/moment category.
The process exited zero. The strict public evidence join also accepts every
step of the existing `v504` public run against this model-order authority:
`generated/qwen_v517_public_model_order_exactness.json`.

Reference report SHA256:
`be22d93372ce8fe2b4e8f188af44117c60fcbf81624343947d297db25ff86ed0`.
Public report SHA256 remains:
`93a0f5ced70949b6aa23ef376cd670bf70b0c59cc572bfdb592340af86421fb8`.
The old packed-order reports remain distinct. This new join establishes the
additional numerical reference contract, not a new same-source public run or
timing authority. No numerical kernel was changed to obtain it.

Next, `v519` runs two complete reference-compared Qwen3-0.6B R32 updates on
the tokenizer-verified S512 fixture. The existing device-less builder produced
`generated/qwen_v519_s512_adamw` (rows 630784, prefix 512 pages, gradients
19712 pages, `device_opened=false`). The execution uses the unchanged streamed
engine; longer sequence support is not being added as a separate owner.
This initial full-model smoke is not public evolving or performance acceptance.

### Full-model S512 smoke accepted — 2026-09-13

`v519` exited zero and completed both Qwen3-0.6B rsLoRA R32/alpha32 updates
on genuine 512-token chat input. Both losses and all 392 tensors per raw
gradient, clipped gradient, parameter, first-moment and second-moment category
are finite and byte-exact against the model-order reference. Runtime evidence
confirms the same explicit precision candidate loaded and completed.
`generated/qwen_v519_s512_smoke2.json` is accepted by the strict internal
summary verifier at minimum two steps. No sequence-specific owner, new
attention algorithm or numerical kernel change was made for this geometry.

The existing attention planner regression covers this exact head geometry
(16 query heads, 8 KV heads, head dimension 128): it reports 167936 CB bytes
per core throughout S128 through S8192, while streaming iterations increase.
That is planner/source evidence, not a new hardware peak-memory measurement.
The two-step full-model result is a generalization smoke, not the required
longer public evolving/workflow/performance qualification.

`v520` next runs the same two-update full-model comparison at S1024 using
the already prepared real-length synthetic chat and device-less descriptor
bundle `generated/qwen_v520_s1024_adamw`. It uses the identical streamed
implementation and remains a smoke until its comparisons actually pass.

### Full-model S1024 smoke accepted; biased projection integration — 2026-09-13

`v520` exited zero: both complete Qwen3-0.6B rsLoRA R32 updates at actual
S1024 are finite and byte-exact for loss and all 392 tensors per gradient,
clipped-gradient, parameter and moment category. The explicitly selected PJRT
candidate records actual loading/completion. The strict internal verifier
accepts `generated/qwen_v520_s1024_smoke2.json`. This extends the unchanged
sequence implementation; two steps are not longer public acceptance or timing.

After that process terminated, biased Q/K/V transport was connected in the
internal streamed layer. The projection owner now has an optional seventh
bias operand, separate operation identity and rebased private tensor indices.
It reuses `ttnn.linear` with the existing rank-one bias/reference-DRAM schedule,
preserving bias inside the base linear before adapter addition. Biasless ABI,
program sequence and reduction selectors remain unchanged. No new C++ math or
attention algorithm was added. The shared-input width selector excludes biased
base linears from unity-scale matmul fusion while retaining eligible A groups.

The internal layer reference now consumes those same frozen bias values through
`F.linear`; this is necessary to avoid a falsely biasless reference. Public
bias admission and the public executor factory still reject bias pending
evolving silicon qualification. A Qwen2.5-0.5B descriptor bundle and synthetic
chat inputs were prepared from its config/tokenizer, without opening a device.

Seventeen new host tests cover descriptor operand indices, rounding placement,
biasless compatibility, input guards, semantic projection handoff, shared-input
geometry and actual CPU reference bias consumption. The first full suite had
two failures because an old hand-built test shape omitted `has_bias`; that
fixture now explicitly declares its existing biasless contract. Initial
evidence is retained in `generated/qwen_v521_owned_tests.log`.

The corrected full owned suite passes **824 tests**, 14 warnings
(`generated/qwen_v521_owned_tests_final.log`). `v521` now runs two complete
Qwen2.5-0.5B rsLoRA R32/alpha32 S128 reference comparisons using the prepared
synthetic chat. Runtime source is frozen for this run. Its authority will be
`generated/qwen_v521_biased_smoke2.json`, not the host tests or this launch note.

`v521` failed at the first projection's operation registration, before any
biased numerical comparison: the installed TT-Lang decorator requires static
positional arity, whereas the new entry used `*tensors`. Its DPS contract also
requires all inputs before outputs. The corrected entry has five inputs
(including bias) followed by two outputs, with all public/private indices
rebased consistently. The biasless entry again exposes six named arguments.
The biased operation identity advances to `bias-v2`; no math changed.

Host builder tests now invoke the installed `_normalize_arg_roles` and
`_positional_arg_count` validators instead of bypassing registration checks.
All **824 tests pass**, 14 warnings (`generated/qwen_v522_owned_tests.log`),
and `git diff --check` is clean. The failed run remains recorded as failed.
`v522` repeats the same two-update Qwen2.5 workload in a fresh process with
this wrapper correction; source stays frozen while it runs.

`v522` progressed past registration but failed TTIR-to-TTNN lowering before
numerical execution: `native TTNN linear bias_rank1 requires a [1, N] operand`.
The canonical packed bias is a 32-row broadcast tile, whereas the existing
linear descriptor requires its logical first-row view. The streamed consumer
now passes `bias[:1]`, retains the packed frozen representation, and validates
logical `[1,N]` at entry. Identity advances to `bias-v3`. This is an operand
layout correction, not new numerical math or a compiler patch. Host tests
verify the view's values/storage and reject the wrong logical bias shape.

All **824 tests pass**, 14 warnings after that correction
(`generated/qwen_v523_owned_tests.log`). `v523` is the fresh two-step retry of
the identical Qwen2.5 configuration; failed `v521/v522` artifacts are retained
and are not counted as numerical passes.

`v523` executes full native forward/backward but **fails first-step numerical
equality**: native loss 0.79296875 differs by 0.01953125; all 168 initial
zero A-gradients match, but the 168 B-gradients do not (largest absolute
difference 2.5419921875). Values are finite. Clipping and optimizer comparison
were not reached. Thus fixing operand registration/layout did not establish
biased-model numerical support, and public admission remains disabled.

`v524` uses the existing first-layer boundary qualifier with initial adapter
parameters and the actual compiled activation reference to locate the earliest
divergence. It captures boundaries separately from any performance claim; no
numerical kernel is being adjusted speculatively from the full-model loss.

`v524` identifies the first forward divergence as **Q projection**. Input,
first RMSNorm and Q/K/V rank-space projections are all byte-exact. Biased Q/K/V
outputs differ (maximum absolute differences 0.25, 0.5, 0.0009765625 on this
captured input). This rules out the input norm and first LoRA matmuls as the
initial cause; it does not yet prove whether reduction or bias rounding differs.
The capture is `generated/qwen_v524_biased_layer.pt`.

`v525` compares eager biased linear, an explicitly materialized BF16 base
followed by bias, and the actual TT-compiled PEFT-shaped projection on that
same captured input and frozen checkpoint weights. Comparisons are against
both captured reference and native outputs. It is a numerical-contract
diagnostic, not a new training reference or production change.

`v525` completed: the native biased Q/K/V outputs are byte-exact with isolated
eager `F.linear` on the captured inputs. Neither isolated eager linear, an
explicit BF16-base-then-bias boundary, nor a separately TT-compiled projection
matches the captured full reference graph. Therefore simply moving bias after
the base pack is not a justified repair. Graph-dependent execution choices
must be inspected; the compiled-projection result is not substituted as a
convenient reference. `v526` reruns the boundary diagnostic with a fresh
serialized-IR cache to inspect actual reference lowering. Numerical source
remains unchanged and biased public admission remains closed.

### Biased shared-input reduction isolated and first layer exact — 2026-09-13

The completed `v526` emitted reference IR proves that the three biased base
projections fuse into one linear with output width 1152 (896+128+128), while
the A projections form a separate width-96 matmul. The native path previously
selected each base reduction at its individual width. At S128 this changes
the selector's K phase from two tiles to one. The compiler source confirms
the same shared-LHS pass handles both MatmulOp and LinearOp (minimum three
candidates, output-width cap 262144). No model-name routing is needed.

The semantic width selector now handles that separate biased linear group,
and the native linear retains the resulting explicit reduction configuration.
`v527` failed before numerical comparison because the runtime forbids combining
its automatic reference-DRAM marker with an explicit program config. `v528`
removes that conflicting marker; no bias rounding or attention math changed.

`generated/qwen_v528_biased_group.json` records two repeated complete first-layer
forward/backward comparisons on Qwen2.5-0.5B rsLoRA R32 S128: all captured
forward boundaries and backward tensors are finite and bit-exact. Process
exit is zero. This is first-layer evidence, not evolving/full-model acceptance.
The focused host suite passed 110 tests before the marker correction; the
full owned suite is being rerun on the corrected source.

`v529` runs 20 full-model evolving comparisons against model-order clipping
and AdamW using the same synthetic S128 chat fixture. The execution source
remains frozen during the run. Public biased-model admission stays disabled
until full-model correctness is demonstrated.

`v529` completed successfully: 20 evolving Qwen2.5-0.5B rsLoRA R32/alpha32
full-model S128 steps, model-order reference, finite byte-exact loss and all
336 tensors in each raw-gradient, clipped-gradient, parameter, m and v
category. The strict summarizer accepts the completed report. All 825 owned
tests pass on that source (`generated/qwen_v529_owned_tests.log`).

After completion, explicit `native_experimental` admission permits uniform
frozen Q/K/V bias through the same streamed executor. Partial Q/K/V bias,
output/MLP bias, trainable bias, unsupported topology and the existing default
path remain guarded. This is candidate admission for public qualification,
not an assertion that every biased geometry is already accepted.

Real-chat CPU preflight for Qwen2.5-0.5B finds actual S256/S288/S320, 15704
useful versus 16928 physical tokens across 64 examples. The first S320 example
is step 45 with the fixed seed/order. Therefore `v531` runs 48 evolving
model-order comparisons, rather than stopping before the rare longest bucket.
The existing device-less builder prepared the S320 canonical optimizer arena
at `generated/qwen_v530_biased_s320_adamw`; no second silicon job was used.
Public workflow qualification follows only if that real-chat reference passes.

The public-admission regression additions verify uniform frozen Q/K/V bias,
renamed-checkpoint invariance, unchanged auto/default behavior, and rejection
of partial Q/K/V or output bias. The full owned suite passes **828 tests**,
14 warnings (`generated/qwen_v530_owned_tests.log`). `git diff --check` passes.

`v531` completed successfully: all 48 real-chat steps are finite and byte-exact
for loss and all 336 tensors in each of the five comparison categories, using
the model-order reference. Actual S256/S288/S320 all execute, including the
first S320 example at step 45. The process exits zero and the selected PJRT
binary records actual loading and completion. Strict evidence is
`generated/qwen_v531_biased_real48.json`; timings include comparisons and are
not performance evidence.

`v532` now runs the existing public workflow driver against this authority:
48-step public training with validation and PEFT export, fresh resume from
step 24 to 48, then fresh PEFT reload with 20 further updates. Its final
authority is `generated/qwen_v532_biased_public_workflow/WORKFLOW.report.json`.
Until all stages pass, this remains a running public qualification, not an
accepted public biased-model workflow or whole-family completion.

`v532` public training completed all 48 updates, validation and PEFT export,
but the evolving comparison was **rejected** and the workflow correctly stopped
before resume/reload. This is retained as a failed matched-qualification attempt.
The public automatic data planner includes S224 for one short example, while
`v531` manually declared only S256/S288/S320/4096. Bucket-local shuffling therefore
changes which examples occupy S256 steps even before S224 first executes.
The same measured shape order did not imply identical training data: first-step
useful-token counts and loss differ. This is not evidence of a new kernel bug.

CPU preflight using the public plan proves exact first-48 useful-token counts,
physical shapes and full epoch-order hash (`qwen_v533_matched_data_preflight_checked.log`).
The first preflight command had a scalar-vs-nested-list shape assertion error;
the corrected check compares the public nested representation explicitly.

The internal qualifier now offers `--auto-sequence-buckets`, retaining the
dataset's actual complete plan in its evidence. The public verifier additionally
checks recorded deterministic data plans; a regression proves equal measured
shapes cannot conceal a changed bucket/order contract. No production execution,
numerical code, dataset or data-ordering algorithm changed. `v533` reruns the
48-step reference with the actual automatic plan. A fresh comparison can join
that completed authority to the existing `v532` public run; the failed original
comparison will not be overwritten or retroactively relabeled as successful.

`v533` completed all 48 evolving model-order comparisons with the actual public
data plan. The strict public join now accepts **every** check: loss and all 336
tensors per category at every step, physical buckets, useful/physical tokens,
initial state, finiteness and deterministic data-plan identity. Evidence is
`generated/qwen_v533_biased_public_join.json`, joining reference SHA256
`5611b3b5ae94cef737fbc0158f256ed7dcd276916eff6929aa47d9efc4ee69ff`
to existing public metrics SHA256
`842694cb4ac00f47dafeccbbe4fd8b9910f57249ce99a56e2cd0850123e33c4e`.
The original `v532` mismatched-plan report stays failed and unchanged.

The workflow driver can now inspect already-completed training artifacts via
`--completed-train`, requiring native runtime completion and the same strict
reference join before proceeding. This reuses on-disk evidence/checkpoints,
not a PJRT process, model object or live optimizer state. Resume/reload still
start fresh processes. Added tests reject missing runtime completion and
verify artifact inspection never starts a process. All **832 tests pass**,
14 warnings (`generated/qwen_v534_owned_tests.log`).

`v534` uses that completed public training evidence and runs fresh resume and
PEFT reload; its independent report is
`generated/qwen_v534_biased_matched_workflow/WORKFLOW.report.json`.

### Biased-model public workflow accepted — 2026-09-13

`v534` completed with all stages accepted: the existing 48-step public training
matches the corrected model-order reference at every step; fresh resume from
24 to 48 matches every suffix loss, gradient, parameter and m/v tensor plus
the actual serialized final checkpoint tensors; fresh PEFT reload verifies
imported adapter bytes and continues for 20 finite, state-changing updates.
Validation runs and final exports complete through the public trainer.
All three stages report streamed resident execution with no fallback, actual
completion of the selected PJRT binary and the same execution-source SHA256
`9a614381d46abb3b5a714e2de36411d8b69fbf1ce4480079b1bc29d106267ee4`.

This accepts Qwen2.5-0.5B rsLoRA R32/alpha32, B1, all-linear, BF16, real-chat
S256/S288/S320 within a 4096 context ceiling through the explicitly selected
native candidate. The full dataset plan also contains S224, but its example
falls outside these 48 training steps, so this run does not qualify S224.
The audit timings are not performance evidence. Default admission and the
bundled PJRT plugin remain unchanged; this is not whole-family completion.

Next is an ordinary-LoRA R8/alpha8 full-model control on biasless Qwen3-0.6B,
using the existing S128 synthetic input fixture and the same execution source.
Its descriptor is generated through the device-less bridge; no second silicon
process is opened while the public workflow runs.

`v535` is now running that 20-step ordinary-LoRA R8 control in a fresh PJRT
process after `v534` terminated successfully. Evidence destination:
`generated/qwen_v535_ordinary_r8_control20.json` (terminal acceptance pending).
The current exec session is 93756. Do not restart it merely because an
observation times out; inspect the existing process/session and report first.

### Ordinary R8 control accepted; single-short-bucket public fix — 2026-09-13

`v535` completed 20 Qwen3-0.6B ordinary-LoRA R8/alpha8 S128 evolving steps:
finite byte-exact loss and all 392 tensors/category against model-order
clipping/AdamW. This is an internal control on synthetic input, not a public
workflow or model-quality result. The public qualification drivers now carry
ordinary versus rank-stabilized scaling consistently through train and PEFT
reload, without changing the production adapter API or numerical owners.

Public CPU preflight found an independent data-policy issue: automatic
bucketing was disabled when all examples shared one tiled length, even when
that length was far below the context ceiling. An S128 dataset therefore
reported S4096. Automatic bucketing now also enables when a populated tiled
length is below the physical ceiling. It does not pack/truncate examples or
change source order for a single populated bucket. Tests cover uniform short
lengths, full-ceiling lengths, source-order equality and actual collated tensor
shapes. The explicit S128 reference plan is unchanged by this auto-only fix.

`v537` now runs ordinary R8 through the same public train/resume/reload workflow
with the S128 fixture and 4096 ceiling. Actual worker shapes, deterministic
data-plan identity and evolving hashes must match `v535`; inspection alone
does not establish the fix's silicon/public acceptance.

`v537` completed with all public stages accepted. Ordinary LoRA R8/alpha8
matches the 20-step model-order reference, exact fresh resume reproduces
steps 11–20 and serialized final tensors, and standard PEFT reload completes
20 further finite state-changing updates. All three public stages actually
execute S128 with a 4096 context ceiling, no fallback and exact deterministic
data-plan identity. Runtime source SHA256 is identical across stages:
`eac6e7f86316d69f67edf9b339a4f2eab22769eb4f157886d5914e13af17c23c`.
The CPU `data_plan()` before/after probes are preserved in
`qwen_v536_r8_data_plan.log` and `qwen_v537_r8_data_plan.log` under `generated/`;
physical tokens per example change from 4096 to 128 without truncation or
packing. This is a correctness/padding result, not a measured speedup claim.

After `v537` terminated, `v538` started 64 evolving model-order reference
comparisons on Qwen2-0.5B rsLoRA R16/alpha16, real chat and automatic buckets.
CPU preflight confirms S224/S256/S288/S320, with rare S320 at step 45 and S224
at step 56. The canonical physical-rank-32 optimizer descriptor is reused by
geometry, not checkpoint identity. Evidence is
`generated/qwen_v538_qwen2_r16_real64.json`; exec session **24307** is the
existing process to inspect before restarting anything. Execution source is
frozen while this qualification runs. Full public workflow and timing remain
pending for this R16/Qwen2 case.

### Qwen2 R16 public acceptance and wider-rank continuation — 2026-09-13

`v538` finished 64 exact evolving full-model steps, including the rare S224
bucket at step 56. `v539` subsequently passed fresh public train64,
resume32→64 and PEFT reload20. All 336 tensors in each gradient/parameter/m/v
category and every loss match the model-order reference during training;
resume also matches serialized final state. Reference SHA256:
`5224b9077844d75db01ca2164351253de8f29216294df5d23cd95b520be894b9`.
Public authority: `generated/qwen_v539_qwen2_r16_public_workflow/WORKFLOW.report.json`.
All public stages use execution-source SHA256
`eac6e7f86316d69f67edf9b339a4f2eab22769eb4f157886d5914e13af17c23c`.
These are correctness/workflow results, not performance measurements.

`v540` separately qualified public R8/S128 latency as summarized above. The
performance verifier ties the completed worker, runtime binary, source hash,
data contract and adapter configuration to `v537` and excludes audited runs.

`v541` then passed two repeated Qwen3-0.6B rsLoRA R128/alpha128 first-layer
forward/backward comparisons, including nonzero changing B parameters and
all 29 captured backward outputs. The existing wide-rank numerical owners
needed no modification. This is not full-model or public R128 acceptance.
`v542` now tests 20 evolving full-model steps against the model-order reference
on S128 with the geometry-derived R128 optimizer descriptor. The public
R32 admission ceiling remains unchanged pending this result.

`v542` completed successfully: 20 evolving exact losses plus all 392 tensors
per raw-gradient/clipped-gradient/parameter/m/v category, with actual candidate
PJRT completion. This needed no numerical/kernel changes. The scalar rsLoRA
contract here is R128/alpha128, S128 synthetic chat, not a quality benchmark.

The explicit streamed admission now covers the existing projection ABI through
rank 128 and checks actual active A/B ranks against the requested plan. Auto
admission, memory/target/accumulation restrictions and numerical owners are
unchanged. Host regressions cover tiled and tail ranks, outside-ABI rejection,
and rank disagreement; these tests do not establish silicon exactness for
unrun ranks. All 869 owned tests pass. `v543` is the fresh-process public
train20/resume10→20/PEFT-reload20 gate for this R128 configuration, using the
same S128 data fixture and 4096 context ceiling. Public acceptance is pending.

`v543` failed before opening the device: the qualification helper still forced
the old `scalable_full_projection` outer-planner override, whose admitted
candidate set did not contain this R128 request. This is distinct from the
worker's explicit streamed-owner admission. The failed report is retained.
The helper now requests only `native_experimental` for both fresh and reloaded
adapters; the existing worker selects the streamed owner semantically, and the
workflow still rejects safe/hybrid fallback or missing silicon completion.
No production compiler/kernel behavior was changed to bypass the override.
The eight driver regression cases now verify that this obsolete override is
absent. All 869 tests pass again (`qwen_v545_owned_tests.log`).
Fresh public retry `v545` is running, with the original `v542` exact reference.

### R128 public workflow accepted — 2026-09-13

`v545` completed all three public gates: 20 exact evolving steps, exact fresh
resume10→20 including final serialized state, and PEFT reload plus 20 finite
state-changing updates. Validation and adapter exports complete. All stages
report actual streamed resident execution with no fallback and candidate
PJRT completion. Execution-source SHA256 is identical across all stages:
`cfdbc8985893fe47ea2fcc5ea2d72b9e72e6a70376010c0509b3cfdb6bea9d7c`.
Authority: `generated/qwen_v545_r128_public_workflow/WORKFLOW.report.json`.
This accepts rsLoRA R128/alpha128 B1/S128 all-linear BF16 on Qwen3-0.6B with
the synthetic chat fixture and 4096 context ceiling. It is not arbitrary-rank,
long-sequence, quality, performance or default-runtime acceptance.

Next, `v546` tests repeated full first-layer forward/backward for irregular
logical rank 73 (physical rank 96). Its descriptor for subsequent evolving
training was built device-less in `generated/qwen_v544_r73_s128_adamw`.
The accepted R128 numerical kernels are unchanged; this test probes rank-tail
handling before the full-model/public gates.

`v546` was rejected by the diagnostic before backward. Inspection of the saved
capture proved the first reported `q_h` mismatch was shape-only (physical 96
versus logical 73); its 73 real columns match bit-for-bit. The fixture also
added its nonzero-B perturbation to every packed padding lane, injecting
extra rank terms into the candidate that the logical reference excludes.
This fixture is not the real trainer, which keeps padding zero.

The layer and chain diagnostic helpers now perturb only logical A/B values,
differentiate logical trainable views, compare logical H columns and check
zero H padding independently. Regression tests verify ranks 8/32/73/128,
preserved source state, unchanged full-tile perturbation, and rejection of
incorrect output shape/nonzero padding. The original `v546` failure/capture
remain intact. No native numerical code was changed. `v548` reruns the R73
layer gate with the corrected fixture before full-model evolving training.

`v548` completed two repeated exact first-layer forward/backward comparisons
at logical R73 / physical R96, including independent zero-padding checks.
The finalized owned suite passes all 877 tests. `v549` is now the sole silicon
job: Qwen3-0.6B rsLoRA R73/alpha73 S128, 20 evolving full-model comparisons
with model-order clipping/AdamW and the existing device-less descriptor.
Evidence target: `generated/qwen_v549_r73_evolving20.json`. Do not count the
layer gate as public/evolving acceptance. Public workflow follows only if
this full-model gate completes exactly.

`v549` completed all 20 full-model evolving comparisons at R73/alpha73:
loss and all 392 tensors per gradient/clipped-gradient/parameter/m/v category
are finite and bit-exact. No numerical changes were necessary for rank tails.
Public resume/export/reload qualification remains separate and pending.
Before that fresh workflow, `v551` checks ordinary LoRA R128/alpha128 at the
first-layer boundaries: unity scaling changes shared-LHS compiler grouping,
so rsLoRA acceptance must not substitute for this control.
The existing S4096 streamed geometry descriptor has also been prepared
device-less (`generated/qwen_v550_s4096_adamw`); no S4096 silicon claim yet.

### Wide-rank unity-scale reduction reconciliation — 2026-09-13

`v551` rejected ordinary LoRA R128/alpha128: first-layer `q_h` has 10,988
bit mismatches (max absolute difference 0.00390625), unlike accepted rsLoRA.
`v552` replays the captured normalized input/A matrix. The standalone
reference and explicit K1 reproduce the discrepancy; explicit K2 matches
the grouped reference, while K4 still differs. The diagnostic records actual
program configurations, not nominal K flags ignored by the wide-rank selector.

The streamed owner already computes the grouped reference K phase, but the
projection builder ignored it above one rank tile. It now uses an explicit
program only when that phase differs from the standalone geometry's phase.
Matching wide-rank automatic schedules and legacy square owners are unchanged.
Changed custom-call variants receive a distinct grouped-rank version suffix.
The choice uses tensor/reduction geometry, not checkpoint or adapter-method
names. All 881 owned tests pass (`qwen_v553_owned_tests.log`). Full-layer
ordinary-R128 retry is `v553`; evolving/public checks are still required before
accepting this numerical-path extension.

`v553` completed two repeated ordinary-R128 full first-layer forward/backward
checks bit-for-bit after the generic reduction fix. This is not evolving
training acceptance. `v554` now runs R73 through the fresh public
train20/resume10→20/PEFT-reload20 workflow against `v549`, also checking that
the new reduction selection leaves this already-exact rsLoRA geometry intact.
The source is frozen throughout the public workflow. Ordinary-R128 evolving
training and the prepared S4096 gate remain next.

### Irregular-rank public workflow accepted — 2026-09-13

`v554` passed all public gates: R73/alpha73 rsLoRA B1/S128 all-linear BF16,
20 evolving exact steps, exact fresh resume10→20 including serialized final
state, and standard PEFT reload followed by 20 finite state-changing updates.
All three stages report streamed resident execution without fallback, actual
candidate PJRT completion, and identical execution-source SHA256
`adbb9ec4ade83c7570b4301ffc15a49507248d1826750d5ffd48e8695bc7051a`.
Authority: `generated/qwen_v554_r73_public_workflow/WORKFLOW.report.json`;
reference SHA256: `73bcbdd1d4bd2a701b23d1efbf9648eac8a2cd6ea99a1eb470a376fb3c7a8396`.
This is real public workflow coverage for a partially filled rank tile, not
arbitrary-rank/sequence or performance acceptance.

`v555` is now the sole silicon job: ordinary LoRA R128/alpha128, Qwen3-0.6B
B1/S128, 20 evolving model-order comparisons to qualify the grouped-rank K
phase correction beyond captured layer operands. Evidence target:
`generated/qwen_v555_ordinary_r128_evolving20.json`. No S4096 job has started;
its device-less descriptor is ready for the next long-sequence gate.

### Ordinary R128 evolving gate passed; S4096 started — 2026-09-13

`v555` completed 20 ordinary-LoRA R128/alpha128 full-model steps, with finite
bit-exact loss and all 392 tensors in each gradient/clipped-gradient/parameter/
m/v category. This qualifies the grouped-rank reduction correction beyond
captured layer operands. Its ordinary-R128 public workflow is still pending;
accepted rsLoRA-R128 and ordinary-R8 workflows do not retroactively supply it.

`v556` now runs two full-model reference-compared rsLoRA R32/alpha32 steps at
actual S4096 on Qwen3-0.6B, using the tokenizer-verified synthetic chat fixture
and existing streamed engine. Evidence target:
`generated/qwen_v556_s4096_smoke2.json`. This is the only silicon job. The
S4096 optimizer descriptor is `qwen_v550_s4096_adamw` (rows 630784, prefix
4096 pages); it was generated device-less. A two-step pass will establish a
long-sequence smoke, not public 20-step, timing or family acceptance.

### S4096 host constant-placement failure isolated — 2026-09-13

`v556` failed before completing step 1, at the loss/top-gradient submission
after native decoder forward. The linker reports `R_X86_64_PC32 out of range`
in `cpu_hoisted_const_eval_55dd4911`; runtime error 13 is downstream of this
link failure. The generated object's `.rodata` is exactly 2,488,711,680 bytes,
equal to `(4096 - 1) * 151936 * 4`, the shifted FP32 loss-tensor geometry.
This is not evidence of attention L1 overflow or genuine P150a capacity OOM.
The failed smoke and logs remain authoritative; S4096 is not accepted.

The isolated existing loss/top-gradient diagnostic `v557` passed at S128 with
CPU constant evaluation enabled. Fresh-process `v558` disables only the
existing `enable_const_eval_on_cpu` option and matches both loss and top
gradient bit-for-bit with identical hashed inputs/head/norm. No attention or
production numerical kernel was changed. `v559` tests this option on the
isolated S4096 loss boundary; a finite isolated result would only justify
further full-model qualification, not production or family acceptance.

`v559` completed actual S4096 loss/top-gradient compilation and silicon
execution with finite outputs after disabling CPU constant evaluation. The
host-linker failure is avoided without changing attention or loss mathematics.
There is no same-S4096 baseline comparison yet because the original placement
does not link. `v560`/the following comparison test S1024 placement equivalence
before the full-model S4096 retry. The internal training qualifier can now
explicitly record this diagnostic compiler override; public defaults remain
unchanged.

`v561` also matches the S1024 CPU-constant baseline `v560` bit-for-bit for
both loss and top gradient. All 881 owned regressions pass again. `v562`
retries the two full-model S4096 evolving comparisons with the compiler
constant-placement override explicitly recorded. This is not a public default
change; native and reference use the same precision and placement options.

`v562` completed native S4096 forward/loss/backward, then failed while
retaining the full reference autograd forward beside the candidate. The
allocator reported about 4.225 GB allocated per DRAM bank. No completed exact
step exists; the report's provisional row is not acceptance. This is a
qualification-memory failure, not a demonstrated standalone model-capacity
exclusion. Fresh candidate-only `v563` then completed two finite S4096 steps,
including native clipping/AdamW and the next forward, without changing native
math. It is explicitly not exactness or public acceptance.

The diagnostic reference now has an opt-in host-checkpoint/per-layer replay
mode, which never enters production or timing. Six host tests check exact
multi-step loss/gradient equivalence, trainable ownership and failure cleanup.
`v564` first tests this mode plus device constant placement for 20 ordinary-R8
S128 steps, to compare against the previously accepted retained-autograd
trajectory before trusting it at S4096. The old reference remains the default.

`v564` completed all 20 evolving comparisons bit-for-bit (392 tensors in each
category). Its complete loss/raw/clipped/parameter/m/v hash trajectory is
also identical to the original retained-autograd `v535` trajectory, not merely
to the adjacent candidate in this run. Authority:
`generated/qwen_v564_reference_trajectory_comparison.json`. This controls both
the reference-memory change and constant placement on a previously accepted
short geometry. It is not a new performance or public-path qualification.
`v565` now uses this bounded diagnostic reference for the two-step S4096 exact
retry; the native engine remains unchanged.

### Recovered-machine continuation and public constant policy — 2026-09-27

The complete recovered dirty tree was preserved before source changes in the
sibling `recovery-preserved-20260927.3L3Rlsos/` COW snapshot. Development continues
on `qwen/closure-20260927`, not a clean HEAD/v0.2.1 checkout. New evidence lives
outside the repositories in sibling `qwen-continuation-20260927.EAkvlwzp/`;
historical generated authorities were not overwritten.

On the temporary Fedora/i7-10700F/32GB host with P150a, KMD2.11.0 and firmware
19.15.0.0, the qualified PJRT candidate SHA256
`6aba98b770415aeec79753072c21d247f8d4309bf4b004d1ed80e7d0bbcaec22`
was verified in actual loaded mappings. External Python3.12 environment,
library aliases to the recovered bundled MPI/hwloc and offline model cache
are recorded in that evidence directory; the default PJRT was not substituted.

Before production edits, both `r8-retained20` and `r8-bounded20` passed20 complete
internal exact steps,392 tensors/category. Their full evolving hash trajectories
equal each other and historical v535/v564. Then `s4096-bounded2` reproduced v565:
Qwen3-0.6B rs32/alpha32, B1 actual4096, model-order bounded reference, explicit
CPU constant evaluation disabled, two complete finite-byte-exact steps across
all392 tensors in each of five categories and loss. Full historical trajectory,
runtime completion, data contract and geometry gates passed. Authorities are
the respective `.validation.json` files plus
`s4096-bounded2.geometry-validation.json`. This restores the internal frontier,
NOT long public lifecycle or family acceptance.

S4096 process RAM had a transient high-water mark above24GiB while ordinary
resident RSS returned near6GiB, with no swap consumption or host-resource
failure. Keep jobs sequential on this host. Existing nanobind shutdown leak
warnings also occur identically in historical v565; preserve, do not suppress,
these runtime cleanup limitations.

The first new production change now wires `streamed_compile_policy` into
`worker._run_public_resident_training`, after actual train/eval tokenization
and before executor construction. The union of actual physical train AND eval
buckets drives the existing byte-geometry policy; unused declared context
ceilings do not change short options. Training's initial bucket/optimizer ABI
is unchanged. Complete policy/options are published before construction and
included in execution metrics. No model-name dispatch, attention, loss,
backward, clipping or AdamW mathematics changed.

Fourteen new host tests exercise the actual worker seam, including eval-only
long geometry, unchanged short options, small-vocabulary long geometry,
invalid/missing physical plans, construction-failure provenance and unchanged
nonstreamed behavior. The focused45-test suite passes. The post-change full
host suite has914passed/1failed (915 total), versus900passed/1failed before
the14 added tests. The sole failure is still missing external Level6 historical
authority files, not a numerical regression. That test was not weakened and
full-suite green is not claimed. Post-change silicon/public gates are in
progress. Canonical1289-file owned-code sentinel:
`60265e928e486f2114cf528833855aa0cc1d7214b1b2a4f79977437f33490e23`.

Review also clarified the historical PEFT reload gate's scope: exact initial
adapter bytes, finite state-changing continuation and final serialized/runtime
agreement, but no independent evolving-reference join for those reload steps.
The new closure must add that stronger trajectory proof rather than relabel
the historical reload result. See external `QUALIFICATION_DECISIONS.md` for
the64-step long-gate rationale (historical clipping divergence first appeared
at step62) and the narrowly scoped continuation order.

Post-change gates now passed: S128 and S1024 CPU/device constant-placement
pairs are finite-byte-exact for loss/top gradient. The new public ordinaryR8
workflow accepted train20, exact resume10→20 and standard reload20 under the
historical reload contract, native streamed/no fallback, unchanged short
options. All stages share runtime source SHA256
`57f094f5b3523b41be82b68a63d0c0073fd0e8d6ea9d3e78d401f2c9e4fdc7ae`.
Authority: external `policy-r8-public-workflow/WORKFLOW.report.json` plus
`WORKFLOW.policy-validation.json`. A fresh post-change `policy-s4096-bounded2`
also reproduced the complete historical v565 trajectory and geometry with
successful runtime completion. Its `.validation.json` and
`.geometry-validation.json` retain the internal-only acceptance boundary.

The next NEW boundary is now running: `ordinary-r128-public-workflow`, using
v555 as an immutable full evolving oracle for fresh current public train20,
resume10→20 and export/reload20. Reusing the oracle does not claim its old
source identity is current: actual current public losses/all state hashes,
data plan and runtime identity must join exactly. Public S4096, longer evolving
long-sequence qualification, cross-combinations and family/performance closure
are still open.

### Temporary-host continuation: ordinary R128 public and stronger reload oracle

`ordinary-r128-public-workflow` completed successfully: fresh public ordinary
R128/S128 train20 exactly joins v555, fresh resume10→20 passes the strict
trajectory/checkpoint join, and export/reload20 passes the historical reload
gate. Its separate policy validator also passes, all stages on runtime source
`57f094f5b3523b41be82b68a63d0c0073fd0e8d6ea9d3e78d401f2c9e4fdc7ae`.
This is single-configuration public acceptance, NOT family or timing closure.

The internal qualifier now optionally starts from that exact PEFT export,
with a fresh AdamW schedule/moments, to independently replay reload updates.
Standard exporter FP32 storage is permitted ONLY after finite, strict-byte
BF16→FP32 roundtrip validation; the public native contract remains BF16.
Initial file/config hashes, complete logical hashes and public-compatible
initial digest identify the oracle. Strict signed-zero comparison is retained.
Gradient activity observes only already captured CPU gradients, without new
device capture or changes to reductions. All default initialization and native
math remain unchanged. Two preliminary harness failures (accidentally displaced
fixture imports, then an overly strict serialized-dtype guard) are retained in
external logs, not represented as silicon/numerical failures. Existing helpers
and their tests were restored unchanged;949 host tests now pass, with the same
one missing-Level6-evidence failure and no additional failures.

New64-record seeded synthetic input `diverse-s4096-inputs` has actual4096 tokens
in every batch and varied145–164-token supervised responses. Its manifest
records texts/input hashes, encoded-record hashes, generator and tokenizer
identity and deterministic data plan. It is not quality evidence or a recovered
copy of missing original demo data. Public harness worker-count options allow
one tokenizer and no dataloader subprocesses on the32GB host, retaining original
auto defaults. Longer exact/public S4096 acceptance is still pending.

The R8 supplement now PASSES: `r8-reload-reference20c.reload-validation.json`
joins all20 public reload steps to a separate evolving reference/optimizer,
all392 tensors/category plus loss, initial export/state/digests, data contract
and qualified runtime completion. The reference still shares native attention
under the historical compiled BF16 contract; this is not independent stock-HF
attention evidence. R128 and long reload supplements remain open.

`s4096-diverse64` is now running sequentially after that gate: rsR32/alpha32,
B1, actual4096, auto-derived physical buckets,64steps, bounded model-order
reference, explicit CPU constant evaluation disabled. Existing telemetry limits
remain4GiB host available RAM,90C host/88C ASIC and285W sustained3samples;
no relaxed numerical or resource acceptance. Train/eval tokenizer provenance
was joined to the pinned offline snapshot, despite the tokenizer object's
missing commit metadata. `validate_long64.py` requires full evolving exactness
and nontrivial late clipping/state activity. No long acceptance is claimed yet.

Extended gate outcomes: `s4096-diverse64` failed at step11 in the bounded
reference loss after10 FULL finite-byte-exact updates. TTNN `where` needed
155,582,464bytes perDRAMbank; free616,097,024 but largestblock104,105,856.
This is a fragmented device allocation, not a numerical mismatch or standalone
native capacity proof. Telemetry recorded no safety event, min host available
4.18GiB. A cycle-collection diagnostic retry then hit a DIFFERENT limit at
step2: host available3.80GiB crossed the unchanged4GiB guard. That is HOST
RESOURCE LIMIT. One exact update and1384 collected Python objects do not prove
GC fixed device fragmentation. PJRT memory-info is UNIMPLEMENTED and sampled
Metal shared-memory counters were uninformative during compiler mock-device
lifetime changes; neither supplies live allocator acceptance.

The focused checker correction is `--bounded-lifetimes`: retain only the
small rotary module in the bucket callback; release the original CPU model
after packed state/edges/reference order are extracted; use the SAME existing
public loss/top-gradient device-data boundary; discard consumed native wrappers
before reference work and CPU captures before the next step. No arithmetic or
production owner changes.49 focused host checks and a separate weakref test
pass. `s4096-diverse64-lifetimes` is the fresh64-step attempt, same strict
comparisons/runtime/limits, without per-step GC. It must pass before acceptance.

Public automatic data policy also differs legitimately from the old forced
diagnostic policy when every sample fills4096: bucketing=False rather thanTrue.
Tokenized content, actual shapes and epoch order are identical; contract hashes
correctly differ. Optional `--public-data-settings` now matches the public
policy; original defaults are preserved. The host-only matched authority is
external `LONG_PUBLIC_DATA_PREFLIGHT.json`, not a public training pass.

2026-09-27 continuation: the bounded-lifetimes attempt failed at step9 reference
loss device allocation after8 exact updates, all matching the previous prefix.
No telemetry safety event; host minimum4.274GiB. Host cleanup is not a proven
device-memory fix. A concrete native owner reference cycle was then reproduced:
the manually created attention context stores a lambda that captures itself,
retaining saved rotated tensors after `_backward_state` is consumed until GC.
The host regression in `test_streamed_layer_state_contract.py` exercises actual
context creation, disables GC, and fails immediate saved-tensor release on the
old source. Replacing that namespace/lambda with an ordinary context class
method passes the regression and54 focused tests. Saved operands/order,
rebindings and every attention/math kernel remain unchanged. Silicon causality
and long acceptance remain UNPROVEN pending the next identical64-step gate;
post-change public/short controls must be renewed. External continuation logs
`attention-context-cycle-before2` and `attention-context-cycle-host` preserve
the failing/passing regression evidence.

The cycle-free `s4096-diverse64-context` then completed62 exact evolving steps,
passing the former allocation failures, but FAILED numerically at step63:
loss3.40625 and392/392 raw gradients exact;392/392 clipped tensors differ and
all parameter/m/v categories consequently differ. No telemetry safety event;
minimum host available4.310GiB. This is NOT64-step or public acceptance. The
first10 full audits also match the original failed diagnostic prefix exactly.

Current investigation must preserve the accepted v489–v492 compact W-reduction
fix and inspect the actual new clipping boundary. Model-order versus packed
norm order was previously qualified (v515/v517), not changed; do not assume
that history proves every new gradient input. Root cause here remains UNKNOWN.
Native attention/raw backward are exact at the failure. The next identical
64-step run will save failure tensors with `--failure-tensors-only`, which
avoids the legacy capture flag's extra per-step optimizer IR observation.
No clipping math has been edited; isolate the saved gradients before any fix.

The capture replay reproduces the entire62-step prefix and identical step63
failure; failure tensor SHA256
`1a8a1f3fca7824725f088d64ae035d782849ba397cfbf8ac235b36347706e99e`.
Isolated `clip63-order-replay` now proves the cause: all392 individual norms
are exact, model-order unobserved framework clip matches392/392 training
tensors, packed-order unobserved clip matches392/392 native tensors. The
coefficients are0.1630859375 versus0.1640625. This is the previously documented
parameter-order distinction exposed by a new real gradient input, not a
regression of the accepted compact W reducer or attention.

`clip63-model-order-candidate` then passes392/392 captured reference clipped
tensors and independent unobserved model-order reconstruction by changing ONLY
the scalar BF16-bit read order in the compact norm reader. Same individual
norms, vector geometry, W reduction and coefficient/scale arithmetic. Optional
permutations are validated and enter both child and parent custom-call IDs;
default/identity retains old IDs and generated-reader text.

The integrated candidate records actual model parameter enumeration in streamed
packed metadata, forwards it to the qualified streamed clipping contract, and
preserves physical parameter/gradient/moment layout. Metadata survives partitions
and bucket views; public provenance and checkpoint physical fingerprint record
it. No checkpoint-name dispatch or hardcoded Q/K/V enumeration. This numerical
contract correction is NOT accepted for evolving/public training until fresh
complete runs pass. All failed evidence remains unchanged.

2026-09-27 22:16 local: `s4096-diverse64-modelorder` has now completed and passed
the strict64-step INTERNAL gate. Every loss and392 tensors in each of five
gradient/state categories is finite-byte-exact, candidate_only=false. All62
complete audits before the earlier step63 failure are identical. Steps63/64 now
also pass; actual4096,64 distinct chats, nonzero aggregate gradients and changing
parameter-state maps, clipping active throughout. This preserves the compact W
fix while correcting the true model-order scalar contract. Same qualified PJRT,
explicit CPU constant evaluation disabled, bounded oracle with shared native
attention (not an independent stock-HF attention oracle).

External authority `s4096-diverse64-modelorder.long64-validation.json` seals
report SHAa6a521860db2d9a7d8ca3b87da613b31f9f5c839183fd53af7103671d2345913.
No telemetry safety/sampling error; minimum host RAM4.322197GiB. Public lifecycle
is NOT yet accepted. A fresh public64/resume32→64/export/reload20 workflow has
started sequentially, followed by a separately initialized exact reload oracle.
No historical failed artifact was overwritten or promoted into acceptance.

The first fresh public4096 workflow then stopped during startup: HOST RESOURCE
LIMIT, available2.903076GiB below unchanged4GiB guard, no completed update. Its
metrics already contain correct generic device constant placement. This is
not a math or device failure. With no active owner, released2verified-free1GiB
hugepages (pool4→2, leaving one used plus one spare); no persistent host setting,
numerical contract or safety threshold changed. Before/after evidence is external
`HOST_HUGEPAGE_HEADROOM.json`. `s4096-diverse64-public-headroom` is the separate
same-contract retry. Public closure remains pending; do not repeat the accepted
internal64 reference or silently lower memory guards.

The SAME-contract `s4096-diverse64-public-headroom` now PASSES: public train64
matches all loss/raw/clipped/parameter/m/v evidence (392 tensors/category/step),
actual4096 and deterministic data plan; fresh checkpoint resume32→64 matches
all32 suffix steps and serialized optimizer/parameters/step; standard PEFT
export/reload completes20 finite changed updates with exact imported bytes and
serialized agreement. This is Qwen3-0.6B rsR32/alpha32 B1 ONLY. Workflow SHA
5e79e5447cf2cf0d6d7254ddc634d3afc0c1b23e140878c05ff0991ef57ab096.

All stages record actual long compile policy, framework-order global norm
metadata, same physical fingerprint7f52ea9b25f6dd47d3daeb82 and runtime-source
e01d6e310cf50996b5e09c4a2fbd6e66534b782dd361f03c7fbe3e0d342cc22f. Qualified candidate
loaded, native streamed/no fallback. Preserved terminal telemetry has no safety
or sampling error, minima4.764/4.480/4.497GiB host available. This does not make
audited timings a performance benchmark or prove the entire family/envelope.

The historical reload gate alone does NOT compare all20 evolved steps to an
independent optimizer/reference. `s4096-public-reload-reference20` is now the
sequential stronger oracle, initialized from this exact public export with
fresh moments/step1, bounded model-order reference and identical input contract.
Require complete trajectory/export/initial-state/runtime joins before claiming
that stronger reload qualification. Native attention remains shared by oracle.

The stronger `s4096-public-reload-reference20.reload-validation.json` now PASSES
all20 public reload steps,392 tensors/category plus loss, exact export hashes,
initial logical-state/train-final/reload digest, data contract and candidate
runtime. Reference SHA6b42eeb1ba8c1413315d880d064af57486355d91f87e6d2b143101f2a7af5825;
joined validation SHA19426336f2e4a4ab2738966d427f5da2b57284c42adafc3f47932e24c0cc163e.
No telemetry safety/error, minimum host available6.340GiB. This closes the
stronger public actual4096 lifecycle for Qwen3-0.6B rsR32 B1 on this source,
NOT the whole Qwen family/rank×sequence envelope or performance requirements.
Current sequential job `modelorder-ordinary-r128-public` renews ordinaryR128
public20/resume10→20/reload20 directly against v555 after the owner/norm changes.

`modelorder-ordinary-r128-public` now PASSES that complete public workflow on
runtime-source e01d6e310cf50996b5e09c4a2fbd6e66534b782dd361f03c7fbe3e0d342cc22f:
train20 full392×5/loss/data join to v555, exact checkpoint resume10→20 and
standard export/reload20 historical gate. Same short options, no fallback,
qualified candidate. `modelorder-r128-reload-reference20` now separately proves
or refutes the stronger FULL20 reload trajectory (still pending). Do not call
historical finite changed reload updates an independent numerical oracle.
Next planned cross is ordinaryR73/physical96 actualS512 using NEW seeded diverse
fixtures; host input/tokenizer/public-data preflights pass, not silicon evidence.

`modelorder-r128-reload-reference20.reload-validation.json` subsequently PASSES
the entire20-step ordinaryR128 public reload trajectory, export/initial state,
data and runtime joins (SHA02ec1d9409002571e961e8cf5b4aecf3c7e6139dc28cde72e5dff570aec357e1).
Public policy/norm/terminal telemetry also passes all stages; no safety errors.
This closes stronger ordinaryR128/S128 current-source lifecycle, not compositional
rank×sequence support. Current sole silicon is `cross-ordinary-r73-s512-diverse64`:
ordinary logical73/physical96, B1 actual512,64 NEW diverse examples, model-order
bounded reference, default short compiler options, same native owners/runtime.
The new device-less descriptor derives1892352state rows/59136gradient pages/
512prefix pages from the actual rectangular-query-aware gradient arena planner;
phase/source/state geometry joins old v544 without overwriting it. Require full
evolving gate before fresh public lifecycle; no cross-axis acceptance yet.

`cross-ordinary-r73-s512-diverse64` has now PASSED64 full exact INTERNAL updates,
392 tensors/category and loss each step, candidate_only=false, all64 updates
nontrivial/clipping-active including62–64. ActualB1/S512, ordinaryR73/physical96,
default short options, qualified candidate. Report SHA
8b16d4c16bef3966299e10f7c708e6995e440bb6b7d5d19e7508657ed1af140d;
validation SHA4f274bae51fb9f439da000d23971a8c223bba57b7266ecd12c159b19435fcc43.
No safety/sampling error, minhost19.210GiB. The independent physical-padding
boundary checks are historical/regression evidence, not new per-step tail captures.
Current sole job `cross-r73-s512-public` proceeds through64/resume32→64/export/
reload20 against this reference; stronger exact reload oracle follows. No public
cross or whole-family completion claim yet. A later rsR128/actual4096 paired
attempt is planned; planner admission alone does not prove actual capacity.

`cross-r73-s512-public` now PASSES public64, exact resume32→64/serialized state,
standard PEFT export/reload20 on the same frozen source/runtime. Workflow SHA
a82cb9ba388565b265df616e879efab33758821aa3089d04a7271e8c9f6adfd9.
All64 evolving hashes392×5/loss/data/actual512 join the reference. Policy/norm/
runtime/terminal telemetry also pass; physical fingerprint9e9c18daba02d107184249a4,
no fallback, short options preserved. Host minima19.794/19.729/19.919GiB.
`cross-r73-s512-reload-reference20` is now the sequential stronger FULL20 reload
oracle, not yet accepted. The later paired rsR128/actual4096 descriptor is ready,
generated device-less from actual geometry (2523136rows,78848gradient pages,
4096prefix) and joined to oldv542 state/source lineage; no paired-maxima silicon
has run yet. All new outputs are separate from recovered historical artifacts.

2026-09-28: the stronger `cross-r73-s512-reload-reference20.reload-validation.json`
also PASSES all20 public reload steps/392×5/loss, export/initial/data/runtime
joins (SHA41c24f8298716d5214bd4159f590bf27b35bb7cc3ece7e930dc36d70ff40ae6e).
Minhost20.948GiB, no safety/error. Thus ordinaryR73/physical96 actualS512 has
full stronger lifecycle evidence on the frozen current source.

Current sole job `cross-rs-r128-s4096-diverse64` tests the simultaneous intended
rank/sequence maxima: rsR128/alpha128 B1 ACTUAL4096, same64 diverse long input,
bounded model-order oracle and explicit CPU constant evaluation=False. Source/
runtime unchanged;4GiB guard/two1GiB hugepages unchanged. No smaller geometry
substitution and no acceptance before complete64 finite exact steps. Classify
host, device capacity and numerical failures separately. Public lifecycle and
family/performance gates remain after this internal paired gate.

2026-09-28 terminal paired-maxima result: `cross-rs-r128-s4096-diverse64`
FAILED at step3 bounded-reference loss backward, TTNN where DRAM allocation.
Two completed loss/raw/clipped/parameter/m/v steps were finite-byte-exact,
392 tensors/category; step3 native forward/backward returned but no full
reference/optimizer comparison completed. Requested1,244,659,712B total /
155,582,464B perbank; free849,393,408B perbank but largest129,365,888B.
This is concurrent diagnostic DEVICE fragmentation, not a proved public-native
capacity exclusion, host failure, or numerical/attention regression.241 telemetry
samples, no safety/sampling error, minimumhost7.465622GiB. Run exit1; all evidence
preserved. No promotion of the two-step prefix to an accepted64-step gate.

Separate still-missing method×maximum-sequence boundary now launched as
`cross-ordinary-r32-s4096-diverse64`: ordinaryR32/alpha32, B1 actual4096,
same64 diverse fixture, v550 descriptor, bounded/model-order oracle, CPUconst0,
same source/runtime/guards. This does not replace or accept failedR128/4096.
Its physical geometry is already proven with rsLoRA; ordinary scaling still
requires its own64-step numerical/public/resume/reload evidence. Current sole
supervisorPID1485552, session53739. No production math changes.

`cross-ordinary-r32-s4096-diverse64` now PASSES the full internal64-step
strict gate. OrdinaryR32/alpha32 actual4096,64 distinct records,392 tensors in
each of five categories plus loss finite-byte-exact; nonzero aggregate gradients,
changing parameter maps, ALL64 clipping-active. Report SHA
447adba36bb0cf95fdfadab6887f245085d9f0af1415f7cc94359bcbe7231970;
validation SHA8e178d93e20790bfba2aa2d7686f07cf63382c22dd156955a8e5d6ae745a2134.
No safety/sampling error, minhost6.501041GiB. Source/runtime unchanged. This is
the ordinary-method long internal boundary, not public or paired-maxima proof.

Fresh `cross-ordinary-r32-s4096-public` now proceeds through64/resume32→64/
checkpoint/export/reload20, with independent full20 reload oracle afterward.
Terminal telemetry observer preserves each stage before shared workspace reuse.
The failed rsR128/4096 case is independently sealed in
cross-rs-r128-s4096-diverse64.failure-classification.json: complete2-step exact
prefix, step3 diagnostic loss allocation fragmentation, public-native capacity
UNKNOWN. Do not erase that failure or substitute the smaller-rank pass for it.

OrdinaryR32/alpha32 actualS4096 now has accepted public64/resume32→64/serialized
checkpoint/export/reload20 evidence in `cross-ordinary-r32-s4096-public`.
Workflow SHAa2c59832124a6c11f06b7efe2d67ef68b9dd85c61ff39aa4dd2411704b35662d;
all64 public392×5/loss/data hashes join the completed reference. Policy/norm/
candidate/runtime-sourcee01d6e.../native/no-fallback and all three preserved
terminal telemetry stages also pass. Host minima4.635731/5.188774/4.722725GiB,
no safety/sampling error. Same physical fingerprint7f52ea9b25f6dd47d3daeb82;
no production numerical/source change.

The stronger `cross-ordinary-r32-s4096-reload-reference20` is now live from the
EXACT new public export, fresh zero moments/step1, same ordinary/data/geometry/
bounded/model-order/constant-placement contract. Its entire20-step independent
join is pending, not implied by historical reload acceptance. Outside the repo,
a potential diagnostic-only moment-residency helper passed13 CPU tests; it is
NOT integrated and not a silicon/allocation fix. No source changes while the
current oracle executes. Family/performance and the failed maxima remain open.

Stronger ordinaryR32/actual4096 reload oracle also PASSED all20 public steps,
392×5/loss/export/initial/data/runtime joins. Validation SHA
a4dbf4e625c0c34b67e7e71763d45c0b593628c3e6a0509af82938e1da07a103;
reference SHA3d385e331ac9d909f43e66f103f52b55b58036a13a46a63dc911a3fb115a4c20.
No safety/error, minhost6.386059GiB. Both ordinary and rsR32 actual4096 now have
stronger public64/resume32→64/export/reload20 evidence; no whole-family claim.

After this terminal result, integrated a DEFAULT-OFF diagnostic-only reference
moment residency option. Reference AdamW exp_avg/exp_avg_sq are host-copied
after synchronized state comparisons and restored immediately before its same
next update. Native packed optimizer, scalar step, parameters/gradients and
all model mathematics unchanged; public runtime sources unchanged. Explicit
--reference-offload-moments requires exact bounded recompute/lifetimes; report
events expose count/bytes. Owned source1293-file SHA
fb57b0afa511df8f05033bfdf07b932a0a693f901933b2bd46183f6c0a27c117.
Focused76passed; full991passed/1known missing Level6 archive-authority failure.
The LIVE reference-offload-r128-v555-control20 must first join all20 historical
v555 updates under original short default options/data before any maxima retry.
Host tests alone do not prove XLA copy equivalence or allocator improvement.

The `reference-offload-r128-v555-control20` silicon control PASSED all20 v555
loss/raw/clipped/parameter/m/v audits plus data contract,392/category, short
DEFAULT opt1/HiFi4/FP32 options unchanged. Report SHA
6ff9200e2bb3678441b58916239e251443b60a719ed306c65d27054cf561a011;
exact validation SHA9ae59e9b07a7dba188ac89ad5d266c13eca65bf1a9a187f320405cbcb29be7b4.
Resource provenance joins20 evictions of784 tensors/322961408bytes; capturable
step/native optimizer remain unchanged. No safety/error,minhost19.875294GiB.
This proves short-copy equivalence, not long allocator recovery.

Now running `cross-rs-r128-s4096-offloaded64`, SAME failed rsR128/alpha128/B1/
ACTUAL4096 diverse64, bounded model-order reference, CPUconstFalse, descriptor,
candidate and4GiB guard; only optional independent reference moment residency
differs. Full64 and both prior complete audits must match before any public
maxima lifecycle begins. No smaller geometry or candidate-only substitute.
Sourcefb57b0... changes only qualification/helper/tests, public runtime unchanged.

2026-09-28 continuation: that offloaded paired-maxima retry FAILED at the same
step3 reference loss backward TTNN where allocation as its predecessor. Only
two full exact steps; offload does not solve allocator pressure. Native-only
capacity remains UNKNOWN; no evidence of an attention numerical failure.

Implemented DEFAULT-OFF --reference-only separate-process oracle mode, with
identical bounded replay, clipping order and AdamW. Explicit reference-only
scope/hash contract, zero native training steps, all finite typed392×5/loss
hashes; legacy paired summarizer rejects this scope. Native acceptance requires
a subsequent complete separate native trajectory join. CPU tests compare20
evolving BF16/FP32 updates against retained autograd and reject partial evidence.
Focused77passed; owned suite1014passed/1missing Level6 authority failure.
Owned1295-file SHA9038318ec2f98534f10623eb9ebc27e0181bf47d44a356f1e014b43a088700a6.
Production runtime inputs unchanged. Currently reference-only-r128-v555-control20
checks original ordinaryR128/S128 historical contract/default short compile
options/candidate; ALL20 audit+data hashes must match before long application.

Separate short oracle PASSED ALL20 historical v555392×5/loss/data hashes;
ordinaryR128/S128, DEFAULT short options unchanged, minhost22.3562088GiB,
no safety/sampling errors. New report SHAddf82095bb3488cb3c74ddd94f430392442ca477f7fad5423ac10fa87b7c1bc5;
validation SHAd546d382adc9069d9dc04a273d17c02c20d95818ae9b83a8421a2c32fe20dd7b.
Public qualification now has an EXPLICIT --separate-reference mode requiring
terminal --reference-runtime identity. It joins full five-category/loss hashes,
data contract/order, geometry, compile options, packing/finiteness and native
no-fallback; default paired gates unchanged. No forged paired comparison rows.
Source1295-file SHA78a1e940fffa94325e141030f51468185a5fca778738d680595b932b1fdd06c4;
only qualification/tests changed, production runtime unchanged. Focused65pass,
full1028pass/1known missing external Level6 authority. Short oracle source files
were unchanged while independent join/workflow tests were added.

Now sole silicon separate-rs-r128-s4096-reference64: SAME maxima/64diverse data,
candidate, bounded/model-order/public-auto, CPUconstFalse, descriptor and guards;
no simultaneous native updates. A complete standalone oracle is explicitly NOT
native acceptance. Require full64 finite hashes + original two exact prefix
updates, then actual public64 full join/resume/export/reload and stronger reload
oracle20 before claiming this combination. Offload failure artifacts are sealed
in cross-rs-r128-s4096-offloaded64.failure-classification.json, not discarded.

2026-09-28 progress: separate-rs-r128-s4096-reference64 passed the old step3
allocation point and reached step48 (47 complete reference updates), preserving
both prior exact prefix audits. Still oracle-only, NOT native/public acceptance.
The separate-oracle public join itself was additionally exercised against the
existing accepted current-source ordinaryR128/S128 public20 metrics: all20
392×5/loss/data/default-options/native checks passed; no duplicate public job.
Evidence separate-reference-existing-public-r128-join.json SHA
a51e8a71fceade2a51f199fca7b6a3ded082d3bc092a14e28cbfb1ae329cae33.

Prepared NEW pinned family inputs via sequential hf CLI, verified every selected
file against Hub LFS/Git blob checksums and recorded SHA256. No deps installed,
no second silicon owner or loaded model weights. Qwen2-.5 revision91d2aff3...
and Qwen3-1.7 revision70d244cc... are new authorities; historical revision remains
UNKNOWN. Qwen2.5-.5 uses surviving anchor060db649... without claiming missing
Level6 acceptance files restored. Full identities in FAMILY_MODEL_INPUTS.json
SHA227e4ea494e42e25a4ec782eb9baa0617175bb859c53cb40c85749e78d54b4d3.
New local offline cache aliases checked equal pins; Qwen3-.6 cache unchanged.

Actual mixed128/512 fixtures: train64/eval4 each model,32 train rows per bucket,
27 switches, positive supervision, deterministic public-auto data contracts.
Geometry-only descriptors/candidates: ordinaryQwen2R16/a32, rsQwen2.5R64/a64,
ordinaryQwen3-1.7R8/a16, B1 and64/resume32/reload20 horizon. Not run yet.
Bare config descriptor false/null bias/qk-norm values are NOT module semantics:
meta-only module mapping plus actual checkpoint tensor headers confirms72 QKV
biases per Qwen2/2.5 model and56 q/k-norm weights in Qwen3-1.7, square2048 query
space. FAMILY_STRUCTURE_PREFLIGHT.json preserves this distinction; not admission
or numerical proof. Complete maxima lifecycle, then these family gates, then
clean performance. Owned production/runtime source remains unchanged.

Standalone maxima oracle64 completed and passed its strict reference gate:
separate-rs-r128-s4096-reference64.json SHAbd9c354b75476f36092d119b084d7ab7e61817817081aba962123a05df63ef38;
gate SHAc81db7d96b6e7cf842b91c875ab5d2afd9c26b8cf0623dfb46c679de205c398d.
All64 updates finite392×5/loss, original two exact prefix updates identical,
nontrivial evolution/late clipping, data/options/runtime/descriptor identity and
terminal telemetry verified. Minhost6.0499268GiB, no safety/sampling errors.
This removes the observed standalone-oracle allocation obstacle for this run,
NOT proof of native/public equality. No mathematics/rank/sequence/guards changed.

After verified terminal exit/no owner, started separate-rs-r128-s4096-public:
fresh native public64 full separate-reference join, resume32→64 serialized state,
export/reload20 plus terminal telemetry preservation. Stronger independent
reload oracle20 remains afterward. This configuration is NOT yet accepted.

That first maxima public workflow FAILED with HOST RESOURCE LIMIT, not a
Blackhole numerical/capacity failure: available RAM3.1460838GiB <= unchanged4GiB
guard, workerterminated-15 during first-step compilation. Zero evolving audits
recorded/global_stepsUNKNOWN, initial validation loss6.546875. Full sealed
classification separate-rs-r128-s4096-public/HOST_RESOURCE_LIMIT.json. Observed
shortfall0.8539162GiB is only a lower bound; unobserved full-run peak UNKNOWN.

After terminal exit/no device owner, sysfs showed two1GiB pages, one free and
zero pending reservations. Released ONLY the verified free page; occupied page
preserved. Pool now1/free0/reserved0, runtime-only (boot/default2MiB unchanged),
recorded HOST_HUGEPAGE_MAXIMA_HEADROOM.json. No cache/evidence deletion or
mathematical/qualification guard change. Fresh SAME full maxima workflow is
separate-rs-r128-s4096-public-headroom. Do not turn the failed predecessor into
acceptance. Stronger independent reload20 remains after full public gates.

The headroom retry's PUBLIC64 training now PASSED full separate-reference exact
join: rsR128/a128/B1 ACTUAL4096, all392 tensors across raw/clipped/parameters/m1/m2
and loss on every64 updates. All data/order/physical shape/compile-option/
packing/model-order/native-no-fallback/finite gates true in
separate-rs-r128-s4096-public-headroom/evolving.json. Train terminal telemetry
completed0/no sampling/safety errors; minhost4.04380798GiB, only ~45MiB sampled
margin above unchanged4GiB guard. This is public TRAIN exactness, not merely
finite/native-only or a reference run. It is not a comfortable32GiB envelope.
Fresh resume32→64 is running; full serialized resume/export/reload20 and
stronger independent reload20 must still pass before lifecycle acceptance.

Resume startup hit another HOST RESOURCE LIMIT:3.9230461GiB <=4GiB guard,
exit-15, no resume update audit recorded. Train64 exact result remains valid;
whole workflow is FAILED, not lifecycle accepted. Headroom/HOST_RESOURCE_LIMIT.json
seals this separately. Sampled shortfall~79MiB; true full-run peak UNKNOWN.

Qualification-only resource fix: reference JSON summarization no longer eagerly
imports Torch/runtime; imports move inside unchanged computational reference
step. Public coordinator now hashes checkpoints in short-lived CPU subprocesses
between completed silicon stages using the SAME _checkpoint_state verifier.
This avoids retaining Torch in the parent for later accelerator compilation;
no checkpoint format/math/worker/guard change. Tests prove import isolation,
unchanged BF16/signed-zero serialized digests and existing evolving reference.
Focused69pass/full1032pass+1known missing Level6 authority. Owned1296-file SHA
86fc10c22f46f19cbb44aa31f3d547768358f9dcf19b5780a8c9af208ab4cbea;
production runtime inputs remain e01d6e... .

New separate-rs-r128-s4096-public-lean explicitly reuses accepted headroom/train
through existing --completed-train with full exact join, then fresh resume/
reload; train64 is NOT rerun. Original terminal train telemetry copied byte-for-
byte with provenance, validators bind each command to actual recorded stage
metrics path (not assumed new-root/train). Stronger independent reload oracle
still required after workflow/policy passes. No acceptance claimed for retry yet.

The lean retry has now completed: separate-rs-r128-s4096-public-lean workflow
accepted evolving64/resume32→64/reload20; workflow SHA256
4ca5ca9c0e3abbc4153d2230726db399e18d83c87e78e4382aadd62a11d6c5c1.
Policy/provenance gate accepted actual4096/model-order/native-no-fallback and
all three terminal stages. Same production runtime sourcee01d6e... . Train64
was explicitly reused from headroom/train and its exact join revalidated.
Minhost train4.04380798/resume4.00336075/reload4.53755951GiB; no safety events,
unchanged4GiB guard. Resume margin only~3.4MiB at sampled minimum is NOT a
comfortable32GiB recommendation. Prior failed attempts remain failed evidence.
Separate stronger reload-reference20 is running from this actual trained
PEFT export. Its full loss/392×5/initial-state/data join is still required;
do not call the whole family or performance closed based on this workflow.

The stronger maxima reload reference has now completed20; explicit separate-
reference join ACCEPTED every loss and392 tensors in each of five categories,
exported initial state, BF16 roundtrip, fresh optimizer moments/scalar contract,
data and native/runtime identity. Gate SHA
c615f19f7d8bff7c41e21c25af39cb7c5e7b4574212547544a6d7717484e9564 at
separate-rs-r128-s4096-reload-reference20.reload-validation.json;
reference d1457f27d64074734a72a4fb53313b19134fa1e5c9ec2bc40b74e8deb2d40927.
Terminal telemetry clean/exit0, minhost7.20397949GiB. This closes rsR128/a128/B1
actual4096 correctness/lifecycle under the recorded contract, not all Qwen or
performance. Same native attention shared by the bounded oracle; not stock-HF
or an independent attention implementation. Prior paired/host failures retained.

Next new control launched sequentially: Qwen2-0.5B ordinaryR16/alpha32/B1,
actual mixed128/512 with64 varied records/updates and27 bucket transitions,
model-order bounded paired reference and qualified default short compile options.
qwen2-0p5b-r16-mixed64-internal is RUNNING, no acceptance yet. New pinned inputs
and module-tree bias semantics are documented externally; no model-name hack.

User requested contiguous automation instead of manual per-stage launches.
External run_family_batch.py now adopts the active Qwen2 internal job and runs
the prepared Qwen2/Qwen2.5/Qwen3-1.7 queue sequentially: internal64, exact gate,
public64/resume32/export/reload20, policy/terminal telemetry, stronger reload20
oracle/full trajectory join. Existing numerical/runtime/host gates unchanged.
Source86fc inventory checked before/after each stage; failure stops for diagnosis
with durable model/stage/exit/evidence report, later work NOT_RUN. No implicit
retry/overwrite/concurrent silicon.4external device-free controller tests pass.
family-lifecycle-batch-v1.report.json is the live authority. A batch pass does
not imply performance or the planned head64 actual4096 lifecycle has passed.

First automated family internal gate PASSED: Qwen2-.5 ordinaryR16/alpha32/B1
actual mixed128/512,64 finite exact loss+336×5 updates, all64 clipping-active,
27 actual bucket transitions. Gate
qwen2-0p5b-r16-mixed64-internal.mixed64-validation.json SHA
2fad27d6f3b429099ee334019a742b7253528df6da0f5a367534f24bb8a6d2b0;
terminal clean/minhost22.073616GiB. Same qualified runtime/source, biased QKV/
head64/GQA7/no qk norm, ordinary scale2. Internal evidence only. Batch advanced
automatically to public64/resume32/export/reload20, then stronger reload oracle;
no public acceptance before those gates complete.

Automated Qwen2-.5 ordinaryR16/a32 mixed128/512 public lifecycle now ACCEPTED:
train64/resume32→64/export/reload20 plus policy/native/runtime/terminal telemetry.
Production source remainse01d6e... . Stronger independent paired reload20 is
currently running; queue will require its full loss/336×5 join before moving
to Qwen2.5, then Qwen3-1.7. No full-family or performance acceptance yet.
Extra biased/head64 actual4096 fixture/descriptor and full sequential runner
are prepared externally, not yet launched;4device-free queue prerequisite/
command tests pass. It will require the whole first batch to pass before its
own64/public/resume/reload/stronger-reference lifecycle. No numerical code edits.

Qwen2-.5 ordinaryR16/a32/B1 actual mixed128/512 stronger reload20 PASSED:
all losses and336 tensors in each of five categories, exported initial state,
fresh optimizer moments, actual data and runtime joined. Gate
2d31e646c13202255c96de89d086544bd6797be6a0ae113e800ede466e90b67e;
accepted public workflow52e0316152c2a2a4bb18cf363fa0bd42888692e8ff9572da739c7409ca882b2c.
Reload oracle terminal completed0/no safety/sampling errors/minhost23.20237732GiB.
This exact current-source configuration's full lifecycle is now closed, not
every Qwen2 configuration. Queue automatically advanced to Qwen2.5-.5 rsR64/a64
mixed128/512 internal64, then will require all public/stronger reload gates.

Qwen2.5-.5 rsR64/a64/B1 actual mixed128/512 INTERNAL64 passed full exact loss
and336×5 categories,27 bucket switches,64 clipping-active updates. Terminal
clean/minhost21.28054810GiB; gate
f4976e7929f816016db352d2c8f490cc5582c31c5a04f7ed0849a945d240e57f at
qwen2p5-0p5b-r64-mixed64-internal.mixed64-validation.json. Automatic queue
advanced to public64/resume32/export/reload20 and stronger reload reference.
Not public acceptance yet; no numerical implementation change was necessary.

Qwen2.5-.5 rsR64/a64/B1 actual mixed128/512 FULL lifecycle now PASSED:
public64/resume32→64/checkpoint/export/reload20, policy/runtime/terminal telemetry,
plus stronger20-step exported-state oracle join for losses and336×5 tensors.
Workflow b2994f2a81b6c40c5f9a6d0f1ef16997cd1508a8fd8584cb41b84de1d7747a60;
stronger reload gate481a6eb04a1560a2a5cd0f5fa44e2b1610a7f239917ddf5023f56bd7d49f66fc
at external continuation/qwen2p5-0p5b-r64-mixed64-reload-reference20.reload-validation.json.
Reference terminal clean/minhost22.34786224GiB. Automatic queue advanced to
Qwen3-1.7 ordinaryR8/a16 mixed128/512 internal64. Production source unchanged.
This accepts one exact configuration, not every Qwen2.5 geometry or whole family.
External native timing queue prepared with5device-free runner controls; NOT RUN
and gated on all current family plus extra biased-long correctness. No new
performance acceptance or safe/native speedup claim.

User-directed scope transition: Qwen3-1.7 ordinaryR8/a16/B1 mixed128/512 current
INTERNAL64 passed (gate5e0b08e908e0a76f81888c24258dd45d78037a7f93caf1d97ace70dbcb154f4b).
Its remaining public lifecycle/strong reload checks and the extra biased-long
case are DEFERRED, not accepted. Only the outer automatic queue controller was
paused then retired after its live internal worker completed; no silicon PID
was interrupted. requested-performance-transition-v1 records this deliberate
user cancellation; frozen original batch state is not evidence of hardware failure.

User requested6 matched performance points: Qwen2-.5/Qwen2.5-.5/Qwen3-1.7 at
ordinaryR8/alpha8/S128 and ordinaryR128/alpha128/actual4096, B1, generic/native
each (12 sequential runs). Added request: ONE native Qwen2.5-.5 R128 comparison
on identical variable-length examples padded4096 versus physical buckets (2runs).
Current matrixv2 first native short run is live; no timing accepted yet.
Matrixv1 failed before card use because request metadata made a fresh output
nonempty; qualification-only sidecar fix/regression preserves direct overwrite
guard. No model/runtime source change. Timings, especially new configurations,
will not be promoted to byte-exact/lifecycle acceptance or original family closure.

2026-09-28 performance continuation: first matched Qwen2-.5 ordinaryR8/a8/B1
actual128 pair accepted, native819.213163ms versus generic8300.062908ms median
synchronized step,10.13175x workload speedup. Both4warmups/20measured/zero
measured XLA compilations; not byte-equivalent algorithm evidence. Native
ordinaryR128/a128 actual4096 also accepted1407.626441ms median, minhost5.869GiB.
Evidence: external continuation requested-performance-matrix-v2-* respective
TIMING.validation.json files. All completed training/export, qualified PJRT.
An external Python/uv device mapping after run3 caused the strict ownership
guard to stop matrixv2. No training failure, no PID killed; application UNKNOWN.
It exited naturally. External controller --resume-from now requires sealed
same-source/request/manifest/harness/inputs and terminal validated runs before
reuse;5host controls passed. Matrixv3 explicitly reuses runs1–3 without reruns
and starts run4 genericR128/S4096. Bucketingv2 waits for matrixv3. Original stopped
reports remain unchanged. No production, numerical, runtime or guard changes.

Run4 generic Qwen2-.5 ordinaryR128/a128 actual4096 failed DEVICE allocation in
first training forward_loss synchronization (torch_xla_ops.py:522), TTNN eq
output buffer469762048bytes/8banks. Needed58720256bytes/bank; free48947008,
largest45090688, allocated4228194368. Not enough total free, not only fragmentation.
Host minimum16.519161GiB/no safety/sampling errors, qualified PJRT loaded and
CPUconstFalse. Initialeval5.75 finite, no complete train update/no timing/no
speedup ratio. Native same-geometry timing had passed1407.626ms. This generic
schedule allocation failure does NOT reopen native attention or establish
unsupported semantics. Detailed sealed external run4/FAILURE_DIAGNOSIS.json.
Buffer size matches14*4096*4096*2 but logical tensor/retention cause UNKNOWN;
do not promote shape arithmetic into a proven compiler/attention diagnosis.

Run5 nativeQwen2.5-.5 ordinaryR8/a8/B1 actual128 accepted814.997689ms median,
20measured after4warmups, zero measured XLAcompiles, minhost24.586452GiB.
Gate12b199883f7d38b49eb04284207b6de619082710a91a2a8728f4e0e6e1973816 at
requested-performance-matrix-v3-qwen2p5-0p5b-r8-s128-native/TIMING.validation.json.
Run6 matching generic now active. Same qualified runtime has background Tracy
sampling threads even when project profile_phases is false; disclose this
unquantified runtime overhead, no silent library/setting change mid-matrix.
Parent RSS growth observed, causal attribution to Tracy remains UNKNOWN.

Run6 genericQwen2.5-.5 ordinaryR8/a8/B1 actual128 timing PASSED:
9069.092089ms median versus native814.997689ms,11.12775191x matched-workload
ratio;20measured/4warmups, both measured windows zero XLA compiles. Generic
gate c76070ff2ea5ca3aa54e7094490e1522f1502e824bbb2edf34886fa52b8162bf at
requested-performance-matrix-v3-qwen2p5-0p5b-r8-s128-generic/TIMING.validation.json.
Numerical equivalence UNKNOWN; this is timing-only acceptance. Run7 native
Qwen2.5-.5 ordinaryR128/a128/actual4096 automatically started. No source change.

Run7 nativeQwen2.5-.5 ordinaryR128/a128/B1 actual4096 timing PASSED:
1400.8809185ms median (outer interval1400.899293ms),20measured/4warmups,
zero measured XLAcompiles, minhost6.111873627GiB. Gate
d5b17ab212235eab57f17c7050b981a4700295076b6eba161b9c038b490710ae at
requested-performance-matrix-v3-qwen2p5-0p5b-r128-s4096-native/TIMING.validation.json.
Actual24steps finite/checkpoint/export completed; NOT a full correctness or
resume/reload acceptance for this new geometry. Matching generic run8 now
running. No source/runtime/guard change and no geometry reduction.

Run8 genericQwen2.5-.5 ordinaryR128/a128/B1 actual4096 FAILED DEVICE allocation
at2026-09-28 06:09:17, first training forward_loss synchronization
(torch_xla_ops.py:522), before a complete step. TTNN eq output requested
469762048bytes/8banks; needed58720256 per bank, free48947008, largest45090688,
allocated4228194368 of4277141376. Total free insufficient, not only fragmentation.
Initialeval finite6.5625; minhost17.307197571GiB/no safety or sampling errors.
Qualified6aba98... PJRT loaded, CPUconstFalse/opt1/HiFi4/FP32accumulation.
Not HOST RESOURCE LIMIT, not v556 linker, not native attention failure.
No timing or ratio against accepted native1400.8809185ms. Exact tensor identity
behind the dense-attention-sized allocation remains UNKNOWN. Preserve run8
FAILURE_DIAGNOSIS.json; terminal telemetrySHA
d489f9bd7087d5d5fc4dfb66c065fc8579921b06ca52a9d773df73616e6c7174.
External tt-smi was closed05:57:16 before initialeval completed/failed training;
startup not controlled cold-start. No reset, retry, downscaling or numerical
change. Queue advanced to requested Qwen3-1.7B nativeR8/a8/S128 run9.

Run9 Qwen3-1.7B native ordinaryR8/a8/B1 actual128 timing PASSED:
1064.729055ms median (p10 1058.278286/p90 1079.427315ms), outer median
1064.7421855ms;20measured/4warmup,minhost16.00907135GiB. Gate
87e54a993019e4b424b9a4569ea5da69cfea9144159411bea144edbd0ae79183 at
requested-performance-matrix-v3-qwen3-1p7b-r8-s128-native/TIMING.validation.json.
Actual native resident executor/no fallback, actual physical128 and short
compile options preserved despite4096context ceiling. Not current1.7B full
lifecycle acceptance (still user-deferred), not byte-equivalent generic/native
proof. Matching generic RUN10 automatically started; no production changes.

2026-09-28 06:21 USER REQUEST: skip RUN12 genericQwen3-1.7B ordinaryR128/S4096
before compilation/training. User expects the same generic DEVICE allocation
limit as runs4/8; record EXPECTED failure, SKIPPED/NOT TESTED, not an observed
hardware/runtime failure. No speedup ratio for that skipped pair. NativeRUN11
and bucketRUN13/14 remain requested. Exact external cancellation authority:
PERFORMANCE_RUN12_SKIP_REQUEST.json, SHA
af16ebc669963a0985bbf28c75a5b36cbceca4d7760692206253d57ce8f1893f.
External driver prelaunch guard returns125 with SKIPPED_BY_USER.json before
runtime/model setup. This receipt overrides the already-live controller's
generic nonzero-exit label.4stdlib-only controls passed; no production/runtime
or numerical changes, no training interruption. Reporting watcher v3 displays
the distinction; original request/report evidence remains preserved.

Run10 Qwen3-1.7B generic ordinaryR8/a8/B1 actual128 timing PASSED:
41564.3925505ms median (p10 41159.491919/p90 41932.065216), outer median
41564.4065985ms. Native1064.729055ms =>39.03753012x matched-workload ratio.
20measured/4warmup/zero measured XLAcompilations; minhost19.51898575GiB.
Gate e32cda0e40ca2122a02bc59843f83bc5c4537a90f642ac7f2638d913460b616a at
requested-performance-matrix-v3-qwen3-1p7b-r8-s128-generic/TIMING.validation.json.
Actual safe_torch_xla_autograd; first361.011s and247.665s excluded. Same
qualified runtime/precision/data, NOT byte-equivalent algorithms or deferred
1.7B public lifecycle acceptance. RUN11 nativeR128/S4096 now active; RUN12
remains explicitly user-skipped, followed by bucketing13/14. No production change.

Run11 Qwen3-1.7B native ordinaryR128/a128/B1 actual4096: HOST RESOURCE LIMIT,
not a Blackhole failure. Initialeval6.96875; first training step never completed.
Existing4GiB host-available guard stopped worker withSIGTERM at2.308433533GiB.
Observed shortfall1.691566467GiB; later peak unseen, full-run required host RAM
UNKNOWN. No second large worker in coarse process samples; last low sample
showed workerRSS21576692KiB/public parent1146284KiB, before finer telemetry's
minimum. Exact dominant host allocation UNKNOWN. No numerical change, no guard
relaxation, no downscale/retry; one occupied1GiB hugepage remains untouched.
Actual4096/CPUconstFalse/native/no fallback were recorded before termination;
final candidate/runtime wrapper evidence was not emitted afterSIGTERM, not
invented as complete. Detailed FAILURE_DIAGNOSIS.json; terminaltelemetrySHA
0272f26f543295e84014045aae5c5de9825e4472699edeffaec55757827ec766.
Run12 prelaunch user skip completed with receipt/exit125, no training/compilation.
Do not call its predicted generic allocation failure observed. Matrix finished
with3accepted short ratios; RUN13/14 smaller-model native bucketing pair proceeds.

Run13 nativeQwen2.5-.5 ordinaryR128/a128/B1, SAME mixed24-example dataset
all padded4096: timing PASSED.48steps,24warmup+24measured, measured epoch
33.866462846s outer interval (loop33.865918904s);34560useful/98304physical tokens,
1020.478583useful tokens/s, zero measured XLAcompiles, minhost6.44617462GiB.
Gate14c9cc49bc9702ca443dfbebe9742abc3609a097196ac430db63e2e588ec5bb5 at
requested-bucketing-timing-v2-fixed4096/BUCKETING_TIMING.validation.json.
RUN14 sameexamples with128/512/1024/4096 physical buckets begins. Whole-epoch
comparison only after its gate, not a ratio of mixed-shape medians or a new
byte-equivalent/lifecycle claim. This is the final requested silicon workload.

Run14 nativeQwen2.5-.5 R128/a128/B1 bucketed128/512/1024/4096 timing PASSED:
23.544900192s measured24-example epoch versus fixed33.866462846s,
1.438377847x whole-epoch speed ratio/30.4772385% elapsed reduction.34560useful
and34560physical tokens versus fixed98304physical;1467.833786 useful tokens/s
versus1020.478583.48totalsteps/24warmup,zero measuredXLAcompiles,
minhost5.59656143GiB. Sameexample multiset, different deterministic order;
not numerical-equivalence/lifecycle proof. GateSHA
3b28fd858421e394def477c7d1f0e6b5160c299f90c01c5198bc803946fc523c at
requested-bucketing-timing-v2-bucketed/BUCKETING_TIMING.validation.json.

Final idle host regression owned-host-final-performance-v1:1032passed,
1unchanged missing historical-authority failure,15warnings,16.85s. No xfail,
skip or archive fabrication. Final owned inventory1296files remains86fc10...
and qualified PJRT6aba98.../compiler75d6... rehash unchanged. All10accepted
timing-gate hashes/80input hashes rechecked; all21lifecycle stage-metrics hashes
matched prior seals. QWEN_CLOSURE_REPORT.md written outside project repository
for review with exact accepted/deferred/host/device boundaries. All requested
benchmark rows terminal; no further silicon or broad-feature jobs launched.
Not an unconditional all-Qwen or fully green release claim.
