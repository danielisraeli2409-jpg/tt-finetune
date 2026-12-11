# Roadmap

CURRENT POLICY UPDATE — 2026-10-25: memory efficiency precedes speed optimization.

Required order: finish combined R/S/B → optimize actual training-memory use and
buffer reuse/lifetimes/planner accounting → re-run previously planner/admission-
excluded configurations → speed profiling/optimization → final native-only
family benchmark. Current jobs continue; no active source/controller/math edit.
Memory improvements must preserve accepted exactness, RNG, state and lifecycle
contracts and be checked against actual physical allocations. Do not bypass
guards or call a software reservation failure measured hardware capacity.
All excluded pinned configurations remain in scope for the memory revisit.
Plan: `model_zoo/TRAINING_MEMORY_OPTIMIZATION_PLAN.md`.
Queue: `reference-system-20261011/DENSE_PHASE_ORDER_20261025_001.json`.

## Current — Source332 XGLM R32/B1/S512 compact phased STRICT5 PASS

2026-10-20. Full pinned **facebook/xglm-564M@f3059f01b98ccc877c673149e0178c0e957660f9**,
ordinaryR32/alpha32/B1/**actualS512**, same32-row fixture: **ALL5 loss hashes and
ALL7200 signed raw/clipped-gradient,adapter,AdamW m/v tensor comparisons exact**.
Signed zero NOT waived;61 retained strict assertions and ALL22 native gates pass.
No ATen/generic fallback; initial state/data/LR/source/runtime/compiler/descriptor
gates preserved. No external numerical/RNG/decoder installer in native.

Proof `reference-system-20261011/source332-framework-attention-interface-001/xglm564-r32-s512-compact-native5-003/STRICT_5_REVIEW_001.json`,
SHA **`3a84f6d6e20fb67a56bb33caa01e21115723372867b1e786d6285026d8e95a57`**.
Current source **332** `1125f831f6e5a566979206049cb4d9c3de20ca49f8d7c2e143e62667f77ee60f`,
owned4156/focused136 HOST unchanged. Independently qualified Original332/frontend009
TT5 reused unchanged, explicit repaired NOT default/frozen253/S128 inheritance.
All24 actual compact owners completed120FW/120BW;8actual IDs join8emitted native
programs with linear/fixed32x32 interfaces and0generic internal tensor operands.
No full device attention mask/probability checkpoint. Selected memory estimate
10,412,359,680B within25,769,803,776B budget; **complete physical peak UNKNOWN**.

Native003 unit terminal0/MainPID0, invocation `d3798ec3708143d7a13bbddff13d3b44`;
all hardware and independent readers terminal.1326.156s diagnostic process,
**NOT a clean performance result or a speedup claim**. Earlier1200s timeout,
startup device stall, independent FW-init failure/reset/tiny health receipts
and interrupted caches preserved; not promoted to PASS. No numerical changes
to make recovery work; no interrupted cache reused in003.

This is **source-bound STRICT5 ONLY**, not FULL/resume/reload/other R/S/B or
whole-engine attention acceptance. Geometry054:42 rows,**21source-scopedPASS**,
16UNTESTED/4BLOCKED/1PENDING. Current **roadmap129/S100/global408/observer004**;
`REFERENCE_LONG_SITE_PROGRESS_006.json` SHA
`561482d660970cfb88f549a3abde380a2f301c56417fcc5154880fbca4ff0ba6`.
No active job. Existing R30/BLOOM3/FULL authorities retain their own scopes.

**NEXT BUILD:** remaining generic nonlinear softcap complete two-axis
FW/BW/rematerialization, then remaining native defaults/physical lifetimes and
strategic S coverage. Preserve accepted225/226 literal BF16 compound math
(`dense_four_norm_compiled_math.SoftcapAdjoint`), actual GQA/rectangular query
geometry and mask order; plain MHA-only BF16 kernel/default widened CPU expression
are NOT substitute oracles. No repeated FULL or broad sweep. Whole-engine/S
incomplete; B/combined/performance gated. This supersedes older RUNNING text.

## Current — Device recovered; fresh-cache native S512003 RUNNING, not accepted

2026-10-20. **Source332 unchanged** `1125f831f6e5a566979206049cb4d9c3de20ca49f8d7c2e143e62667f77ee60f`,
owned4156/focused136 HOST; no numerical kernel/helper/optimizer/precision edits.
Qualified R32/S512 Original TT5 remains unchanged (82 gates/7200 records/365
callbacks), SHA `23f1f222381f54b554ea840b687d98bedffc2cf499cb827fb6d303134c9ca71f`.

Native001 timed out1200s after4 matching evolving loss values, NOT STRICT5.
Native002 then stalled BEFORE training in TT-Metal device-write queue, actual
repeated native stacks in `fetch_queue_reserve_back`/PJRT `ensure_layout`.
It was safely cancelled while its controller retained the lock until worker exit.
A separate fresh-cache tiny control failed firmware initialization/physical
cores1-2 timeout and explicitly requested reset. This is **device-state evidence,
NOT attention mathematics, host RAM or model-capacity failure**. The initial
trigger (watchdog/cache/another runtime condition) remains UNKNOWN.

Previously authorized card0/PCI04:00.0 reset underflock/all-owner guards succeeded
4.001s; existing actual device-data add then signed-bit exact/finite/ATen0/qualified
runtime in20.003s (diagnostic, NOT performance). Source/runtime/FW19.16/KMD2.11
unchanged. Recovery proof `source332-s512-runtime-recovery-001/RECOVERY_REVIEW_001.json`,
SHA `004bfe20f3b039bbe0027459a32ce7f4fb23bfea6cb5d1ed6a1342d94c11d58d`.
All failed attempts/caches preserved, not accepted or reused again.

The SAME R32/alpha32/B1/actualS512 native STRICT5 now runs as **native003**,
fresh process/cache,1800s bound, no reference rerun or state injection.
Unit `tt-finetune-xglm564-r32-s512-source332-compact-native5-v3-20261020.service`,
invocation `d3798ec3708143d7a13bbddff13d3b44`. It passed the prior stalled
initialization boundary; ALL5 losses/7200 signed records/61 strict/22 native/
actual-owner/compiler-shape gates remain PENDING. Verify THIS unit before work;
never edit active source/controllers/readers or launch a duplicate.

**Operational invariant:** no FD owners proves ownership release, NOT healthy
firmware after a hard timeout/forced stop. Require fresh-cache known real-device
exact health control BEFORE model retries; reset only if justified underidle/flock.

Live `REFERENCE_LONG_SITE_PROGRESS_005.json`; **roadmap128/S099/global407/
geometry053/observer004**. Geometry counts remain20 source-scopedPASS/16UNTESTED/
4BLOCKED/1PENDING/1RUNNING; no new model accuracy/FULL/peak claim. S/whole-engine
two-axis incomplete; B/combined/performance gated. Supersedes older current text.

Next nonlinear port must preserve `dense_four_norm_compiled_math.SoftcapAdjoint`
and its accepted literal BF16/compound contracts, NOT widened CPU-expression
semantics. Existing MHA-only BF16 score loop is NOT a drop-in GQA/rectangular
softcap owner (actual Gemma2-2B hidden2304,Q8x256,KV4). Preserve225/226 authorities.

## Current — S512 native002 RUNNING after preserved harness wall-clock cutoff

2026-10-20. **Source332 unchanged**, owned4156/focused136 HOST authorities intact.
New R32/alpha32/B1/actualS512 Original TT5 remains independently qualified:
82 gates,7200 finite signed records,365 actual RNG callbacks; proof SHA
`23f1f222381f54b554ea840b687d98bedffc2cf499cb827fb6d303134c9ca71f`.
Explicit repaired332/frontend009, NOT default/frozen253/CPU/inheritedS128.

Native001 is **terminal FAILED by its1200s watchdog**, NOT live despite its
stale training-metrics running field. Four evolving loss values match exactly;
full gradient/parameter/moment comparison UNKNOWN. No STRICT5 acceptance.
Minimum sampled available RAM47.973GiB: not HOST RESOURCE LIMIT or demonstrated
device-capacity/numerical failure. Entire process exited/card released; no reset.
Preserved `source332-framework-attention-interface-001/xglm564-r32-s512-compact-native5-001/TIMEBOUND_REVIEW_001.json`,
SHA `96b84d6536c91f566deb1589281275a1a4b9f4115c5825f2cefb2ecb5b4edf3c`.

Only the new **native002** is RUNNING:
`tt-finetune-xglm564-r32-s512-source332-compact-native5-v2-20261020.service`,
invocation `039833eb86194e3c948a1b78dc02a88f`. Fresh process/outputs,1800s bound;
285 immutable cache files39,481,021B hash-verified and privately copied before
device launch. No evolving tensor state restored; actual cache-hit benefit UNKNOWN.
Same source/model/data/seed/optimizer/precision/policy; NO reference rerun or
kernel changes. ALL5 losses/7200 signed records/61 strict/22 native/owner/compiler
gates still mandatory. Do not edit active source/controllers/readers or launch duplicates.

Live authority `reference-system-20261011/REFERENCE_LONG_SITE_PROGRESS_004.json`,
SHA `69f7130464d27dc901bf512becb78c0fa772de00ae99e6d6aa060eab438e8898`.
Current **roadmap127 / S098 / global406 / geometry052 / observer004**.
Geometry42 rows:20 historical source-scopedPASS,16UNTESTED,4BLOCKED,1PENDING,
1RUNNING (new XGLM R32/S512, NOT pass). Remaining nonlinear/default two-axis
paths, complete physical peak and S closure remain open; B/combined/performance
gated. This supersedes ALL older RUNNING/current text below.

## Current — Source332; R32/S512 Original TT5 qualified, compact native5 RUNNING

2026-10-20. Source332 `1125f831f6e5a566979206049cb4d9c3de20ca49f8d7c2e143e62667f77ee60f`:
**4156 owned /136 focused HOST PASS**. Only generic architecture-runtime
interface selection and honest dense-framework memory accounting changed.
All numerical kernels/owners/model helper/loss/clip/AdamW bytes unchanged.
Incompatible long-attention callers keep their real framework implementation;
this quadratic **Original reference is NOT called bounded native attention**.
Short/default pure-planner results and eligible streamed paths are unchanged.

Expanded resource frontend008 actual TT API component: **35,651,584 signed
floating words +16,777,216 mask elements exact**, registered VJP retained.
Its first real model attempt FAILED before training: Dynamo resolved a new
cloned geometry limit through immutable005's module. 42.006s diagnostic,
no safety event, >50GiB sampled available RAM; NOT native math/device capacity.
Failed008 source/logs/results preserved. New009 changes ONLY pure geometry
module identity, same AST/API bytecode/owners; **15 HOST checks** reproduce
the exact old failure and verify the new actual Dynamo trace without mutation.

The new TT5 reference completed and passed **all82 independent gates**:
5 actual steps,288 adapters,7200 saved finite signed tensor records,365 actual
RNG callbacks independently rederived, no ATen fallback. Proof SHA
`23f1f222381f54b554ea840b687d98bedffc2cf499cb827fb6d303134c9ca71f`.
298.04s diagnostic, NOT performance. Explicit repaired332/frontend009, **NOT
default, frozen253 or inheritedS128**. Reference acceptance alone is NOT native accuracy.

Actual compact native5 is RUNNING on the same pinned XGLM/32-row fixture,
ordinaryR32/alpha32/B1/actualS512. Unit
`tt-finetune-xglm564-r32-s512-source332-compact-native5-v1-20261020.service`,
invocation `46c5000d8c0b4e4e8b745cac707a0654`. All5 losses/7200 signed
raw/clipped/p/m/v records/all61 strict/all22 native gates required; no fallback.
Verify the SAME live unit before any new job; no edits to active source/readers.
**Native STRICT5 remains UNACCEPTED until terminal independent comparison.**

Live progress `reference-system-20261011/REFERENCE_LONG_SITE_PROGRESS_003.json`
supersedes002/001 and the earlier reference-RUNNING queue snapshot below.
At the last verified live observation:2 evolving native loss values match the
qualified TT reference exactly; full5-step tensor comparison STILL PENDING.
The same native unit remains active; do not launch a duplicate or alter its
1200s bound/hash-bound source. A wall-clock cutoff is NOT capacity/numerical failure.
API proof `reference-rng-resource-extension-001/API_RESOURCE_COMPONENT_REVIEW_001.json`;
namespace proof `API_DYNAMO_NAMESPACE_HOST_REVIEW_009.json`.
Current **roadmap126 / S097 / global405**, geometry051/observer004 unchanged.
Latest phased model accuracy remains Source329 R8/B1/S128 STRICT5; no new
long-S/native/FULL/capacity/complete-peak claim. Next actual compact R32/S512
STRICT5, then remaining nonlinear/default two-axis paths and physical lifetimes.
S/whole-engine incomplete; B/combined/optimization gated. Supersedes old current text.

## Current — Source331 unchanged; long-site reference blocker localized, RNG storage primitive exact

2026-10-20. Current production source remains **Source331**
`eff144831aded98d51346d26090af825dfa4803a0aee108a5d88ff52346d391a`,
4143 owned/167 focused HOST authority unchanged. No production or historical
reference/helper/kernel was modified; no new Original model job was launched.

The proposed pinned XGLM-564M R32/alpha32/B1/S512 requires a NEW reference.
Historical frozen253/frontend007 S512 attempt is preserved FAILED before training:
`XGLMAttention.config` assumption in the old streamed installer. Independently,
frontend007 and its uniform owner reject16x512x512=4,194,304 RNG elements above
the old1,048,576 cap. These are **reference integration/resource capability gaps,
not native numerical or Blackhole capacity failures**. Do not rerun unchanged
attempts, reuse S128 bytes as S512, lower S silently or invent a model oracle.

One isolated external full-uniform storage candidate now passes **32 HOST checks**
and **8,388,608 complete uniform words** (4,194,304 each high23/low7) plus complete
padded RNG states/full64 counter wrap against four unchanged old one-Mword
controls per case. Four actual IDs join6 emitted native programs; zero generic
internal tensor operands/no ATen fallback. Old admitted-size rendered C++ is
byte-identical; larger rendering changes only row/job counts. Three fixed CB pages
remain; output is explicitly budgeted DRAM. Candidate declares64MiB output cap,
but **only16MiB output per format was tested**, not the full declared range.

Proof `reference-system-20261011/reference-rng-resource-extension-001/UNIFORM_RESOURCE_COMPONENT_REVIEW_001.json`,
SHA `56464bdd26d0022810eb6a93ab32b98512bb37462f9d90c51eb739de4c47c5a9`.
Unit `tt-finetune-source331-rng-resource-v3-20261020.service`, invocation
`3f879b34e0bc4f41b8700293f8cf542b`, terminal0/MainPID0/card released.
16.003s diagnostic process, NOT performance. **Primitive ONLY**: expanded
dropout/Bernoulli/VJP API, reference installer and R32/S512 Original remain
UNQUALIFIED; native model R32/S512 remains UNTESTED/strict5 BLOCKED.

Next isolated resource-admitted frontend preserving actual API/seed/registered
VJP boundaries, then bounded API qualification and generic reference integration.
Only independently qualified actual TT5 can authorize the native STRICT5 comparison.
Existing Source329 phased short model proof, Source331 physical S4096 samples,
all prior R30/BLOOM3/FULL authorities retain own scopes. No new model/geometry/
lifecycle/peak acceptance. Remaining nonlinear/default attention and S incomplete;
B/combined/optimization gated. Current **roadmap125 / S096 / global404 /
geometry051 / observer004**, `REFERENCE_RNG_RESOURCE_PROGRESS_001.json` and
`MIXED_PHASED_TWO_AXIS_PROGRESS_006.json`. Supersedes older current text.



## Latest — Source331 phased memory ledger and actual two-axis owner observations PASS

2026-10-20. Source331 `eff144831aded98d51346d26090af825dfa4803a0aee108a5d88ff52346d391a`:
**4143 owned /167 focused HOST PASS**. Actual production compact phased owner
completed FW, saved-frame rematerialization and dQ/dK/dV at synthetic B1/H2/D64:
S512 F32, S2048 BF16/F32, S4096 BF16/F32. All outputs finite; no ATen fallback.
All **20 actual owner IDs joined25 emitted native programs**, linear/fixed32x32
interfaces and zero generic internal tensor operands. All sampled allocator deltas
fit the selected source-owned reserves. S4096 sampled DRAM: BF16 **23,511,040B**
(reserve28,319,744B), F32 **32,784,384B** (reserve40,902,656B).
S4096/S2048 sampled ratios1.96845/1.98315, NOT universal asymptotic or peak proof.

New `runtime/dense_phased_attention_memory.py` replaces obsolete quadratic
reservations ONLY for the selected compact phased policy. It preserves frozen/
optimizer/nonattention/head reserves, actual budget,1.25 headroom and full-buffer
RNG guards. Bucket-private identities persist; active checkpoint/workspace and
serial conversion phases use MAX, not SUM. Optional rematerialization and physical
tiled shapes are explicit; no unproven alias credit. L1/CB is separate from DRAM.
All old kernel/owner/evolving math/Original bytes and legacy default estimate
unchanged. Numerical source329 proof is NOT relabelled331.

Memory proof `reference-system-20261011/attention-physical-observer-001/COMPACT_PHASED_OWNER_MEMORY_REVIEW_001.json`,
SHA `aa288aa633dabff6fe0aa1f16a7125c2b53b1b9f4d0477e62577b18451d23705`.
Seal `source331-phased-physical-memory-001/SOURCE_331_001.json`, SHA
`574c97ff8f93b731668853879a8a2c4410b14f8b131a98dd781ba567cff87ae1`.
Unit `tt-finetune-source331-phased-owner-memory-v1-20261020.service`,
invocation `a8a34cf2c34f4be0ae65002e795f342a`, terminal0/MainPID0/card released.
266.035s diagnostic process time, NOT clean performance. Allocation observations
precede output CPU captures, which can move PJRT backing storage to host.

**Component memory/finite execution evidence ONLY**: NOT Original-TT model
STRICT5/FULL, long-S model training, other R/B/heads, capacity or complete transient/
per-core/CB peak acceptance. Latest phased public model accuracy remains
Source329 XGLM R8/B1/S128 STRICT5. Long input/residual full-uniform limits,
remaining nonlinear/other semantics and legacy defaults remain open.
Next context/resource-compatible long-site model STRICT5 plus remaining semantics;
no repeated FULL/Cartesian sweep. Complete physical peak UNKNOWN; S incomplete,
B/combined/optimization gated. Current **roadmap124 / S095 / global403 /
geometry051 / observer004**; `PHASED_ATTENTION_MEMORY_PROGRESS_002.json` and
`MIXED_PHASED_TWO_AXIS_PROGRESS_005.json`. This supersedes older RUNNING text.



## Current — Source331 selected phased memory ledger HOST PASS; hardware observation RUNNING

2026-10-20. Source331 `eff144831aded98d51346d26090af825dfa4803a0aee108a5d88ff52346d391a`:
**4143 owned /167 focused HOST PASS**; no errors/failures/skips/device initialization.
Only the selected compact phased resource ledger/observation integration changed.
All prior numerical kernels/owners/dropout/loss/clip/AdamW/Original bytes unchanged.
Legacy default estimate unchanged. Selected ledger counts actual linear destinations,
optional rematerialization, checkpoint roots without alias credit, and MAX of serial
conversion/active-bucket phases. Frozen/optimizer/nonattention/head reserves, budget,
1.25 headroom and actual full-buffer RNG limits remain. L1/CB is separate from DRAM.

One guarded sequential physical-owner diagnostic is **RUNNING, not accepted**:
`tt-finetune-source331-phased-owner-memory-v1-20261020.service`,
invocation `a8a34cf2c34f4be0ae65002e795f342a`.
Synthetic B1/H2/D64: S512 F32, S2048 and S4096 BF16/F32; actual native forward,
saved-frame rematerialization and dQ/dK/dV, calibrated public parent-mesh samples
before output CPU captures. Verify the SAME live unit before any new job; do not
edit source/controllers/reviewer while live. No model/reference/FULL job repeated.

Seal `reference-system-20261011/source331-phased-physical-memory-001/SOURCE_331_001.json`,
SHA `574c97ff8f93b731668853879a8a2c4410b14f8b131a98dd781ba567cff87ae1`.
Current job details: `reference-system-20261011/PHASED_ATTENTION_MEMORY_PROGRESS_001.json`.
Latest actual phased model proof remains Source329 XGLM R8/B1/S128 STRICT5,
NOT relabelled331 or long-S accuracy. Complete physical peak UNKNOWN; whole-engine/S
incomplete, B/combined/optimization gated. Remaining nonlinear/default semantics
and context-compatible long-S model checks follow the physical review.
This entry supersedes older Source330 current text; queue094/roadmap123/global402
are the last terminal publication, not a claim that Source331 has model acceptance.



## Current — Source330 stochastic metadata/allocation admission separated, HOST PASS

2026-10-20. Current owned source **Source330**
`b29eecdc32aff458d228832394f47ee163abfe9f8068be88112fd300a02b7843`:
**4121 owned /270 focused HOST PASS**, zero failures/errors/skips/device
initialization. No silicon job or model qualification was repeated for this change.

Logical phased sites now use the already-qualified random-access ThreeFry address
validator, independently of allocating a full uniform buffer. Selected compact
probability consumers bind to the actual two-axis attention object, not an unused
full-buffer dropout owner. The original **2^20 full-buffer limit remains enforced**
before allocation, including input/residual and legacy probability consumers.
Serialized site fields, full64 keys, frames, checkpoint/resume identity, all kernel
bytes and evolving forward/backward/dropout/optimizer methods are unchanged.

HOST checks include S512/S1536/S2048/S4096 logical probability sites and exact-object
owner rejection. These are **metadata/ownership checks, NOT long-S native/model or
capacity evidence**. Long input/residual sites exceeding the real full-uniform
limit remain explicitly blocked; this change does not bypass that separate limit.
The initial new HOST scaffold failed one test when it tried S768 input observation
on its 128-position mock; log/executed source preserved. The corrected test uses
explicitly synthetic validator metadata, without changing production observation.

Seal `reference-system-20261011/source330-phased-stochastic-admission-001/SOURCE_330_001.json`,
SHA `6b5a16f9761a01140f438c4bb6a0f5dcbbb75505899df19a5e5345d478a1ebc6`.
Complete dirty/.git/untracked/generated/runtime snapshot preserved. Latest actual
compact phased public model proof remains **Source329 XGLM-564M R8/B1/S128 STRICT5**
(all5 losses/all7200 signed records/all22 gates), NOT relabelled Source330.
Historical R30/BLOOM3/FULL and other attention-owner authorities retain own sources.

**Next:** derive/observe selected phased-owner lifetime/layout accounting and
replace only obsolete quadratic reservations; then context-compatible long-S
controls/STRICT5 and remaining nonlinear/default semantics. The old conservative
quadratic estimate and legacy default remain unchanged. Complete physical peak
is UNKNOWN. S/whole-engine attention incomplete; B/combined/optimization gated.
No broad sweep or redundant FULL. Current pointers **roadmap123 / S094 / global402 /
geometry051 / observer003**, `MIXED_PHASED_TWO_AXIS_PROGRESS_004.json`.
All HOST readers terminal, no hardware owner at publication. This section
supersedes older current/RUNNING headings below.



## Latest accepted — Source329 compact phased public STRICT5 PASS

2026-10-20. Pinned **facebook/xglm-564M@f3059f01b98ccc877c673149e0178c0e957660f9**,
ordinaryR8/alpha8/B1/actualS128: **ALL5 losses and ALL7200 signed raw/clipped/
adapter/AdamW records byte-exact**, ALL22 native gates,61 retained strict
assertions. All24 actual compact owners executed120 FW/120 BW calls;8 actual
IDs join8 emitted native programs with linear/fixed metadata interfaces and
zero internal tensor operands. No fallback. All workers terminal0/MainPID0.

Current Source329 `896ea90383a321d02e86dbbe5fc991ddd4c5f2376f37f1aaadedfab42b376785`,
4100 owned/253 focused HOST PASS. Proof:
`source329-compact-phased-attention-001/xglm564-r8-s128-native5-001/STRICT_5_REVIEW_001.json`,
SHA `2235f1ba983ff30d8b9220f82bf4f1f1e154992070df95e91cbdfd5dc8067d65`.
Qualified frozen253/frontend007 TT5 reused unchanged, explicitly repaired
NOT unmodified DEFAULT. No new reference or repeated FULL lifecycle.
218.028s is diagnostic process time, NOT a clean performance result.

This validates the explicit compact policy's complete native FW/BW at this
tested geometry. **NOT FULL/resume/reload/physical-padding, R32, longer S,
B>1, capacity or whole-engine acceptance.** Legacy default still quadratic;
old conservative resource estimate and full-site stochastic guard unchanged.
Physical complete peak remains UNKNOWN. S incomplete; B/combined/optimization
gated. R30/BLOOM3 and older model lifecycles retain their source identities.

Next separate logical RNG address metadata from actual full-buffer admission,
derive/observe selected phased memory lifetimes, close nonlinear/remaining
semantics and default routing, then targeted context-compatible long-S checks.
No broad sweep or redundant FULL. `MIXED_PHASED_TWO_AXIS_PROGRESS_003.json`;
current pointers **roadmap122 / S093 / global401 / geometry051 / observer003**.
This entry supersedes the older RUNNING publication below.



## Current — Source329 compact phased public STRICT5 RUNNING, not accepted

2026-10-20. Native-loop FW/dQ/dK/dV transferred successfully:
**106,496 signed words exact**, both BF16/F32, H2/S64/D64 and H1/S160/D32.
All16 actual owners join to16 emitted native programs, zero internal tensor
operands, no per-pair Python dispatch, no ATen fallback. This is Source328
COMPONENT evidence, not Original model-training acceptance.
Proof `mixed-phased-two-axis-001/MIXED_NATIVE_LOOP_BACKWARD_REVIEW_001.json`,
SHA `2c40d7b023c30c9a65327fa5f5594aac10c8281cd5c1016be9cb2cee7cf39bb9`.

**Source329** `896ea90383a321d02e86dbbe5fc991ddd4c5f2376f37f1aaadedfab42b376785`:
**4100 owned /253 focused HOST PASS**, no failures/errors/skips/device init.
Ported physical programs identical to the reviewed prototypes; legacy attention/
residual/projection AST and all previous kernels/loss/clip/AdamW unchanged.
New explicit `TT_FINETUNE_PHASED_ATTENTION_MEMORY_POLICY=two_axis_native_loop_candidate`
selects bounded probability dropout, five linear checkpoint tensors and three
native BW programs. Selected factory uploads no full mask. Default legacy route,
old conservative resource reservation and full-site metadata guard remain unchanged.

Actual public pinned XGLM-564M ordinaryR8/alpha8/B1/S128, five evolving steps:
**RUNNING at this publication; accuracy PENDING**. Reuses qualified frozen253/
frontend007 TT5 unchanged, explicitly repaired NOT unmodified DEFAULT; no new
reference/FULL job. Unit
`tt-finetune-xglm564-source329-compact-phased-native5-v1-20261020.service`,
invocation `67344befbcec4dd6a7fea7ccea183317`. Check the live unit/result, not
old RUNNING text, before any new job. No production/controller edits while live.

Source seal `source329-compact-phased-attention-001/SOURCE_329_001.json`, SHA
`9fac134d4f9c226eee826e23ff8ba3b7f51794dd40a7b28de9254008059be8d5`.
Details `MIXED_PHASED_TWO_AXIS_PROGRESS_002.json`; pointers
**roadmap121 / S092 / global400 / geometry051 / observer003**.
Remaining: model STRICT5 review, selected-owner accounting/physical peak,
long-site admission, nonlinear/remaining semantics and default dispatch.
**S/whole-engine attention INCOMPLETE; B/combined/optimization gated.**
Historical R30/BLOOM3/model lifecycles keep their own source identities.



## Current frontier — mixed/phased two-axis component and native-loop forward exact

2026-10-20. Canonical **Source328 UNCHANGED**,4007 owned/169 focused HOST PASS.
Complete external two-axis FW/rematerialization/dQ/dK/dV matches **133,120 signed
words** across BF16/F32 at H2/S64/D64 and H1/S160/D32. Separate native FP32
dropout packing matches **18,432 FW/registered-VJP words** at p.1/.2/.5.
Native-loop forward + saved-key replay now matches **36,864 signed words**:
FP32 H2/S64/D64 and both phases H1/S160/D32. Three actual owners joined to
three emitted native programs, linear/fixed metadata interfaces, zero internal
tensor operands; no per-attention-pair Python dispatch. No ATen fallback.

These are **existing-native COMPONENT controls, not independently qualified
Original-TT model training or new STRICT5/FULL/R/S/B acceptance**. Public mixed
sequential attention STILL retains its legacy quadratic state. Native-loop BW,
generic public integration, remaining semantics/defaults, long-site admission
and complete physical peak remain OPEN. S incomplete; B/combined/optimization
gated. Historical R30/BLOOM3 and Source327 Phi2 STRICT5 retain their own sources.

Next native-loop row correction/dQ/dKdV with exact RNG/FP32 dropout/clamp-tie
boundaries, then narrow integration + HOST + affected actual XGLM public STRICT5
against its independently qualified Original. No broad sweep/FULL repetition.
Evidence and preserved build/HOST/reader failures:
`reference-system-20261011/mixed-phased-two-axis-001/README.md`;
`MIXED_PHASED_TWO_AXIS_PROGRESS_001.json`.
Current pointers **roadmap120 / S091 / global399 / geometry051 / observer003**.
All workers terminal/card released at publication; supersedes older LIVE text.



## Latest component — fixed-tile stochastic forward/backward exact

2026-10-20. Production **Source328 remains UNCHANGED** (4007 owned HOST PASS).
External random-access ThreeFry: **49,152 output words +98,304 metadata/echo
words including padding exact**, both high23/low7, full64 counter wrap and
runtime origins. Eight actual IDs joined to eight emitted fixed-tile programs.
Separate phased dropout: **61,440 signed words exact** (36,864 FW/24,576
registered native-API BW), BF16/F32 and functional frozen-input FW, probabilities
.1/.2, saved forward frame retained after actual controller advance.
Final RNG scaffold has three4KiB CBs;12KiB/core is a SOURCE bound, NOT peak proof.
Controls are unchanged native RNG/logical transport and PhasedDropoutOwner,
NOT CPU floating outputs or newly qualified Original-TT training references.
Proofs under `reference-system-20261011/attention-two-axis-dropout-001/`:
`THREEFRY_RANDOM_ACCESS_COMPONENT_REVIEW_003.json` SHA
`ebfdb55901106b2b53bd400b895546aa4ba0345e751efacce53530d659dab9de`;
`PHASED_DROPOUT_TILE_COMPONENT_REVIEW_004.json` SHA
`065dd6b0e0d53f8c3e234d4efaa868ab1ac74ce94787fbf2ef2c6333f1fb8b4a`.
Details and preserved ABI/tuple-harness failures: `DEVICE_PROGRESS_001.md`.

**NOT complete attention/model/STRICT5/FULL/long-S/B acceptance.** Functional
frozen-input BW and existing full-site admission guard remain unchanged.
Mixed sequential attention STILL retains full masked/P/dropped matrices.
Next implement its actual BF16-first/FP32-later QK + additive/clamp + FP32
probability/dropout/PV and registered-VJP/clamp-tie grammar with bounded tiles.
Then nonlinear softcap/remaining defaults and complete physical accounting.
No accepted oracle/kernel changed. S incomplete; B/combined/performance gated.
Current pointers **roadmap119 / S090 / global398 / geometry051 / observer003**;
`TWO_AXIS_STOCHASTIC_PROGRESS_001.json` is component-only, not model progress.
All workers terminal/card released at publication; supersedes older LIVE text.


## Latest frontier — Source328 selected typed physical-memory ledger HOST PASS

2026-10-20. Owned source `ea12e0685c73505ec9a824b56577461d78ce5182522ae192491e48ecb10e98c1`;
**4007 owned /169 focused HOST PASS**, zero failures/errors/skips/device initialization.
Only selected compact typed admission/accounting and a pre-upload policy-drift guard changed;
ALL numerical kernels/forward/backward/loss/clip/AdamW and legacy default estimates unchanged.
Obsolete quadratic attention reservation is removed ONLY for that selected owner. Actual tiled
head/channel padding, persistent identities, checkpoint and serial conversion reserves are explicit;
inactive checkpoint buckets and mutually exclusive conversion phases use MAX, not SUM.
Frozen/optimizer/non-attention/head-projection reserves, budget and1.25 headroom are preserved.
Seal `reference-system-20261011/source328-typed-physical-memory-ledger-001/SOURCE_328_001.json`,
SHA `abb603ead595d67fe8b32b152e37018905499f8b59142bcb4f8cb6bfa2d25bde`.

Separate Source327 owner observations:12 BF16/FP32 cases through S4096,102 actual generic programs
with zero internal tensor operands. Lifetime/layout review confirms BSHD H2->32/D80->96 padding:
dropping EACH FP32 returned output releases6,291,456B atS512 and25,165,824B atS2048.
Do NOT scale this synthetic H2 return buffer by16 to infer actual H32 model memory.
See `reference-system-20261011/attention-physical-observer-001/TYPED_LIFETIME_AND_LAYOUT_FINDING_002.md`
and `COMPACT_TYPED_OWNER_LIFETIME_REVIEW_002.json` (SHA `45edc92b26e59f437b834abace9d332da1e382ebdd626cf8ff9a4f5a3520b440`).
No CPU capture/finite gate in that attribution-only control; earlier cohort separately checked finite.
Neither memory control is model accuracy or complete physical peak evidence.

Latest actual model proof remains **Source327 Phi-2 STRICT5**, all5 exact losses/all9600 signed
records/all22 gates. NOT relabelled current Source328 or rerun for this metadata-only change.
Complete transient/per-core/physical-CB peak stays **UNKNOWN**. Other attention semantics/default
dispatch and S remain incomplete; B/combined/performance gated. Next nonlinear softcap and indexed
probability-dropout two-axis gaps, with preserved Original contracts and targeted component/STRICT5.
Pointers **roadmap118 / S089 / global397 / geometry051 / observer003**.
All workers terminal/card released at publication. This entry supersedes older current/running text.


## Latest frontier — Source327 Phi-2 compact typed attention STRICT5 PASS

2026-10-20. Current owned source `a059e2bce0107adee956f5e754ccc928b144897760af89344efbb63e2873935b`;
**3976 owned /294 focused HOST PASS**. Pinned Phi-2
`810d367871c1d460086d9f82db8696f2e0a0fcd0`, ordinaryR8/alpha8/B1/actualS128:
**ALL5 losses and ALL9600 signed raw/clipped/adapter/AdamW records byte-exact**,
ALL22 native gates. All32 actual compact typed owners:320 FW/160 BW;
5 reported SDK loss forwards,5 complete logical replays,5 real backwards.
Source217's independently qualified EXPLICITLY REPAIRED Original TT reused
UNCHANGED; old207 remains INVALID. No new oracle/ATen waiver/fallback/ref rerun.
Proof `reference-system-20261011/source327-compact-typed-attention-001/phi2-r8-s128-native5-001/STRICT_5_REVIEW_001.json`,
SHA `c3bc55c2ad1dd3094620e3afe7517a4f1059cb83260fafdb87e724a66f205782`.
Source seal SHA `c2bf5d23b65c30349368f755e98871607768382aee321e245aebb3de3a36d382`.

New opt-in `TT_FINETUNE_TYPED_LOGICAL_ATTENTION_MEMORY_POLICY=two_axis_native_loop_candidate`
keeps distinct BF16-first/FP32-later logical replay/adjoint and SDK loss primal.
No chain device full-mask upload; fixed32x32 attention tiles, five linear saved
tensors, logicalD80/physical96. Actual27 owner IDs joined to emitted programs.
Legacy selection/reports and ALL previous kernels, Original TT, loss/clip/AdamW
bytes unchanged. Component reported/adjoint words and replay API separately reviewed.
188.027s is a diagnostic, NOT clean performance. This is tested STRICT5 ONLY:
not a repeated FULL/resume/reload/physical-padding or broader R/S/B grant.

**Still open:** mixed-profile estimator retains obsolete quadratic reservation;
must derive real selected-owner/lifetime accounting, not raise/bypass budgets.
Scoped destination filter in this run is empty; NOT allocation evidence.
Complete transient/per-core/physical-CB peak remains UNKNOWN. Other native
attention contracts/default dispatch still require closure. Details:
`source327-compact-typed-attention-001/MEMORY_ACCOUNTING_FOLLOWUP_001.md`.
Current pointers **roadmap117 / S088 / global396 / geometry051 / observer002**.
Historical sources keep their identities, not relabelled Source327.
S/all-engine bounded attention INCOMPLETE; B/combined/performance gated.
All workers terminal/card released at publication; older RUNNING entries are historical.

## Latest attention component — typed BF16/FP32 compact adjoint exact

2026-10-20. Production Source326 and its NemotronMini4B STRICT5 remain unchanged.
External typed logical attention now matches **ALL2621440 signed words** for
reported output/dQ/dK/dV, BF16-first AND FP32-later, logicalD80/physical96/S128.
A missing dQ FIFO27 publication wait was isolated; earlier failed attempts remain.
Proof `reference-system-20261011/typed-logical-two-axis-001/COMPACT_TYPED_COMPONENT_REVIEW_004.json`,
SHA `1361c167e7410f93dabbe1086d96b9fd8f490c8991dfcd06e4cdef68392db147`.
31 external HOST PASS; owned suite remains3932, not3963. Candidate is NOT routed:
logical replay output/API and actual-model integration/STRICT5 remain pending.
Physical peak UNKNOWN; not FULL/all-RSB/whole-engine acceptance. Next details in
`typed-logical-two-axis-001/README.md` and `DQ_PUBLICATION_WAIT_FINDING_001.md`.
Current pointers **roadmap116 / S087 / global395 / geometry050 / observer002**.
All component workers terminal/card released. S incomplete; B/combined/perf gated.

## Latest frontier — Source326 compact raw-GQA STRICT5 PASS

2026-10-20. Source326 owned `b275d0b6178e466397b5c9a1b8649dc8011c6e8e078166469d9a389a2f423419`;
**3932 owned /55 focused HOST PASS**. Pinned Nemotron-Mini-4B
`791833e92ebddb0bc2c1007f6d2b6764f886a2ae`, ordinaryR8/alpha8/B1/actualS128:
**ALL5 losses, ALL9600 signed raw/clipped/adapter/AdamW records, ALL22 native
gates exact** against independently qualified raw Original209, reused UNCHANGED.
All32 actual compact GQA owners ran5FW/5BW each, with fixed32x32 score tiles,
six sequence-linear saved tensors and no full mask/P/resident adjoint arena.
The real custom unit-offset norms, partial-position boundaries, BF16 K expansion
BEFORE FP32 root, BF16 dQ BEFORE inverse position, and one-pack GQA are retained.
No fallback, source/runtime drift, CPU oracle, scalar/ATen waiver or safety event.
Proof `reference-system-20261011/source326-compact-raw-gqa-reporting-001/nemotron-mini-r8-s128-native5-002/STRICT_5_REVIEW_001.json`,
SHA `9adeea8ccb74091ac73189ae186190972a45e92493e73e43fd503a97f6f83d36`.
Attempt001's copied observer rejected normal native-planner metadata before training;
it is preserved. Retry requires positive typed admission and all65 original norm
definition checks; no production mathematics or strict gate was weakened.
202.026s diagnostic process time is NOT a clean performance result.

Separate Source324 actual compact-program observations span S128/512/2048/4096:
28 serialized generic programs, zero internal tensor operands; sampled live
DRAM deltas grow approximately linearly. These and Source326's3 owner-return
snapshots are **NOT complete transient peak/per-core/physical-CB proof**.
Physical peak remains UNKNOWN. Candidate selections remain opt-in; legacy/default
dispatch and remaining typed attention paths are not whole-engine acceptance.
Source326 proof is tested STRICT5 ONLY, NOT new FULL/resume/reload/broader R/S/B.
Earlier accepted sources retain their own identities, not silently Source326.
Current pointers: **roadmap115 / S086 / global394 / geometry050 / observer002**.
Next remaining typed two-axis owners and actual allocation/lifetime accounting;
S/all-engine attention INCOMPLETE; B/combined/performance remain gated.
This latest entry supersedes older paragraphs labelled current/running below.

## Current frontier — Source324 compact module attention STRICT5 PASS

2026-10-20: Source324 `284683abab973e818424af7b2dc948fe0da8f5146fd56a324cad5aae93b0a1e5`;
3920 owned/165 focused HOST checks PASS. Pinned OpenELM-450M B1/ordinary
R8/alpha8/actual S128 now passes ALL5 exact losses, ALL4000 signed evolving
raw/clipped gradient, adapter and AdamW records, and ALL22 native gates.
All20 layers used the compact two-axis owner:200 FW,100 compact checkpoint
and100 BW calls; fallback=null. Independently qualified frozen Original197
reused UNCHANGED; no new oracle or relaxed signed-zero gate.
Proof `reference-system-20261011/source324-module-preflight-dispatch-001/openelm450-r8-s128-native5-001/STRICT_5_REVIEW_001.json`,
SHA `6239a100654dc3a16c8a920efee8293984a6b485e240dadbb1a7be551f219d83`.
Worker exited0/MainPID0. This is tested STRICT5 ONLY: not FULL/resume/reload,
not broader module R/S/B, not measured physical allocator/peak acceptance.
Fixed32x32 tile/source/interface bounds do NOT replace physical observations.
Current pointers: roadmap114 / S085 / global393 / geometry049.
Next: actual existing-mesh allocation observation and remaining supported
bounded-attention paths. S incomplete; B/combined/performance remain gated.
Earlier RUNNING/pending entries below are historical, superseded by this proof.


## Previous observation — Source324 model STRICT5 was running (now PASS above)

2026-10-20: Source324 `284683abab973e818424af7b2dc948fe0da8f5146fd56a324cad5aae93b0a1e5`,
3920 owned/165 focused HOST PASS. Complete opt-in module FW/checkpoint/remat/BW
now uses fixed32x32 attention tiles, no full device mask/P/adjoint arena.
CPU semantic-preflight dispatch corrected; no kernel or reference math changed.
One pinned OpenELM-450M R8/B1/S128 native5 worker is RUNNING against frozen
independently qualified Original197 evidence. Unit
`tt-finetune-source324-openelm450-r8-s128-native5-v1-20261020.service`.
NOT a numerical PASS yet;4000 signed records and all22 gates pending review.
Existing module compiled-joint R8/S128 guard retained; broader geometry not inferred.
Physical peak UNKNOWN, S incomplete, B/perf gated. Details:
[attention status](/home/danielisraeli/model_zoo/NATIVE_ATTENTION_MEMORY_STATUS.md).

## Current frontier — bounded SDK component exact; module integration next

2026-10-20: roadmap110 / S081 / global389. Source322 unchanged; no silicon job active.
SDK forward exact73728 words; grouped S128 SDK/PV/dQ/dK/dV component exact.
S160 failed legacy native-control comparison is preserved. Literal compiled-TT
dQ40960 and dK10240 (shared one-pack group reducer) match the bounded candidate;
NOT a replacement qualified Original training oracle or model STRICT5.
Proof `module-finite-mask-two-axis-001/S160_LITERAL_ADJOINT_REVIEW_001.json`, SHA
`4d3f94d6bfe0e3f0fd3af23eb242bcfc83af01ec6c29bfff15bb0f7d9cbc850c`.
CB-epoch hypothesis rejected; no production math change. Compact module integration
then actual model STRICT5 next. S incomplete, physical peak UNKNOWN; B/perf gated.
Details: [attention status](/home/danielisraeli/model_zoo/NATIVE_ATTENTION_MEMORY_STATUS.md).

## 2026-10-20 — bounded SDK forward component exact

Source322 unchanged. External SDK explicit finite-mask forward matches ALL73728 signed
words at actual S128/S160, with both tile axes32 and no mask/internal tensor operands.
Proof `module-finite-mask-two-axis-001/SDK_FORWARD_COMPONENT_REVIEW_001.json` SHA
`39c9a5003db280066286911541b395ba888cb032a1cbc0612876837eca3afbe3`.
Preserve actual per-owner HiFi2/BF16 contract. NOT model STRICT5 or physical-peak acceptance.
Grouped composition/module integration next; S incomplete, peak UNKNOWN, B/perf gated.
See [attention status](/home/danielisraeli/model_zoo/NATIVE_ATTENTION_MEMORY_STATUS.md).

## Current frontier — S2048 STRICT5 PASS; finite-mask GQA component exact, SDK primal next

2026-10-20: roadmap109 / S_AXIS_QUEUE_080 / global388 / geometry048.
Source322 `fb11677dbf99d2cf785fef2a7b6b1bbbc7bf99fc2e762acac4e60bbd50aadee4`
owned3852/focused339 HOST PASS. Generic compile-only head precision election
closes BOTH same-source controls against unchanged independently qualified TT:
- BLOOM560 R8/alpha8/B1/S128: ALL5 losses, ALL4800 signed records, ALL22 gates
  EXACT; compiler-elected BF16 caller, no FP32 head owner instantiated.
  `source322-compiler-head-election-001/bloom560-r8-s128-regression5-001/STRICT_5_REVIEW_001.json`,
  SHA `2f890d5e76f6eadc63a90a8f6bdde872a9b6e5efe2f9294009177ed100cf13df`.
- BLOOM560 R32/alpha32/B1/S512: ALL5 losses, ALL4800 signed records, ALL22 gates
  EXACT; compiler-elected unrounded FP32 caller, five consumed native FW/BW
  generations, no FP32 frozen weight duplicate.
  `source322-compiler-head-election-001/bloom560-r32-s512-native5-001/STRICT_5_REVIEW_001.json`,
  SHA `b7a1ddb9effe6fb6ddcd311e1f0c2d37c8bf42a1c02398197af2d5d027372a31`.

Join `source322-compiler-head-election-001/HEAD_ELECTION_INTEGRATION_REVIEW_001.json`.
The exact compiled graph-key, serialization, affine/head def-use and loaded
PJRT/compiler/runtime hashes are verified. NO model-name/specific-S lookup,
changed reference, kernel mathematics, precision option, tolerance or fallback.
Both Original5 controls reused, not rerun; old Source321 PASS/FAIL preserved.
Short reader001 mistakenly requested the long controller's unrecorded live-call
file; preserved. Reader002 validates the ACTUAL saved static bias owner evidence
plus every unchanged canonical strict gate; no hardware rerun or invented calls.

H2560/logicalD80/physicalD96 BLOOM3B R8/B1/S128 now also STRICT5 PASS:
ALL5 exact losses, ALL6000 signed records, ALL22 gates and all30 actual two-axis
owner FW/BW/checkpoint calls; actual compiler-elected BF16 head. Unchanged
qualified Original288 reused, not rerun. Proof
`source322-compiler-head-election-001/bloom3b-r8-s128-regression5-001/STRICT_5_REVIEW_001.json`,
SHA `dae0bdac1ed26d6ddad865283be56cdbd9e0866dc83ebd0ce701d17e2063d584`.
Current Source322 total:20 exact losses/20400 signed records across4 controls,
NOT a new FULL, all-model/source-wide, or physical-memory acceptance.

NEW actual BLOOM560 R32/alpha32/B1/S2048 ORIGINAL reference5 independently
QUALIFIED: all72 assertions/all4800 finite signed records, actual2048 data-plan/
label join, no ATen waiver. Reference
`source322-compiler-head-election-001/bloom560-r32-s2048-original5-001/QUALIFIED_REFERENCE_REVIEW_001.json`,
SHA `70b2bec39074f9a0d054846e94fb5ad723d55ac1ee9f4d975eac2eec93f9eb5f`.
Original source remains frozen288
`e97d6ebeacc003914e4564ec18c43f2d0d8b66c0cf1eb0f7047f25cc19e5f992`;
same opt1/hifi4/FP32-dest/CPU-constevalFalse and disclosed static-select layout/
code-cache lifetime controls, NO new floating/compiler arithmetic repair.
Reader001 nested scope still pointed at old S512, so rejected its old geometry;
preserved. Reader002 verifies both actual S2048 bindings and every existing gate.
No hardware rerun or numerical waiver.

Actual S2048 native attempt001 hit its guarded 900-second harness deadline,
not a demonstrated numerical, device, or HOST RESOURCE LIMIT failure. ALL3
completed losses and ALL2880 saved signed records are exact to the qualified
Original. Proof `source322-compiler-head-election-001/bloom560-r32-s2048-native5-001/LIVE_PREFIX3_REVIEW_001.json`,
SHA `24e3ce1ef2d50b1c05de1a32a4287af3d9b80a08a9adeb08419a0c8818eb4cd3`.
This is THREE_STEP_PREFIX_EXACT, NOT STRICT5; no final checkpoint or full
physical AdamW/resume proof. Stale metrics saying running do not override the
terminal unit and EXECUTION timeout. Minimum global available host memory was
31.64 GiB, not a measured per-job RSS peak.

After the terminated process tree released ownership, one tiny real device
add passed all1024 signed words with qualified runtime and ATen0; NO card reset.
Same-source native5 attempt002 now STRICT5 PASS:
`tt-finetune-bloom560-r32-s2048-source322-native5-v2-20261020.service`,
invocation `f0dab1a4df504546bafb5007d202ef3d`, terminal exited0/MainPID0,
1392.184 diagnostic seconds with no safety event. ALL5 exact losses:
[0.609375,0.6171875,0.5625,0.54296875,0.5390625]; ALL4800 saved signed records
(raw/clipped gradients, parameters, first/second moments) and ALL22 gates PASS.
Actual compiler-elected unrounded FP32 head and all24 actual two-axis FW/BW/
checkpoint owners verified. Independent complete proof
`source322-compiler-head-election-001/bloom560-r32-s2048-native5-002/STRICT_5_REVIEW_001.json`,
SHA `59d2cccd2c9177bda3b3629a95bc8a20ed8c564f9da49acb068766775a4cac4d`.
The1800s budget was justified by the observed335s first/267s later steps; ONLY
the external time allowance changed. Source/reference/runtime/owner/resource
guards, numerical gates, precision, geometry, data and LR unchanged. Only
verified inactive content-addressed Metal cache reused, not XLA graph cache or
model state. No repeated Original, HOST suite or source snapshot. This is
actual S2048 STRICT5, NOT20/resume/reload/FULL or physical-peak acceptance.

The isolated finite-mask primitive now COMPONENT EXACT, not model acceptance:
`tt-finetune-finite-mask-two-axis-source322-v1-20261020.service`,
invocation `c8564f0bbb3b4f01b2c31ea7c9ea26de`, terminal exited0/MainPID0.
ALL131072 signed PV/dQ/dK/dV words exact for BF16 and FP32 finite-min masks at
B1/H2/S128/D64; ATen0, qualified unchanged runtime, source inputs unchanged.
Independent `module-finite-mask-two-axis-001/COMPONENT_REVIEW_001.json`,
SHA `933ea51ebf9a225daa38840301057d08642e188ee6cfedfdbfb16658b19aed76`.
24.004 diagnostic seconds, NOT clean performance. No hardware worker active.

Canonical Source322 UNCHANGED. External
`module-finite-mask-two-axis-001/finite_mask_prototype.py` preserves actual
finite-min/negative-zero mask words procedurally in fixed32x32 readers, with
inherited FP32 compute/writer/CB/reduction order unchanged.17 pure pattern
and65 AST descriptor checks PASS; scope `module-finite-mask-two-axis-001/HOST_REVIEW_001.json`.
The first two HOST descriptor attempts were fixture errors, preserved, not
silicon failures. Existing literal TTNN probability/PV and resident adjoint are
COMPONENT controls, NOT a replacement Original training reference. Diagnostic
controls intentionally retain full mask/P; this is NOT a whole-job memory
acceptance run. Candidate is not selected in production. SDK reported-forward,
GQA, whole-module/model and physical-allocation acceptance remain UNPROVEN.
The first GQA component failure remains preserved:
`module-finite-mask-two-axis-001/GQA_FAILURE_REVIEW_001.json`,
SHA `e26f3e81745be1e9009fc17ee557a5b67a9128e5fd5b47b8e9b280c8bd5a5cae`.
PV was exact; dQ29812/dK1731/dV1723 words differed. A bounded actual NoC prefix
now LOCALIZES the operand role, not an attention-math defect:
`module-finite-mask-two-axis-001/GQA_PREFIX_REVIEW_001.json`,
SHA `9909a8acce28433560dd467aeaedd846e1310a14a81af2cd0d1680af7c934807`.
ALL1024 repeated scaled FP32 K words equal a BF16 round-trip, while the actual
adjoint consumes the original unexpanded FP32 K. P, dP, row correction and V
transport are exact. ALL1024 apparent dS differences are exactly the old
diagnostic's Default TF32 publication truncation. Do NOT add a dS round-trip,
rewrite softmax or change unpack modes. This repeat behavior is already in
2026-10-13 ADD105; preserve actual numerical profiles instead of applying its
BF16-repeat-before-root fix blindly to this distinct rounded-score module path.
Prefix001's local TTL-module capture failure is preserved; prefix002 fixes
only the diagnostic scaffold, reuses saved controls, and publishes raw NoC
tiles. HOST prefix16/17 checks PASS; intermediate HOST collection error retained.

One justified generic candidate now GQA COMPONENT EXACT at B1/H4/HK2/S128/D64:
ALL98304 signed PV/dQ/dK/dV words exact, ATen0, actual qualified runtime.
`module-finite-mask-two-axis-001/GQA_SEPARATE_KEY_REVIEW_001.json`,
SHA `84961e197cef18afb7f736684b43cb6f25901dc3db6df8acb0098777caca4bd8`.
Unit `tt-finetune-finite-mask-gqa-separate-key-source322-v1-20261020.service`,
invocation `7217e6bf2bcb4686906796451fef2b26`, exited0/MainPID0.
The new `finite_separate_key_adjoint.py` changes ONLY the retained dQ-key NoC
input/role to original compact FP32 KV keys; score K still uses its ACTUAL
rounded producer. Compute source, CBs, MMA/normalization/scale math unchanged;
16 HOST role/ABI cases PASS. Reuse the EXISTING one-pack whole-tile GQA reducer,
not the rejected FP32 H-reduce proposal. Old component controls reused without
rerunning the reference or full adjoint. Canonical Source322 UNCHANGED.

The new plans remain OUTSIDE the repository in reference-system-20261011/
module-finite-mask-two-axis-001; NOT in the wheel/public worker/production selection.
This is NOT SDK-primal, model STRICT5/FULL, universal GQA/S, or memory acceptance.
The second S160/HK1 candidate is still UNTESTED. Next implement bounded procedural
SDK explicit-mask primal and compact module rematerialization, then targeted
full-model STRICT5. Do NOT substitute FP32 P@V or implicit causal for the actual
SDK primal (historically rejected).
New source-only public parent-mesh bridge finding is recorded separately in
`attention-physical-observer-001/MESH_PARENT_BRIDGE_SOURCE_FINDING_001.md`;
not called live, matching public-header dependencies unresolved, peak UNKNOWN.
BLOOM560 R32/S128 remains UNTESTED (not inferred from R8). S/all-engine two-axis
incomplete, physical peak UNKNOWN; B/combined/perf gated.

## Previous frontier — compiler election integrated, short control pending

2026-10-20: roadmap100 / S_AXIS_QUEUE_071 / global379 / geometry042.
Source322 `fb11677dbf99d2cf785fef2a7b6b1bbbc7bf99fc2e762acac4e60bbd50aadee4`:
owned3852/focused339 HOST PASS, no device initialization, complete dirty snapshot.
Source321 S512 PASS and short FAIL remain immutable, not erased/relabelled.

A small unchanged norm/head diagnostic independently reproduces the qualified
Original callers (S128 BF16; S512 unroundedFP32). Compile-only warmup produces
IDENTICAL serialized programs and the exact 128-bit graph hash names each cache
entry. Authority `source321-unrounded-frozen-head-001/HEAD_GEOMETRY_PROBE_REVIEW_001.json`,
SHA `9fbf556e576e68c48ab948ddb366970d16bdc93c70cc598d7b962b4d8854d60b`.
Compile-only setup001 lacked a fresh cache directory; preserved, fixed002 only
that setup. No compiler/reference repair or new training oracle.

New `runtime/dense_compiled_head_contract.py` compiles the unchanged grammar
WITHOUT executing its head, inspects ONLY that exact graph-keyed executable,
verifies affine→cast/head def-use and records actual loaded runtime hashes.
No model name, specific-S threshold, arbitrary cache scan, FP32 weight copy,
Dynamo/global IR/cache/options reset, or generic training fallback. The two
native arithmetic owners, default Tensor lifetimes, all old kernels and
attention/head reserves are unchanged. Untested whole-graph precision contexts
remain unproven; metadata is NOT numerical acceptance.

ONE short R8/B1/S128 native5 currently RUNNING:
`tt-finetune-bloom560-r8-s128-source322-regression5-v1-20261020.service`,
invocation `69325b77145b431fb29e984826ba4ffa`. Requires ALL5 exact losses,
ALL4800 signed records, ALL22 gates and actual BF16 compiler election against
UNCHANGED qualified Original281. Then one current-source S512 strict control
against unchanged Original288. No dependent3B/S sweep until both pass.
Physical peak UNKNOWN; all-engine two-axis/S incomplete; B/combined/perf gated.

## Previous frontier — Source321 S512 PASS, short FAIL (preserved)

2026-10-20: roadmap099 / S_AXIS_QUEUE_070 / global378 / geometry041.
Canonical Source321 remains `8162527f350603e58efd8cfb2b31d4aa9d2b18bff2fa3d459b8ac07919474bcf`,
owned3819/focused302 HOST PASS. It is an IN-PROGRESS source with a known short
regression, NOT globally accepted. Old R30/BLOOM FULL/Qwen/etc. authorities remain
valid at their recorded old source; none is relabelled Source321.

- Actual BLOOM560 ordinaryR32/alpha32/B1/S512: STRICT5 PASS, ALL5 losses and ALL4800
  signed gradient/adapter/AdamW records exact, ALL22 native/runtime gates.
  Proof `source321-unrounded-frozen-head-001/bloom560-r32-s512-native5-001/STRICT_5_REVIEW_001.json`,
  SHA `6b327e3e3b1a2ffa51827cdb65c1ff38fbcdfc8fb33587bf0317885243fb26cd`.
- Subsequent R8/alpha8/B1/S128 short control: functional5/all22 gates PASS, but
  STRICT5 FAILED at step1 loss (.46484375 vs qualified .50390625).
  All4800 records compared; proof `source321-unrounded-frozen-head-001/bloom560-r8-s128-regression5-001/STRICT_5_REVIEW_001.json`,
  SHA `6a82d63ee20db2832984be6f08d1f930de344bd66ba196bfef4b7f10f958b3e6`.
  Reader001 stopped on an obsolete legacy-quadratic resource assertion;002
  verifies the ACTUAL selected compact ledger and retains canonical strict gates.
  No hardware rerun, threshold waiver or invented PASS.

Passive actual cached programs explain the next missing generic selection:
both unlowered TTIR head operands are BF16, but the qualified S128/R8 TTNN head
caller is BF16, whereas S512/R32 is unrounded FP32. Stable norm source and compiler
options agree. The exact conversion/validation/folding predicate is UNKNOWN;
rank/full-program resource context is NOT ruled out. Do NOT infer an S threshold
from two points, add model-name dispatch, or unconditionally apply FP32 everywhere.
Authority `source321-unrounded-frozen-head-001/HEAD_PRECISION_GEOMETRY_REVIEW_001.json`,
SHA `e1ffa14c98a47f1fc5e842e104f7e92f21f9ecf68d03ade80ab8371167c57eb4`.

No active hardware worker. Partial-head3B and dependent S sweeps NOT launched.
Next: locate the qualified compiler decision or derive a small typed compiler
metadata probe from actual head/normalization geometry, options and resources.
Select between the existing proven BF16 path and component-proven FP32 path;
preserve default Tensor lifetimes, shared weights, exact references and gates.
Then rerun only affected short/S512 controls. No attention rewrite, unchanged
full Original reruns, repeated FULL, B/combined/performance. Physical peak UNKNOWN;
all-engine two-axis/S incomplete. S128/R32 remains UNTESTED, not failed by R8 inference.


## Previous frontier — Source321 unrounded head integrated; S512 STRICT5 running

2026-10-20: roadmap097 / S_AXIS_QUEUE_068 / global376 / geometry039.
The matched calibrated-hidden head component closes ALL128974849 signed
logit/loss/top-gradient words against unchanged installed compiled-TT norm/head
arithmetic. Current rounded caller differed16113636 logits and488820 top-gradient
words despite identical scalar loss1.1171875. Actual cached component control
confirms the same private FP32 affine caller as the qualified full program.
Component authority `source320-compact-frozen-memory-001/s512-coupled-head-component-002/REVIEW_001.json`,
SHA `56781bdc0f142fa671d512ffbb10c4701f78a0db8ad1595d3a10bec541c066a3`.
No full host model/FP32 head duplicate, no ATen waiver/new training oracle.
Component001's checkpoint-prefix setup failure and both rejected Original
forward observers remain preserved, not numerical acceptance.

Source321 `8162527f350603e58efd8cfb2b31d4aa9d2b18bff2fa3d459b8ac07919474bcf`,
owned3819/focused302 HOST PASS, no physical initialization; complete dirty source
snapshot sealed. New typed FP32 caller→shared BF16 frozen head→BF16 result,
same-generation checkpoint lease, consumed caller, no inactive-bucket logits
retention, active-MAX4*S*H additional reserve. ALL old kernels/attention/
optimizer/Original/rotary bytes unchanged. Default causal-head operation AST
AND old normalized local lifetime retained. Reported BF16 norm formula unchanged.
Focused001's3 test-only fixture/exception-contract failures preserved;002 passed.

ONE actual ordinaryR32/alpha32/B1/S512 native5 is RUNNING, unit
`tt-finetune-bloom560-r32-s512-source321-native5-v1-20261020.service`,
invocation `afab2cd70d6f445d990316a5cf18aaad`. Qualified frozen Original2885
reused unchanged. All5 exact losses/all4800 signed records/all22 gates and
actual new head/attention owner calls remain mandatory. No new model PASS yet.
After passing: short aligned/partial-head regressions, not FULL repeats.
Physical peak UNKNOWN; all-engine two-axis/S incomplete; B/combined/perf gated.


## Current frontier — S512 private FP32 head caller identified; no new STRICT5 PASS

2026-10-20: roadmap096 / S_AXIS_QUEUE_067 / global375 / geometry038.
Source320 remains `40f68c49c0a89c66acd6e82819ff1b271af04c550762ff1b48973f549ba36446`,
HOST3785/focused250 unchanged; NO production numerical/kernel/Original edit.

Two intrusive Original first-step observers completed finite training, with
unchanged initial/data/LR/loss, but changed96 B tensors in EACH raw/clipped/
adapter/m/v category. BOTH captures are REJECTED as a qualified oracle, whether
published before backward or after the step. Their ALL960 signed records match
the failed native first step exactly; that is diagnostic, NOT acceptance.
CPU authority `source320-compact-frozen-memory-001/observer-effect-review-002/RESULT.json`
SHA `a9553a8c5cad49bd6faf19f6750d4c9c5be39737de24463bac0191ca98d71581`.
Observer001's raw-config alias startup failure is also preserved.

Native one-step capture002 then calibrated ALL960 saved signed records plus
loss/initial/data/LR to its OWN uncaptured baseline. Its26 BF16 forward fields
match the instrumented Original's26 fields, NOT an independently calibrated
uninstrumented Original. Passive decoding of actual caches identifies a concrete
difference: both saved uninstrumented forward programs feed the final affine
FP32 result DIRECTLY into the LM-head matmul; the instrumented program inserts
a BF16 round-trip. Published BF16 norm output is not its private caller contract.
Authority `source320-compact-frozen-memory-001/NATIVE_PREFIX_AND_HEAD_BOUNDARY_REVIEW_001.json`,
SHA `c3cab74a0a9ca38e7aa4e28056d18861979d9a13d2785b61314456b62ef27037`.
This is a concrete candidate, NOT proof it is the sole S512 training root.
Cache presence does not assign invocation order.511 integer-label arguments
must NOT be misread as evidence the transformer executes511 token rows.

No active hardware worker. Next: inspect the uninstrumented cached head/norm
adjoint precision, then ONE bounded matched-hidden head/adjoint component using
the calibrated native hidden. No more blind intrusive Original captures, new
oracle, attention rewrite or dependent sweep. S512 STRICT5 remains FAILED;
historical R30/BLOOM FULL/short controls preserved. Physical peak UNKNOWN;
all-engine two-axis/S incomplete; B/combined/performance remain gated.


## Active frontier — Source320 S512 model STRICT5 FAILED; attention component exact

2026-10-20: roadmap095 / S_AXIS_QUEUE_066 / global374 / geometry037.
The selected compact ownership ledger is implemented and HOST3785/focused250
passed; source `40f68c49c0a89c66acd6e82819ff1b271af04c550762ff1b48973f549ba36446`.
Base budgets, legacy reservations, FW/BW formula AST and all existing kernels
are unchanged. This is source accounting, NOT measured physical-memory proof.

Actual BLOOM560 ordinaryR32/alpha32/B1/S512: native completed5 finite steps,
all22 native gates passed, but STRICT5 FAILED. First saved divergence is step1
raw gradients:96 LoRA-B tensors. Step1 loss matches1.1171875; steps2–5 losses
and evolving words differ. Failure authority
`reference-system-20261011/source320-compact-frozen-memory-001/bloom560-r32-s512-native5-001/STRICT_5_REVIEW_001.json`,
SHA `69f771544630248415736ca14196b005a5e9d1c5c479297a99f48aded1f225a6`.
Qualified unchanged Original288 reference remains valid: proof SHA
`6a3352e14a24b0defdd42d64569a24a1a5328ad23a348d260da907de47761a74`;
all72 qualification assertions retained, no ATen waiver. Reader001's short
fixture32-row assumption was corrected to the exact pinned12-row long fixture
using the same sealed planner/seed/tokenizer, not a new oracle or hardware rerun.

One bounded H16/S512/D64 attention component then passed FW/dQ/dK/dV:
ALL2097152 signed words exact against unchanged literal TTNN controls.
Proof `reference-system-20261011/source320-compact-frozen-memory-001/FROZEN_H16_S512_COMPONENT_REVIEW_001.json`,
SHA `3a91f266972b8f98cc3a6e4e066d125dbc8691a5fb8d26c46eea98a900f55e67`.
This does NOT prove the full model's forward is exact or identify its root.
Do not rewrite attention or blame clipping/AdamW from a pre-clipping mismatch.

No active hardware worker. Next: ONE matched first-step forward-prefix capture
per backend with unchanged loss/raw/clipped/adapter/m/v prefix calibration,
then compare decoder input, per-layer outputs and final norm to locate the
earliest actual model boundary. Reuse existing observer machinery/caches.
No further lengths/FULL or B/combined/performance. S2048 is held on numerical
dependency, NOT labelled a physical capacity failure from the obsolete legacy
quadratic estimate. Physical peak UNKNOWN; S/all-engine requirement incomplete.


## Previous frontier — Source320 selected-memory ledger HOST PASS; R32/S512 reference running

2026-10-20: roadmap093 / S_AXIS_QUEUE_064 / global372 / geometry035.
Source320 owned `40f68c49c0a89c66acd6e82819ff1b271af04c550762ff1b48973f549ba36446`,
owned3785/focused250 HOST PASS; complete dirty snapshot sealed. Existing FW/BW
and head-transport formula AST, ALL kernels/optimizer/Original/default dispatch
and the legacy quadratic admission tail remain unchanged. No old-source model
PASS is relabelled Source320. Focused001's new score-precision rejection-message
mismatch is preserved; explicit typed rejection corrected and focused002 passed.

Only the actually selected two-axis frozen-score owner receives its linear
workspace ledger. It validates actual preflight observations and constructed
owner identity, enforces named destination shapes/dtypes, counts padded physical
unpad outputs, deduplicates cached frozen products by actual object identity,
SUMs retained destinations across buckets, and MAXes active-bucket Q/K checkpoints.
L1/CB phase maxima stay separate from DRAM. Base/device budgets and conservative
linear conversion/affine reserves are unchanged. No measured-capacity claim.

One actual BLOOM560 ordinaryR32/alpha32/B1/S512 Original5 is running under frozen
qualified Original288 operators, existing disclosed static-select/CODE-cache
lifetime repairs and long real-token fixture. Unit
`tt-finetune-bloom560-r32-s512-frozen288-original5-v1-20261020.service`,
invocation `d7cffcbea4084cc6bb143007e660e701`. It must pass independent reference
qualification before the matched native5 starts. Native S512 remains UNTESTED;
this is a new R32 S-axis row, not another R8 FULL/reference repeat.
Physical peak UNKNOWN; remaining typed semantics/S incomplete; B/combined/perf wait.


## Previous frontier — Source319 partial-head AND aligned model STRICT5 PASS

2026-10-20: roadmap092 / S_AXIS_QUEUE_063 / global371 / geometry034.
Source319 `a554df2ee14644b391f31df6324c946c6f3908ab5676114d88d1cdc531abb300`,
owned3751/focused216 HOST PASS; full dirty source/runtime snapshot preserved.
Both ordinaryR8/alpha8/B1/actualS128 integrations are independently reviewed:

- BLOOM-3B D80→physical96: ALL5 exact losses/ALL6000 signed gradient, adapter
  and AdamW records/ALL22 gates. Proof `reference-system-20261011/source319-partial-head-words-001/bloom3b-r8-s128-two-axis-native5-001/STRICT_5_REVIEW_001.json`,
  SHA `c7c6a845d45971e86560968342a5b78ee4fde5990b71261019f84af34e9577a8`.
  Live read-only audit confirms all30 owners completed5 FW and5 BW calls.
- BLOOM-560M alignedD64 regression: ALL5 exact losses/ALL4800 signed records/
  ALL22 gates. Proof `reference-system-20261011/source319-partial-head-words-001/bloom560-r8-s128-two-axis-regression5-002/STRICT_5_REVIEW_001.json`,
  SHA `6e861a280ee7be5a5e0a647965c5f3c42c071382c7f22992174f66c22d41cfd5`.

Unchanged qualified Original288/281 evidence reused, NOT rerun or relabelled.
Earlier225280-word partial-head component remains exact. Synthetic input -0
diagnostic is resolved against actual numeric device words, not cached upload
.cpu() bytes; no signed-zero waiver. The first aligned controller failed HOST
preflight on a historical document path before any device job; corrected002
ran once, with the failure retained in its systemd journal.

No active silicon worker remains. These are targeted R8 integration proofs,
NOT new R32 S-axis rows, repeated FULL or all-geometry/memory acceptance.
Next: selected-owner memory/planner/lifetime accounting and a calibrated
physical observer; remaining typed semantics still require implementation.
Physical peak UNKNOWN; S/all-engine memory incomplete; no B/combined/performance.


## Previous frontier — Source319 partial heads integrated; BLOOM3B STRICT5 running

2026-10-20: roadmap091 / S_AXIS_QUEUE_062 / global370 / geometry033.
D80/S128 and D112/S160 FW/dQ/dK/dV component EXACT225280 signed words:
`reference-system-20261011/source318-two-axis-frozen-score-public-001/FROZEN_PARTIAL_HEAD_COMPONENT_REVIEW_004.json`,
SHA `5bb15f179e3b661ed00efda0690713dd1d44815cc5a666212a629d6ec4d95482`.
Unchanged saved logical-D TT controls reused; no reference rerun/sign waiver.
Actual-device input captures supersede the earlier transpose-root hypothesis:
synthetic -0 words canonicalize before the bridge; cached upload .cpu() was
not a device-word authority. Both before/after bridge device words are exact.

Source319 owned `a554df2ee14644b391f31df6324c946c6f3908ab5676114d88d1cdc531abb300`,
owned3751/focused216 HOST PASS with no physical initialization. Complete dirty
snapshot sealed. Generic raw BF16 logical↔physical transport; actual logicalD
alpha and existing frozen-score kernels/optimizer/Original/default dispatch
unchanged. First focused attempt's oversized-job test fixture was corrected;
its failed evidence remains, not acceptance.
One actual BLOOM-3B R8/alpha8/B1/S128 native5 RUNNING against unchanged qualified
Original288: ALL5 losses/ALL6000 signed records/ALL22 gates still required.
Unit `tt-finetune-bloom3b-r8-s128-source319-two-axis-native5-v1-20261020.service`,
invocation `133b357f8b784b9d94e7b8a351dce30f`. Read-only actual owner call audit,
not startup-counter assumptions. No model PASS yet; not R32 S-axis/FULL.
Physical peak UNKNOWN; remaining semantics/planner/lifetimes/S incomplete.
No B/combined/performance or new FULL. Older RUNNING entries are historical.


## Active frontier — Source318 BLOOM560 two-axis STRICT5 PASS

2026-10-20: roadmap090 / S_AXIS_QUEUE_061 / global369 / geometry032.
BLOOM-560M ordinaryR8/alpha8/B1/actualS128: ALL5 losses/ALL4800 signed
raw-gradient, clipped-gradient, adapter and AdamW-m/v records/ALL22 gates exact.
Proof `reference-system-20261011/source318-two-axis-frozen-score-public-001/bloom560-r8-s128-two-axis-native5-001/STRICT_5_REVIEW_001.json`,
SHA `f2608c8d22c464e57fe60a5dd483d0c6616d124a2304b3b32282eeca54402fca`.
Source `3aa623d51ff904826dab954c52dfc7402e09c80f872bab7e15e4daf1f8ffe69d`;
owned3722/focused187 HOST PASS, legacy defaults and existing numerical owners
unchanged. Reused qualified Original281; NO repeated reference/FULL.
This targeted R8 integration control is NOT an R32 S-axis row or new FULL.

Both external component geometries (D64/S128, D128/S160) were exact first;
observed compiled F32 VJP→F32 alpha is preserved, not the eliminated BF16/F32
round trip. The first failed candidate remains preserved. All24 packed frozen
biases also join historical TT words: metadata-prefixed hash `2f572616…f2c82`,
raw-byte hash `14f822b1…7736b7`; receipt `FROZEN_BIAS_RAW_METADATA_HASH_JOIN_001.json`.
Reader001 assumed live counters in a startup snapshot and mixed hash schemas;
reader002 corrects those assumptions with independent frozen-constant evidence.
NO signed-word, reference, runtime or optimizer gate was relaxed. Configured
owners are NOT an independent live-invocation trace or physical-memory proof.

Next: generic logical partial-head transport (D80), remaining typed contracts,
obsolete quadratic planner reservations and actual allocation/lifetime proof.
Source317 Qwen3 S1536 PASS and historical BLOOM FULLs remain source-scoped.
S/all-engine memory INCOMPLETE; no B/combined/performance or new FULL.
No silicon job remains active after this reviewed result.

## Previous frontier — Source318 HOST3722 PASS; compact frozen-score model regression running

2026-10-20: roadmap089 / S_AXIS_QUEUE_060 / global368 / geometry031.
Source318 owned SHA `3aa623d51ff904826dab954c52dfc7402e09c80f872bab7e15e4daf1f8ffe69d`,
owned3722/focused187 HOST PASS. Seal:
`reference-system-20261011/source318-two-axis-frozen-score-public-001/SOURCE_318_001.json`.
New generic opt-in compiled frozen-score owner: fixed32x32 FW/all3 BW
programs, compact checkpoint, one retained linear packed bias, legacy default
class unchanged. All existing numerical kernels/rotary/optimizer/Original TT
sources unchanged. No default or whole-engine memory acceptance.

External component FW/dQ/dK/dV is signed-exact on D64/S128 and D128/S160:
229376 words; proof SHA `880314dda1aecbc1b9d3005fa8aff3ef1737391300a46d534321e23bab1486da`.
First failed candidate preserved. Actual TT captures showed compiled elimination
of the apparent BF16→FP32 dScore round trip; explicit extra rounding caused
the mismatch. Preserve observed F32 VJP→F32 alpha, NOT a guessed BF16 boundary.
No historical reference/kernel was rewritten to obtain that component result.

One model job RUNNING: BLOOM-560M ordinaryR8/alpha8/B1/S128 native5 against
unchanged qualified Original281. This is a targeted integration regression
reusing valid reference4800-record evidence, NOT a new R32 S-axis row or FULL.
Source317 Qwen3 S1536 STRICT5 PASS remains source-scoped, not relabelled318.

Focused HOST attempt001 failed and unintentionally initialized the idle device
because a cached class bypassed an existing mock. NOT HOST acceptance; evidence
preserved in `source318-two-axis-frozen-score-public-001/HOST_SAFETY_INCIDENT_001.md`.
Late lookup fixed and regression added. Accepted HOST reruns held the existing
owner lock defensively and recorded NO physical initialization. Preflight also
bound the selected copy's topology YAML to the SAME two already-approved
tray0/tray4 byte states; no executable/runtime/library waiver or file rewrite.

Model exactness, D80, remaining typed semantics, obsolete quadratic planner
reservations and actual physical allocation/peak proof are still unresolved.
S/all-engine requirement INCOMPLETE; B/combined/performance remain stopped.

## Previous frontier — Qwen3 S1536 STRICT5 PASS; frozen-score backward localized next

2026-10-20: roadmap087 / S_AXIS_QUEUE_058 / global366 / geometry029.
Source317 Qwen3-0.6B ordinaryR32/alpha32/B1/actualS1536 now passes ALL5
losses/ALL9,800 signed gradient, parameter and AdamW records/ALL22 gates.
Proof `reference-system-20261011/source317-compile-mode-frozen-rotary-001/qwen3-r32-s1536-native5-001/STRICT_5_REVIEW_001.json`,
SHA `ccff5b371679ea9a1d56934d3ed2c7573dce2401e2184791564af29a90ea6581`.
Actual compiler-mode constant selection fixed the Source316 regression;
no attention/kernel/optimizer/Original/precision-option rewrite. HOST3678 PASS.
NOT FULL, other geometry, or physical-peak acceptance.

The separate external frozen-score/ALiBi component001 compiled: first D64/S128
forward signed-exact, first dQ FAILED (6,929 words, maxabs0.0001220703125,
finite). Fail-fast; D128 and dK/dV not yet tested. Unchanged controls and inputs
were saved BEFORE candidate; source/runtime unchanged, ATen fallback empty,
no safety event. Do not promote it or blame an unproven root. Next: bounded
earliest derivative-boundary localization, reusing saved controls, NOT another
model sweep/FULL/reference run. S/all-semantic two-axis and actual memory
proof remain INCOMPLETE; B/combined/performance still wait.

## Previous frontier — Source317 HOST3678 PASS; corrected Qwen3 S1536 STRICT5 running

2026-10-20: roadmap086 / S_AXIS_QUEUE_057 / global365 / geometry028.
Generic compile-mode selection is sealed, owned3678/focused156 HOST PASS.
Source `reference-system-20261011/source317-compile-mode-frozen-rotary-001/SOURCE_317_001.json`,
owned SHA `c69d1d92f1dd2777c513d06f4372d0f0a9c742f25ff4e4bd16fdf7a903b2ee71`.
Worker passes actual selected compile options unchanged; default/enabled CPU
constant evaluation keeps the historically qualified scalar constants. Explicit
False alone selects the unchanged TT module producer. No model/S dispatch,
attention/kernel/optimizer/reference/precision-option changes.

Actual Qwen3-0.6B ordinaryR32/alpha32/B1/S1536 native5 is RUNNING against
unchanged qualified Original294. All5 losses/all9800 signed records/all22 gates
remain required; no numerical PASS yet. Unit
`tt-finetune-qwen3-r32-s1536-source317-native5-v1-20261020.service`,
invocation `8ae33f17f9f7428598c14edfb00ede1c`.
No repeated reference/FULL, no repeated NULL default-mesh probe.
Failed Source316 Qwen3 trajectory remains FAILED; sine-mode mismatch is a
confirmed constant-hash clue, not yet proof of the complete model failure cause.
Source316 Qwen2.5 S2048 PASS is preserved, NOT relabelled current Source317.
ALiBi prototype stays HOST-only/on hold. Physical peak UNKNOWN; mandatory
all-semantic two-axis/S incomplete; B/combined/performance still wait.

## Earlier frontier — Qwen3 STRICT5 failed; Source317 compile-mode fix in HOST verification

2026-10-20: roadmap085 / S_AXIS_QUEUE_056 / global364 / geometry027.
Source316 Qwen3-0.6B R32/B1/S1536 completed finite training/all22 gates,
but independently FAILED all9800-record strict comparison: first divergence
step1 raw gradients (196/392 tensors); later all392 per category. First3 losses
match; steps4/5 do not. Proof SHA
`d8e6e4afb4236f59d338aa404d9cab6d0413d0a7ef8f5383f8cb773ec8145828`.
No current Qwen3 accuracy PASS. Source316 Qwen2.5 S2048 STRICT5 PASS remains
preserved (`076c08c2…80601`); do not invalidate or broaden that source-scoped proof.

Pure HOST check with the ACTUAL worker HF class/interpreter recreates the
unchanged, historically accepted Source295 scalar producer: cosine hash equal,
sine hash DIFFERENT from Source316's selected TT tables. Authority
`reference-system-20261011/source316-rotary-public-admission-001/QWEN3_S1536_FROZEN_TABLE_HOST_COMPARE_002.json`.
No TT imports/device/model training; constant diagnostic, NOT a new byte oracle
or proof of the complete failure cause. Investigate placement before rewriting
attention: S1536 uses CPU-constant-evaluation default, S2048 explicitly disables it.

Source317 narrowly passes actual selected worker compile options into the
factory: preserve historical scalar constants when CPU folding is enabled;
use unchanged TT module producer only when explicitly disabled. No model/S
dispatch, attention/kernel/optimizer/reference/precision/budget changes.
Implemented, focused156 HOST PASS; owned baseline RUNNING, no sealed/current
silicon PASS yet. New source candidate SHA
`c69d1d92f1dd2777c513d06f4372d0f0a9c742f25ff4e4bd16fdf7a903b2ee71`.
No hardware owner. Hold ALiBi prototype/hardware and dependent geometry fanout
until this root is closed. Default-mesh getter returned NULL (not memory proof).
S/all-semantic two-axis and physical-memory acceptance incomplete; B/combined/perf wait.

## Earlier frontier — Source316 S2048 STRICT5 PASS; Qwen3 D128/QK-norm regression running

2026-10-20: roadmap084 / S_AXIS_QUEUE_055 / global363 / geometry026.
Qwen2.5-0.5B ordinaryR32/alpha32/B1/ACTUAL S2048: all5 losses and ALL8,400
raw-gradient/clipped-gradient/adapter/AdamW-m/v records match the unchanged,
independently qualified Original295 BYTE-EXACTLY, including signed zero.
All22 gates PASS, no fallback/ATen/source drift/safety event. Selected actual-TT
rotary table hashes match prefix-valid Original constants; all24 configured
two-axis adjoints complete their5 calls with SDK forward unchanged.
Losses [.42578125,.396484375,.373046875,.33203125,.314453125].
Authority `reference-system-20261011/source316-rotary-public-admission-001/qwen25-r32-s2048-native5-001/STRICT_5_REVIEW_001.json`,
SHA `076c08c27a3943985968382c9f806cf4f4448cac3afc5816f4f9d6c6c9880601`.
Source SHA `9b7a70792a1de6a101db74796bb788122c871cd3c4553f537cd1875a0b3be100`,
owned3665/focused143 HOST PASS. Diagnostic926.121s is NOT a clean benchmark.
STRICT5/checkpoint logical-state + independent packed-moment unpack proof,
NOT FULL/resume/full physical-padding or whole-engine memory acceptance.
Source314 numerical failure and Source315 pre-step flag rejection preserved.

One relevant regression now RUNNING: Qwen3-0.6B R32/B1/actualS1536, same source,
28 QK-norm/D128/GQA/rectangular-query owners. Reuses qualified Original294,
not a new reference run; requires all5 losses/all9800 signed records/all22 gates.
Preserves S1536 opt1/HiFi4/FP32-destination DEFAULT CPU-constant placement,
not S2048's False override. No new FULL or equivalent-model sweep.
Unit `tt-finetune-qwen3-r32-s1536-source316-native5-v1-20261020.service`,
invocation `d9e2625c3d724071bffab00539948b59`. Keep source/controllers frozen.
Other attention semantics and physical L1/CB/DRAM peak/lifetimes remain
UNQUALIFIED/UNKNOWN. S/all-semantic two-axis incomplete; B/combined/perf wait.

## Earlier frontier — Source316 HOST3665 PASS; actual S2048 native5 running

2026-10-20: roadmap083 / S_AXIS_QUEUE_054 / global362 / geometry025.
Source315's first hardware attempt stopped BEFORE training in32.004s:
the real public worker omits the optional memory flag, while the initializer
incorrectly required it. Safe initialization rejection, not a numerical,
device or host-resource failure. Failed source/run/receipts preserved.

Source316 makes the allocating initializer perform actual-packing admission
itself with either optional flag setting. Focused143 and owned3665 HOST PASS.
No kernel, attention, optimizer, precision, Original-TT bytes or memory limit
changed. Complete dirty source seal:
`reference-system-20261011/source316-rotary-public-admission-001/SOURCE_316_001.json`,
owned SHA `9b7a70792a1de6a101db74796bb788122c871cd3c4553f537cd1875a0b3be100`.
Public Qwen2.5-0.5B ordinaryR32/alpha32/B1/actualS2048 native5 RUNNING:
`tt-finetune-qwen25-r32-s2048-source316-native5-v1-20261020.service`,
invocation `ed927640098641c0afa9717dd84fdf63`.
Reuses unchanged qualified Original295; requires all5 exact losses/all8400
signed records/all22 gates plus generated rotary hashes versus prefix-valid
Original capture. No accuracy PASS yet; no duplicate reference or FULL.
The two-sine-word cause below remains proven, not full-model acceptance.
Physical peak UNKNOWN; S/all-semantic two-axis incomplete; B/combined/perf wait.

## Earlier frontier — Source315 HOST3664 PASS; S2048 exact run pending

2026-10-20: roadmap082 / S_AXIS_QUEUE_053 / global361 / geometry024.
The completed prefix-valid Original295/native314 captures locate the first
forward difference to TWO frozen BF16 sine words. Same Q/K/V + captured
Original tables restore exact SDK attention output; the actual frozen rotary
module run on qualified TT also restores that output. No attention/kernel,
optimizer, reference, precision or signed-zero gate was changed.

Source315 implements actual-TT frozen rotary constant materialization after
actual-packing memory admission and before decoder upload, using the existing
bucket packing ABI. Focused142 and owned3664 HOST tests PASS. Source seal
`source315-actual-TT-frozen-rotary-001/SOURCE_315_001.json` under
reference-system-20261011, owned SHA
`bcc0c48f9f31f3f4f716d3181c0b8cc203dbe18b10b7bd4464bb48c1df289375`.
Actual public Qwen2.5-0.5B R32/alpha32/B1/S2048 native5 is RUNNING, not accepted.
Unit `tt-finetune-qwen25-r32-s2048-source315-native5-v1-20261020.service`,
invocation `ebcd97dc6ac0428cbc601055837e41fd`. Reuses qualified Original295;
all5 losses/all8400 signed records and captured rotary hashes remain required.
No duplicate Original5 or FULL. Source314 failure remains FAILED/preserved.
Physical peak UNKNOWN; whole-engine two-axis/S incomplete; B/combined/perf wait.

## Earlier frontier — Source314 S2048 STRICT5 FAILED; bounded forward localization

2026-10-20: roadmap081 / S_AXIS_QUEUE_052 / global360 / geometry023.
Public Qwen2.5-0.5B ordinaryR32/alpha32/B1/actualS2048 completed all5 finite
steps, checkpoint/export, all22 functional/native/runtime gates PASS, no
fallback/ATen/source drift/safety event. Independent strict comparison of
all8,400 signed tensor records FAILS; first divergence is step1 reported loss.
Native losses [.427734375,.396484375,.37109375,.33203125,.3125] versus
qualified Original [.42578125,.396484375,.373046875,.33203125,.314453125].
Step1 differs in168/336 tensors per category (initial A gradients zero);
later steps differ in336/336. Equal scalar losses at steps2/4 do NOT grant
accuracy. Native checkpoint versus its OWN audit/moment unpack passes, not
checkpoint equality to Original. Diagnostic1090.148s is NOT a clean benchmark.
Authority `source314-two-axis-safe-public-001/qwen25-r32-s2048-native5-001/STRICT_5_REVIEW_001.json`
under reference-system-20261011, SHA
`e11736d8730085f82547e21f60a1fc84e3a96b6ab68c4d3fa4f1f2974b93acb7`.
Hardware unit terminal0/MainPID0; strict reader correctly exits1.

The first reported loss PRECEDES the new adjoint. Do not blame/rewrite the
proved Source313 two-axis attention component without causal evidence.
Initial adapter identity, effective saved batches and LR were matched.
No new kernel math changed during this investigation. Dependent S fanout,
FULL, B/combined/performance remain stopped; all prior proofs source-scoped.

One bounded first-step Original FORWARD OBSERVER is running on the exact
frozen Source295, not an altered reference. Its captured tensors are invalid
unless its loss AND all five categories reproduce the existing qualified
first-step prefix byte-for-byte. The qualified Original5 is not replaced or
rerun in full. A matching Native314 one-step observer is prepared, not launched.
Original capture unit
`tt-finetune-qwen25-r32-s2048-source295-original-capture1-v1-20261020.service`,
invocation `600f3413200a488899e10aed3c1fec2f`, output
`source314-two-axis-safe-public-001/qwen25-r32-s2048-original-forward-capture1-001/`.
Preserve active source/controllers; next isolate the first real forward
difference using prefix-validated observations, then implement only a justified
generic correction. No new numerical oracle, rounding waiver or model hack.

A HOST-only reader for qualified Metal's version3 shared-memory tracker
passes8 synthetic-file tests, links no TT runtime, opens no device and maps
read-only. Observation authority
`attention-physical-observer-001/SHM_SOURCE314_OBSERVATION_001.json`,
SHA `9f84391d9c58785daa02a52fef0c239ba658b360a09f1c6435552350dfb51141`.
It identifies the actual worker plus three stale PID slots, but DRAM counters
remain zero during real training. This is NOT valid allocation/peak evidence.
Source registers the tracker once while GraphTracker processors are
thread_local; actual execution-thread coverage remains unproven. Do not clear
SHM, invent capacity/zero usage, or treat stale slots as live hardware owners.
Physical peak and whole-engine two-axis memory acceptance remain UNKNOWN /
INCOMPLETE. Source313 component and Source311/308/306 proofs are preserved.

## Earlier live entry — Source314 public S2048 attempt

2026-10-20: roadmap080 / S_AXIS_QUEUE_051 / global359 / geometry022.
Source313's new rectangular query-chunk/GQA component is independently EXACT:
991,232 raw FP32 dQ/dK/dV partial words +376,832 final BF16 gradient words
(all1,368,064 signed words). Actual controls: MHA S512/D64, GQA S160/D64
including128+32 tail, MQA S128/D128; original query128 reduction, post-chunk
scale/add and GQA-before-BF16 order preserved. No additional dS mask that
changes signed zero. Both attention tile axes32, no Cq*S/S*Ck candidate score
workspace. Unchanged SafeStreamedFP32Adjoint TT controls were frozen before
candidate work; no CPU training oracle.
Authority `source313-two-axis-query-chunk-scalar-init-001/QUERY_CHUNK_COMPONENT_REVIEW_001.json`
under reference-system-20261011, SHA
`170851fa62424088e6ae3fcaed794bf386c0c98c43592c614a9582fb823d1936`.
Source312 first silicon candidate stopped at an undeclared SDK initializer,
not numerical/device failure. Source313 uses the actual bundled SDK
binop_with_scalar_tile_init; regression checks its declaration. All three
controls reused (SHA8ff8fccb…bf8a), failed evidence/source seals retained.
Terminal0/no ATen/source drift/safety event. Component only, NOT public
Original-model STRICT5/FULL/physical-memory acceptance.

Source314 adds only an explicit safe-family adjoint selector to the public
streamed owner; SDK forward, position/inverse position, chunk/GQA boundaries
and conservative resource guards unchanged. Legacy/default retained while
the candidate is being qualified; this is NOT completed mandatory rollout.
All3,649 owned HOST PASS, no skip/failure. Complete dirty seal SHA
`5f30fd78e2349978fe6b2950e65759614c087b80f192abd1719fb05a0839d151`.
Actual public Qwen2.5-0.5B pin060db6499f32faf8b98477b0a26969ef7d8b9987,
ordinaryR32/alpha32/B1/actualS2048, native5 RUNNING against independently
qualified frozen Original295 safe-query128 TT5 SHA
`15a1b4d0fcdafb83b4cc4054a71f443ff40f62e520238d7d75b092e8ae54fbc7`.
Original NOT rerun, no fallback/reference repair/precision relaxation.
Unit `tt-finetune-qwen25-r32-s2048-source314-native5-v1-20261020.service`,
invocation `43ebb21e44984b69ba2d6e514aa6307d`, output
`source314-two-axis-safe-public-001/qwen25-r32-s2048-native5-001/`.
Pending until terminal execution +independent all5loss/all8,400signed-record/
all22gate/physical-moment reader. No new S2048 PASS or FULL claim.

Previous Source311 Pythia/Source308 OPT/Source306 Neo proofs remain
source-scoped. Whole-engine two-axis rollout, other semantic owners and actual
physical peak verification remain INCOMPLETE/UNKNOWN. No B, combined, general
performance or additional FULL. Continue from the authoritative unit above;
never restart because observation is quiet or a polling call expires.

## Latest accepted public frontier — Source311 parallel FP32 STRICT5 PASS

Latest: roadmap079 / S_AXIS_QUEUE_050 / global358 / geometry021.
Pythia-410M pin9879c9b5f8bea9051dcb0e68dff21493d67e9d4f,
ordinaryR32/alpha32/B1/actualS512, NEW two-axis FP32-probability parallel
owner: all5 loss words/all4,800 signed raw/clipped/adapter/AdamW-m/v records/
all22 native gates EXACT. All24 configured owners compact32x32; unchanged SDK
reported forward, split-root scale, affine norms and partial-RoPE. No fallback,
ATen, numerical waiver, source/runtime drift or safety event.
Authority `reference-system-20261011/source311-two-axis-parallel-fp32-public-001/pythia410-r32-s512-native5-001/STRICT_5_REVIEW_001.json`,
SHA `57fc47a7148dca1fa3a8924fede7eaa1a1473460903f2c5f82bcfefc8fd9a063`.
Qualified frozen Original232 TT5 `11fd34ff…beb` reused unchanged; historical
reference qualification/repair boundaries retained. No reference/FULL rerun.

Complete dirty Source311 SHA
`c8e2af36d9daee36ba40bc3802516987359282613f3c0bcc699b28a957257dd9`,
3,597 owned +145 focused HOST PASS. Source310 component independently exact:
524,288 signed FP32 forward/dQ/dK/dV words across four geometries, authority
`source310-two-axis-fp32-fifo-modes-001/FP32_PROBABILITY_COMPONENT_REVIEW_001.json`,
SHA `c9a0893d32bad25d899dd5a059496619346aab05edd1771facafdf7d6f24e005`.
Source309 failed role-specific FIFO modes preserved; no change to the oracle.
Original Source311 reader lacked hashlib in a cloned helper namespace;
successor002 supplies that import only, keeps all assertions/bit comparisons,
and reads the SAME completed silicon run. Failed reader retained; no silicon
rerun. Unit source311 terminal0/MainPID0, diagnostic120.017s NOT benchmark.

This is STRICT5, NOT a new FULL, whole-engine memory or GQA acceptance.
Prior Source306 Neo/local and Source308 OPT proofs remain source-scoped.
Historical Pythia/CodeGen R32/S512 FULL and R30/BLOOM3 authorities preserved.
Next: true two-axis query-chunked FP32/GQA adjoint, preserving literal
per-query-chunk dK/dV accumulation and scale/cast order; separately cover other
distinct owners. Physical allocation/peak evidence remains UNKNOWN; existing
two rejected observer probes are not memory proof. S and all-semantic two-axis
attention INCOMPLETE. No B/combined/performance advance, guard relaxation or
additional FULL queued.

## Earlier frontier — Source308 BF16 public STRICT5 PASS

Latest: roadmap078 / S_AXIS_QUEUE_049 / global357 / geometry020.
Actual OPT-350M pinned08ab08cc…3703c, ordinaryR32/alpha32/B1/S128,
NEW true-two-axis BF16-score owner: all5 losses, all7,300 signed
raw/clipped/adapter/AdamW-m/v records, all22 native gates EXACT.
All24 attention owners use fixed32x32 native loops, compact Q/K/V/max/inverse,
no full probability or mask tensor. Exact live-ThreeFry240-callback join,
all nonattention/RNG profile fields unchanged. Qualified Original281
892ff24a…83543 reused unchanged with its explicit historical frontend repair;
not historical unmodified TT/default acceptance and not a new oracle.

Authority reference-system-20261011/source308-two-axis-bf16-public-001/
opt350-r32-s128-two-axis-native5-001/STRICT_5_REVIEW_001.json
SHA172084dc…0a401. Source308 62627245…b6bc7, complete dirty snapshot sealed;
all3,499 owned HOST PASS. First host runner omitted historical CPU-only
mkldnn.enabled=False and hit five oneDNN BF16-backward platform errors;
restored that same historical setting, all3499 pass, no test/numerical waiver.
All prior kernel/optimizer/Original-TT bytes unchanged; only pre-existing
production edit is the postnorm branch's explicit owner factory.
Legacy/default retained; candidate opt-in, no blanket owner flip.
Diagnostic64.009s, NOT clean performance. No new FULL.

Source306 Neo125 R32/B1/S128 and S512 STRICT5 remain valid source-scoped
authorities, not relabeled308; Source307 BF16 component196608-word authority
also preserved. Whole-engine two-axis attention and S remain INCOMPLETE.
Next: full-FP32-probability/split-root/GQA typed owners, then representative
long-sequence qualification; no B/combined/general-performance advance.

Physical peak UNKNOWN. A second tiny probe uses the qualified runtime's own
TT_RUNTIME_MEMORY_LOG_LEVEL=all logger (no second device/ABI shim/rebuild).
Known MAX before/after verified4MiB+8MiB live allocations exact, terminal0,
no fallback/drift/safety event, but ZERO memory snapshots emitted. Rejected
as physical evidence; don't infer zero allocation or repeat unchanged.
RUNTIME_MEMORY_LOGGING_REVIEW_001.json SHA5651a60c…1814e records this limit.
No hardware worker active at publication. R30/BLOOM3 FULL histories retained.

## Earlier Source307 frontier — retained, superseded

## Current frontier — 2026-10-20, Source307 component / Source306 model proofs

Latest: roadmap077 / S_AXIS_QUEUE_048 / global356 / geometry019.
Source306 complete native-loop two-axis attention passed actual public
GPT-Neo-125M ordinaryR32/alpha32/B1 at S128 AND S512: all5 losses,
all3,600 signed raw/clipped/adapter/m/v records and all22 gates EACH.
S512 materially exercises local256; unchanged qualified Originals reused.
Proofs under reference-system-20261011/source306-two-axis-native-loop-001:
S128 STRICT_5_REVIEW_001 SHA2da4d49e…12d17; S512 SHAd903be4a…91144.
Source306 fcbdbe87…73e1; 3,433 owned/689 focused HOST PASS.
One native forward/three backward programs; no Python query/key-tile loops.

NEW distinct BF16-score/additive-mask candidate Source307 86c73582…794c0
preserves BF16 QK -> BF16 finite-min mask addition -> FP32 softmax ->
BF16 P/PV, and FP32 VJP pack -> BF16 dS -> BF16 dQ/dK MMA terminals.
All196,608 signed FW/dQ/dK/dV words exact at B1/H2/S128/D64 and D128.
Independent authority source307-two-axis-bf16-score-001/
BF16_SCORE_COMPONENT_REVIEW_001.json SHA1e621d85…99ef0; 291 focused HOST PASS.
All pre-existing owned files unchanged. NOT publicly routed, model STRICT5,
FULL, all-semantic or physical-memory acceptance. First component failed only
because its capture iterated a single returned dQ Tensor; successor002 fixes
the reader, reuses frozen controls, changes NO arithmetic. Both preserved.
Diagnostic22.004s, NOT clean performance evidence.

Next: narrow public BF16-owner integration and one representative STRICT5,
then remaining full-FP32-probability/split-root/GQA contracts. Physical peak
still UNKNOWN: physical Device default-allocator GetMemoryView is not the
actual PJRT MeshBuffer allocator; rejected zero probe must not be rerun unchanged.
Fixed source CB bounds are NOT actual measured peaks. Complete all-semantic
two-axis attention and S phase remain INCOMPLETE; no B/combined/performance
advance, default-owner flip, guard bypass, new FULL fan-out or oracle change.
R30 and all three BLOOM own FULL authorities preserved source-scoped.

## Earlier journal — superseded frontier, retained evidence

Latest: roadmap076 / S_AXIS_QUEUE_047 / global355 / geometry018.
Source305 public true-two-axis Neo125 R32/alpha32/B1/S128 STRICT5 PASS retained:
all5 losses/3600 signed tensor records/all22 gates, proof8424ce5d…92f936.
NEW isolated native-loop FORWARD component003 also passes all212992 signed
output/MAX/inverse words across B1/S128/D64, B2/S160/D64/local64 and
B4/S128/D32; one bounded native program per forward, no reference rerun.
Authority attention-native-row-prototype-001/NATIVE_LOOP_FORWARD_COHORT_REVIEW_001.json
SHA3ccdf093…b6a10; source/controllers preserved in executed_prototype.
46 prototype HOST checks pass. Both prototype failures preserved: accessor
prefix used tensor-count instead of CB-count; then pack-only probability cast
omitted the actual SDK FP32-to-BF16 SFPU conversion. Restoring that real
operation resolves all90 earlier output differences; no threshold/oracle change.
Production305 and historical accepted owners unchanged. Component only:
native-loop backward/public model/all-semantic/physical-peak NOT accepted.
Next: bounded native-loop backward with original phases/casts/transposes,
then held full-component proof before another actual model STRICT5.
No hardware owner active at this publication. Physical observer still invalid
(zero response to verified allocations); actual allocation/peak remains UNKNOWN.
Whole-engine attention/S INCOMPLETE; no B/combined/general performance advance.
Details: NATIVE_ATTENTION_MEMORY_STATUS.md.

Earlier journal state (superseded where the current entry above differs):

Latest: roadmap075 / S_AXIS_QUEUE_046 / global354 / geometry018.
Source305aa9bf799…f69cd actual public TWO-AXIS Neo125 R32/alpha32/B1/S128
STRICT5 PASS: all5 loss hashes/all3600 signed raw/clipped/adapter/m/v records,
all22 gates, exact final adapters and independently unpacked packed moments.
Authority reference-system-20261011/source305-two-axis-public-bridge-001/
neo125-r32-s128-two-axis-native5-001/STRICT_5_REVIEW_001.json,
SHA8424ce5d…92f936. Frozen qualified Original reused unchanged; no waiver,
fallback, new oracle or FULL claim. Model unit terminal0; diagnostic2768.31s
is NOT clean performance. Source3053265 owned/521 focused HOST PASS.
Physical observer probe fails its positive-allocation gate (zero views despite
verified4/8MiB live buffers); NOT valid memory evidence or a model/card failure.
Native-loop forward prototype is separate from frozen production;45 HOST
checks pass. First component hit accessor-prefix ABI before arithmetic, preserved;
successor002 derives prefix from physical CB count and is being checked.
No claim of native-loop backward/all-semantic or actual physical-peak closure.
S/whole-engine memory remain INCOMPLETE; R30/BLOOM3 and historical50-pin
source-scoped numerical authorities preserved. No B/combined/performance advance.
Latest component/physical findings: NATIVE_ATTENTION_MEMORY_STATUS.md.

Earlier journal state (superseded where the current entry above differs):

Latest: roadmap074 / S_AXIS_QUEUE_045 / global353 / geometry018.
Source305aa9bf799…f69cd:3265 owned/521 focused HOST PASS; explicit generic
two_axis_recompute_candidate bridge added, legacy/old kernels/oracles unchanged.
Actual Neo125 pin21def018…e7d7db ordinaryR32/alpha32/B1/S128 native5 RUNNING
against frozen independently qualified Original5 (944d9992…933dd), not rerun.
Unit tt-finetune-two-axis-neo125-source305-native5-v1-20261019.service,
inv539622eb49164c5a8f8b63a03a8380f7. Current worker constructed all12 actual
two-axis owners, resident_exact/fallback=null; numerical result still PENDING.
Source + bound controller/reader must stay frozen while process tree owns card.
One sequential job, host resource guards,3h bounded diagnostic orchestration;
no FULL, new oracle or benchmark. Three304 FW/BW component proofs retained.
Full all-semantic attention/memory/S acceptance remains INCOMPLETE; physical
peak UNKNOWN. No B/combined/performance phase advance. Detailed journal:
NATIVE_ATTENTION_MEMORY_STATUS.md.

Earlier journal state (superseded where the current entry above differs):

Latest: roadmap073 / S_AXIS_QUEUE_044 / global352 / geometry018.
TRUE TWO-AXIS criterion remains mandatory; whole-engine attention/S INCOMPLETE.
Source3044dd756d3…9f9b5 now has3 complete attention-owner component PASSes:
B1/H2/S128/D64; B2/H2/S160/D64/local64; B4/H2/S128/D32.
Forward/dQ/dK/dV all byte-exact,360448 signed words total, no ATen.
Authority: reference-system-20261011/source304-two-axis-tile-publication-001/
TWO_AXIS_COMPONENT_COHORT_REVIEW_001.json, SHA c3d3db7a…39a6a2.
Fixed32x32 score/P/dP/dS/mask tiles; QKV/statistics/output/gradients linear.
COMPONENT ONLY—not Original-model STRICT5/FULL, public or physical-peak acceptance.
Source303 full HOST3248/504 retained; Source304131 relevant current HOST PASS.
Only the new candidate's tile-publication transport/test changed after303:
four-axis slices avoid compiler xla::unselect/unsupported FullOp buffer type.
Old kernels/owners/references/accepted contracts unchanged; failed evidence kept.
No worker active. Next: explicit controlled public bridge and actual model
STRICT5 reusing qualified Original5; actual physical allocation observation,
remaining typed semantic paths. No query-only/full-oracle substitution,
no new FULL fanout, no B/combined/performance phase advance.
Detailed source, evidence and limitations: NATIVE_ATTENTION_MEMORY_STATUS.md.

Earlier journal state (superseded where the current entry above differs):

Latest: roadmap072 / S_AXIS_QUEUE_043 / global351 / geometry018.
Mandatory TWO-AXIS O(Cq*Ck) attention scratch; BOTH axes independent of S.
Cq*S and S*Ck attention slices explicitly NOT architectural acceptance.
Source301c9e941c5…5f990:3141 owned+397 focused HOST PASS, plus3 existing
cache-identity HOST tests. New fixed-tile native MAX/SUM row-stat carries pass
all1024 physical state words EACH against same SDK key128 control, using four
key32 calls, query32, compact32x32 state. Guarded component004 proof
61e54a9d…9e1a6a, no ATen/source drift/safety event. COMPONENT ONLY: not full
attention FWD/BWD, Original model oracle, lifecycle or measured device peak.
CRITICAL: prior components omitted EXISTING native semantic-cache identity
guard; same-shaped MAX/SUM control words were identical (cache alias).
Corrected004 installs existing guard and checks distinct controls. Preserve
failed artifacts but DO NOT treat their mismatches as valid numerical oracles.
Old MAX unpack-change necessity remains UNPROVEN. Public worker already
installs guard; accepted models unaffected. Earlier synthetic dV/transpose
controls were also unguarded, NOT proof of an attention-math defect.
Source299 Neo125 R32/B1 S128+S512 STRICT5 proofs remain valid NUMERICAL-only,
not two-axis architecture; all5 losses/all3600 signed records/all22 gates EACH.
Next: actual true two-axis multi-pass FWD, full-order accumulators, dQ/dK/dV,
remat/mask/RNG and physical allocator validation; preserve existing exact TT
contracts. Full memory architecture and S INCOMPLETE; B/combined/performance
HELD. No hardware worker active; no more query-only sweep/FULL queued.
Detailed authority and DO NOT REDISCOVER: NATIVE_ATTENTION_MEMORY_STATUS.md.

Earlier journal state (superseded where the current entry above differs):
Latest: roadmap068 / S_AXIS_QUEUE_039 / global347 / geometry018.
Mandatory TRUE TWO-AXIS O(Cq*Ck) scratch applies end-to-end, both tile axes
independent of S. Cq*S and S*Ck attention workspaces NOT acceptable. S remains
INCOMPLETE; B/combined/performance HELD, no hidden fallback or relaxed oracle.
Source299 Neo125 R32/B1 S128 AND S512 STRICT5 PASS: all5 losses/all3600 signed
records/all22 gates EACH. S512 actual local256 semantics, proof013fd840…2eeb;
S128b4d2c216…2c685. NUMERICAL ONLY, not two-axis memory or FULL acceptance.
Both frozen Original references reused unchanged. No query-only sweep queued.
Source300bd9e8418…2c590:3141 owned+397 focused HOST PASS; additive fixed-tile
native MAX/SUM carry primitive (query32/key32-128/state32x32, CB20KiB source
bound, not observed peak). First MAX carry component FAILS26 row values;
SUM not executed (fail-fast). Failure/source/runtime evidence preserved,
no safety event/card issue. New experimental carry loses prior maxima at the
FP32 unpack/within-face restoration boundary; Source301 narrows MAX to the
existing transposing SRCA load while preserving SUM's FP32 carry, HOST
qualification in progress. All old production owners/references untouched.
No hardware worker active; full two-axis engine and measured physical peak
still unproven. Detailed source/evidence: NATIVE_ATTENTION_MEMORY_STATUS.md.

Earlier journal state (superseded where the current entry above differs):
Latest: roadmap067 / S_AXIS_QUEUE_038 / global346 / geometry018.
BINDING USER CLARIFICATION: genuine TWO-AXIS attention required. BOTH Cq/Ck
bounded independently of S; score/probability/attention-gradient/mask/dropout/
compiler-private scratch O(Cq*Ck), with allowed QKV/output/gradient/statistics
sequence-linear state O(S*d). Query-only Cq*S and S*key-tile attention slices
are NOT final acceptable architecture. Applies to full training/remat lifecycle.
Source299 Neo125 R32/B1/S128 STRICT5 PASSb4d2c216…2c685: five exact losses,
all3600 signed records/all22 gates; unchanged independently qualified Original.
This is NUMERICAL evidence only, NOT two-axis or physical memory acceptance.
Already-live S512 control (local256 actually active) finishes safely, unit
tt-finetune-bounded-neo125-s512-source299-native5-v1-20261019.service,
inv19defc1841594729904fe824b621042e, reusing qualified Original496f4777…daa69d
with disclosed historical frontend dispatch fix. No new Original run/FULL.
No further query-only sweep queued. Reuse actual existing two-axis primitives
only where exact contracts match; implement missing typed numerical/semantic
owners without altering oracles. Mandatory attention requirement/S INCOMPLETE;
physical peak UNKNOWN, B/combined/performance HELD. Source2994da2d7f2…58f92,
3118 owned+374 focused HOST PASS. NATIVE_ATTENTION_MEMORY_STATUS.md is the
detailed memory/implementation journal; old accepted sources remain scoped.

Earlier journal state (superseded where the current entry above differs):
Latest: roadmap064 / S_AXIS_QUEUE_035 / global343 / geometry018.
Source2994da2d7f2…58f92:3118 owned+374 focused HOST PASS. The actual typed
Boolean mask provenance is now validated, not rejected/erased or reinterpreted
as additive masking. Source298 first actual attempt rejected BEFORE steps at
this guard, no numerical/card/host failure; failed evidence preserved.
New Neo125 R32/B1/S128 bounded native5 RUNNING, unit
tt-finetune-bounded-neo125-source299-native5-v1-20261019.service,
inve60511aad67d4b70904155fc2cbce7bf. Frozen Original5 still unchanged944d9992…933dd;
no rerun/FULL/new oracle. Compact remat checkpoint and local/global window
semantics retained. Numerical PASS still PENDING. Default legacy behavior,
accepted references and old kernels/optimizer remain unchanged. End-to-end
all-semantic bounded memory INCOMPLETE; absolute physical peak UNKNOWN.
No B/combined/performance advance. See NATIVE_ATTENTION_MEMORY_STATUS.md.

Earlier journal state (superseded where the current entry above differs):
Latest: roadmap062 / S_AXIS_QUEUE_033 / global341 / geometry018.
Source298 b5c64634…ca64b:3108 owned+364 focused HOST PASS. Explicit generic
bounded compiled-eager bridge now reaches the actual public native worker;
legacy/default and Original TT paths unchanged. Compact FP32 Q/K + BF16 V
remat checkpoints; reported-only forward retains no checkpoint/lease. Enclosing
layer rebind preserves the live context identity. No square-mask constructor,
saved-P provenance or model-name dispatch. Candidate remains UNACCEPTED.
Neo125 ordinary R32/B1/S128 native5 RUNNING, unit
tt-finetune-bounded-neo125-source298-native5-v1-20261019.service,
inv2f23e73597284b4aac9958c0d12d2a23; frozen qualified Original944d9992…933dd
reused WITHOUT rerun/change. Local256/global selection preserved. No FULL.
All-semantic bounded memory requirement INCOMPLETE; actual allocator peak
UNKNOWN; old-memory sweeps/B/combined/performance HELD. Existing R30/BLOOM/
Qwen source-scoped authorities intact. See NATIVE_ATTENTION_MEMORY_STATUS.md.

Earlier journal state (superseded where the current entry above differs):
Latest: roadmap061 / S_AXIS_QUEUE_032 / global340 / geometry018.
MANDATORY bounded native attention remains INCOMPLETE; S/B/combined/performance
held. Source297d9ad589c…51490:3089 owned+345 focused HOST PASS; only candidate
and new batched original-context factory change, existing public routes/math/
kernels/Original references preserved. Original unsliced K grouping in actual
batched tile descriptor/cache identity fixes first QK divergence: held B1/H2/
S128/D64 FWD+dQ+dK ALL16384 signed words EACH exact. dV still FAILS16375/16384;
no ATen. B2/B4 not executed (fail-fast), no new model/public/lifecycle PASS.
Neutral296 boundary capture preserves all component words and proves output
assembly exact.005 transpose diagnostic fails producer-control reproduction;
006 verifies reuploaded input bytes but still does not reproduce the live
producer's dV. This is a producer/transport-context question, NOT a demonstrated
Original-TT model conflict. Do not manufacture an oracle or copy wrong math.
Next: generic bounded compiled-eager bridge + one actual Neo125 R32/S128
native5 versus frozen independently qualified Original944d9992…933dd. Existing
context.training=save_backward must govern report-forward/non-retaining versus
remat checkpoint leases; avoid old constructor's full S*S mask and false saved-P
provenance. Source297 standalone candidate is NOT public-integrated yet.
GraphTracker events are compile MOCK allocations, NOT physical PJRT peak data;
actual peak UNKNOWN. No second device or runtime replacement. All workers
terminal/device idle; no repeated Original run or FULL. Prior R30/BLOOM FULL/
Qwen295 S512+S1536 strict authorities intact. Detailed findings/next pointers:
model_zoo/NATIVE_ATTENTION_MEMORY_STATUS.md.

Earlier journal state (superseded where the current entry above differs):
Latest: roadmap058 / S_AXIS_QUEUE_029 / global337 / geometry018.
Mandatory bounded-attention architecture INCOMPLETE; S/B/combined/performance
held. Source296fcad46e0…9c531 additive candidate sealed:3061 owned+317 focused
HOST PASS; ALL preexisting source/kernel/router bytes unchanged. New typed
head-batched recompute primitive owns FWD+dQ/dK/dV with compact Q/K/V checkpoints,
linear query/key slices, full-query gradient reductions and a single runtime
coordinate vector (no per-query CPU mask constant bank). NOT public routing,
model accuracy or complete two-axis online Flash acceptance. Other semantic/
precision/caller/RNG owners and physical allocator completeness remain gaps.
Tiny held TT owner-equivalence component002 RUNNING inv95dd57cf…1e8b0d:
B1/S128, B2/S160/local64, B4/S128 fail-fast. Unchanged native owner is a COMPONENT
control, NOT an invented Original-TT model oracle. Graph capture NORMAL probes
actual allocation events without a second device or runtime replacement.
First001 failed PRE-worker directory ordering; preserved, not a numerical/card
failure. Source295 S512/S1536 strict proofs and qualified Qwen2.5 Original2048
remain frozen; no repeated training sweep/reference or new FULL.
See model_zoo/NATIVE_ATTENTION_MEMORY_STATUS.md for all explicit memory gaps.

Earlier journal state (superseded where the current entry above differs):
Latest: roadmap057 / S_AXIS_QUEUE_028 / global336 / geometry018.
MANDATORY S-phase priority: end-to-end bounded native attention memory, NOT
optional performance work. See model_zoo/NATIVE_ATTENTION_MEMORY_STATUS.md.
Known real quadratic owners include compiled MHA probability/replay, batched
adjoint dP/dS, compiled eager/BF16 and frozen-baddbmm checkpoints/masks. Existing
Flash forward does NOT establish bounded backward or whole-engine support.
Architecture requirement INCOMPLETE. Source295 accepted S512/S1536 STRICT5 and
all historical authorities preserved; no oracle/gate/precision changes.
Qwen2.5 S2048 Original295 independently QUALIFIED15a1b4d0…54fbc7: all8400
finite evolving records, no ATen waiver, explicit public installed auto/safe
contract; rawS128 remains separate. Worker finished safely; no silicon job
running. Native S2048 and other old-memory sweeps HELD for architecture work.
Next generic head-batched bounded recompute primitive, actual destination/
lifetime/CB/DRAM audit and held TT exactness before public routing. Query/softmax
and full-query dK/dV order must remain explicit; do not sum rounded partials or
replace whole-block BF16-P with SDK bytes. All-semantic memory coverage and
runtime high-water memory are NOT proven: current PJRT stats unimplemented;
compile-boundary snapshots are not exact runtime peaks. No guard increases.
No B/combined/performance advance; no new FULL or Cartesian fan-out. Reuse the
complete dirty295 snapshot as prechange, no redundant whole-tree copies.

Earlier journal state (superseded where the current entry above differs):
Latest: roadmap055 / S_AXIS_QUEUE_026 / global334 / geometry016.
Source295 actual Qwen3-.6B ordinary R32/B1 S1536 STRICT5 PASS605b66b4…ca25b0
AND S512 regression STRICT5 PASSac1ff5e7…49620: all5 losses/all9800 signed
records/all22 gates each. Frozen Original294/293 unchanged, no reference reruns.
Both whole-model proofs include actual scalar frozen-table factory provenance;
old294 failures preserved. Source29596067541…77dc;3013+269 HOST PASS.
Now Qwen2.5-.5B R32/alpha32/B1/S2048 ORIGINAL5 RUNNING inv7319683a…3ae6ee.
New explicit unmodified public auto/safe-query128 TT contract; independently
qualify before native5. Old rawS128 authority retained, NOT relabelled. Distinct
D64/Q14/KV2/bias/no-head-QK-norm owner; enable_const_eval_on_cpu=False from
actual physical geometry. No native/model accuracy acceptance yet. S4096
Qwen2.5 reservation39.46GiB exceeds28.04GiB guarded budget: BLOCKED estimate,
NOT physical card-capacity proof; no guard bypass or silent shorter substitute.
S matrix:15 PASS,17 UNTESTED,5 BLOCKED,1 RUNNING (source scopes retained).
S/B/combined/optimization remain incomplete. No new FULL or Cartesian fan-out.

Earlier journal state (superseded where the current entry above differs):
Latest: roadmap054 / S_AXIS_QUEUE_025 / global333 / geometry015.
**Actual Qwen3-.6B ordinary R32/alpha32/B1/S1536 STRICT5 PASS on Source295**,
605b66b4…ca25b0: all5 losses/ALL9800 signed raw/clipped/adapter/m/v records,
all22 native/runtime/compiler/no-fallback gates. Unchanged Original294
929fafbf…e8625 reused, NOT rerun or relabelled295. Native source
96067541…77dc;3013 owned+269 focused HOST PASS. This closes the whole-model
failure, not just the held component. Actual S1536, NOT S2048/S4096 or FULL.
Next affected S512 regression RUNNING inv7585b526…00adcf against frozen
Original293; no new reference. Qwen2.5-.5B actual S2048 controller295 is
HOST-prepared for the distinct biased/no-head-QK-norm owner and explicit
public auto/safe Original TT, with enable_const_eval_on_cpu=False selected
by the unchanged actual-geometry policy. It has NOT run; historical rawS128
contract remains separate. No CPU training oracle/reference repair. R30/30
and all3 BLOOM own FULL remain source-scoped complete; remaining S/B/combined/
optimization not complete. No new FULL or equivalent-model fan-out.

Earlier journal state (superseded where the current entry above differs):
Latest: roadmap053 / S_AXIS_QUEUE_024 / global332 / geometry014.
Source295 96067541…77dc sealed:3013 owned +269 focused HOST PASS. S1536
native5 RUNNING invd1e25af8…99289 vs UNCHANGED independently qualified
Original294929fafbf…e8625; no reference rerun. Whole-model acceptance PENDING.
Actual first-layer captures preserve ALL initial/batch/LR/loss/state words.
Input/Q/K exact; first attention diverges702 words starting token654. Held TT
component45505007…05f31 proves only TWO BF16 cosine constants differ between
CPU vector-cos and original scalar-libm constant producer: replacing just these
makes ALL3145728 actual Original first-head words exact. Component != STRICT5.
Generic295 selects the existing scalar factory only for actual BF16/full-width
split-half/unit-amplitude physical buckets in explicit installed-safe-streamed
Original-TT family. Constant preparation, NOT CPU training/new oracle. Actual
producer grammar verified; old AUTO/legacy/short branch AST, attention/backward/
optimizer/kernel bytes and memory budgets unchanged. All failed294 evidence
preserved; no S1536 PASS until all5 losses/all9800 signed records/all22 gates.
Next S512 regression vs frozen Original293, then remaining distinct S owners.
R30/30 and all3 BLOOM OWN FULL remain source-scoped accepted. S/B/combined/
optimization incomplete; no new FULL or dependent S sweep while this gate runs.

Earlier journal state (superseded where the current entry above differs):
Latest: roadmap052 / S_AXIS_QUEUE_023 / global331 / geometry013.
S1536 remains FAILED, dependent S runs held. BOTH native and Original last-
boundary captures reproduce ALL uncaptured step1 words. Valid forward review
cb4333dd…4c650 shows846786 differing final-hidden words and845852 differing
last-layer INPUT words: divergence is already in forward, not primarily clip/
AdamW. Native reported/local replay agree through attention and gate/up, then
differ at the intentionally distinct MLP remat product; cause still UNKNOWN.
First-layer native capture801a7f8f…7be49b also preserves ALL step1 words.
First-layer Original pre-input capture RUNNING inva9a27138…aa569a; no gradient
hooks. Preserve all authorities; no production math fix/new oracle or FULL.
Earlier capture001 was a PRE-worker cache collision, not numerical evidence.

Current Source29465de8203…40dac:2988 owned +244 focused HOST PASS, complete
dirty snapshot preserved. Safe-streamed scratch now reuses identical phase/
shape destinations and retains only one query mask. Arithmetic/order and all
kernel/optimizer bytes unchanged; old full-GQA worker guard remains on OLD
owner only. Actual Source294 S512 STRICT5 PASS69755469…15005: all5 losses and
all9800 signed records exact versus frozen Original29304b36f56…d08191, NO
reference rerun. Actual R32/B1/S1536 Original5 independently QUALIFIED929fafbf…
e8625, but native STRICT5 FAILED27b5e479…a05b8: step1 raw gradients ALL196
B tensors differ; A zero gradients exact. All22 runtime/native gates pass;
finite loss is NOT numerical acceptance. Original losses .53515625,.466796875,
.4453125,.419921875,.380859375 versus native .53515625,.46875,.4453125,
.419921875,.376953125. Root cause UNKNOWN; stop dependent S sweeps and localize.
Qwen2.5 S2048 HOST-prepared only, NOT launched; raw/installed reference split
is explicitly recorded in S_SEQUENCE_REFERENCE_BINDING_NOTE_001.md. No FULL,
B/combined/optimization. Guarded
Qwen3 R32 S2048/S4096 estimates still exceed the
unchanged memory budget:29.43/55.33GiB, NOT measured physical capacity. Do not
bypass this guard; strongest preflighted admitted long alternative is S1536.

**Qwen3-.6B ordinary R32/alpha32/B1/actualS160 STRICT5 PASS on Source293**:
7a24fcbf…72436, all5 losses and ALL9800 raw/clipped/adapter/m/v tensor records
byte-exact including signed zeros; all22 gates/no fallback/qualified6aba runtime,
independent frozen Original289 unchanged. This is STRICT5, NOT FULL or all-S.

The accepted correction is numerical-family/context-driven: separate safe-
streamed FP32 adjoint, local backward remat from EACH reported layer input,
and reported final hidden for norm backward. Old split-root SDPA/S128/AUTO/
legacy kernel math remains intact. Short-path current HOST/default-protocol
regressions plus inactive-branch AST equivalence pass (impact a4d3a0b6…6bb4);
old short silicon authorities retain actual old source identities, NOT reruns.
Reuse those proofs; no repeated FULL workflow. Source2932967+223 HOST PASS.

New milestone: **Qwen3-.6B ordinary R32/alpha32/B1/actualS512 STRICT5 PASS**,
8c8e41dd…4d4ad: all5 losses and ALL9800 signed raw/clipped/adapter/m/v
records exact, all22 gates, no fallback, actual Source293 a2d6663d…85a8dd.
Independent Original29304b36f56…d08191 unchanged; real-long fixture7f1d853b…
684f5e, actual input512. NOT FULL, S2048/S4096 or all-model sequence acceptance.
Matrix008:14 PASS (including12 source-scoped reuses),21 UNTESTED,2 BLOCKED;
these include explicit context/estimated-budget exclusions, NOT physical card
capacity measurements. Next: bounded safe-streamed native scratch ownership
and truthful long-S resource admission; do NOT change score/softmax/reduction
order or old numerical families. No Cartesian/FULL fan-out. R30 and all3
BLOOM own FULL complete. S/B/combined/optimization remain incomplete/gated.

Latest 2026-10-19 19:02: roadmap039 / S_AXIS_QUEUE_010 / global318 / geometry
progress004. Source293 a2d6663d…85a8dd:2967 owned +223 focused HOST PASS; complete
dirty snapshot sealed. Actual Qwen3-.6B ordinary R32/B1/actualS160 STRICT5 is
RUNNING invc498afad…eddb15 against UNCHANGED qualified Original289 feaa1767…17732.
No numerical PASS yet; prior291/292 failures, rejected gradient-hook capture and
first failed293 HOST log remain intact. Content-addressed Metal kernels reused
with unchanged compiler/runtime/precision/kernel bytes; NO XLA graphs/state reuse.

Root boundary evidence: valid forward-only Original capture preserves ALL step1
training words and matches native REPORTED final hidden exactly; global replay
differs153749 words. Original backward IR uses that saved hidden for norm, but
locally recomputes FP32 sigmoid/BF16 SiLU/product. Held actual last-down dB matches
ALL32768 signed words only with reported norm + local MLP remat (bf8c9f1b…60269).
Generic293 therefore replays EACH layer from ITS reported input, never propagates
local replay outputs between layers, and returns reported final hidden for norm.
Distinct local-replay contract ID prevents relabeling failed292 global state.
All existing attention/optimizer/kernel bytes and old S128/AUTO/legacy math stay
unchanged. Source293 first full HOST caught2 legacy direct-owner protocol cases;
restored original default family, no test/gate weakened; second full run PASS.

R30/30 and all3 BLOOM own FULL remain source-scoped complete; S still PENDING.
No dependent S sweep, extra FULL, B/combined or optimization. Conservative110
worker/24GiB owner guards and quadratic reservation remain; NOT S4096 support.

Latest: roadmap037 / S_AXIS_QUEUE_008 / global316 / geometry progress003.
Source292 S160 finished5 finite native/no-fallback steps, all22 gates PASS, but
**STRICT5 FAILED**8d193d6b…8f612: step1 raw gradients196 B tensors differ;
first2 losses exact is NOT strict2 acceptance. Native losses .302734375,
.236328125,.1767578125,.1240234375,.09326171875 versus Original .302734375,
.236328125,.17578125,.1220703125,.09375. All9800 signed comparisons preserved.
Safe-streamed adjoint COMPONENT remains exact; remaining whole-model cause is
UNKNOWN. A bounded cached native1 capture is running to compare reported/replay
checkpoint and head ownership, with ALL uncaptured first-step hashes required.
No numerical override, new reference, dependent S sweep or FULL. R30 and all3
BLOOM own FULL unchanged; B/combined/optimization remain UNTESTED/gated.

Latest 2026-10-19 18:31: roadmap036 / S_AXIS_QUEUE_007 / global315;
SEQUENCE_GEOMETRY_PROGRESS_002 contains37 explicit model/geometry rows. R30/30
STRICT5 and all3 BLOOM own FULL remain complete at their actual source scopes.
Current S160 Qwen3/R32/B1 Source292 bb9c8aea…c6592:2960 owned +174 focused HOST
PASS, complete dirty source/runtime preserved. Actual native STRICT5 RUNNING,
invfbfbb041…1729d, versus UNCHANGED qualified Original289 feaa1767…17732.

Confirmed generic boundary: Original at S160 installs tt_streamed/safe_exact,
query128, whereas S128 normal plan uses the distinct compiled-SDPA family. New
explicit safe-streamed TTNN owner matches all held dQ/dK/dV words at layers0/27;
old attention methods/all kernel+optimizer bytes unchanged. Original hook
attempt changed training hashes: ALL its intermediate words REJECTED/not used.
One-block160 control alone did not fix the discrepancy. No relaxed gate, CPU
oracle, model-name dispatch, memory guard override, new FULL or reference rerun.

Whole S160 accuracy is still PENDING. Source291 FAILED evidence retained. After
actual5 exactness, require a relevant short regression before continuing S.
B/combined/optimization remain UNTESTED/gated; conservative all-layer memory
reservation and110-worker admission retained, so this is NOT S4096 support yet.

Current 2026-10-19: roadmap034 / S_AXIS_QUEUE_005 / global313. R30/30 STRICT5
and all3 BLOOM own FULL remain complete at their actual sealed sources. S160
Qwen3-.6B/R32/B1 Source291: native5 finite/no fallback, but **STRICT5 FAILED**
96c9c55a…052eb. Initial loss exact; earliest saved divergence step1 raw gradients:
196 B tensors differ,196 A zero gradients exact; later losses diverge. Source291
2935 owned +60 focused HOST pass. Both admission guards fixed; actual numerical
root cause UNKNOWN, focused localization active, no worker currently running.
Frozen Original289 feaa1767…17732 remains qualified and is NOT rerun/modified.
No S acceptance or dependent sweep; B/combined/optimization remain UNTESTED/gated.
See source291…/qwen3-r32-s160-native5-001/SAVED_GRADIENT_LOCALIZATION_001.json.
Diagnostic cosines are NOT relaxed exactness gates; no numerical kernel fix yet.

Immediate order (2026-10-18): **R → BLOOM → S → B → combined R/S/B →
optimization**. R requires all30 STRICT5 cases. BLOOM560M/3B/7B1 then EACH require
their own qualified Original-TT FULL lifecycle; no sibling substitution or silent
deferral to S. Sequence/batch use distinct-owner STRICT5 plus separately labelled
functional coverage; no geometry Cartesian product or automatic FULL-per-row.
Detailed authoritative gates: workspace `model_zoo/DENSE_NATIVE_PHASE_ORDER.md`,
`RBS_VALIDATION_STATUS.md`, and `reference-system-20261011/DENSE_DEVELOPMENT_ROADMAP_032.json`.
Longer-term work below stays behind this milestone; these are not support claims.

Planned work includes:

- broader automatic geometry and full-step execution optimization;
- wider dynamic sparse-expert scheduling and MoE semantic coverage;
- more architecture and long-context qualification;
- faster, more portable compilation and executable caching;
- additional parameter-efficient training methods;
- multi-device training;
- selected multimodal and state-space architectures after their semantics and
  memory contracts are defined.

Roadmap items are not current support claims.
