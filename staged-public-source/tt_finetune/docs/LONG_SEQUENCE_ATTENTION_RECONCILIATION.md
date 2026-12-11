# Long-sequence attention reconciliation

Date: 2026-08-30

## Decision

Current-stack requalification (2026-09-12): calling the preserved Python
Flash entry alone does not guarantee Flash lowering. The current PJRT default
`optimization_level=0` decomposes it into dense scores. The supported setting
`optimization_level=1` preserves the existing TTNN Flash operation, verified
by emitted IR and real P150a execution at S128/288/320/512/1024/4096
(`qwen_v391` and `qwen_v393` diagnostic evidence). No Flash kernel was replaced.
This new evidence is an isolated forward architecture smoke, not a replacement
for the frozen evolving-training acceptance or full-layer integration gate.
Production defaults have not been globally changed.

Follow-up: the optimized pipeline initially erased explicit matmul precision
because PJRT assigned LLVM options without marking an occurrence. The isolated
PJRT candidate fixes that plumbing, not attention arithmetic. Qwen3-1.7B R32
first-layer forward is now bit-exact at all 23 captured boundaries in repeated
changed-state runs at S288/S320/S1024/S4096, with real Flash lowering preserved
(`v403/v404`). Existing Qwen2.5-0.5B R32/S128 training also remains exact for
20 evolving steps with that candidate (`v406`). The full Qwen3 streamed
backward/training gates are still open; the bundled production binary is
unchanged. See `QWEN_NATIVE_CLOSURE.md` for hashes, patch and evidence.

The frozen streamed attention engine is the architectural authority for all
sequence-scaled attention work. The experimental query-row resident owner is
not a second long-sequence implementation and must not be extended with
S288/S320-specific storage banks or schedules.

The accepted invariant is:

> Per-core CB/L1 working memory is bounded by the selected attention block and
> head dimension. Increasing sequence length increases loop/block iterations;
> it does not increase full-sequence resident storage and never creates an
> S-by-S DRAM checkpoint.

The unfinished `attention-resident-bwd-v56-prefix-before-stream` direction is
therefore frozen and rejected as the long-sequence production design. Its
useful exact reduction-order and GQA/NoC findings remain diagnostic input to
the streamed engine.

## Frozen streamed implementation still present

The following production components are present and unchanged from the
`v0.2.0` frozen source (the relevant tree diff against `v0.2.0` is empty):

- `tt_finetune/kernels/streamed_causal_attention.py`
  - causal TTNN FlashAttention-2 forward;
  - deterministic bounded safe backward;
  - native `tt.scaled_dot_product_attention_backward` custom-call entry;
  - GQA expansion/reduction contract;
  - no public attention weights.
- `tt_finetune/integration/streamed_attention.py`
  - Transformers attention-interface installation;
  - causal/dropout/mask admission;
  - planner-selected safe/native streamed backend.
- `tt_finetune/runtime/geometry_planner.py`
  - dense versus blocked-streamed selection;
  - 128-token query-block policy;
  - native streamed and safe streamed numerical contracts.
- Bundled TT-Train sources under
  `tt_finetune/_resources/ttml/tt-train/sources/ttml/metal/ops/`:
  - `sdpa_fw`: online causal FlashAttention forward with chunked K/V reads and
    one FP32 logsumexp tile per query row;
  - `sdpa_bw`: query and KV backward programs that recompute a single score
    tile at a time and emit only dQ/dK/dV.
- The bundled `libTTMLIRRuntime.so` contains the
  `ttml_sdpa_q_bw`/`ttml_sdpa_kv_bw` runtime symbols and the
  `scaled_dot_product_attention_backward` runtime operation.

Frozen source hashes recorded during this audit:

- `streamed_causal_attention.py`:
  `b713f7db288faf341c959228cce5ebb76af00e9bbf49c69e7bb6971c95fdd8c1`
- `streamed_attention.py`:
  `17b3d79a7c5d1aca06d0989923a84cdaf61fe87c9033ca5885e6a77527c0bad7`
- Q-backward program factory:
  `c480a372cf7eebb85a4340ee1e005e3e10cb3fcbe557fb9bfdd5f73a3b18e9e4`
- KV-backward program factory:
  `54326892afbd43184de55feeef087690f787354b3d3642c5de99411157bd2b96`

The immutable acceptance evidence remains in the original development tree:

- `generated/level5_acceptance_v1.json`
- `generated/level5_native_sdpa_final_smol_r8_b1_s4096_candidate_lifetime_v3.json`
- `generated/level5_auto_qwen_r128_b2_s4096_candidate_v1.json`
- `blackhole_training/docs/LEVEL5_COMPLETION.md`

It proves SmolLM2 R8/B1/S4096 and Qwen R128/B2/S4096 over 20 evolving steps,
with no full S-by-S backward shape and one native backward custom call per
attention layer.

## Why the newer resident owner did not reuse it

The resident owner was designed and accepted earlier for the S128 exact
execution boundary. The project history records its full attention backward
acceptance on 2026-08-03/09; the streamed sequence engine was accepted later,
on 2026-08-23. The newer Qwen3 coverage work extended the older resident
owner rather than rebasing it on the later streamed engine.

The two paths also target different immediate contracts:

- The resident owner reproduces the decomposed framework schedule bit for bit.
  It consumes the saved FP32 softmax probability and keeps dP/dS plus the GQA
  reduction inside one TT-Metal program.
- The frozen native streamed engine recomputes probabilities from Q/K and one
  FP32 logsumexp row statistic. It is deterministic and evolving-exact against
  its canonical native contract, but the frozen acceptance explicitly does
  not claim low-bit identity with the safe/decomposed schedule.
- The resident owner was built for direct L1/NoC composition with inverse
  RoPE, Q/K/V projection backward, LoRA gradient production, and full-layer
  resident ownership. The frozen streamed custom call publishes dQ/dK/dV as
  DRAM tensors and currently runs forward-recompute, Q backward, and KV
  backward as separate TTNN programs inside one runtime call.

This history explains the split, but does not justify keeping two
sequence-scaling algorithms.

## Storage audit

### Frozen streamed engine

The Q and KV backward CB allocations depend on `qWt`/`vWt` (head dimension),
not `Ht` (sequence tiles). For head dimension 128, their configured per-core CB
payload is approximately 148 KiB for Q backward and 164 KiB for KV backward,
independent of S. `Ht` appears only in reader/compute loop bounds and work
distribution.

Device tensors that scale linearly with S are legitimate model state or
streaming checkpoints: Q, K, V, dO, O, dQ, dK, dV, one FP32 logsumexp tile per
query row, and one FP32 `u_scaler` tile per query row. No tensor or CB scales
as S squared.

### Experimental resident/composed owner

The current composed forward allocates or publishes:

- `NativeComposedAttentionArena.probability` with shape
  `[QH*S, S]` FP32: O(QH*S^2) DRAM;
- score pages in `attention_forward_prefix_arena_shape`:
  `QH*St*St` pages: O(QH*S^2) DRAM;
- an external dense causal mask with shape `[S,S]`: O(S^2) DRAM.

The current resident backward allocates the following CBs with logical
capacity proportional to `St = S/32`:

- probability/softmax row state: `p_row`, `p_column`, `pt`, `dp`, `product`,
  `centered`, `ds`, `ds_scaled`, `p_bf16`;
- transpose/handoff state: `partial`, `ds_handoff`, `ds_column`, `ds_t`.

The v56 patch bounded the old full-vector Q/K/V/dO CBs to a 32-tile stream,
but it did not remove the row-wide CB set, the S-by-S probability/score
checkpoints, or the `QH*St` worker topology. Measured planner accounting for a
single Q/KV head at D128 grows from 428,032 configured CB bytes at S128 to
944,128 bytes at S320 and rejects S512 at the L1 budget. The builder also
rejects row payloads above 32 tiles, making S greater than 1024 structurally
impossible. This violates the accepted invariant.

## Capabilities required by the Qwen3 resident path

The frozen streamed math already supports the core properties needed by
Qwen3:

- causal attention without an external dense mask;
- tile-aligned arbitrary S through repeated row/block iterations;
- GQA, including even group sizes;
- head dimension 128 through `qWt = vWt = 4`;
- balanced or ordinary work distribution without one core per sequence row;
- bounded CB/L1 storage and no S-by-S probability tensor.

The missing capabilities are integration and numerical-contract work, not a
need for another attention algorithm:

1. Qwen3 Q/K RMSNorm occurs before RoPE and is outside the frozen SDPA op.
2. Inverse RoPE must consume dQ/dK before projection backward.
3. Projection/LoRA owners need a private device handoff instead of public
   PJRT dQ/dK/dV tensors.
4. The runtime needs preallocated destination/resident-buffer support for
   dQ/dK/dV and, eventually, direct consumer CB/NoC handoff.
5. The three internal TTNN programs need an explicit composed lifetime and
   phase contract if they are embedded in a larger resident owner.
6. Tile-aligned terminal epochs such as S288 must be admitted and qualified;
   the TT-Train kernels are structurally tiled and already have an ordinary
   non-balanced path for odd `Ht`, but the frozen planner only qualified
   complete 128-token epochs.
7. The streamed native reduction schedule must be reconciled with the current
   strict bit-exact reference. Frozen evidence only guarantees exactness
   within the native streamed contract. The resident replacement must not be
   enabled until its declared production oracle passes evolving exactness.

None of items 1-6 requires S-proportional L1 or an S-by-S tensor. Item 7 is a
numerical schedule requirement, not a storage requirement.

## Replacement architecture

Evolve the frozen streamed engine rather than the v56 row-resident owner:

1. Use causal FlashAttention forward with internal masking and retain only O
   plus per-row online-softmax statistics.
2. Run the existing streamed Q and KV backward loops with fixed CB working
   sets. Add geometry-driven query/KV block sizes and generic tiled-tail
   handling; never add sequence-value branches.
3. Preallocate dQ/dK/dV into an owner arena. Keep `u_scaler` private to the
   composed runtime call and stream/reuse it by bounded blocks where possible.
4. Append inverse RoPE and Q/K RMSNorm backward as device phases, consuming
   streamed dQ/dK without a PJRT boundary.
5. Hand final normalized Q/K and V gradients directly to the existing
   projection/LoRA owners through planner-described L1/NoC mappings.
6. Preserve the exact BF16 pack/reduction boundaries selected by the accepted
   numerical contract. Use the older resident owner's exact schedule findings
   as tests and kernel-level guidance, not as its memory architecture.

S128, S256, S288, S320, S512, S1024, and S4096 are qualification points for
this one engine. Beyond S4096 must require only additional iterations and
resource admission for linearly growing model activations, never a new
attention implementation.

## Immediate acceptance gates

- Static source test: no production attention arena or CB capacity is a
  function of full `St`, except a fixed planner-selected block size.
- Memory-accounting test: identical per-core attention CB bytes for S128,
  S320, S1024, and S4096 at fixed D/block geometry.
- StableHLO/runtime audit: no S-by-S probability, score, or causal-mask output.
- Exact isolated forward/backward at S128/S256/S288/S320.
- Lightweight S512/S1024 qualification, followed by restored S4096 evolving
  qualification.
- Qwen3 D128/GQA and Q/K RMSNorm/inverse-RoPE integration.
- Repeated invocation, evolving training, checkpoint/resume, and full-step
  performance before selection over the safe path.

## Reconciliation implementation and silicon result

The sequence-scaled composed owner now delegates causal SDPA to the frozen
streamed engine instead of extending the query-row resident implementation.
Its public arena contains only the linear-S inverse-RoPE final-gradient
destination; it contains no prefix score arena and no probability matrix.
The framework dense mask is not an operand of the streamed custom owner, so
causality remains internal to FlashAttention and dead-mask elimination can
remove the upstream mask from the compiled graph.

The inverse-RoPE phase was also converted from `jobs_per_node` CB allocation
to fixed two-tile streams. Its kernels already iterate over all assigned jobs,
so this removes the final accidental per-core L1 growth without changing its
arithmetic schedule.

Fresh-process P150a qualification passed twice, deterministically and with
finite output/dQ/dK/dV, at S256, S288, S320, S512, S1024, and S4096 for
QH16/KVH8/D128. Every geometry reported the same 167,936-byte peak per-core
SDPA CB payload. S288 exercised the ordinary odd nine-tile path; no
sequence-value branch or special owner exists. The machine-readable evidence
is in `LONG_SEQUENCE_ATTENTION_RECONCILIATION_EVIDENCE.json`.

During silicon qualification, the release runtime exposed a package bug:
TT-Train sources were bundled but their logical kernel root and shared-header
root were not discoverable from an arbitrary working directory. Runtime
bootstrap now sets package-relative `TT_METAL_KERNEL_PATH` and `CPATH`; the
same standalone runtime then compiled and executed all six geometries.

This closes the storage-architecture reconciliation. It does not by itself
promote the new full public Qwen3 path: evolving model exactness, projection
handoff, resume/export, and matched full-step performance remain gates of the
native-coverage objective.

## Projection-owner composition follow-up

The Qwen3 composed owner no longer requires the older full-sequence grouped
Q/K/V projection arena. When all three frozen Linear + PEFT projections are
already owned by the geometry-parametric scalable projection family, the
attention owner reuses those owners and limits its own state to per-head
Q/K normalization, streamed SDPA, and inverse RoPE. Selection is based on the
installed owner contract and tensor geometry, not model or sequence names.

This combined path executed two evolving forward/backward/AdamW invocations
on P150a at S320, S512, and S1024 with QH16/KVH8/D128 and rsLoRA R32. All
outputs, gradients, parameters, and optimizer states remained finite. S512
and S1024 are beyond the old resident Q/K/V schedule's M limit, so their
successful execution proves that the integration is no longer structurally
coupled to that full-sequence arena.

The combined reports remain qualification evidence rather than production
acceptance. Against the decomposed eager BF16 oracle, first-step output maximum
absolute error was 0.00390625 at all three geometries; the accepted frozen
streamed attention contract is deterministic but intentionally not bit-exact
to that decomposed schedule. Twenty-step bounded-agreement, full public-model
training, resume/export, and matched performance are still required before
planner promotion.
