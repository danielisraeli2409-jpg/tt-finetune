# Native coverage closure

Last updated: 2026-09-01

## Authority and claim boundary

The frozen target authority is
`blackhole_training/fixtures/native_coverage_matrix.json`: 30 historical
checkpoints, of which 4 are frozen single-P150a capacity exclusions and 26
must execute a real evolving public training workload without the
`safe_torch_xla_autograd` full-stack executor.

The current planning-only audits are:

- `generated/native_coverage_current_lora_v5.json`
- `generated/native_coverage_current_rslora_v5.json`

They report two unqualified resident candidates (Qwen2.5 small and medium)
and 24 fitting checkpoints on the safe full-stack path.  This is the honest
starting point, not an accepted coverage result.  A planner decision or an
isolated native kernel is never counted as native silicon acceptance.

## Accepted component evidence

- Native LoRA/rsLoRA scaling is parameterized by the PEFT scalar contract.
  The existing qualification covers ordinary LoRA and rsLoRA, ranks
  7/8/16/32, multiple target topologies, deterministic resume, PEFT
  export/reload and continued training.  The authoritative summary is
  `generated/native_rslora_qualification_v2.json`.
- The Qwen resident attention backward lifecycle defect is fixed.  Q reused
  the K accumulator CB as its final destination, while the Q writer consumed
  the FIFO before Q compute had replaced the old K value.  The writer now
  waits on the raw Q-compute completion fence before touching the numeric
  FIFO.  Repeated rank-8 and rank-32 runs produced exact dQ/dK/dV, LoRA
  gradients and final dHidden.
- Long-sequence attention remains based on the bounded streamed causal SDPA
  engine.  Per-core CB/L1 memory is independent of full sequence length; the
  qualified S256/S288/S320/S512/S1024/S4096 points change iteration count,
  not resident buffer size.  See
  `LONG_SEQUENCE_ATTENTION_RECONCILIATION.md` and its JSON evidence.
- Focused source/contract regressions currently pass: 80 tests across native
  coverage classification, rsLoRA, long-sequence attention, scalable
  projection, Q/K RMSNorm and compact MLP composition.

## Current execution gate

The Qwen2.5-0.5B rsLoRA R32 all-linear public `resident_exact` path is in
fresh-process evolving qualification.  It emits five public custom calls per
step and 1,330 serialized physical programs.  The first step spends a long
single-threaded interval compiling the full resident program sequence; this
is recorded separately from steady training performance.  No coverage claim
will be promoted until the run executes, evolves, exports and is compared to
the matched safe numerical authority.

## Generic closure strategy

Coverage work is clustered by semantic/physical owner contract, never by
checkpoint name:

1. Close the separate-Q/K/V, RMSNorm, SwiGLU/GQA resident family used by
   Qwen2.5.
2. Extend the native full-stack graph family with Q/K RMSNorm and bounded
   streamed causal attention for Qwen3.  The existing composed attention and
   scalable projection owners are component evidence only until MLP,
   normalization, model edges and optimizer ownership are complete.
3. Add reusable LayerNorm + ordinary-MLP + fused/separate-QKV block families
   for Pythia/GPT-NeoX, BLOOM, CodeGen, GPT-Neo, OPT, XGLM, StableLM and
   GPT-2/Conv1D semantics.  Absolute/local-position and pre/post/parallel-norm
   variants remain explicit semantic capabilities.
4. Run evolving public correctness, finiteness, resume/export and matched
   synchronized full-step performance for every fitting checkpoint.

The `hybrid_native_owner_graph` label remains deliberately non-accepted.  It
may be promoted to a new full-stack executor only after an ownership audit
proves that no generic safe Transformer/autograd path remains.
