"""Audit captured probability pages and V-LoRA hidden-state handoff on silicon.

First-step diagnostic only: compares with an uninstrumented reference audit.
It neither accepts evolving training nor changes the native execution path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch

from blackhole_training.compare_resident_forward_layers import tiled_pages, decode_matrix
from blackhole_training.diagnose_native_attention_backward_contract import compare


def tensor_hash(value):
    return hashlib.sha256(value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("forward", "probe", "reference", "candidate", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--segment", type=int, required=True)
    parser.add_argument("--kv-heads", type=int, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--adapter-checkpoint", type=Path)
    parser.add_argument("--epsilon", type=float, default=1e-6)
    parser.add_argument("--native-rank-probe", action="store_true")
    args = parser.parse_args()
    forward = torch.load(args.forward, weights_only=False, map_location="cpu")
    probe = torch.load(args.probe, weights_only=False, map_location="cpu")
    segment = forward["segments"][args.segment]
    layer = segment["layers"] - 1
    global_layer = sum(s["layers"] for s in forward["segments"][:args.segment]) + layer
    arena = segment["arenas"][layer % 2]
    base = (layer // 2) * segment["layer_allocated_pages"]
    layout = segment["layout"]["attention"]
    probability = probe["probability"]
    _, heads, rows, _ = probability.shape
    hidden = decode_matrix(tiled_pages(arena),
        offset=base + layout["v_rank_hidden"]["page_offset"], rows=rows, columns=args.rank)
    import torch_xla
    from tt_finetune.runtime.custom_call_identity import install_native_semantic_identity
    from tt_finetune.kernels.tt_lang_raw_fp32_checkpoint import build_raw_fp32_checkpoint_unpack
    install_native_semantic_identity()
    device = torch_xla.device()
    unpack = build_raw_fp32_checkpoint_unpack(rows=heads * rows, columns=rows,
        arena_rows=arena.shape[0], arena_columns=arena.shape[1],
        page_offset=base + layout["probability_fp32"]["page_offset"])
    ad, hd, dvd = torch_xla._XLAC._xla_tensors_from_aten(
        [arena, hidden, probe["reference_dv_bf16"]], [str(device)] * 3)
    recovered = unpack(ad, torch.zeros((heads * rows, rows), dtype=torch.float32, device=device))
    group = heads // args.kv_heads
    dim = dvd.shape[-1]
    reduced = dvd.reshape(1, args.kv_heads, group, rows, dim).sum(2)
    dy = reduced.transpose(1, 2).reshape(rows, args.kv_heads * dim)
    # Preserve the reference matmul orientation; algebraic transposition can
    # change the hardware accumulation schedule and is not an exact oracle.
    db = (hd.transpose(0, 1) @ (dy * args.scale)).transpose(0, 1)
    torch_xla.sync(wait=True)
    recovered_host, db_host = recovered.cpu().reshape_as(probability), db.cpu()
    name = f"base_model.model.model.layers.{global_layer}.self_attn.v_proj.lora_B.default.weight"
    hashes = {}
    for label, path, key in (("reference", args.reference, "safe_evolving_audit"),
                             ("candidate", args.candidate, "resident_evolving_audit")):
        audit = json.loads(path.read_text())[key][0]
        if audit["step"] != 1:
            raise ValueError("This zero-B operand capture is only valid for step one")
        normalized = {k.removeprefix("_orig_mod."): v for k, v in audit["raw_gradients"].items()}
        hashes[label] = normalized[name]
    digest = tensor_hash(db_host)
    report = {"diagnostic_only": True, "layer": global_layer,
              "checkpoint_probability": compare(recovered_host, probability),
              "v_lora_b": {"computed_hash": digest, **hashes,
                           "reference_exact": digest == hashes["reference"],
                           "candidate_exact": digest == hashes["candidate"]}}
    extra = {}
    if args.weights or args.adapter_checkpoint:
        if not (args.weights and args.adapter_checkpoint) or layer == 0:
            parser.error("norm replay requires weights, adapter checkpoint and a preceding local layer")
        from safetensors import safe_open
        from tt_finetune.kernels.tt_lang_rmsnorm_forward import build_tt_lang_rmsnorm_forward
        previous = layer - 1
        width = forward["checkpoint_hidden"].shape[-1]
        x = decode_matrix(tiled_pages(segment["arenas"][previous % 2]),
            offset=(previous // 2) * segment["layer_allocated_pages"] + segment["layout"]["layer_output"]["page_offset"],
            rows=rows, columns=width)
        with safe_open(args.weights, framework="pt", device="cpu") as weights:
            gamma = weights.get_tensor(f"model.layers.{global_layer}.input_layernorm.weight").to(torch.bfloat16)
        state = torch.load(args.adapter_checkpoint, weights_only=False, map_location="cpu")["model_state_dict"]
        a_name = name.replace("lora_B", "lora_A")
        state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
        # A has zero gradient and remains unchanged at this first zero-B step;
        # assert identical safe/candidate parameter hashes before using it.
        for path, key in ((args.reference, "safe_evolving_audit"), (args.candidate, "resident_evolving_audit")):
            audit = json.loads(path.read_text())[key][0]
            parameter_hashes = {k.removeprefix("_orig_mod."): v for k, v in audit["parameters"].items()}
            if parameter_hashes[a_name] != tensor_hash(state[a_name]):
                raise ValueError("A checkpoint does not match both audited states")
        xd, gd, aa = torch_xla._XLAC._xla_tensors_from_aten([x, gamma.reshape(1, -1), state[a_name]], [str(device)] * 3)
        rms = build_tt_lang_rmsnorm_forward(sequence_length=rows, hidden_size=width,
                                            epsilon=args.epsilon, stage="ttnn_fused_final")
        normalized = rms(xd, gd, torch.zeros((32, 32), dtype=torch.bfloat16, device=device),
                         torch.zeros((32, 32), dtype=torch.float32, device=device), torch.zeros_like(xd))
        replay_hidden = normalized @ aa.transpose(0, 1)
        replay_db = (replay_hidden.transpose(0, 1) @ (dy * args.scale)).transpose(0, 1)
        # The reference compiler groups the shared-input Q/V/K rank matmuls.
        # Probe that wider physical matmul separately from isolated V.
        grouped_a = torch.cat([state[a_name.replace("v_proj", member)].transpose(0, 1)
                               for member in ("q_proj", "v_proj", "k_proj")], dim=1).to(device)
        grouped_hidden = (normalized @ grouped_a)[:, args.rank:2 * args.rank]
        grouped_db = (grouped_hidden.transpose(0, 1) @ (dy * args.scale)).transpose(0, 1)
        torch_xla.sync(wait=True)
        replay_h_host, replay_db_host = replay_hidden.cpu(), replay_db.cpu()
        report["v_rank_hidden_replay"] = compare(hidden, replay_h_host)
        report["v_db_replay"] = {"hash": tensor_hash(replay_db_host),
                                 "reference_exact": tensor_hash(replay_db_host) == hashes["reference"]}
        report["v_grouped_hidden"] = compare(hidden, grouped_hidden.cpu())
        report["v_grouped_db"] = {"hash": tensor_hash(grouped_db.cpu()),
                                  "reference_exact": tensor_hash(grouped_db.cpu()) == hashes["reference"]}
        extra = {"replay_hidden": replay_h_host, "replay_db": replay_db_host,
                 "grouped_hidden": grouped_hidden.cpu(), "input": x}
        if args.native_rank_probe:
            from tt_finetune.kernels.tt_lang_frozen_linear_lora import build_tt_lang_frozen_linear_lora_forward_prototype
            report["native_rank_reduction"] = {}
            output_width = args.kv_heads * dim
            for phase, init in ((2, 0), (1, 0), (1, 4)):
                owner = build_tt_lang_frozen_linear_lora_forward_prototype(
                    scale=args.scale, tokens=rows, input_features=width,
                    output_features=output_width, physical_rank=args.rank,
                    n_tiles_per_block=1, lora_k_tiles_per_phase=phase,
                    exact_reduction=True, lora_init_schedule=init)
                zero = lambda *shape: torch.zeros(shape, dtype=torch.bfloat16, device=device)
                result = owner(normalized, zero(output_width, width), aa,
                               zero(output_width, args.rank), zero(rows, output_width + args.rank))
                torch_xla.sync(wait=True)
                native_hidden = result.cpu()[:, output_width:].contiguous()
                report["native_rank_reduction"][f"phase{phase}_init{init}"] = compare(
                    native_hidden, grouped_hidden.cpu())
    torch.save({"report": report, "checkpoint_probability": recovered_host,
                "v_rank_hidden": hidden, "v_lora_b": db_host, **extra}, args.output)
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["checkpoint_probability"]["exact"] and report["v_lora_b"]["reference_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
