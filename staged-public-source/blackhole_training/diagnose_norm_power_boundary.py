"""Isolate BF16 unary-power output from the norm reduction on silicon."""
import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
import torch_xla
import ttl
from tt_torch.tt_lang import tt_lang_operation
from blackhole_training.qualify_saved_rank_backward import compare
from tt_finetune.runtime.custom_call_identity import install_native_semantic_identity
from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--bf16-dst',action='store_true')
    args = parser.parse_args()
    if args.cache:
        import torch_xla.runtime as xr
        if args.cache.exists():
            parser.error('diagnostic cache must be fresh')
        xr.initialize_cache(str(args.cache.resolve()))
    install_native_semantic_identity()
    torch.set_num_threads(2)
    torch_xla.set_custom_compile_options(dict(optimization_level=1,math_fidelity='hifi4',fp32_dest_acc_en=True))
    device = torch_xla.device()
    # Exhaust all positive finite BF16 inputs, plus zero padding to 32 tiles.
    host = torch.arange(32768,dtype=torch.int16).view(torch.bfloat16).reshape(-1,32)
    host[~host.isfinite()] = 0
    value = host.to(device)
    destination = torch.full_like(host,.375).to(device)

    @ttl.operation(grid='full',fp32_dest_acc_en=not args.bf16_dst)
    def program(source_tensor,output_tensor):
        source = ttl.make_dataflow_buffer_like(source_tensor,shape=(1,1),block_count=2)
        output = ttl.make_dataflow_buffer_like(output_tensor,shape=(1,1),block_count=2)
        @ttl.datamovement()
        def read():
            x,y = ttl.node(dims=2)
            node = y*8+x
            if node < 32:
                with source.reserve() as tile:
                    tx = ttl.copy(source_tensor[node:node+1,0:1],tile)
                    tx.wait()
        @ttl.compute()
        def compute():
            x,y = ttl.node(dims=2)
            node = y*8+x
            if node < 32:
                with source.wait() as tile:
                    with output.reserve() as target:
                        target.store(tile*tile)
        @ttl.datamovement()
        def write():
            x,y = ttl.node(dims=2)
            node = y*8+x
            if node < 32:
                with output.wait() as tile:
                    tx = ttl.copy(tile,output_tensor[node:node+1,0:1])
                    tx.wait()

    template = Path('tt_finetune/kernels/cpp/grouped_gradient_l2_norm_compute.cpp').read_text()
    headers = template.split('void kernel_main()')[0].replace('@SCALAR_POWER_CONTRACT@','1').replace('@BF16_ROUNDING_CONTRACT@','0')
    compute_source = headers + '''void kernel_main() {
        const uint32_t node = get_absolute_logical_y()*8+get_absolute_logical_x();
        if (node >= 32) return;
        constexpr uint32_t src = get_compile_time_arg_val(0);
        constexpr uint32_t out = get_compile_time_arg_val(1);
        compute_kernel_hw_startup(src,src,out);
        CircularBuffer input(src), output(out);
        input.wait_front(1); output.reserve_back(1);
        tile_regs_acquire();
        copy_tile_to_dst_init_short_with_dt(src,src); copy_tile(src,0,0);
        abs_tile_init(); abs_tile(0);
        reference_bf16_square_tile(0);
        tile_regs_commit(); input.pop_front(1); tile_regs_wait();
        pack_tile<true>(0,out,0); tile_regs_release(); output.push_back(1);
    }
    '''
    identity = f'norm-power-boundary-v4-bf16dst{int(args.bf16_dst)}'
    @tt_lang_operation(operation_id=f'tt_finetune.diagnostic.{identity}',
        arg_roles=('in','out'),version_tag=identity)
    def operation(source,output):
        _clear_ttl_compile_wrapper_cache(program)
        result = program(source,output)
        found = 0
        for name,cell in zip(program.__code__.co_freevars,program.__closure__ or ()):
            if name == 'cache':
                for compiled in cell.cell_contents.values():
                    for path,role in compiled.kernel_paths:
                        if role == 'compute':
                            Path(path).write_text(compute_source)
                            found += 1
        if found != 1:
            raise RuntimeError('unrecognized unary diagnostic kernel layout')
        return result
    native = operation(value,destination)
    reference = value.abs().pow(2)
    multiply = value*value
    torch_xla.sync(wait=True)
    native,reference = native.cpu(),reference.cpu()
    multiply = multiply.cpu()
    mask = native != reference
    normal = (host >= .125) & (host <= 8)
    cpu_square = host.float().square()
    truncated = (cpu_square.view(torch.int32)&-65536).view(torch.float32).to(torch.bfloat16)
    report = dict(comparison=compare(native,reference),
        bit_exact=torch.equal(native.view(torch.int16),reference.view(torch.int16)),
        reference_vs_truncated_square=compare(reference[normal],truncated[normal]),
        normal_comparison=compare(native[normal],reference[normal]),
        native_vs_multiply=compare(native[normal],multiply[normal]),
        reference_vs_multiply=compare(reference[normal],multiply[normal]),
        normal_mismatches=[dict(input=float(x),native=float(n),reference=float(r),multiply=float(m))
                    for x,n,r,m in zip(host[mask & normal][:32],native[mask & normal][:32],
                                       reference[mask & normal][:32],multiply[mask & normal][:32])],
        mismatches=[dict(input=float(x),native=float(n),reference=float(r))
                    for x,n,r in zip(host[mask][:32],native[mask][:32],reference[mask][:32])])
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
