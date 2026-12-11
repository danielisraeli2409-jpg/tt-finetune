"""Experimental omission of guarded, positive-zero KV prefix transitions.

The original guard, reader and active-epoch arithmetic stay literal.  A
guard-approved leading epoch only applies zero fill, positive scalar multiply
and positive-zero additions to a positive-zero accumulator.  Initialize that
same state directly in the original absolute-epoch parity bank.  This removes
identity operations, not an active reduction or the first nonzero partial's
positive-zero Add.  Device signed-word evidence is still required.
"""
import copy, hashlib, json, re
from pathlib import Path
from .guarded_causal_KV_prefix_4799 import GuardedCausalKVPrefix, program as previous
from .resident_query_epoch_kv_3275 import once
from tt_finetune.kernels.tt_lang_two_axis_output_schedule import block_end

SOURCE = Path(__file__).resolve()


def program(plan):
    old, proof = previous(plan)
    p = copy.deepcopy(old)
    g = plan.geometry
    nt, dt = g.query_tokens // 32, g.dimension // 32
    blocks = (g.tokens // 32 + 1) // 2
    pages = 2 * dt
    # All removed cycles traverse complete circular-buffer capacities.  Do not
    # assume an empty FIFO resets its physical read/write pointers.
    for index in (19, 26, 32, 33, 34, 35):
        cb, = [c for c in p['cb_configs'] if c['buffer_index'] == index]
        assert cb['data_format'] == 'Float32'
        assert cb['page_size'] == 4096 and cb['total_size'] == pages * 4096
    source = p['kernels'][1]['cpp_source']
    start = source.index('void resident_kv_initial_state()')
    stop = block_end(source, source.index('{', start))
    original_init = source[start:stop]
    odd_init = re.sub(r'(?<![0-9A-Za-z_])(32|34)(?![0-9A-Za-z_])',
                      lambda m: str(int(m[1]) + 1), original_init)
    odd_init = once(odd_init, 'void resident_kv_initial_state()',
                    'void resident_kv_initial_odd_state()')
    source = source[:stop] + '\n' + odd_init + source[stop:]
    marker = ('        resident_kv_initial_state();\n'
              f'        for(uint32_t query_epoch=0;query_epoch<{plan.epochs}u;++query_epoch){{')
    replacement = f'''        const uint32_t first_active_epoch=guard_allowed?
            ((attention_output_job%{blocks}u)*2u)/{nt}u:0u;
        if(first_active_epoch&1u)resident_kv_initial_odd_state();
        else resident_kv_initial_state();
        for(uint32_t query_epoch=first_active_epoch;query_epoch<{plan.epochs}u;++query_epoch){{'''
    source = once(source, marker, replacement)
    p['kernels'][1]['cpp_source'] = source
    assert p['cb_configs'] == old['cb_configs']
    assert p['kernels'][0] == old['kernels'][0]
    assert p['kernels'][2] == old['kernels'][2]
    return p, dict(proof,
        contract='GUARDED_CAUSAL_KV_POSITIVE_ZERO_PREFIX_IDENTITY_ELISION_V1',
        original_positive_zero_initialization_and_every_epoch_scale_FP32_PACK_Add_and_banks_retained=False,
        omitted_operations='ONLY_GUARD_APPROVED_LEADING_ZERO_FILL_SCALE_PACK_ADD_TRANSITIONS',
        active_epoch_arithmetic_and_absolute_order_unchanged=True,
        original_first_active_positive_zero_Add_preserved=True,
        original_final_bank_and_original_absolute_epoch_parity_preserved=True,
        removed_circular_buffer_cycles_are_integral_full_capacities=True,
        no_empty_FIFO_reset_or_rebase_assumption=True,
        reader_writer_guard_semaphores_CB_layout_and_ports_unchanged=True,
        additional_L1_or_DRAM_bytes=0,
        component_and_full_step_acceptance=False)


class CollapsedCausalKVPrefix(GuardedCausalKVPrefix):
    def program(self):
        return program(self)[0]

    def identity(self):
        rendered = json.dumps(self.program(), sort_keys=True, separators=(',', ':'))
        return hashlib.sha256((super().identity() + hashlib.sha256(SOURCE.read_bytes()).hexdigest()
                               + rendered).encode()).hexdigest()
