"""Original guarded causal correction, using the Layerwise row owner."""

from dataclasses import dataclass
from functools import lru_cache

from ..tt_lang_program_composition import _rebase_tensor_accessor_cta_offsets
from .correction_peer_cache import plan_cache, reader_prefix
from .execution import TransportRowCorrection
from .peer_L1_explicit_source_3391 import program as peer_collective


# Charge a complete interleaved tile across every bank, with a second bank
# allowance for the existing layout/allocator ownership policy.
DIRECTORY_RESERVE_BYTES = 65536
_DIRECTORY = dict(source_operand=0, memory="clone", layout="tile", shape=[32, 32],
                  data_format="Float32", initialization="empty")

_ROW_BOUND = '''
bool bounded_correction_row(uint32_t gradient, uint32_t maximum, uint32_t inverse, uint32_t depth) {
    const auto* dy=reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(gradient);
    const auto* mx=reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(maximum);
    const auto* iv=reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(inverse);
    for (uint32_t i=0;i<depth*1024u;++i)
        if ((dy[i]&0x7fffffffu)>0x47800000u) return false;
    for (uint32_t row=0;row<32u;++row) {
        const uint32_t at=(row/16u)*512u+(row%16u)*16u;
        if ((mx[at]&0x7fffffffu)>0x47800000u || iv[at]>0x47800000u) return false;
    }
    return true;
}
'''

_COMPUTE_GUARD = '''
bool bounded_correction_carry() {
    cb_wait_front(sum_cb,1);
    const auto* words=reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_tile_address(sum_cb,0));
    bool allowed=true;
    for (uint32_t row=0;row<32u;++row) {
        const uint32_t at=(row/16u)*512u+(row%16u)*16u;
        const uint32_t magnitude=words[at]&0x7fffffffu;
        allowed=allowed&&(magnitude>=0x0d800000u)&&(magnitude<=0x71800000u);
    }
    return allowed;
}

void publish_correction_control(uint32_t output, float value) {
    compute_kernel_hw_startup(18,output);fill_tile_init();tile_regs_acquire();fill_tile(0,value);
    tile_regs_commit();cb_reserve_back(output,1);tile_regs_wait();
    pack_reconfig_data_format(output);pack_tile(0,output);
    tile_regs_release();cb_push_back(output,1);
}
'''


def _replace(source, original, replacement):
    if source.count(original) != 1:
        raise ValueError(f"Original row-correction dependency changed: {original}")
    return source.replace(original, replacement, 1)


def _reader_source(source, geometry, cb_count):
    topology = peer_collective()["kernels"][0]["cpp_source"]
    collective = topology[topology.index("constexpr uint32_t kWorkers"):
                          topology.index("void kernel_main()")]
    value_pages = geometry.batch_size * geometry.heads * (geometry.tokens // 32) * (geometry.dimension // 32)
    main = "void kernel_main() {"
    source = _replace(source, main, collective + _ROW_BOUND + main)
    setup = f'''
    CircularBuffer eligible(32),reply(33),directory_scratch(34);
    directory_scratch.reserve_back(1);
    const uint32_t scratch=directory_scratch.get_write_ptr();
    volatile tt_l1_ptr uint32_t* words=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    bool values_bounded=true;
    for (uint32_t page=attention_output_tile_worker;page<{value_pages}u;page+=kWorkers) {{
        noc.async_read(value,CoreLocalMem<uint32_t>(scratch),4096,{{.page_id=page}},{{}});
        noc.async_read_barrier();
        for (uint32_t word=0;word<1024u;++word)
            if ((words[word]&0x7fffffffu)>0x47800000u) {{values_bounded=false;break;}}
        if (!values_bounded) break;
    }}
    const auto directory=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::
        get_tensor_accessor_args_cta_offset<7,{cb_count}>(),6>(),get_common_arg_val<uint32_t>(6),4096);
    words[0]=values_bounded?0x3f800000u:0u;
    words[1]=0u;words[2]=0u;words[3]=0u;
    noc.async_write(CoreLocalMem<uint32_t>(scratch),directory,16,{{}},
        {{.page_id=0,.offset_bytes=attention_output_tile_worker*16u}});
    noc.async_write_barrier();arrive_wait(0,1);
    noc.async_read(directory,CoreLocalMem<uint32_t>(scratch),4096,{{.page_id=0}},{{}});
    noc.async_read_barrier();
    for (uint32_t lane=0;lane<kWorkers;++lane)
        values_bounded=values_bounded&&(words[lane*4u]==0x3f800000u);
    arrive_wait(2,3);
'''
    marker = "    CircularBuffer q(0),k(1),dy(2),v(14),maximum((st%2)?6:7),inverse(11),correction(25);"
    source = _replace(source, marker, setup + marker)
    loop = f"            for (uint32_t inner=0;inner<{geometry.tokens // 32}u;++inner) {{"
    source = _replace(source, loop, '''            // Keep the original final accumulator CB parity.
            const uint32_t first_future=outer+1u;
            const uint32_t suffix=first_future+((st-first_future)&1u);
            bool row_bounded=false;
''' + loop + '''
                if (inner==suffix && st-inner>=2u) {
                    eligible.reserve_back(1);
                    auto* flag=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(eligible.get_write_ptr());
                    flag[0]=(values_bounded&&row_bounded)?0x3f800000u:0u;
                    eligible.push_back(1);reply.wait_front(1);
                    const bool omit=(*reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(reply.get_read_ptr())==0x3f800000u);
                    reply.pop_front(1);
                    if (omit) break;
                }
''')
    return _replace(source,
        "                noc.async_read_barrier();maximum.push_back(1);inverse.push_back(1);",
        "                noc.async_read_barrier();\n"
        "                if (inner==0u && st-suffix>=2u)\n"
        "                    row_bounded=bounded_correction_row(dyaddr,maddr,iaddr,dt);\n"
        "                maximum.push_back(1);inverse.push_back(1);")


def _compute_source(source, geometry):
    main = "void kernel_main() {"
    source = _replace(source, main, _COMPUTE_GUARD + main)
    loop = f"            for (uint32_t inner=0;inner<{geometry.tokens // 32}u;++inner) {{"
    source = _replace(source, loop, '''            const uint32_t first_future=outer+1u;
            const uint32_t suffix=first_future+((st-first_future)&1u);
            bool neutral_tail=false;
''' + loop + '''
                if (inner==suffix && st-inner>=2u) {
                    cb_wait_front(32,1);
                    const auto* flag=reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_tile_address(32,0));
                    const bool admissible=*flag==0x3f800000u;
                    const bool stable_carry=bounded_correction_carry();
                    cb_pop_front(32,1);
                    neutral_tail=admissible&&stable_carry;
                    publish_correction_control(33,neutral_tail?1.f:0.f);
                }
''')
    active = '''                if (inner > outer + 0u) {publish_fully_masked_score();}
                else {score_tile();}
                exponential_tile();backward_probability();probability_gradient();
#if 0 == 0
                row_product();'''
    # Feed two positive-zero tiles through the original reduction call sites.
    # Every active pair keeps its original operations, including dP PACK.
    source = _replace(source, active, '''
                if (neutral_tail) {
                    publish_correction_control(26,0.f);
                } else {
''' + active.replace("#if 0 == 0\n", "") + '''
                }
#if 0 == 0''')
    return _replace(source, "                if (inner+1==st) publish_correction();",
        "                if (inner+1==st || (neutral_tail && inner==suffix+1u)) publish_correction();\n"
        "                if (neutral_tail) {if (inner==suffix+1u) break;continue;}")


@dataclass(frozen=True)
class GuardedRowCorrection(TransportRowCorrection):
    kv_heads: int = 0
    internal_program_tensors = (_DIRECTORY,)

    def program(self):
        program = super().program()
        g = self.geometry
        if (not g.causal or g.window is not None or g.mask_fill != float("-inf")
                or g.query_start != 0 or self.phase != "row_correction"
                or program["core_range"] != {"start": [0, 0], "end": [10, 9]}
                or g.dimension > 128 or program["num_tensors"] != 7):
            raise ValueError("Guarded correction needs its original typed causal row and worker map")
        buffers = program["cb_configs"]
        if {row["buffer_index"] for row in buffers} != set(range(32)):
            raise ValueError("Guarded correction needs independent control pages")
        buffers.extend(dict(buffer_index=index, data_format="Float32", page_size=4096,
                            total_size=4096, num_tiles=1, block_count=1) for index in (32, 33, 34))
        cache = plan_cache(g, self.kv_heads, sum(entry["total_size"] for entry in buffers))
        if cache is not None:
            buffers.extend(dict(buffer_index=index, data_format="Float32", page_size=4096,
                                total_size=4096 * cache.slots_per_worker,
                                num_tiles=cache.slots_per_worker, block_count=1) for index in (35, 36))
        if sum(entry["total_size"] for entry in buffers) + 131072 > 1395968:
            raise ValueError("Guarded correction exceeds the existing Blackhole L1 guard")
        reader, compute, writer = program["kernels"]
        if reader["tensor_indices"] != list(range(6)) or writer["tensor_indices"] != [6]:
            raise ValueError("Guarded correction's public tensor bindings changed")
        if _rebase_tensor_accessor_cta_offsets(program["kernels"], old_offset=32, new_offset=len(buffers)) != 10:
            raise ValueError("Guarded correction's circular buffer argument table changed")
        reader["cpp_source"] = _reader_source(reader["cpp_source"], g, len(buffers))
        if cache is not None:
            reader["cpp_source"] = reader_prefix(reader["cpp_source"], g, self.kv_heads,
                                                  cache, len(buffers), _replace)
        reader["tensor_indices"].append(7)
        compute["cpp_source"] = _compute_source(compute["cpp_source"], g)
        compute["kernel_config"]["unpack_to_dest_modes"].extend(["Default"] * (len(buffers) - 32))
        program.update(format_version=2, num_tensors=8, num_pipe_sync_semaphores=4,
                       semaphores=[dict(id=index, core_type="worker", core_range=program["core_range"],
                                        initial_value=0) for index in range(4)])
        for kernel in program["kernels"]:
            kernel["core_range"] = program["core_range"]
        return program


@lru_cache(maxsize=4)
def qualify_row_correction(geometry, kv_heads=0):
    plan = GuardedRowCorrection(geometry, "row_correction", kv_heads=kv_heads)
    plan.program()
    return plan
