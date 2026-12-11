"""Apply the original exact causal dQ suffix to a bounded Layerwise owner."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from ..tt_lang_program_composition import _rebase_tensor_accessor_cta_offsets
from ..tt_lang_two_axis_output_schedule import block_end
from .column_packet_DQ_4900 import ColumnPacketDQ, once
from .guarded_row_correction import _DIRECTORY
from .peer_L1_explicit_source_3391 import program as peer_collective


_CHECKS = r"""
bool dq_bounded_words(uint32_t address, uint32_t count) {
    const auto* words=reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(address);
    for (uint32_t i=0;i<count;++i)
        if ((words[i]&0x7fffffffu)>0x47800000u) return false;
    return true;
}

bool dq_bounded_statistics(uint32_t mx,uint32_t iv,uint32_t correction,uint32_t lanes) {
    const auto* maximum=reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(mx);
    const auto* inverse=reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(iv);
    const auto* c=reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(correction);
    for (uint32_t lane=0;lane<lanes;++lane) {
        for (uint32_t row=0;row<32u;++row) {
            const uint32_t at=lane*1024u+(row/16u)*512u+(row%16u)*16u;
            if ((maximum[at]&0x7fffffffu)>0x47800000u
                || inverse[at]>0x47800000u || (c[at]&0x7fffffffu)>0x47800000u) return false;
        }
    }
    return true;
}
"""


def _reader(source, geometry, packet_rows, count):
    # Unlike the original full-cache variant, use the existing distributed
    # scan and private directory. This leaves the L1 footprint linear in one row.
    topology = peer_collective()["kernels"][0]["cpp_source"]
    collective = topology[topology.index("constexpr uint32_t kWorkers"):
                          topology.index("void kernel_main()")]
    main = "void kernel_main() {"
    source = once(source, main, collective + _CHECKS + main)
    pages = geometry.batch_size * geometry.heads * (geometry.tokens // 32) * (geometry.dimension // 32)
    setup = f"""
    CircularBuffer eligible(32),reply(33),directory_scratch(34);
    directory_scratch.reserve_back(1);
    const uint32_t scratch=directory_scratch.get_write_ptr();
    auto* flags=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    bool kv_bounded=true;
    for (uint32_t page=attention_output_tile_worker;page<{pages}u;page+=kWorkers) {{
        noc.async_read(key,CoreLocalMem<uint32_t>(scratch),4096,{{.page_id=page}},{{}});
        noc.async_read_barrier();
        if (!dq_bounded_words(scratch,1024u)) {{kv_bounded=false;break;}}
        noc.async_read(value,CoreLocalMem<uint32_t>(scratch),4096,{{.page_id=page}},{{}});
        noc.async_read_barrier();
        if (!dq_bounded_words(scratch,1024u)) {{kv_bounded=false;break;}}
    }}
    const auto directory=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::
        get_tensor_accessor_args_cta_offset<8,{count}>(),7>(),get_common_arg_val<uint32_t>(7),4096);
    flags[0]=kv_bounded?0x3f800000u:0u;flags[1]=0u;flags[2]=0u;flags[3]=0u;
    noc.async_write(CoreLocalMem<uint32_t>(scratch),directory,16,{{}},
        {{.page_id=0,.offset_bytes=attention_output_tile_worker*16u}});
    noc.async_write_barrier();arrive_wait(0,1);
    noc.async_read(directory,CoreLocalMem<uint32_t>(scratch),4096,{{.page_id=0}},{{}});
    noc.async_read_barrier();
    for (uint32_t lane=0;lane<kWorkers;++lane)
        kv_bounded=kv_bounded&&(flags[lane*4u]==0x3f800000u);
    arrive_wait(2,3);
"""
    source = once(source, "    uint32_t mask_kind[", setup + "    uint32_t mask_kind[")
    loop = f"        for(uint32_t inner=0;inner<{geometry.tokens // 32}u;++inner){{"
    source = once(source, loop, f"""
        const uint32_t suffix=qbase+{packet_rows}u;
        bool job_bounded=false;
{loop}
            if (inner==suffix && st-suffix>=2u) {{
                eligible.reserve_back(1);
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(eligible.get_write_ptr())=
                    job_bounded?0x3f800000u:0u;
                eligible.push_back(1);
                reply.wait_front(1);
                const bool omit=*reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(reply.get_read_ptr())==0x3f800000u;
                reply.pop_front(1);
                if (omit) break;
            }}""")
    # Sample only the initialized words before publishing their FIFO. QK is
    # discarded by the original Boolean where for this fully future suffix.
    old = "            noc.async_read_barrier();maximum.push_back("
    return once(source, old, f"""            noc.async_read_barrier();
            if (inner==0u && st-suffix>=2u)
                job_bounded=kv_bounded&&dq_bounded_words(dyaddr,{packet_rows}u*dt*1024u)
                    &&dq_bounded_statistics(mxaddr,ivaddr,caddr,{packet_rows}u);
            maximum.push_back(""")


def _compute(source, geometry, packet_rows):
    end = geometry.tokens // 32
    at = source.index("void column_gradient_mma(")
    begin = source.rfind("template <", 0, at)
    original = source[begin:block_end(source, source.index("{", at))]
    neutral = once(original, "void column_gradient_mma(", "void neutral_carry_publication(")
    neutral = once(neutral, "    matmul_block(lhs,rhs,left_tile,right_tile,0,0,dt,1,phase_tiles);",
                   "    // The guarded neutral update preserves the original reload and terminal PACK.")
    control = f"""
bool dq_normal_carry() {{
    cb_wait_front(16,{packet_rows}u*dt);cb_wait_front(17,{packet_rows}u*dt);
    bool allowed=true;
    for (uint32_t tile=0;tile<{packet_rows}u*dt;++tile) {{
        const auto* words=reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_tile_address(16,tile));
        for (uint32_t i=0;i<1024u;++i) {{
            const uint32_t magnitude=words[i]&0x7fffffffu;
            allowed=allowed&&(magnitude>=0x0d800000u)&&(magnitude<=0x71800000u);
        }}
    }}
    return allowed;
}}

void dq_publish_suffix_decision(bool omit) {{
    compute_kernel_hw_startup(16,33);fill_tile_init();tile_regs_acquire();fill_tile(0,omit?1.f:0.f);
    tile_regs_commit();cb_reserve_back(33,1);tile_regs_wait();
    pack_reconfig_data_format(33);pack_tile(0,33);tile_regs_release();cb_push_back(33,1);
}}
"""
    source = once(source, "void kernel_main() {", neutral + "\n" + control + "void kernel_main() {")
    loop = f"        for(uint32_t inner=0;inner<{end}u;++inner){{"
    # Every interior neutral cycle retires a whole-capacity partial FIFO.
    # Preserve the original reload and terminal FP32 output, including order.
    return once(source, loop, loop + f"""
            if (inner==causal_qbase+{packet_rows}u && {end}u-inner>=2u) {{
                cb_wait_front(32,1);
                const auto* flag=reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_tile_address(32,0));
                const bool inputs_bounded=*flag==0x3f800000u;
                cb_pop_front(32,1);
                const bool omit=inputs_bounded&&dq_normal_carry();
                dq_publish_suffix_decision(omit);
                if (omit) {{
                    for(uint32_t lane=0;lane<{packet_rows}u;++lane)
                        neutral_carry_publication<27,22,16,17,19,1u,false>(0,0,{end-1}u);
                    break;
                }}
            }}""")


@dataclass(frozen=True)
class GuardedColumnDQ(ColumnPacketDQ):
    internal_program_tensors = (_DIRECTORY,)

    def program(self):
        program = super().program()
        g = self.geometry
        packet_rows = self.rows_per_packet
        if (not g.causal or g.window is not None or g.mask_fill != float("-inf")
                or g.tokens % (32 * packet_rows) or not 0 < g.score_scale <= 65536
                or program["num_tensors"] != 8 or program["num_pipe_sync_semaphores"]
                or program["core_range"] != {"start": [0, 0], "end": [10, 9]}):
            raise ValueError("Guarded dQ requires the original full-packet causal layout and verified grid")
        buffers = program["cb_configs"]
        if {cb["buffer_index"] for cb in buffers} != set(range(32)):
            raise ValueError("Guarded dQ requires independent control buffers")
        for index in (16, 17, 19):
            cb, = (entry for entry in buffers if entry["buffer_index"] == index)
            if (cb["page_size"] != 4096 or cb["data_format"] != "Float32"
                    or cb["total_size"] != packet_rows * (g.dimension // 32) * 4096):
                raise ValueError("Guarded dQ requires full-capacity original FP32 carry and output cycles")
        buffers.extend(dict(buffer_index=i, data_format="Float32", page_size=4096,
                            total_size=4096, num_tiles=1, block_count=1) for i in (32, 33, 34))
        if sum(cb["total_size"] for cb in buffers) + 2*131072 > 1395968:
            raise ValueError("Guarded dQ exceeds the Blackhole L1 reserve")
        reader, compute, writer = program["kernels"]
        if reader["tensor_indices"] != list(range(7)) or writer["tensor_indices"] != [7]:
            raise ValueError("Guarded dQ's public tensor bindings changed")
        if _rebase_tensor_accessor_cta_offsets(program["kernels"], old_offset=32, new_offset=len(buffers)) != 8:
            raise ValueError("Guarded dQ's circular buffer argument table changed")
        reader["tensor_indices"].append(8)
        reader["cpp_source"] = _reader(reader["cpp_source"], g, packet_rows, len(buffers))
        compute["cpp_source"] = _compute(compute["cpp_source"], g, packet_rows)
        compute["kernel_config"]["unpack_to_dest_modes"].extend(["Default"] * 3)
        program.update(format_version=2, num_tensors=9, num_pipe_sync_semaphores=4,
                       semaphores=[dict(id=i, core_type="worker", core_range=program["core_range"],
                                        initial_value=0) for i in range(4)])
        for kernel in program["kernels"]:
            kernel["core_range"] = program["core_range"]
        return program

    def identity(self):
        return sha256((super().identity()+sha256(Path(__file__).read_bytes()).hexdigest()).encode()).hexdigest()


@lru_cache(maxsize=4)
def qualify_guarded_dq(geometry):
    plan = GuardedColumnDQ(geometry, "dq")
    plan.program()
    return plan
