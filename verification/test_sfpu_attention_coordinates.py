import pytest

from native_engine.attention_rng_row_indices import whole_head_tile_coordinates


def _coordinate_fixture(batch, heads, tokens, phase):
    suffix = tokens**2
    tiles = tokens // 32
    groups = batch * heads
    counter = (
        f"        const uint64_t row=uint64_t(head)*{tokens}ull+qi*32+r;\n"
        f"        const uint64_t flat=row*{tokens}ull+ki*32+c;\n"
        f"        const uint64_t prefix=flat/({heads}ull*{suffix}ull);\n"
        f"        const uint64_t coordinate=(flat/{suffix}ull)%{heads}ull;\n"
        f"        const uint64_t counter=base+prefix*({heads}ull/2*{suffix}ull)"
        f"+(coordinate/2)*{suffix}ull+flat%{suffix}ull;\n"
    )
    call = "                prepare_dropout(dropout_mask,rng_k0,rng_k1,rng_base,group,qi,ki);\n"
    if phase == "forward":
        body = (
            "for (uint32_t job=output_worker;job<bh*st;job+=110u) {\n"
            "        const uint32_t group=job/st,qi=job%st;\n"
            "            for (uint32_t ki=0;ki<st;++ki) {\n" + call
        )
        calls = 1
    else:
        calls = 2 if phase == 2 else 1
        body = (
            f"for (uint32_t output_job=output_worker;output_job<{groups * tiles}u;output_job+=110u) {{\n"
            f"        const uint32_t group=output_job/{tiles}u,outer=output_job%{tiles}u; {{\n"
            "            for (uint32_t inner=0;inner<st;++inner) {\n"
            f"                const uint32_t qi=({phase}==2)?inner:outer;\n"
            f"                const uint32_t ki=({phase}==2)?outer:inner;\n"
            + call * calls
        )
    reader = (
        "void prepare_dropout(CircularBuffer& keep,uint32_t k0,uint32_t k1,"
        "uint64_t base,uint32_t head,uint32_t qi,uint32_t ki){\n"
        "    for(uint32_t r=0;r<32;++r)for(uint32_t c=0;c<32;++c){\n"
        + counter
        + "        odd[face]=coordinate&1u;\n    }\n}\n"
        + f"constexpr uint32_t st={tiles},dt=2,capacity=2,bh={groups};\n"
        + body
    )
    desc = dict(
        shape=[groups * tokens, 64],
        layout={"memory_desc": {"data_type": "Float32"}},
    )
    return {"type": {"io_tensors": [{"desc": desc.copy()}, {"desc": desc.copy()}]}}, {
        "reader": reader,
        "counter": counter,
        "mask_tiles_per_pair": calls,
    }


@pytest.mark.parametrize("geometry", [(7, 12, 1568), (3, 4, 128), (1, 2, 32)])
@pytest.mark.parametrize("phase", ["forward", 0, 1, 2])
def test_hoists_the_whole_tile_even_head_counter(geometry, phase):
    operation, spec = _coordinate_fixture(*geometry, phase)
    reader = whole_head_tile_coordinates(
        spec["reader"], operation["type"]["io_tensors"], spec["mask_tiles_per_pair"]
    )
    assert "const uint32_t coordinate=head&1u;" in reader
    assert "const uint64_t counter=first+uint64_t(r)*" in reader
    assert "prefix=flat" not in reader
    original = spec["reader"]
    writes = "        odd[face]"
    assert reader[reader.index(writes):] == original[original.index(writes):]


@pytest.mark.parametrize(
    "mismatch", ["batch", "odd_heads", "head_stride", "offset", "swapped_bounds", "coordinate_overflow"]
)
def test_preserves_existing_rng_for_a_nonmatching_coordinate_contract(mismatch):
    heads = 11 if mismatch == "odd_heads" else 12
    tokens = 2**32 if mismatch == "coordinate_overflow" else 1568
    operation, spec = _coordinate_fixture(7, heads, tokens, 2)
    if mismatch == "batch":
        operation["type"]["io_tensors"][1]["desc"]["shape"] = [6 * 12 * 1568, 64]
    elif mismatch == "head_stride":
        wrong = spec["counter"].replace("flat/(12ull*", "flat/(10ull*")
        spec.update(reader=spec["reader"].replace(spec["counter"], wrong), counter=wrong)
    elif mismatch == "offset":
        spec["reader"] = spec["reader"].replace("rng_base,group,qi,ki", "rng_base,group+1,qi,ki")
    elif mismatch == "swapped_bounds":
        spec["reader"] = spec["reader"].replace("inner<st", "inner<st+1")
    assert whole_head_tile_coordinates(
        spec["reader"], operation["type"]["io_tensors"], spec["mask_tiles_per_pair"]
    ) is None
