"""Source-sealed packed-state precision; never infer a cast from capacity."""


def source_state_precision(layout):
    dtype=layout.get('state_dtype','torch.bfloat16')
    table={'torch.bfloat16':dict(dtype='torch.bfloat16',itemsize=2,data_type_enum=2,tile_page_bytes=2048,descriptor_type='BFloat16'),
           'torch.float32':dict(dtype='torch.float32',itemsize=4,data_type_enum=0,tile_page_bytes=4096,descriptor_type='Float32')}
    if dtype not in table:raise ValueError('Unrepresented source optimizer-state precision')
    value=table[dtype]
    for key,target in (('state_itemsize','itemsize'),('state_data_type_enum','data_type_enum'),('state_tile_page_bytes','tile_page_bytes')):
        actual=layout.get(key,value[target]if dtype=='torch.bfloat16'else None)
        if type(actual)is not int or actual!=value[target]:
            raise ValueError('Source optimizer-state type, element size or physical page is inconsistent')
    return value


def physical_publication_plan(layout,rows,regions):
    precision=source_state_precision(layout)
    if precision['dtype']=='torch.float32':
        from ..kernels.tt_lang_fp32_physical_state_merge import FP32PhysicalStateMergePlan
        return FP32PhysicalStateMergePlan(rows,regions)
    from ..kernels.tt_lang_physical_state_merge import PhysicalStateMergePlan
    return PhysicalStateMergePlan(rows,regions)
