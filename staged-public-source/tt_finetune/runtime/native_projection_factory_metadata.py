"""Render only the sealed original factories' program-table metadata.

This is not a training executor, Tensor stand-in, or numerical proof. The
existing immutable implementation builds its own exact dictionary sequence;
an isolated function clone replaces only its compile/probe access. No SDK
resolve, client, numerical kernel, cached executable, or device is invoked.
"""
import inspect
from types import FunctionType,SimpleNamespace

BUILDERS={
 'tt_finetune.kernels.tt_lang_native_lora_o_path':
    'build_tt_lang_native_lora_o_path.<locals>.implementation',
 'tt_finetune.kernels.tt_lang_native_frozen_lora_backward':
    'build_tt_lang_native_frozen_lora_backward.<locals>.implementation'}


def _cell(value):return(lambda:value).__closure__[0]


def original_factory_program_metadata(operation,ports):
    entry=operation._tt_lang_operation_entry
    outer=entry.impl
    closed=dict(zip(outer.__code__.co_freevars,outer.__closure__ or()))
    implementation=closed.get('implementation')
    if implementation is None:raise ValueError('Original projection metadata entry changed')
    implementation=implementation.cell_contents
    if(not inspect.isfunction(implementation)
            or BUILDERS.get(implementation.__module__)!=implementation.__qualname__):
        raise ValueError('Only the two existing sealed projection metadata factories are represented')
    probe_name='_probe'if implementation.__module__.endswith('tt_lang_native_lora_o_path')else'probe'
    if probe_name not in implementation.__code__.co_freevars:
        raise ValueError('Original metadata factory lost its explicit compile probe')
    sink=SimpleNamespace();called=[]
    def omitted_compile_probe(*_metadata):called.append(True)
    cells=[]
    for name,cell in zip(implementation.__code__.co_freevars,implementation.__closure__ or()):
        cells.append(_cell(omitted_compile_probe)if name==probe_name else cell)
    namespace=dict(implementation.__globals__)
    namespace['_clear_ttl_compile_wrapper_cache']=lambda _probe:None
    namespace['compiled_ttl_program']=lambda _probe:sink
    metadata_builder=FunctionType(implementation.__code__,namespace,implementation.__name__,
        implementation.__defaults__,tuple(cells))
    # Only shape/dtype are read in this exact metadata section. There are no
    # numerical values, buffers, completion flags or Tensor allocations here.
    metadata_builder(*(SimpleNamespace(shape=tuple(row['shape']),dtype=row['dtype'])for row in ports))
    if called!=[True]or not isinstance(getattr(sink,'program_sequence',None),list):
        raise ValueError('Original metadata factory changed its single-probe table construction')
    return dict(programs=sink.program_sequence,internal_tensors=sink.internal_tensors)
