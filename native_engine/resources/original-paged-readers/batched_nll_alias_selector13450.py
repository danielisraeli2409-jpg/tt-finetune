"""Recognize only literal, previously qualified batched-gradient publishers."""
import re
from batched_nll_alias_pages13446 import original, original_program, program


def transform(reader, descriptor):
    kernels = descriptor['kernels']
    if len(kernels) != 1 or kernels[0]['config_type'] != 'ReaderKernelConfig':
        return None
    if 'const auto previous=TensorAccessor(' not in reader:
        return None
    shape = re.search(r'constexpr uint32_t kS=(\d+)u,kOutputRows=(\d+)u,kVocabulary=(\d+)u;', reader)
    interval = re.search(r'if\(compact>=(\d+)u && compact<(\d+)u\)', reader)
    if not shape or not interval:
        return None
    sequence, output_rows, vocabulary = map(int, shape.groups())
    begin, end = map(int, interval.groups())
    if output_rows % sequence:
        return None
    plan = original.BatchedNLLWordsPlan(output_rows//sequence, sequence, vocabulary,
                                       'publish', begin, end-begin)
    before, after = original_program(plan), program(plan)
    assert [k['cpp_source'] for k in before['kernels']] == [reader], 'NOT_LITERAL_ORIGINAL_PUBLISHER'
    assert before['cb_configs'] == after['cb_configs']
    assert {k:v for k,v in before.items() if k != 'kernels'} == {k:v for k,v in after.items() if k != 'kernels'}
    changed = after['kernels'][0]['cpp_source']
    assert changed != reader
    return changed, dict(policy='SKIP_UNCHANGED_PAGES_ONLY_WHEN_ACTUAL_PREVIOUS_EQUALS_OUTPUT',
                        geometry=vars(plan), original_kernel_bytes_matched=True,
                        distinct_output_retains_original_full_copy=True,
                        arbitrary_previous_causal_and_vocabulary_padding_still_cleared=True,
                        same_CB_NoC_barriers_dtype_ports_and_precision=True,
                        no_new_allocation_or_floating_point_math=True,
                        full_model_accuracy_memory_and_latency='PENDING')
