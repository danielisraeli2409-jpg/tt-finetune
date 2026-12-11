"""Original signed-word-qualified scalar constant placement (control6797).

The Source inline definition stays the structural compilation authority. Its
already qualified runtime placement is selected by the existing component's
exact original schedule variant, never by model identity or guessed constants.
"""
import copy
from pathlib import Path
from .structural import read, pin


def prepare(program, *, directory):
    scalar = program['scalar_module']
    if scalar.get('contract') == 'NO_EXTERNAL_OPTIMIZER_SCALARS_V1':
        return program
    old = scalar['definition']
    target = old['original_schedule_variants'][0]
    if target['binary']['sha256'] == old['reusable_variant']['binary']['sha256']:
        return program
    review_pin = scalar['qualified_component']
    assert pin(review_pin['path']) == review_pin
    review = read(review_pin['path'])
    assert review['status'] == 'UNCHANGED_NATIVE_DYNAMIC_COUNTER_COMPONENT_SIGNED_WORD_PASS'
    assert review['compared_Float32_signed_words'] == 47104 and review['steps'] == list(range(2, 25))
    assert review['zero_sign_bits_preserved'] and review['full_two_output_32_by_32_tiles_compared']
    for key in ('module', 'result', 'runtime', 'saved_words'):
        item = review[key]
        assert pin(item['path']) == item
    assert old == read(review['module']['path']), 'COMPONENT_DOES_NOT_QUALIFY_THIS_SCALAR_DEFINITION'
    assert target['step'] == 2
    assert target['slice_index'] == old['reusable_counter_slot'] == old['reusable_variant']['slice_index']
    # Reuse the existing packaged counter-resource relocation, including its
    # exact signed authority. No development-tree binary paths are consumed.
    from tt_finetune.runtime.native_counter_resource import prepare_counter
    selected_component = prepare_counter(Path(directory)/'scalar-placement',
        captured_images={target['binary']['sha256']})
    selected_review = read(selected_component)
    selected_definition = read(selected_review['module']['path'])
    selected = selected_definition['reusable_variant']
    assert selected['binary']['sha256'] == target['binary']['sha256']
    assert selected['metadata']['sha256'] == target['metadata']['sha256']
    for key in ('binary', 'metadata'):
        item = selected[key]
        assert pin(item['path']) == {k:item[k] for k in ('path', 'sha256')}
    source_doc = read(old['reusable_variant']['metadata']['path'])
    selected_doc = read(selected['metadata']['path'])
    for port in ('inputs', 'outputs'):
        assert [x['desc'] for x in source_doc['programs'][0][port]] == [x['desc'] for x in selected_doc['programs'][0][port]]
    assert len(selected_doc['programs'][0]['inputs']) == 1 and len(selected_doc['programs'][0]['outputs']) == 2
    new = copy.deepcopy(program)
    new['scalar_module']['definition']['reusable_variant'] = copy.deepcopy(selected)
    new['experimental_qualified_scalar_constant_placement'] = dict(
        contract='EXISTING_SIGNED_WORD_QUALIFIED_SCALAR_PLACEMENT_V1',
        component_review=review_pin, source_inline_definition=review['module'],
        source_reusable_variant=old['reusable_variant'], selected_reusable_variant=selected,
        steps_qualified=list(range(2, 25)), signed_Float32_words_exact=47104,
        serialized_program_equality_NOT_claimed=True, CPU_scalar_arithmetic=False,
        original_first_step_fused_contract_preserved=True,
        no_change_to_neural_modules_optimizer_arithmetic_or_hyperparameters=True)
    inverse = copy.deepcopy(new)
    inverse['scalar_module'] = copy.deepcopy(scalar)
    inverse.pop('experimental_qualified_scalar_constant_placement')
    assert inverse == program
    return new
