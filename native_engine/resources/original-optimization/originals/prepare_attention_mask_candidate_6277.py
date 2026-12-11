"""Use the existing literal IO/table linker for a component-proven mask producer."""
import inspect
from pathlib import Path
import prepare_sfpu_model_rng_6197 as parent
from sfpu_attention_mask_6269 import recognize,expected_program

code=inspect.getsource(parent.main)
changes=[("M/'sfpu-uniform-state-card1-6196'","M/'sfpu-attention-mask-card1-6276'"),
    ("cr['compared_uint32_words']==1077248","cr['compared_uint32_words']==2097152 and cr['math_approx_mode']is True"),
    ("M/'rng-program-overlay-6193/BUILD.json'","M/'attention-mask-overlay-6271/BUILD.json'"),
    ('WORD_QUALIFIED_SFPU_THREEFRY_UNIFORM_PROGRAM_V1','EXACT_TILED_SFPU_DROPOUT_MASK_PROGRAM_V1'),
    ("program['experimental_sfpu_rng_program']","program['experimental_sfpu_attention_masks']"),
    ('CB_bytes_per_core=32768','additional_CB_bytes_per_core=20480'),
    ('EXPERIMENTAL_WORD_EQUIVALENT_SFPU_RNG_ONLY;OTHER_NUMERICAL_TABLES_LITERAL;FINAL_MODEL_ACCEPTANCE_PENDING',
     'MASK_TILE_INTEGER_GENERATION_MOVED_TO_MATH;COUNTER_FORMULAS_AND_ATTENTION_ARITHMETIC_LITERAL'),
    ('SFPU_RNG_REVIEW.json','SFPU_ATTENTION_MASK_REVIEW.json'),
    ('GENERIC_WORD_QUALIFIED_SFPU_RNG_MODEL_CANDIDATE;NO_MODEL_ACCEPTANCE','TILE_WORD_QUALIFIED_SFPU_KEEP_MASK_CANDIDATE;NO_MODEL_ACCEPTANCE'),
    ("R/'sfpu_threefry_uniform_6189.py'","R/'sfpu_attention_mask_6269.py'"),
    ("S/'tt_finetune/kernels/cpp/threefry_uniform_reader.cpp'","S/'tt_finetune/kernels/tt_lang_two_axis_phased_forward.py'"),
    ('all_non_rng_training_state_RNG_schedule_and_host_input_contracts_unchanged','all_non_mask_training_state_RNG_schedule_and_host_input_contracts_unchanged'),
    ('sfpu_rng_parent=','attention_mask_parent='),('sfpu_rng_review=','attention_mask_review='),
    ('SFPU_RNG_MODEL_CANDIDATE_HOST_READY','SFPU_ATTENTION_MASK_CANDIDATE_HOST_READY')]
for old,new in changes:
    assert old in code,old;code=code.replace(old,new)
scope=dict(vars(parent),recognize=recognize,expected_program=expected_program,__file__=str(Path(__file__).resolve()))
exec(compile(code,str(Path(__file__).resolve()),'exec'),scope)
if __name__=='__main__':scope['main']()
