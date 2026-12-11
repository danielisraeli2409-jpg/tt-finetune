"""Bind to the corrected component include, preserving the first failed run."""
from pathlib import Path
R=Path(__file__).resolve().parent
code=(R/'prepare_attention_mask_candidate_6277.py').read_text()
assert 'sfpu-attention-mask-card1-6276'in code
code=code.replace('sfpu-attention-mask-card1-6276','sfpu-attention-mask-card1-6281')
exec(compile(code,str(Path(__file__).resolve()),'exec'))
