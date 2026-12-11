"""Conservative literal CPU value identity without implicit tile-padding credit.

Only matrices with complete logical 32x32 tiles receive cross-creator equality.
Vectors, narrow ranks, dynamic inputs and generated/RNG recipes keep the
unchanged per-creation value identity and all existing alias invalidation.
"""
from exact_caller_values_5967 import ExactCallerValues
from literal_CPU_caller_values11760 import literal_key
from modular_shared_value_analysis_002 import digest

def aligned_literal_key(program,event):
    key=literal_key(program,event)
    if key is None:return None
    shape=event['shape']
    if len(shape)<2 or any(type(x)is not int or x<=0 for x in shape):return None
    if shape[-1]%32 or shape[-2]%32:return None
    return key

class AlignedLiteralCPUValues(ExactCallerValues):
    def execute(self,event,scope,inject_write_to=None):
        super().execute(event,scope,inject_write_to=inject_write_to)
        key=aligned_literal_key(self.program,event)
        if key is not None:self.values[event['outputs'][0]]=digest(key)
