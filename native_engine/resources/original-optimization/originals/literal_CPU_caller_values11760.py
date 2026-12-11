"""Source-word identities for independently verified static CPU creators.

Value equality is separate from allocation identity. Every original allocation,
origin token, unknown-write invalidation and dynamic/RNG generation stays intact.
This is compiler analysis only, not elision or hardware admission permission.
"""
from exact_caller_values_5967 import ExactCallerValues
from modular_shared_value_analysis_002 import digest

ORIGIN='ORIGINAL_HOST_CREATOR_ARGUMENTS;NEVER_DEVICE_READBACK_WORDS'

def literal_key(program,event):
    if not event['kind'].startswith('create_') or event.get('dynamic_role') is not None:
        return None
    recipe=program['initializers'].get(event.get('initializer'))
    if not recipe or recipe.get('kind')!='CPU_creator_segment':
        return None
    assert recipe['origin']==ORIGIN and recipe['bytes']==event['bytes']>0
    sha=recipe['sha256'];assert len(sha)==64 and all(c in '0123456789abcdef' for c in sha)
    assert len(event['outputs'])==1 and not event['inputs']
    assert len(event['shape'])==len(event['stride'])
    return ('VERIFIED_ORIGINAL_CPU_WORDS_V1',sha,recipe['bytes'],event['data_type_enum'],
        event['itemsize'],tuple(event['shape']),tuple(event['stride']))

class LiteralCPUCallerValues(ExactCallerValues):
    def execute(self,event,scope,inject_write_to=None):
        super().execute(event,scope,inject_write_to=inject_write_to)
        key=literal_key(self.program,event)
        if key is not None:
            # Never replace origins or invalidate fewer aliases on later writes.
            self.values[event['outputs'][0]]=digest(key)
