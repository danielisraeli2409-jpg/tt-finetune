"""Canonical BF16 flattened-MQA transport and ONE joint head/token carry.

Different from repeat-KV/group-sum and the Original-TT FP32 stochastic profile.
Reuse the typed canonical score/softmax and SplitMix BF16 probability product
without changing their arithmetic. Only compact addresses and the literal
H*S dK/dV reduction extent differ. Component/model qualification is separate.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from .tt_lang_two_axis_canonical_bf16 import CanonicalBF16ForwardPlan,CanonicalBF16BackwardPlan
from .tt_lang_two_axis_canonical_dropout import CanonicalDropoutAttentionPlan,_once
from .tt_lang_two_axis_flattened_mqa import FlattenedMQAGeometry


@dataclass(frozen=True)
class CanonicalFlattenedMQAAttentionPlan:
    parent: CanonicalDropoutAttentionPlan

    def __post_init__(self):
        if (type(self.parent) is not CanonicalDropoutAttentionPlan
                or type(self.parent.parent) not in (CanonicalBF16ForwardPlan,CanonicalBF16BackwardPlan)
                or type(self.geometry) is not FlattenedMQAGeometry or self.geometry.batch_size!=1):
            raise ValueError('canonical flattened MQA needs explicit BF16 parent and complete head-token context')

    @property
    def geometry(self):return self.parent.geometry
    @property
    def phase(self):return self.parent.phase
    @property
    def vector_shape(self):return self.parent.vector_shape
    @property
    def kv_shape(self):return self.geometry.tokens,self.geometry.dimension
    @property
    def statistics_shape(self):return self.parent.statistics_shape
    @property
    def arg_roles(self):return self.parent.arg_roles
    @property
    def qk_dtype(self):return self.parent.qk_dtype
    @property
    def cb_bytes(self):return self.parent.cb_bytes
    def cbs(self):return self.parent.cbs()

    def program(self):
        program=self.parent.program()
        reader,compute,writer=program['kernels'];h=self.geometry.heads
        source=reader['cpp_source']
        if self.phase=='forward':
            if source.count('(group*st+ki)*dt+d')!=2:
                raise ValueError('canonical flattened forward compact KV boundary changed')
            source=source.replace('(group*st+ki)*dt+d',f'((group/{h}u)*st+ki)*dt+d')
        elif self.phase=='dkdv':
            source=_once(source,'group<bh;','group<1u;')
            source=_once(source,'inner<st;',f'inner<{h}u*st;')
            source=_once(source,'const uint32_t qi=(2==2)?inner:outer;','const uint32_t qi=inner%st;')
            source=_once(source,'const uint32_t qrow=group*st+qi,krow=group*st+ki;',
                f'const uint32_t qrow=(group*{h}u+inner/st)*st+qi,krow=group*st+ki;')
            # The stochastic consumer is [H*S,S], not [KV*S,S]. Each
            # head's counter remains unchanged across the joint reduction.
            for buffer in ('probability_input','probability_dp'):
                source=_once(source,f'canonical_probability_tile_inplace({buffer},probability_product,group,qi,ki,',
                    f'canonical_probability_tile_inplace({buffer},probability_product,group*{h}u+inner/st,qi,ki,')
            body=compute['cpp_source']
            body=_once(body,f'group<{h}u;','group<1u;')
            body=_once(body,'inner<st;',f'inner<{h}u*st;')
            if body.count('reduction_index+1==st')!=4:
                raise ValueError('canonical flattened terminal carry epoch changed')
            body=body.replace('reduction_index+1==st',f'reduction_index+1=={h}u*st')
            body=_once(body,'if (inner+1==st) {cb_wait_front(21,1);',
                f'if (inner+1=={h}u*st) {{cb_wait_front(21,1);')
            compute['cpp_source']=body
            writer['cpp_source']=_once(writer['cpp_source'],
                f'tile<{h}u*{self.geometry.tokens//32}u*{self.geometry.dimension//32}u;',
                f'tile<1u*{self.geometry.tokens//32}u*{self.geometry.dimension//32}u;')
        else:
            source=_once(source,'const uint32_t qrow=group*st+qi,krow=group*st+ki;',
                f'const uint32_t qrow=group*st+qi,krow=(group/{h}u)*st+ki;')
        reader['cpp_source']=source
        return program

    def identity(self):
        return hashlib.sha256(json.dumps(dict(contract='canonical_BF16_flattened_MQA_joint_head_token_two_axis_v1',
            program=self.program(),parent=self.parent.identity(),
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),sort_keys=True).encode()).hexdigest()
