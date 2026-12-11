"""Unrouted literal NLL word-storage candidates; no reduction mathematics.

The accepted positive-mask transport supplies scheduling/address conventions.
New loss-term and signed-seed modes require their OWN TT component proof.
The first actual raw-device component rejected IEEE negative-zero seeds:
ordinary compiled TT produced positive zero, including finite masked terms.
That observed boundary is explicit below; full CE still needs its own proof.
No planner credit or production routing is provided here.
"""
from dataclasses import dataclass
from functools import lru_cache, wraps
import hashlib
import json
from pathlib import Path

import torch

from .tt_lang_nll_target_mask_words import NLLTargetMaskWordsPlan

ttl = None
tt_lang_operation = None


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError('NLL word transport dependency changed: '+old)
    return source.replace(old, new, 1)


@dataclass(frozen=True)
class NLLLossWordsPlan:
    rows: int
    vocabulary_size: int
    phase: str
    ignored_index: int = -100

    def __post_init__(self):
        NLLTargetMaskWordsPlan(self.rows, self.vocabulary_size)
        if (self.phase not in ('target_weights', 'negative_seed', 'loss_terms')
                or type(self.ignored_index) is not int or not -(2**31) <= self.ignored_index < 2**31):
            raise ValueError('NLL words require an explicit phase and represented INT32 ignore index')

    @property
    def base(self):
        return NLLTargetMaskWordsPlan(self.rows, self.vocabulary_size)

    @property
    def metadata_shape(self):
        return self.base.metadata_shape

    @property
    def output_shape(self):
        return self.base.output_shape

    @property
    def has_source(self):
        return self.phase == 'loss_terms'

    @property
    def arg_roles(self):
        return ('in', 'in', 'out') if self.has_source else ('in', 'out')

    @property
    def cb_bytes(self):
        return 10240 if self.has_source else 8192

    def word(self, *, target, column, source_word=0, logical=True):
        """HOST candidate word rule, NOT an independent TT numerical oracle."""
        if (type(target) is not int or not -(2**31) <= target < 2**31
                or type(column) is not int or not 0 <= column < self.vocabulary_size
                or type(source_word) is not int or not 0 <= source_word < 2**16 or type(logical) is not bool):
            raise ValueError('NLL word requires exact INT32 target/BF16 bits/logical scope')
        if not logical:
            return 0
        hot = target == column
        valid = target != self.ignored_index
        if self.phase == 'target_weights':
            return 0x3f80 if hot and valid else 0
        if self.phase == 'negative_seed':
            return 0xbf80 if hot and valid else 0
        if not hot:
            return 0
        # Native raw captures, not CPU IEEE arithmetic: TT's actual finite
        # zero/subnormal boundary produces positive zero for both signs.
        negated = (source_word ^ 0x8000) if source_word & 0x7f80 else 0
        if valid:
            return negated
        # Observed finite ignored-target products also use positive zero.
        # Nonfinite inputs remain nonfinite; their exact payload is unqualified.
        return 0x7fc0 if source_word & 0x7f80 == 0x7f80 else 0

    def program(self):
        program = self.base.program()
        reader, _, writer = program['kernels']
        r, w = reader['cpp_source'], writer['cpp_source']
        old = f'            words[i]=(row<{self.rows}u && column<{self.vocabulary_size}u && target==static_cast<int32_t>(column))?0x3f80u:0u;'
        scope = f'''            const bool logical=row<{self.rows}u && column<{self.vocabulary_size}u;
            const bool hot=target==static_cast<int32_t>(column);
            const bool valid=target!=static_cast<int32_t>({self.ignored_index});
'''
        if self.phase == 'target_weights':
            body = scope+'            words[i]=(logical && hot && valid)?0x3f80u:0u;'
        elif self.phase == 'negative_seed':
            body = scope+'            words[i]=(logical && hot && valid)?0xbf80u:0u;'
        else:
            body = scope+'''            const uint16_t source_word=source_words[i];
            const uint16_t negated=(source_word&0x7f80u)?(source_word^0x8000u):0u;
            const uint16_t ignored_word=((source_word&0x7f80u)==0x7f80u)?0x7fc0u:0u;
            words[i]=(!logical || !hot)?0u:(valid?negated:ignored_word);'''
        r = once(r, old, body)
        if self.has_source:
            r = r.replace('get_tensor_accessor_args_cta_offset<0,2>', 'get_tensor_accessor_args_cta_offset<0,3>')
            r = once(r, '    CircularBuffer labels(0),outgoing(1);', '''    const auto values=TensorAccessor(TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<1,3>(),0>(),get_common_arg_val<uint32_t>(1),2048);
    CircularBuffer labels(0),incoming(1),outgoing(2);''')
            r = once(r, '        outgoing.reserve_back(1);', '''        incoming.reserve_back(1);
        noc.async_read(values,CoreLocalMem<uint32_t>(incoming.get_write_ptr()),2048,{.page_id=job},{});
        noc.async_read_barrier();
        incoming.push_back(1);
        incoming.wait_front(1);
        const auto* source_words=reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(incoming.get_read_ptr());
        outgoing.reserve_back(1);''')
            r = once(r, '        outgoing.push_back(1);', '        outgoing.push_back(1);\n        incoming.pop_front(1);')
            w = once(w, 'get_tensor_accessor_args_cta_offset<1,2>', 'get_tensor_accessor_args_cta_offset<2,3>')
            w = once(w, '    CircularBuffer outgoing(1);', '    CircularBuffer outgoing(2);')
            program['num_tensors'] = 3
            program['cb_configs'][1].update(total_size=2048, block_count=1)
            program['cb_configs'].append(dict(buffer_index=2, data_format='BFloat16', page_size=2048,
                total_size=4096, num_tiles=1, block_count=2))
            reader['tensor_indices'] = [0, 1]
            writer['tensor_indices'] = [2]
        reader['cpp_source'], writer['cpp_source'] = r, w
        assert sum(cb['total_size'] for cb in program['cb_configs']) == self.cb_bytes
        return program

    def identity(self):
        value = dict(contract='literal_public_BF16_NLL_word_storage_candidate_v2_observed_positive_zero', geometry=vars(self),
            program=self.program(), positive_transport_identity=self.base.identity(),
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=32)
def build_nll_loss_words(plan):
    if type(plan) is not NLLLossWordsPlan:
        raise ValueError('literal NLL words require the explicit typed plan')
    global ttl, tt_lang_operation
    if ttl is None:
        import ttl as module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl, tt_lang_operation = module, decorator
    from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from .tt_lang_program_composition import compiled_ttl_program

    if plan.has_source:
        @ttl.operation(grid=(11, 10))
        def probe(metadata, values, output):
            labels = ttl.make_dataflow_buffer_like(metadata, shape=(1, 1))
            incoming = ttl.make_dataflow_buffer_like(values, shape=(1, 1))
            outgoing = ttl.make_dataflow_buffer_like(output, shape=(1, 1))

            @ttl.datamovement()
            def read():
                with labels.reserve() as tile:
                    transaction = ttl.copy(metadata[0:1, 0:1], tile)
                    transaction.wait()
                with incoming.reserve() as tile:
                    transaction = ttl.copy(values[0:1, 0:1], tile)
                    transaction.wait()

            @ttl.compute()
            def compute():
                with labels.wait() as _:
                    pass
                with incoming.wait() as tile:
                    with outgoing.reserve() as target:
                        target.store(tile)

            @ttl.datamovement()
            def write():
                with outgoing.wait() as tile:
                    transaction = ttl.copy(tile, output[0:1, 0:1])
                    transaction.wait()
    else:
        @ttl.operation(grid=(11, 10))
        def probe(metadata, output):
            labels = ttl.make_dataflow_buffer_like(metadata, shape=(1, 1))
            outgoing = ttl.make_dataflow_buffer_like(output, shape=(1, 1))

            @ttl.datamovement()
            def read():
                with labels.reserve() as tile:
                    transaction = ttl.copy(metadata[0:1, 0:1], tile)
                    transaction.wait()
                with outgoing.reserve() as tile:
                    transaction = ttl.copy(output[0:1, 0:1], tile)
                    transaction.wait()

            @ttl.compute()
            def compute():
                with labels.wait() as _:
                    pass

            @ttl.datamovement()
            def write():
                with outgoing.wait() as tile:
                    transaction = ttl.copy(tile, output[0:1, 0:1])
                    transaction.wait()
    identity, program = plan.identity(), plan.program()

    def execute(args):
        _clear_ttl_compile_wrapper_cache(probe)
        result = probe(*args)
        compiled = compiled_ttl_program(probe)
        compiled.num_tensors = len(plan.arg_roles)
        compiled.program_sequence = [program]
        compiled.internal_tensors = []
        return result

    # The installed decorator validates static arity even for its documented
    # variadic sentinel. Give each actual ABI an explicit signature.
    if plan.has_source:
        def invoke(metadata, values, output):
            return execute((metadata, values, output))
    else:
        def invoke(metadata, output):
            return execute((metadata, output))
    operation = tt_lang_operation(operation_id='tt_finetune.experimental.public_nll_words.'+identity,
        arg_roles=plan.arg_roles, version_tag=identity)(invoke)

    operation.programs = [program]
    operation.source_geometry_identity = identity
    operation.physical_programs = operation.public_custom_calls = 1
    operation.artifact_format = 4
    operation.safe_default = False

    @wraps(operation)
    def checked(*args):
        if len(args) != len(plan.arg_roles):
            raise ValueError('NLL word argument arity changed')
        metadata, output = args[0], args[-1]
        if (metadata.device.type != 'xla' or output.device != metadata.device
                or metadata.dtype != torch.int32 or output.dtype != torch.bfloat16
                or tuple(metadata.shape) != plan.metadata_shape or tuple(output.shape) != plan.output_shape):
            raise ValueError('NLL words changed INT32 metadata/BF16 output device ABI')
        if plan.has_source and (args[1].device != output.device or args[1].dtype != output.dtype
                or tuple(args[1].shape) != plan.output_shape):
            raise ValueError('NLL loss terms changed their BF16 logprob input ABI')
        return operation(*args)

    return checked
