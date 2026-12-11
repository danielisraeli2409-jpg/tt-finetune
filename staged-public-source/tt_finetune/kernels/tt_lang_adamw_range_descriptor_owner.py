"""Bounded private storage around the existing four exact AdamW phases.

Only integer NoC page addresses change. Compute CPP, CB metadata, scalar
operands, reserved-back moment forwarding and immutable full input/output
state remain the existing exact descriptor contract. Physical admission must bind this actual range owner.
"""
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache, wraps
import hashlib
import json
from pathlib import Path
import re

from tt_finetune.kernels.adamw_descriptor_bundle import (
    PHASE_ORDER, PHASE_TENSORS, load_exact_adamw_descriptor_bundle)
from tt_finetune.kernels.tt_lang_program_composition import _matching_parenthesis, remap_serialized_child

ttl = tt_lang_operation = None


@dataclass(frozen=True)
class AdamWRangePlan:
    full_rows: int
    gradient_prefix_pages: int
    chunk_rows: int
    granularity: int = 1

    def __post_init__(self):
        if (any(type(n) is not int for n in vars(self).values())
                or self.full_rows <= 0 or self.chunk_rows <= 0 or self.granularity <= 0
                or self.full_rows % (32*self.granularity) or self.chunk_rows % (32*self.granularity)
                or self.gradient_prefix_pages < 0
                or 4*self.full_pages >= 2**31
                or self.gradient_prefix_pages+self.full_pages >= 2**31):
            raise ValueError('AdamW ranges require exact positive physical rows/pages and complete original granularity')

    @property
    def full_pages(self): return self.full_rows//32
    @property
    def private_rows(self): return min(self.full_rows,self.chunk_rows)
    @property
    def state_shape(self): return 3*self.full_rows,32
    @property
    def gradient_shape(self): return (self.gradient_prefix_pages+self.full_pages)*32,32
    @property
    def ranges(self):
        return tuple((begin,min(self.chunk_rows,self.full_rows-begin)) for begin in range(0,self.full_rows,self.chunk_rows))

    def state_page(self, begin, local_rows, page):
        pages=local_rows//32
        if (type(page) is not int or page < 0 or page >= 3*pages
                or (begin,local_rows) not in self.ranges):
            raise ValueError('state page is outside its exact physical parameter/m/v range')
        region,offset=divmod(page,pages)
        return region*self.full_pages+begin//32+offset


def _page_expression(call, replacement):
    matches=list(re.finditer(r'\.page_id\s*=\s*(static_cast<uint32_t>\(\s*[A-Za-z_][A-Za-z0-9_]*\s*\))',call))
    if len(matches)!=1:
        raise ValueError('range relocation requires one existing pure integer page expression')
    match=matches[0]
    return call[:match.start(1)]+replacement(match.group(1))+call[match.end(1):]


def relocate_pages(program, *, transfers):
    """Keep qualified TensorAccessor types; modify only actual NoC page IDs.

    No derived accessor wrapper: that historical approach changed raw FP32
    publication words. Transfers are keyed by (read/write, local tensor ID).
    """
    result=deepcopy(program)
    counts={key:0 for key in transfers}
    for kernel in result['kernels']:
        if kernel['thread_type']=='compute': continue
        source=kernel['cpp_source']
        arguments={match.group(1):int(match.group(2)) for match in re.finditer(
            r'auto\s+(\w+)\s*=\s*TensorAccessorArgs<tensor_accessor::detail::get_tensor_accessor_args_cta_offset<\s*(\d+)\s*,',source)}
        accessors={}
        for match in re.finditer(r'TensorAccessor\s+(\w+)\s*=\s*TensorAccessor\(\s*(\w+)\s*,',source):
            if match.group(2) not in arguments:
                raise ValueError('range descriptor accessor has unrepresented metadata source')
            accessors[match.group(1)]=arguments[match.group(2)]
        replacements=[]
        for match in re.finditer(r'\b\w+\.async_(read|write)\s*\(',source):
            opened=source.find('(',match.start())
            closed=_matching_parenthesis(source,opened)
            call=source[match.start():closed+1]
            direction=match.group(1)
            names=[name for name in accessors if (re.search(r'async_read\s*\(\s*'+re.escape(name)+r'\s*,',call)
                if direction=='read' else re.search(r',\s*'+re.escape(name)+r'\s*,',call))]
            if len(names)!=1:
                raise ValueError('range NoC transfer must retain one qualified tensor accessor')
            key=direction,accessors[names[0]]
            if key not in transfers: continue
            rewritten=_page_expression(call,transfers[key])
            replacements.append((match.start(),closed+1,rewritten))
            counts[key]+=1
        for first,last,replacement in sorted(replacements,reverse=True):
            source=source[:first]+replacement+source[last:]
        kernel['cpp_source']=source
    return result,counts


def range_programs(plan, local_bundles):
    from tt_finetune.runtime.native_execution_policy import AdamWPageGroupPlan
    grouped=type(plan)is AdamWPageGroupPlan
    if type(plan)not in(AdamWRangePlan,AdamWPageGroupPlan):
        raise ValueError('bounded AdamW requires its exact physical range plan')
    result,proof=[],[]
    from tt_finetune.runtime.descriptor_provenance import adamw_owned_source_fingerprint
    fingerprint=adamw_owned_source_fingerprint()
    mapping=dict(state_in=0,gradient=1,decay_factor=2,denominator_scale=3,scaled_epsilon=4,
        moments=8,denominator_raw=9,denominator=10,state_out=7)
    for begin,rows in plan.ranges:
        if rows not in local_bundles:
            raise ValueError('missing current-source descriptor for an actual tail range')
        bundle=load_exact_adamw_descriptor_bundle(local_bundles[rows],rows=rows,
            gradient_prefix_pages=0,gradient_pages=rows//32,granularity=plan.granularity)
        manifest=json.loads((Path(local_bundles[rows])/'manifest.json').read_text())
        if manifest.get('owned_source_sha256')!=fingerprint:
            raise ValueError('range template does not match the current exact AdamW owned source')
        pages=rows//32
        def state_page(expression):
            if grouped:
                local=f'(({expression}) % {pages}u)'
                return f'({plan.page_expression(begin,local)} + (({expression}) / {pages}u) * {plan.full_pages}u)'
            return f'({begin//32}u + (({expression}) % {pages}u) + (({expression}) / {pages}u) * {plan.full_pages}u)'
        def gradient_page(expression):
            if grouped:return f'({plan.gradient_prefix_pages}u + {plan.page_expression(begin,expression)})'
            return f'({plan.gradient_prefix_pages+begin//32}u + ({expression}))'
        for phase in PHASE_ORDER:
            original=bundle.descriptors[phase]
            transfers=({('read',0):state_page,('read',1):gradient_page} if phase=='moments'
                else {('write',3):state_page} if phase=='parameter' else {})
            if transfers:
                selected,counts=relocate_pages(original,transfers=transfers)
                expected={('read',0):3,('read',1):1} if phase=='moments' else {('write',3):3}
                if counts!=expected: raise ValueError(('qualified range address sites changed',phase,counts))
            else:
                selected,counts=deepcopy(original),{}
            assert selected['cb_configs']==original['cb_configs']
            assert [k for k in selected['kernels'] if k['thread_type']=='compute']==[k for k in original['kernels'] if k['thread_type']=='compute']
            if phase=='parameter':
                # The producer's reserved back pointer must stay unchanged.
                before=sum(k['cpp_source'].count('async_write(CoreLocalMem<uint32_t>(cb_ctarg_'+str(i)+'.get_write_ptr())')
                    for k in original['kernels'] for i in (1,2))
                after=sum(k['cpp_source'].count('async_write(CoreLocalMem<uint32_t>(cb_ctarg_'+str(i)+'.get_write_ptr())')
                    for k in selected['kernels'] for i in (1,2))
                if before!=2 or after!=before:
                    raise ValueError('range execution lost exact raw reserved-back moment forwarding')
            outer=remap_serialized_child(selected,{i:mapping[name] for i,name in enumerate(PHASE_TENSORS[phase])})
            result.append(outer)
            proof.append(dict(begin=begin,rows=rows,phase=phase,original_descriptor_hash=bundle.hashes[phase],
                modified_integer_address_sites={direction+':'+str(tensor):count for (direction,tensor),count in counts.items()},
                compute_CPP_and_CB_metadata_unchanged=True,
                **(dict(physical_page_segments=plan.page_groups[begin])if grouped else{})))
    return result,proof


@lru_cache(maxsize=16)
def build_range_adamw(plan, local_bundles_items):
    import torch
    from tt_finetune.kernels.tt_lang_adamw import _clear_ttl_compile_wrapper_cache
    from tt_finetune.kernels.tt_lang_program_composition import compiled_ttl_program
    global ttl,tt_lang_operation
    if ttl is None:
        import ttl as module
        from tt_torch.tt_lang import tt_lang_operation as decorator
        ttl,tt_lang_operation=module,decorator
    bundles=dict(local_bundles_items)
    programs,proof=range_programs(plan,bundles)
    identity=hashlib.sha256(json.dumps(dict(plan=vars(plan),programs=programs,
        implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),sort_keys=True).encode()).hexdigest()

    @ttl.operation(grid=(1,1))
    def probe(state,gradient,decay,scale,epsilon,moments_seed,denominator_seed,output):
        incoming=ttl.make_dataflow_buffer_like(state,shape=(1,1))
        outgoing=ttl.make_dataflow_buffer_like(output,shape=(1,1))
        @ttl.datamovement()
        def read():
            with incoming.reserve() as item: tx=ttl.copy(state[0:1,0:1],item);tx.wait()
        @ttl.compute()
        def compute():
            with incoming.wait() as item:
                with outgoing.reserve() as target: target.store(item)
        @ttl.datamovement()
        def write():
            with outgoing.wait() as item: tx=ttl.copy(item,output[0:1,0:1]);tx.wait()

    private=[dict(source_operand=5,memory='clone',shape=[4*plan.private_rows,32],data_format='BFloat16',layout='tile'),
        dict(source_operand=6,memory='clone',shape=[plan.private_rows,32],data_format='Float32',layout='tile'),
        dict(source_operand=6,memory='clone',shape=[plan.private_rows,32],data_format='Float32',layout='tile')]

    @tt_lang_operation(operation_id='tt_finetune.adamw_range_descriptor_owner.'+identity,
        version_tag=identity,arg_roles=('in',)*7+('out',))
    def operation(state,gradient,decay,scale,epsilon,moments_seed,denominator_seed,output):
        _clear_ttl_compile_wrapper_cache(probe)
        value=probe(state,gradient,decay,scale,epsilon,moments_seed,denominator_seed,output)
        compiled=compiled_ttl_program(probe)
        compiled.num_tensors=8
        compiled.program_sequence=programs
        compiled.internal_tensors=private
        return value

    @wraps(operation)
    def checked(*args):
        shapes=(plan.state_shape,plan.gradient_shape,(32,32),(32,32),(32,32),(32,32),(32,32),plan.state_shape)
        dtypes=(torch.bfloat16,torch.bfloat16,torch.bfloat16,torch.float32,torch.float32,
            torch.bfloat16,torch.float32,torch.bfloat16)
        if (len(args)!=8 or not all(isinstance(t,torch.Tensor) for t in args)
                or args[0].device.type!='xla' or args[0] is args[-1]
                or any(tuple(t.shape)!=shape or t.dtype!=dtype or t.device!=args[0].device
                    for t,shape,dtype in zip(args,shapes,dtypes,strict=True))):
            raise ValueError('range AdamW changed its actual immutable physical state/gradient/scalar/template ABI')
        return operation(*args)
    checked.plan,checked.programs,checked.address_proof,checked.identity=plan,programs,proof,identity
    checked.compiler_private_specs=private
    checked.compiler_owned_internal_tensors=3
    checked.safe_default=False
    checked.physical_programs=len(programs)
    return checked
