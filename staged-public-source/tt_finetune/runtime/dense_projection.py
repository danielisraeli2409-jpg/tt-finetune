"""Actual-role native dense projections and their explicit backward state.

Experimental consumer of shape-parametric native programs, not a coverage
claim. The qualified seven-role Qwen caller/shape guard is unchanged. CPU is
a component diagnostic; XLA uses native owners with no autograd fallback.
Fused QKV keeps ONE real A/B pair and ONE saved rank activation.
"""
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from .dense_state import DenseProjectionState
from tt_finetune.kernels.interleaved_matmul_contract import interleaved_matmul_k_phase


class DenseDestinations:
    """Distinct DPS identities; selected scratch caches expire at a boundary.

    Legacy buffers remain persistent. Released caches retain only their serial
    and geometry metadata: never recycle a marker or resize an expired name.
    Tensor/checkpoint references, not this cache, govern actual allocation life.
    """
    def __init__(self,device,*,namespace):
        if isinstance(namespace,bool) or not isinstance(namespace,int) or not 0 <= namespace < 2**48:
            raise ValueError('dense destination namespace must be an explicit 48-bit integer')
        self.device = torch.device(device)
        self.namespace = namespace
        self.values = {}
        self._identities = {}
        self._released_names = set()
        self._released_buffers = self._release_boundaries = 0
        self.compiled_expression_profile = None
        self._scalar_boundary_retirement = False

    @property
    def scalar_boundary_retirement_enabled(self):
        return self._scalar_boundary_retirement

    def enable_completed_scalar_retirement(self):
        if self.values:
            raise RuntimeError('scalar lifetime selection requires a fresh cache without live roots')
        self._scalar_boundary_retirement = True

    def buffer(self,name,shape,dtype=torch.bfloat16):
        if name not in self.values:
            prior = self._identities.get(name)
            if prior is not None and prior[1:] != (tuple(shape),dtype):
                raise ValueError('dense destination geometry changed within one owner')
            serial = len(self._identities)+1 if prior is None else prior[0]
            if serial >= 2**24 or math.prod(shape) < 12:
                raise ValueError('dense destination identity exceeds its geometry/namespace')
            marker = (self.namespace << 24)|serial
            marker_digits = []
            for digit in range(11):
                marker_digits.append((marker%128)/128)
                marker //= 128
            from .segmented_resident_engine import symbolic_device_seed
            prefix = (*marker_digits, 1.0)
            prepared = (symbolic_device_seed(shape, dtype, (self.namespace << 24) | serial, prefix=prefix)
                        if self.device.type == 'xla' else None)
            if prepared is None:
                # Like streamed projection buffers, each DPS destination has
                # a private tag and a bitwise zero tail, even after retirement.
                from .streamed_state import upload_streamed_seed
                prepared = upload_streamed_seed(self.device, shape, dtype, prefix)
            self.values[name] = prepared
            self._identities[name] = (serial,tuple(shape),dtype)
        value = self.values[name]
        if tuple(value.shape) != tuple(shape) or value.dtype != dtype:
            raise ValueError('dense destination geometry changed within one owner')
        return value

    def rebind_after_boundary(self,name,*,source,replacement,retired_tensors):
        """Replace one owned cache wrapper after its actual completion join.

        Names pass through the same scope/phase mapping as buffer creation.
        Never create an alias key, allocate a seed, change a serial, force
        donation or release another owner's references here.
        """
        if not isinstance(name,str) or not name:
            raise ValueError('destination rebinding needs one explicit owned name')
        if not isinstance(source,torch.Tensor) or name not in self._identities or self.values.get(name) is not source:
            raise RuntimeError('destination rebinding requires its current owned cache source')
        if (not isinstance(replacement,torch.Tensor) or tuple(replacement.shape)!=tuple(source.shape)
                or replacement.dtype!=source.dtype or replacement.device!=source.device
                or replacement.device!=self.device or self._identities[name][1:]!=(tuple(source.shape),source.dtype)):
            raise ValueError('destination rebinding changed actual tensor metadata')
        if not any(value is replacement for value in retired_tensors):
            raise RuntimeError('destination rebinding requires its completed enclosing tensor boundary')
        self.values[name]=replacement
        return replacement

    def finish_scalar_after_boundary(self,name,*,source,replacement,retired_tensors):
        """Opt-in cache-reference retirement, never returned-storage mutation."""
        retired_tensors=tuple(retired_tensors)
        result=self.rebind_after_boundary(name,source=source,replacement=replacement,retired_tensors=retired_tensors)
        if self.scalar_boundary_retirement_enabled:
            self.release_after_boundary((name,),retired_tensors=retired_tensors)
        return result

    def release_after_boundary(self,names,*,retired_tensors):
        """Drop cache references ONLY after the enclosing full tensor boundary.

        Do not mutate tensor storage, force donation, clear checkpoints or
        assume async method return means completion. Validate the entire live
        selected set before releasing anything. Missing/not-yet-used names are
        harmless; every live cache entry must join the completed boundary.
        """
        names=tuple(names)
        if len(set(names))!=len(names) or any(not isinstance(name,str) or not name for name in names):
            raise ValueError('scratch release needs distinct explicit destination names')
        live=tuple(name for name in names if name in self.values)
        retired={id(tensor) for tensor in retired_tensors}
        if any(id(self.values[name]) not in retired or name not in self._identities for name in live):
            raise RuntimeError('scratch cache release requires its completed enclosing tensor boundary')
        for name in live:
            del self.values[name]
        self._released_names.update(live)
        self._released_buffers+=len(live)
        self._release_boundaries+=bool(live)
        return live

    def boundary_release_provenance(self):
        return dict(released_cache_entries=self._released_buffers,nonempty_completed_boundaries=self._release_boundaries,
            released_names=sorted(self._released_names),identity_metadata_entries=len(self._identities),
            serials_and_geometry_survive_release=True,checkpoint_references_NOT_cleared_or_overwritten=True,
            physical_allocator_reuse_or_complete_peak_NOT_proven=True)

    def release_all_after_boundary(self,*,retired_tensors):
        """Release this containing cache using its actual absolute key space."""
        return self.release_after_boundary(tuple(self.values),retired_tensors=retired_tensors)

    def cached_buffers(self,names):
        """Read ONLY already-created declared roots; never allocate seeds."""
        names=tuple(names)
        if len(set(names))!=len(names) or any(not isinstance(name,str) or not name for name in names):
            raise ValueError('scratch release needs distinct explicit destination names')
        return tuple(self.values[name] for name in names if name in self.values)

    def scoped(self, prefix):
        """Opt-in namespacing with ONE parent's serial/identity authority.

        Separate observed expressions can use identical node numbers but
        different physical geometries. Never instantiate a second allocator
        with the same namespace or silently resize a live destination.
        Historical unscoped callers retain their exact names/identities.
        """
        return _ScopedDenseDestinations(self, prefix)


def release_attention_boundary_scratch(attentions,*,retired_tensors):
    """One capability seam AFTER an enclosing owner's complete tensor boundary.

    Callers still own retirement and checkpoint rebinding. This helper does no
    tensor arithmetic/synchronization and never walks arbitrary cache prefixes.
    Legacy owners have no capability; declared names keep one DPS authority.
    """
    retired_tensors=tuple(retired_tensors)
    for attention in attentions:
        scratch=getattr(attention,'boundary_scratch_names',None)
        if scratch is not None:
            attention.destinations.release_after_boundary(scratch(),retired_tensors=retired_tensors)


def retire_attention_boundary_scratch(attentions,*,boundary,extra=()):
    """Complete a distinct chain boundary before dropping declared cache roots.

    Ordinary/branch/four-norm layers already own full boundaries and use the
    release-only helper. Typed/phased chains have no such enclosing rebind:
    join only opted-in cache roots, the owner's live checkpoint/frozen tensors,
    and returned values. Keep every saved alias; never force storage donation.
    Legacy/empty owners add NO boundary or allocation. Failed retirement does
    not release anything. Scoped destinations retain one parent DPS authority.
    """
    extra=tuple(extra);selected=[];roots=list(extra)
    for attention in attentions:
        scratch=getattr(attention,'boundary_scratch_names',None)
        if scratch is None:continue
        names=tuple(scratch());cached=attention.destinations.cached_buffers(names)
        if not cached:continue
        selected.append(attention);roots.extend(cached);roots.extend(attention.tensors)
    if not selected:return extra
    unique=tuple({id(value):value for value in roots}.values())
    leaves=tuple(boundary(unique))
    if len(unique)!=len(leaves) or any(a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device
            for a,b in zip(unique,leaves,strict=True)):
        raise ValueError('attention scratch boundary changed its tensor contract')
    mapping=dict(zip(map(id,unique),leaves,strict=True))
    for attention in selected:attention.rebind(mapping)
    for attention in selected:
        values=attention.destinations.values
        values.update({name:mapping.get(id(value),value) for name,value in values.items()})
    release_attention_boundary_scratch(selected,retired_tensors=leaves)
    return tuple(mapping[id(value)] for value in extra)


def retire_completed_layer_destinations(owner, attention, *, boundary, extra=()):
    """Apply the original completed-layer storage policy at a proven join."""
    if not attention.destinations.cached_buffers(attention.boundary_scratch_names()):
        raise RuntimeError('Completed layer destination lifetime requires its actual attention boundary')
    # One-time ThreeFry state destinations are initialized once, not recur ports.
    names = tuple(name for name, value in owner.values.items()
                  if value.dtype != torch.int32 or tuple(value.shape) != (32, 32))
    roots = owner.cached_buffers(names)
    leaves = retire_attention_boundary_scratch((attention,), boundary=boundary, extra=(*extra, *roots))
    # Returned activations, gradients and saved checkpoints retain their aliases.
    released = owner.release_after_boundary(names, retired_tensors=leaves)
    return leaves[:len(extra)], len(released)


class _ScopedDenseDestinations(DenseDestinations):
    def __init__(self, parent, prefix):
        if not isinstance(parent, DenseDestinations) or not isinstance(prefix, str) or not prefix:
            raise ValueError('scoped destinations need one typed parent and explicit prefix')
        self.parent, self.prefix = parent, prefix
        self.device, self.namespace = parent.device, parent.namespace

    @property
    def values(self):
        return self.parent.values

    @property
    def compiled_expression_profile(self):
        return self.parent.compiled_expression_profile

    @property
    def scalar_boundary_retirement_enabled(self):
        return self.parent.scalar_boundary_retirement_enabled

    def enable_completed_scalar_retirement(self):
        return self.parent.enable_completed_scalar_retirement()

    def buffer(self, name, shape, dtype=torch.bfloat16):
        return self.parent.buffer(self.prefix + '.' + name, shape, dtype)

    def rebind_after_boundary(self,name,*,source,replacement,retired_tensors):
        return self.parent.rebind_after_boundary(self.prefix+'.'+name,source=source,
            replacement=replacement,retired_tensors=retired_tensors)

    def release_after_boundary(self,names,*,retired_tensors):
        return self.parent.release_after_boundary((self.prefix+'.'+name for name in names),retired_tensors=retired_tensors)

    def boundary_release_provenance(self):
        return self.parent.boundary_release_provenance()

    def cached_buffers(self,names):
        return self.parent.cached_buffers((self.prefix+'.'+name for name in names))

    def release_all_after_boundary(self,*,retired_tensors):
        return self.parent.release_all_after_boundary(retired_tensors=retired_tensors)


@dataclass(frozen=True)
class DenseProjectionCheckpoint:
    source: torch.Tensor
    rank_hidden: torch.Tensor
    lora_a: torch.Tensor
    lora_b: torch.Tensor
    generation: int


class DenseProjectionOwner:
    def boundary_tensors(self):
        values=[v for v in (self.weight,self.bias,self.a,self.b)if v is not None]
        if self.pending is not None:
            p=self.pending;values.extend((p.source,p.rank_hidden,p.lora_a,p.lora_b))
        return tuple(values)

    def rebind_leaves(self,mapping):
        from dataclasses import replace
        leaf=lambda value:None if value is None else mapping[id(value)]
        self.weight,self.bias,self.a,self.b=map(leaf,(self.weight,self.bias,self.a,self.b))
        if self.pending is not None:
            p=self.pending
            self.pending=replace(p,source=leaf(p.source),rank_hidden=leaf(p.rank_hidden),
                lora_a=leaf(p.lora_a),lora_b=leaf(p.lora_b))

    def __init__(self,projection: DenseProjectionState,*,tokens,device,destinations,
                 reference_base_width=None,reference_rank_width=None,shared_frozen_from=None):
        if projection.dora_magnitude is not None:
            raise ValueError('DoRA requires its actual multi-branch projection/adjoint owner')
        if getattr(projection,'lora_dropout_source_module',None)is not None:
            raise ValueError('LoRA input dropout requires its actual coefficient-aware projection owner')
        self.projection = projection
        self.tokens = tokens
        self.device = torch.device(device)
        self.destinations = destinations
        self.outputs,self.inputs = projection.weight_out_in.shape
        self.logical_rank = projection.logical_rank
        from .physical_geometry import RankGeometry
        self.physical_rank = RankGeometry(self.logical_rank).physical_rank
        self.reference_base_width = self.outputs if reference_base_width is None else reference_base_width
        self.reference_rank_width = self.logical_rank if reference_rank_width is None else reference_rank_width
        if (self.device.type not in ('cpu','xla') or self.device != destinations.device
                or any(v <= 0 or v%32 for v in (tokens,self.inputs,self.outputs))
                or self.logical_rank <= 0
                or any(isinstance(v,bool) or not isinstance(v,int) or v <= 0
                       for v in (self.reference_base_width,self.reference_rank_width))
                or not math.isfinite(projection.lora_scale) or projection.lora_scale <= 0):
            raise ValueError('dense projection requires tiled B1 tokens/features and positive logical rank')
        # One immutable frozen upload. Do not retain another whole packed
        # frozen stream or a physically materialized W.T on this 32GB host.
        if shared_frozen_from is None:
            from .segmented_resident_engine import stream_initialized_input
            self.weight = stream_initialized_input('dense.projection.weight', projection.weight_out_in, self.device)
            self.bias = (None if projection.bias is None else
                         stream_initialized_input('dense.projection.bias', projection.bias, self.device))
        else:
            if (not isinstance(shared_frozen_from,DenseProjectionOwner)
                    or shared_frozen_from.projection is not projection or shared_frozen_from.device!=self.device):
                raise ValueError('shared frozen projection must have the same canonical owner and device')
            self.weight,self.bias=shared_frozen_from.weight,shared_frozen_from.bias
        self.a = self.b = None
        self.generation = 0
        self.pending = None
        self.adjoint_device_leaves = False
        self.adjoint_device_leaf_calls = 0
        self.reference_input_gradient_columns = None
        self.reference_forward_input_group = None
        self.forward_program = self.backward_program = None
        if self.device.type == 'xla':
            from tt_finetune.kernels.tt_lang_native_lora_o_path import build_tt_lang_native_lora_o_path
            from tt_finetune.kernels.tt_lang_native_frozen_lora_backward import build_tt_lang_native_frozen_lora_backward
            from .native_l1_plan import normal_l1_cb_budget
            # Default widths describe an independent fused/ordinary pair.
            # Separate-QKV consumers explicitly supply their effective shared
            # input group widths: R128 unity scale must not use the isolated
            # rank schedule just because operands are native-owned separately.
            self.forward_program = build_tt_lang_native_lora_o_path(tokens=tokens,
                hidden_features=self.inputs,output_features=self.outputs,logical_rank=self.logical_rank,
                scale=projection.lora_scale,memory_mode='all_dram',fused_bf16_epilogue=True,has_bias=self.bias is not None,
                epilogue_cb_ceiling=normal_l1_cb_budget(),
                rank_k_tiles_per_phase=interleaved_matmul_k_phase(rows=tokens,reduction=self.inputs,
                    columns=self.reference_rank_width),
                base_k_tiles_per_phase=interleaved_matmul_k_phase(rows=tokens,reduction=self.inputs,
                    columns=self.reference_base_width))
            self.backward_program = build_tt_lang_native_frozen_lora_backward(tokens=tokens,
                input_features=self.inputs,output_features=self.outputs,physical_rank=self.physical_rank,
                logical_rank=self.logical_rank,scale=projection.lora_scale,
                use_saved_rank=True,private_memory='clone')

    def bind_forward_input_group(self, base_columns, rank_columns):
        """Bind an observed common-LHS context before any forward/state refresh.

        Same-phase bindings keep the identical old program. No concatenated
        weights, extra computation, changed arithmetic or live rebinding.
        """
        if (type(base_columns) is not int or type(rank_columns) is not int
                or not self.outputs <= base_columns <= 262144 or base_columns % 32
                or not self.logical_rank <= rank_columns <= 262144):
            raise ValueError('forward input group requires represented actual projection widths')
        if (self.reference_forward_input_group is not None or self.pending is not None
                or self.generation != 0 or self.a is not None or self.b is not None):
            raise RuntimeError('forward input grouping requires an unbound initial idle owner')
        phase = lambda columns: interleaved_matmul_k_phase(rows=self.tokens,
            reduction=self.inputs, columns=columns)
        if self.device.type == 'xla' and (phase(base_columns) != phase(self.reference_base_width)
                or phase(rank_columns) != phase(self.reference_rank_width)):
            from tt_finetune.kernels.tt_lang_native_lora_o_path import build_tt_lang_native_lora_o_path
            from .native_l1_plan import normal_l1_cb_budget
            self.forward_program = build_tt_lang_native_lora_o_path(tokens=self.tokens,
                hidden_features=self.inputs, output_features=self.outputs, logical_rank=self.logical_rank,
                scale=self.projection.lora_scale, memory_mode='all_dram',fused_bf16_epilogue=True, has_bias=self.projection.bias is not None,
                epilogue_cb_ceiling=normal_l1_cb_budget(),
                rank_k_tiles_per_phase=phase(rank_columns), base_k_tiles_per_phase=phase(base_columns))
        self.reference_base_width, self.reference_rank_width = base_columns, rank_columns
        self.reference_forward_input_group = (base_columns, rank_columns)

    def bind_input_gradient_group(self, reference_columns):
        """Bind one actual shared-gradient group before the first state boundary.

        Default and same-phase owners retain their exact historical program.
        This is a numerical context, not permission to widen stored tensors or
        concatenate weights. The semantic caller must establish the group.
        """
        if (type(reference_columns) is not int or reference_columns < self.inputs
                or reference_columns % 32 or reference_columns > 262144):
            raise ValueError('shared input-gradient width must be a represented tiled group')
        if (self.reference_input_gradient_columns is not None or self.pending is not None
                or self.generation != 0 or self.a is not None or self.b is not None):
            raise RuntimeError('shared input-gradient binding requires an unbound initial idle owner')
        options = self._input_gradient_group_options(reference_columns)
        if self.device.type == 'xla' and options:
            from tt_finetune.kernels.tt_lang_native_frozen_lora_backward import build_tt_lang_native_frozen_lora_backward
            self.backward_program = build_tt_lang_native_frozen_lora_backward(tokens=self.tokens,
                input_features=self.inputs,output_features=self.outputs,physical_rank=self.physical_rank,
                logical_rank=self.logical_rank,scale=self.projection.lora_scale,
                use_saved_rank=True,private_memory='clone',**options)
        self.reference_input_gradient_columns = reference_columns

    def _input_gradient_group_options(self, reference_columns=None):
        columns = self.reference_input_gradient_columns if reference_columns is None else reference_columns
        if columns is None:
            return {}
        phase = lambda width: interleaved_matmul_k_phase(rows=self.tokens,
            reduction=self.outputs, columns=width)
        selected, options = phase(columns), {}
        if selected != phase(self.inputs):
            options['input_gradient_reference_columns'] = columns
        # With unity scaling, the SAME output gradient also multiplies B.
        # Its standalone R73/R128 shape can select K1 while the actual
        # shared O/down group selects K2. R8/R32 same-phase owners keep their
        # historical descriptors, identities and BF16 arrival boundaries.
        if float(torch.tensor(self.projection.lora_scale,dtype=torch.bfloat16,device='cpu')) == 1. and selected != phase(self.logical_rank):
            options['rank_gradient_reference_columns'] = columns
        return options

    def refresh(self,logical_state):
        if self.pending is not None:
            raise RuntimeError('cannot change projection state before consuming its backward')
        a,b = (logical_state[n] for n in (self.projection.a_parameter_name,self.projection.b_parameter_name))
        if (a.shape != (self.logical_rank,self.inputs) or b.shape != (self.outputs,self.logical_rank)
                or a.dtype != torch.bfloat16 or b.dtype != a.dtype
                or a.device != self.device or b.device != self.device):
            raise ValueError('dense projection must refresh from its exact current logical A/B')
        self.a,self.b = a,b
        name=self.projection.trainable_bias_parameter_name
        if name is not None:
            bias=logical_state[name]
            if bias.shape!=(self.outputs,)or bias.dtype!=a.dtype or bias.device!=self.device:
                raise ValueError('dense trainable bias must refresh from its current original vector')
            self.bias=bias
        self.generation += 1

    def bind_adjoint_device_leaves(self):
        """Own a compiled caller's completed BF16 adjoint edges, not new math.

        This is an explicit construction-time contract. Default projections
        retain their historical root/lifetime behavior exactly.
        """
        if (self.device.type != 'xla' or self.generation != 0 or self.pending is not None
                or self.adjoint_device_leaves or self.adjoint_device_leaf_calls):
            raise RuntimeError('adjoint device leaves require an unbound idle XLA projection')
        self.adjoint_device_leaves = True

    def _retire_adjoint_device_edges(self,saved,gradient,dx,da,db,accumulated,dbias=None):
        from .segmented_resident_engine import _device_data_leaves
        # Retire the SAME current parameter generation, saved primals and
        # incoming gradient with their completed native outputs. No clone,
        # conversion, CPU read, arithmetic or new destination bank is added.
        roots=(dx,da,db,*((dbias,)if dbias is not None else ()),gradient,saved.source,saved.rank_hidden,saved.lora_a,saved.lora_b)
        if accumulated is not None:
            roots=(*roots,accumulated)
        leaves=tuple(_device_data_leaves(roots,allow_materialized_aliases=True))
        if len(leaves)!=len(roots) or any(a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device
                for a,b in zip(roots,leaves)):
            raise RuntimeError('projection adjoint retirement changed its current edge ABI')
        self.adjoint_device_leaf_calls += 1
        return leaves[:3]if dbias is None else leaves[:4]

    def _buffer(self,name,shape):
        return self.destinations.buffer(self.projection.path+'.'+name,shape)

    def bucket_scratch_names(self):
        """The fully written destinations of the stock forward and adjoint."""
        return tuple(self.projection.path + '.' + name
                     for name in ('output', 'rank', 'dx', 'da', 'db'))

    @torch.no_grad()
    def forward(self,source,*,save_backward=True,complete_written_destinations=False):
        if self.a is None or self.pending is not None:
            raise RuntimeError('projection needs current state and an idle backward lifetime')
        if (source.shape != (self.tokens,self.inputs) or source.dtype != torch.bfloat16
                or source.device != self.device):
            raise ValueError('dense projection source differs from its physical token/feature geometry')
        if self.device.type == 'xla':
            output,rank = self.forward_program(source,self.weight,
                F.pad(self.a,(0,0,0,self.physical_rank-self.logical_rank)),
                F.pad(self.b,(0,self.physical_rank-self.logical_rank)),
                *((self.bias.reshape(1,-1),) if self.bias is not None else ()),
                self._buffer('output',(self.tokens,self.outputs)),
                self._buffer('rank',(self.tokens,self.physical_rank)))
            if complete_written_destinations:
                from .segmented_resident_engine import bind_symbolic_auxiliary_outputs

                bind_symbolic_auxiliary_outputs((output, rank))
            rank = rank[:,:self.logical_rank]
        else:
            rank = F.linear(source,self.a)
            output = F.linear(source,self.weight,self.bias)+F.linear(rank,self.b)*self.projection.lora_scale
        if save_backward:
            self.pending = DenseProjectionCheckpoint(source,rank,self.a,self.b,self.generation)
        return output

    @torch.no_grad()
    def backward(self,gradient,*,accumulated=None,adapter_gradient_first=False):
        saved = self.pending
        if saved is None or saved.generation != self.generation:
            raise RuntimeError('dense backward requires the unchanged current projection forward')
        if type(adapter_gradient_first) is not bool:
            raise ValueError('projection branch arrival selection must be an explicit Boolean')
        if (gradient.shape != (self.tokens,self.outputs) or gradient.dtype != torch.bfloat16
                or gradient.device != self.device):
            raise ValueError('dense output gradient differs from its saved projection')
        if accumulated is not None and (accumulated.shape != saved.source.shape
                or accumulated.dtype != saved.source.dtype or accumulated.device != self.device):
            raise ValueError('accumulated dense input gradient differs from its saved source')
        if self.device.type == 'xla':
            operation = self.backward_program
            if accumulated is not None or adapter_gradient_first:
                from tt_finetune.kernels.tt_lang_native_frozen_lora_backward import build_tt_lang_native_frozen_lora_backward
                operation = build_tt_lang_native_frozen_lora_backward(tokens=self.tokens,
                    input_features=self.inputs,output_features=self.outputs,physical_rank=self.physical_rank,
                    logical_rank=self.logical_rank,scale=self.projection.lora_scale,
                    use_saved_rank=True,private_memory='clone',accumulate_input_gradient=accumulated is not None,
                    **({'adapter_gradient_first':True} if adapter_gradient_first else {}),
                    **self._input_gradient_group_options())
            dx,da,db = operation(saved.source,gradient,self.weight,saved.lora_a,saved.lora_b,
                saved.rank_hidden,*((accumulated,) if accumulated is not None else ()),self._buffer('dx',saved.source.shape),
                self._buffer('da',saved.lora_a.shape),self._buffer('db',saved.lora_b.shape))
        else:
            scaled = gradient*self.projection.lora_scale
            dh = scaled@saved.lora_b
            db = (saved.rank_hidden.T@scaled).T.contiguous()
            da = (saved.source.T@dh).T.contiguous()
            base = gradient@self.weight
            adapter = dh@saved.lora_a
            first,second = (adapter,base) if adapter_gradient_first else (base,adapter)
            if accumulated is not None:
                first = accumulated+first
            dx = first+second
        dbias=(gradient.sum(dim=[0],keepdim=True).view(self.outputs)
            if self.projection.trainable_bias_parameter_name is not None else None)
        if self.adjoint_device_leaves:
            values=self._retire_adjoint_device_edges(saved,gradient,dx,da,db,accumulated,dbias)
            dx,da,db=values[:3]
            if dbias is not None:dbias=values[3]
        named={self.projection.a_parameter_name:da,self.projection.b_parameter_name:db}
        if self.projection.trainable_bias_parameter_name is not None:
            # Bias receives the original, unscaled base-output adjoint. This
            # source expression remains compiled TT math, never a HOST sum.
            named[self.projection.trainable_bias_parameter_name]=dbias
        self.pending = None
        return dx,named
