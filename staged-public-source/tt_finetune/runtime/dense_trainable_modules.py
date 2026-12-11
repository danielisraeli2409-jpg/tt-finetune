"""Isolated trainable-module foundation; no Native/public admission.

Observe the actual selected callable, including PEFT modules_to_save and the
existing tail-row wrappers. Replay uses the existing typed expression lifetime
owner. Existing BF16 embedding VJP remains literal aten.embedding_dense_backward.
The missing FP32 embedding contract has an explicit ordered-word device owner;
no BF16 cast or CPU fallback. HOST agreement is not TT acceptance.
"""
from dataclasses import dataclass, field, replace
import hashlib
import json

import torch

from .dense_input_edges import _isolated_modules
from .dense_projection_expression import (
    ProjectionExpression, ProjectionExpressionOwner, ProjectionNode, _OPS,
    _Record, _decode,
)


_MODULE_OPS = {**_OPS, **{str(op): op for op in (
    torch.ops.aten.embedding.default,
    torch.ops.aten.embedding_dense_backward.default,
    torch.ops.aten.clamp.default,
    torch.ops.aten.ge.Scalar,
    torch.ops.aten.native_layer_norm.default,
    torch.ops.aten.native_layer_norm_backward.default,
    torch.ops.aten.pow.Tensor_Scalar,
    torch.ops.aten.mean.dim,
    torch.ops.aten.rsqrt.default,
    torch.ops.aten.mul.Scalar,
    torch.ops.aten.div.Scalar,
)}}
_MODULE_DTYPES = (torch.bfloat16, torch.float32, torch.int32, torch.int64, torch.bool)


def _portable_metadata(value):
    """Serialize operator type metadata without changing the executable tape."""
    if isinstance(value,(torch.dtype,torch.layout,torch.memory_format,torch.device)):
        return str(value)
    if isinstance(value,dict):
        return {key:_portable_metadata(item)for key,item in value.items()}
    if isinstance(value,(tuple,list)):
        return type(value)(_portable_metadata(item)for item in value)
    if value is None or isinstance(value,(str,int,float,bool)):
        return value
    raise TypeError('Unexpected executable object in module provenance: '+type(value).__name__)


@dataclass(frozen=True)
class TrainableParameter:
    name: str
    aliases: tuple[str, ...]
    shape: tuple[int, ...]
    dtype: torch.dtype
    value: object


@dataclass(frozen=True)
class ModuleTupleNode(ProjectionNode):
    """ONE original multi-result op, with individually owned tensor outputs."""
    outputs: tuple


def _output_indices(node):
    return tuple(item[0] for item in node.outputs if item is not None) if isinstance(node, ModuleTupleNode) else (node.index,)


def trainable_parameter_inventory(module, *, prefix=""):
    """Enumerate actual optimizer Parameters once, retaining tied aliases.

    Distinct Parameter objects are never merged just because they share bytes.
    No source values are copied, initialized or converted.
    """
    entries = {}
    for name, parameter in module.named_parameters(remove_duplicate=False):
        if not parameter.requires_grad:
            continue
        name = f"{prefix}.{name}" if prefix else name
        if parameter.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("Trainable parameter needs an explicit original precision owner")
        item = entries.setdefault(id(parameter), [parameter, []])
        item[1].append(name)
    return tuple(TrainableParameter(names[0], tuple(names), tuple(value.shape),
                                   value.dtype, value)
                 for value, names in entries.values())


class _ModuleRecord(_Record):
    """Same scalar/tensor encoding, with explicit integer embedding ports."""
    def __init__(self, roots, *, tuple_dtypes=None, allow_abstract_tuple_metadata=False):
        super().__init__(roots)
        self.tuple_dtypes = dict(tuple_dtypes or {})
        self.observed_tuple_dtypes = {}
        self.allow_abstract_tuple_metadata = allow_abstract_tuple_metadata
        self.abstract_tuple_metadata = set()

    def _tuple_metadata(self, name, args, kwargs, output):
        """Select result precision from an explicit source profile or CPU op.

        Meta LayerNorm statistics are FP32 even when this installed CPU kernel
        returns BF16. Never cast runtime results to conceal that difference.
        A bounded, zero-input operation observes CPU result *types* only. TT
        callers must supply their own source-qualified tuple dtype profile.
        """
        profile = self.tuple_dtypes.get(name)
        if (profile is None and name == 'aten.native_layer_norm.default'
                and self.allow_abstract_tuple_metadata):
            # An outer composed observation describes topology only. Its real
            # high-level Source norm owner supplies the numerical tuple and
            # VJP; these Meta tuple types are NEVER a replay authority.
            self.abstract_tuple_metadata.add(name)
            return output
        if profile is None and name == 'aten.native_layer_norm.default':
            from torch.utils._python_dispatch import _disable_current_modes
            x, normalized, weight, bias, epsilon = args
            if any(type(n)is not int or n<1 for n in normalized):
                raise ValueError('LayerNorm metadata requires its actual normalized geometry')
            # Preserve the true reduction width but only one normalized row.
            # No actual model/activation values, RNG or gradients are consumed.
            import math
            if math.prod(normalized)>1024*1024:
                raise ValueError('Large normalization metadata needs an explicit source tuple profile')
            with _disable_current_modes(), torch.no_grad():
                probe=torch.zeros((1,)* (x.ndim-len(normalized))+tuple(normalized),dtype=x.dtype)
                pw=None if weight is None else torch.ones(tuple(weight.shape),dtype=weight.dtype)
                pb=None if bias is None else torch.zeros(tuple(bias.shape),dtype=bias.dtype)
                profile=tuple(v.dtype if v is not None else None for v in _MODULE_OPS[name](probe,normalized,pw,pb,epsilon))
        if profile is None:
            return output
        if len(profile)!=len(output):
            raise ValueError('Explicit tuple source metadata changes output arity')
        if any((value is None)!=(dtype is None)or(dtype is not None and dtype not in _MODULE_DTYPES)
               for value,dtype in zip(output,profile,strict=True)):
            raise ValueError('Tuple source profile changes optional outputs or uses an unknown dtype')
        self.observed_tuple_dtypes[name]=tuple(profile)
        from torch.utils._python_dispatch import _disable_current_modes
        with _disable_current_modes():
            return tuple(None if value is None else torch.empty_like(value,dtype=dtype)
                         for value,dtype in zip(output,profile,strict=True))

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        name, kwargs = str(op), kwargs or {}
        if name not in _MODULE_OPS or op._schema.is_mutable:
            raise ValueError("Trainable module needs an explicit owner for " + name)
        if name == "aten._to_copy.default":
            if (set(kwargs) - {"dtype", "memory_format", "device", "layout"}
                    or kwargs.get("device", args[0].device) not in (None, args[0].device)
                    or kwargs.get("layout", args[0].layout) not in (None, args[0].layout)):
                raise ValueError("Module casts cannot change device or layout")
        encoded_args = tuple(self.encode(value) for value in args)
        encoded_kwargs = tuple((key, self.encode(value)) for key, value in kwargs.items())
        output = op(*args, **kwargs)
        if isinstance(output, tuple):
            output=self._tuple_metadata(name,args,kwargs,output)
            descriptors=[]
            for value in output:
                if value is None:
                    descriptors.append(None)
                    continue
                if (not isinstance(value,torch.Tensor)or value.device.type!='meta'
                        or value.dtype not in _MODULE_DTYPES):
                    raise ValueError('Module tuple output requires explicit typed metadata tensors')
                descriptors.append((self.next_index,tuple(value.shape),value.dtype))
                self.tags[id(value)]=self.next_index;self.next_index+=1;self.retained.append(value)
            first=next((item for item in descriptors if item is not None),None)
            if first is None:raise ValueError('Module tuple operation has no tensor result')
            self.nodes.append(ModuleTupleNode(first[0],name,encoded_args,encoded_kwargs,
                first[1],first[2],tuple(descriptors)))
        else:
            if (not isinstance(output, torch.Tensor) or output.device.type != "meta"
                    or output.dtype not in _MODULE_DTYPES):
                raise ValueError("Module observation needs explicitly typed metadata tensors")
            self.nodes.append(ProjectionNode(self.next_index, name, encoded_args,
                                             encoded_kwargs, tuple(output.shape), output.dtype))
            self.tags[id(output)] = self.next_index
            self.next_index += 1
            self.retained.append(output)
        return output


@dataclass(frozen=True)
class TrainableModuleExpression:
    expression: ProjectionExpression
    parameter_ports: tuple[tuple[str, str], ...]
    frozen_ports: tuple[tuple[str, object], ...]
    source_parameter_order: tuple[str, ...]
    source_kind: str
    tuple_result_dtypes: tuple = ()
    source_root_strides: tuple = ()
    abstract_tuple_metadata: tuple = ()
    runtime_ports: tuple = ()
    # Non-executable identity metadata; excluded from provenance/expression hashes.
    frozen_source_origins: tuple = field(default=(), compare=False, repr=False)
    source_literal_contracts: tuple = field(default=(), compare=False, repr=False)

    def provenance(self):
        metadata = dict(contract="ACTUAL_TRAINABLE_MODULE_METADATA_TAPE_V1",
                    source_kind=self.source_kind,
                    parameter_ports=self.parameter_ports,
                    source_parameter_order=self.source_parameter_order,
                    tuple_result_dtypes=self.tuple_result_dtypes,
                    source_root_strides=self.source_root_strides,
                    expression=self.expression.provenance(),
                    no_fake_adapter_rank=True, public_admission=False,
                    native_numerical_accepted=False, physical_accepted=False)
        if self.source_literal_contracts:
            metadata['source_literal_contracts']=self.source_literal_contracts
        if self.abstract_tuple_metadata:
            metadata.update(abstract_tuple_metadata=self.abstract_tuple_metadata,
                literal_execution_permitted=False,
                tuple_authority='ABSTRACT_TOPOLOGY_ONLY_HIGH_LEVEL_SOURCE_OWNER_REQUIRED')
        if self.runtime_ports:
            metadata['runtime_ports']=self.runtime_ports
        from .dense_fp32_embedding import fp32_embedding_profiles
        profiles=fp32_embedding_profiles(self.expression)
        if profiles:metadata['typed_module_execution_profiles']=profiles
        return _portable_metadata(metadata)


def _prune_unused_roots(expression):
    """Drop registered-but-unread operands, preserving the literal op tape.

    PEFT modules_to_save retains an inactive original_module. Uploading its
    complete weight alongside the evolving active copy wastes device memory.
    Only roots absent from ALL recorded reads/results/saves are removed.
    """
    count=len(expression.root_names)
    used={0,count-1,expression.output_index,*expression.saved_indices,
          *(index for _,index in expression.gradient_indices)}
    for node in (*expression.forward_nodes,*expression.backward_nodes):used.update(node.references)
    keep=tuple(index for index in range(count)if index in used)
    if len(keep)==count:return expression
    mapping={index:new for new,index in enumerate(keep)}
    cursor=len(keep)
    for node in (*expression.forward_nodes,*expression.backward_nodes):
        for index in _output_indices(node):mapping[index]=cursor;cursor+=1
    def encoded(value):
        kind,item=value
        if kind=='tensor':return kind,mapping[item]
        if kind in('tuple','list'):return kind,tuple(encoded(child)for child in item)
        return value
    def reindex(node):
        changes=dict(index=mapping[node.index],args=tuple(encoded(value)for value in node.args),
            kwargs=tuple((name,encoded(value))for name,value in node.kwargs))
        if isinstance(node,ModuleTupleNode):
            changes['outputs']=tuple(None if item is None else(mapping[item[0]],item[1],item[2])for item in node.outputs)
        return replace(node,**changes)
    return replace(expression,root_names=tuple(expression.root_names[index]for index in keep),
        root_shapes=tuple(expression.root_shapes[index]for index in keep),
        root_dtypes=tuple(expression.root_dtypes[index]for index in keep),
        forward_nodes=tuple(map(reindex,expression.forward_nodes)),
        backward_nodes=tuple(map(reindex,expression.backward_nodes)),
        output_index=mapping[expression.output_index],
        gradient_indices=tuple((name,mapping[index])for name,index in expression.gradient_indices),
        saved_indices=tuple(mapping[index]for index in expression.saved_indices))


def observe_trainable_module(module, *, input_shape, input_dtype, output_shape,
                             output_dtype, prefix="", tuple_result_dtypes=None,input_stride=None,
                             allow_frozen=False, allow_abstract_tuple_metadata=False,
                             runtime_buffers=()):
    """Record one real input/output callable and every actual trainable VJP.

    Explicit output metadata avoids executing the callable twice. Integer IDs
    have no invented gradient. Frozen Parameters and registered buffers are
    explicit roots, including the old tail-selector buffer.
    """
    if (not isinstance(input_shape, tuple) or not input_shape
            or not isinstance(output_shape, tuple) or not output_shape
            or any(type(n) is not int or n < 1 for n in (*input_shape, *output_shape))
            or input_dtype not in _MODULE_DTYPES or output_dtype not in (torch.bfloat16, torch.float32)):
        raise ValueError("Trainable module requires complete positive typed caller geometry")
    if type(allow_abstract_tuple_metadata)is not bool:
        raise ValueError('Abstract tuple metadata must be an explicit topology-only caller choice')
    inventory = trainable_parameter_inventory(module, prefix=prefix)
    if type(allow_frozen)is not bool:raise ValueError('Frozen module observation must be an explicit caller choice')
    if not inventory and not allow_frozen:
        raise ValueError("Trainable module must own at least one actual trainable Parameter")
    view = _isolated_modules(module)
    input_grad = input_dtype in (torch.bfloat16, torch.float32)
    if input_stride is not None and (not isinstance(input_stride,tuple)or len(input_stride)!=len(input_shape)
            or any(type(n)is not int or n<0 for n in input_stride)):
        raise ValueError('Module input stride must describe its actual source tensor')
    source = (torch.empty(input_shape,device='meta',dtype=input_dtype,requires_grad=input_grad)
        if input_stride is None else torch.empty_strided(input_shape,input_stride,
            device='meta',dtype=input_dtype,requires_grad=input_grad))
    root_values, root_names = [source], ["input"]
    gradient_values = [source] if input_grad else []
    gradient_names = ["input"] if input_grad else []
    replacements, parameter_ports, frozen_ports, frozen_origins = {}, [], [], []
    buffers=dict(module.named_buffers(remove_duplicate=False))
    runtime_by_identity={};runtime_ports=[]
    for role,name,value in runtime_buffers:
        if (not isinstance(role,str)or not role or role in ('input','output_gradient')
                or role.startswith(('parameter::','buffer::'))
                or name not in buffers or buffers[name]is not value
                or id(value)in runtime_by_identity or any(role==r for r,_ in runtime_ports)
                or value.requires_grad or value.dtype not in(torch.bfloat16,torch.float32)):
            raise ValueError('Module runtime input requires a unique actual nontrainable typed buffer')
        runtime_by_identity[id(value)]=role
        runtime_ports.append((role,name))
    by_identity = {}
    for kind, iterator in (("parameter", module.named_parameters(remove_duplicate=False)),
                           ("buffer", module.named_buffers(remove_duplicate=False))):
        for name, value in iterator:
            key = (kind, id(value))
            if key in by_identity:
                replacements[name] = by_identity[key][1]
                continue
            if value.dtype not in _MODULE_DTYPES or (kind == "parameter" and value.requires_grad
                                                     and value.dtype not in (torch.bfloat16, torch.float32)):
                raise ValueError("Unrepresented trainable-module root dtype")
            runtime_role=runtime_by_identity.get(id(value))if kind=='buffer'else None
            role = runtime_role or f"{kind}::{name}"
            trainable = kind == "parameter" and value.requires_grad
            shadow = torch.empty_strided(tuple(value.shape),tuple(value.stride()),device='meta',
                dtype=value.dtype,requires_grad=trainable)
            root_names.append(role)
            root_values.append(shadow)
            replacements[name] = shadow
            by_identity[key] = (role, shadow)
            if trainable:
                logical_name = f"{prefix}.{name}" if prefix else name
                parameter_ports.append((role, logical_name))
                gradient_names.append(role)
                gradient_values.append(shadow)
            elif runtime_role is None:
                frozen_ports.append((role, value.detach()))
                frozen_origins.append((role, value if kind == "parameter" else None))
    gradient = torch.empty(output_shape, device="meta", dtype=output_dtype)
    root_names.append("output_gradient")
    root_values.append(gradient)
    record = _ModuleRecord(root_values,tuple_dtypes=tuple_result_dtypes,
        allow_abstract_tuple_metadata=allow_abstract_tuple_metadata)
    with torch.random.fork_rng(devices=[]), torch.enable_grad(), record:
        output = torch.func.functional_call(view, replacements, (source,), strict=True)
        if not isinstance(output, torch.Tensor) or tuple(output.shape) != output_shape or output.dtype != output_dtype:
            raise ValueError("Actual module output differs from declared caller metadata")
        end = len(record.nodes)
        output_index = record.tags[id(output)]
        gradients = torch.autograd.grad(output, tuple(gradient_values), gradient)if gradient_values else ()
        gradient_indices = tuple((name, record.tags[id(value)])
                                 for name, value in zip(gradient_names, gradients, strict=True))
    forward, backward = tuple(record.nodes[:end]), tuple(record.nodes[end:])
    produced = {index for node in backward for index in _output_indices(node)}
    needed = set().union(*(node.references for node in backward)) - produced - {len(root_values) - 1}
    needed.update(index for _, index in gradient_indices if index not in produced and index != len(root_values) - 1)
    expression = ProjectionExpression(tuple(root_names), tuple(tuple(value.shape) for value in root_values),
        tuple(value.dtype for value in root_values), forward, backward, output_index,
        gradient_indices, tuple(sorted(needed)), "")
    expression=_prune_unused_roots(expression)
    if any(role not in expression.root_names for role,_ in runtime_ports):
        raise ValueError('Declared module runtime buffer is not read by the actual source callable')
    if runtime_ports:
        expression=replace(expression,runtime_input_names=tuple(role for role,_ in runtime_ports))
    frozen_ports=tuple((name,value)for name,value in frozen_ports if name in expression.root_names)
    root_strides=tuple((name,tuple(value.stride()))for name,value in zip(root_names,root_values,strict=True)
                      if name in expression.root_names)
    digest_metadata=dict(expression=expression.provenance(),source_root_strides=root_strides)
    if runtime_ports:digest_metadata['runtime_ports']=tuple(runtime_ports)
    if record.abstract_tuple_metadata:
        digest_metadata['abstract_tuple_metadata']=tuple(sorted(record.abstract_tuple_metadata))
    digest = hashlib.sha256(json.dumps(digest_metadata,sort_keys=True,default=str).encode()).hexdigest()
    expression = replace(expression, sha256=digest)
    from .native_compact_token_row_family import source_literal_contracts
    literal_contracts=tuple(item for item in source_literal_contracts(module,roles=expression.root_names)if item['role']in expression.root_names)
    return TrainableModuleExpression(expression, tuple(parameter_ports), tuple(frozen_ports),
        tuple(item.name for item in inventory), type(module).__module__ + "." + type(module).__qualname__,
        tuple(sorted(record.observed_tuple_dtypes.items())),
        root_strides,tuple(sorted(record.abstract_tuple_metadata)),tuple(runtime_ports),
        frozen_source_origins=tuple((role,value)for role,value in frozen_origins if role in expression.root_names),
        source_literal_contracts=literal_contracts)


class _ModuleReplay(ProjectionExpressionOwner):
    def _execute(self, nodes, bindings, *, input_arrival=None):
        for node in nodes:
            if isinstance(node,ModuleTupleNode):
                value=_MODULE_OPS[node.operator](*(_decode(arg,bindings,self.device)for arg in node.args),
                    **{name:_decode(arg,bindings,self.device)for name,arg in node.kwargs})
                if not isinstance(value,tuple)or len(value)!=len(node.outputs):
                    raise ValueError('Module tuple replay changed its original result arity')
                for descriptor,tensor in zip(node.outputs,value,strict=True):
                    if descriptor is None:
                        if tensor is not None:raise ValueError('Module tuple optional result changed')
                    else:
                        index,shape,dtype=descriptor
                        if (not isinstance(tensor,torch.Tensor)or tuple(tensor.shape)!=shape
                                or tensor.dtype!=dtype or tensor.device!=self.device):
                            raise ValueError('Module tuple replay changed original typed result metadata')
                        bindings[index]=tensor
                continue
            if node.operator in _OPS:
                super()._execute((node,), bindings, input_arrival=input_arrival)
                continue
            if input_arrival is not None and node.index == input_arrival[0]:
                raise ValueError("A trainable-module extension cannot invent an input arrival join")
            args=tuple(_decode(arg,bindings,self.device)for arg in node.args)
            kwargs={name:_decode(arg,bindings,self.device)for name,arg in node.kwargs}
            if (self.device.type=='xla' and node.dtype==torch.float32
                    and node.operator in('aten.embedding.default','aten.embedding_dense_backward.default')):
                from .dense_fp32_embedding import fp32_embedding_forward,fp32_embedding_dense_backward
                operation=(fp32_embedding_forward if node.operator=='aten.embedding.default'
                    else fp32_embedding_dense_backward)
                value=operation(*args,**kwargs,_destinations=self.fp32_embedding_destinations,
                    _role="embedding.node."+str(node.index),_generation=self.generation)
            else:value=_MODULE_OPS[node.operator](*args,**kwargs)
            if tuple(value.shape) != node.shape or value.dtype != node.dtype or value.device != self.device:
                raise ValueError("Trainable module replay changed its actual typed metadata")
            bindings[node.index] = value


def trainable_module_memory(observation):
    """Account every native tuple result; no hidden norm-statistics omission."""
    from .dense_projection_expression import projection_expression_memory
    def flatten(nodes):
        return tuple(ProjectionNode(index,node.operator,node.args,node.kwargs,shape,dtype)
            for node in nodes for index,shape,dtype in (
                tuple(item for item in node.outputs if item is not None)if isinstance(node,ModuleTupleNode)
                else((node.index,node.shape,node.dtype),)))
    expression=observation.expression
    expanded=replace(expression,forward_nodes=flatten(expression.forward_nodes),backward_nodes=flatten(expression.backward_nodes))
    result=projection_expression_memory(expanded)
    from .dense_fp32_embedding import fp32_embedding_profiles
    profiles=fp32_embedding_profiles(expression)
    if profiles:
        result['typed_module_execution_profiles']=profiles
        import math
        destinations=[]
        for node in(*expression.forward_nodes,*expression.backward_nodes):
            if node.dtype==torch.float32 and node.operator in('aten.embedding.default','aten.embedding_dense_backward.default'):
                rows=math.prod(node.shape[:-1]);columns=node.shape[-1]
                destinations.append(dict(node=node.index,logical_shape=node.shape,
                    physical_bytes=((rows+31)//32)*((columns+31)//32)*4096))
        result['persistent_FP32_embedding_DPS_destinations']=destinations
        result['persistent_FP32_embedding_DPS_bytes']=sum(item['physical_bytes']for item in destinations)
    result.update(contract='ACTUAL_TRAINABLE_MODULE_ALL_OUTPUT_LIFETIMES_V1',
                  original_expression_sha256=expression.sha256,
                  tuple_operations_execute_once=True,
                  tuple_tensor_outputs=sum(len(_output_indices(node))for node in (*expression.forward_nodes,*expression.backward_nodes)
                                          if isinstance(node,ModuleTupleNode)))
    return result


class TrainableModuleOwner:
    """Generation-safe experimental owner; no default engine selection."""
    safe_default = False
    typed_projection_checkpoint = True

    def __init__(self, observation, *, device, boundary=lambda values: values, frozen_pool=None):
        if observation.abstract_tuple_metadata:
            raise ValueError('Abstract tuple metadata cannot execute as a literal module owner; use its actual high-level Source owner')
        self.device = torch.device(device)
        if self.device.type=='xla':
            roles=observed_linear_parameter_roles(observation)
            if roles:
                from .dense_projection_expression import compiled_tt_observed_linear_weight_adjoint
                observation=replace(observation,expression=compiled_tt_observed_linear_weight_adjoint(
                    observation.expression,parameter_roles=roles))
            from .dense_mixed_linear_adjoint import select_source_first_mixed_linear_adjoint
            observation=replace(observation,expression=select_source_first_mixed_linear_adjoint(
                observation.expression,parameter_roles=tuple(role for role,_ in observation.parameter_ports)))
            bias_roles=observed_linear_bias_parameter_roles(observation)
            if bias_roles:
                from .dense_projection_expression import compiled_tt_observed_linear_bias_adjoint
                observation=replace(observation,expression=compiled_tt_observed_linear_bias_adjoint(
                    observation.expression,parameter_roles=bias_roles))
        self.observation = observation
        from .dense_fp32_embedding import fp32_embedding_profiles,FP32EmbeddingDestinations
        self.fp32_embedding_destinations=(FP32EmbeddingDestinations(self.device)
            if self.device.type=='xla'and fp32_embedding_profiles(observation.expression)else None)
        def module_boundary(values):
            values=tuple(values)
            if values:
                return (boundary(values)if self.fp32_embedding_destinations is None
                    else self.fp32_embedding_destinations.complete(boundary,values))
            # A frozen integer lookup has neither an input VJP nor parameter
            # VJPs. Its replay still checks the saved generation and incoming
            # gradient, but there is no tensor to submit or synchronize.
            if observation.expression.gradient_indices or observation.expression.backward_nodes:
                raise ValueError('An empty module boundary cannot discard a recorded adjoint')
            return ()
        self.replay = _ModuleReplay(observation.expression, device=self.device, boundary=module_boundary)
        self.replay.fp32_embedding_destinations=self.fp32_embedding_destinations
        self.frozen_pool = frozen_pool
        origins = dict(observation.frozen_source_origins)
        from .native_compact_token_row_family import verify_literal_contracts
        verify_literal_contracts(observation)
        self.frozen = {name: (value.to(self.device) if frozen_pool is None else
            frozen_pool.acquire(origins.get(name), value)) for name, value in observation.frozen_ports}

    @property
    def pending(self):
        return self.replay.pending

    @property
    def generation(self):
        return self.replay.generation

    def refresh(self, logical_state):
        if self.frozen_pool is not None:self.frozen_pool.require_unchanged()
        required = {name for _, name in self.observation.parameter_ports}
        if not required.issubset(logical_state):
            raise ValueError("Current state omits actual trainable-module parameters")
        values={**self.frozen, **{role:logical_state[name]for role,name in self.observation.parameter_ports}}
        expected=dict(self.observation.source_root_strides)
        if any(tuple(value.stride())!=expected[name]for name,value in values.items()):
            raise ValueError('Trainable module root layout differs from its recorded source stride')
        self.replay.refresh(values)
        if self.fp32_embedding_destinations is not None:
            self.fp32_embedding_destinations.begin_generation(self.replay.generation)

    def forward(self, source, *, save_backward=True, runtime_inputs=None):
        if tuple(source.stride())!=dict(self.observation.source_root_strides)['input']:
            raise ValueError('Trainable module input layout differs from its recorded source stride')
        return self.replay.forward(source, save_backward=save_backward,runtime_inputs=runtime_inputs)

    def backward(self, gradient):
        values = self.replay.backward(gradient)
        parameters = {name: values[role] for role, name in self.observation.parameter_ports}
        return values.get("input"), parameters

    def boundary_tensors(self):
        values = list(self.frozen.values())
        if self.replay.current is not None:
            values.extend(self.replay.current.values())
        if self.pending is not None:
            values.extend(self.pending.tensors)
        if self.fp32_embedding_destinations is not None:values.extend(self.fp32_embedding_destinations.tensors())
        return tuple(values)

    def rebind_leaves(self, mapping):
        leaf = lambda value: mapping[id(value)]
        if self.fp32_embedding_destinations is not None:self.fp32_embedding_destinations.rebind(mapping)
        self.frozen = {name: leaf(value) for name, value in self.frozen.items()}
        if self.replay.current is not None:
            self.replay.current = {name: leaf(value) for name, value in self.replay.current.items()}
        if self.pending is not None:
            self.replay.pending = self.pending.rebind(lambda values: tuple(map(leaf, values)))


def observed_linear_bias_parameter_roles(observation):
    """Only real Float32 direct Linear/addmm bias roots, never norm vectors."""
    expression=observation.expression
    nodes={node.index:node for node in expression.forward_nodes}
    output=expression.output_index
    views={'aten.view.default','aten._unsafe_view.default','aten.reshape.default',
           'aten.alias.default','aten.detach.default'}
    while output in nodes and nodes[output].operator in views:
        value=nodes[output].args[0]
        if value[0]!='tensor':return ()
        output=value[1]
    call=nodes.get(output)
    if call is None or call.operator!='aten.addmm.default'or len(call.args)!=3:return ()
    roles=[]
    for role,_ in observation.parameter_ports:
        root=expression.root_names.index(role)
        if (expression.root_dtypes[root]==torch.float32 and len(expression.root_shapes[root])==1
                and call.args[0]==('tensor',root)):
            roles.append(role)
    return tuple(roles)


def observed_linear_parameter_roles(observation):
    """Candidates only; the existing source selector proves full ancestry.

    Matrix shape alone grants nothing. Embedding scatter/reduction, norm,
    scale and branch-combined derivatives do not enter the Linear selector.
    No model/module class names, fabricated A/B aliases or dtype casts.
    """
    expression=observation.expression
    nodes={node.index:node for node in (*expression.forward_nodes,*expression.backward_nodes)}
    gradients=dict(expression.gradient_indices)
    views={'aten.view.default','aten._unsafe_view.default','aten.reshape.default',
           'aten.alias.default','aten.detach.default','aten.t.default'}
    roles=[]
    for role,_ in observation.parameter_ports:
        if len(expression.root_shapes[expression.root_names.index(role)])!=2:continue
        index=gradients[role];seen=set()
        while index in nodes and nodes[index].operator in views:
            if index in seen:raise ValueError('Cyclic actual module gradient ancestry')
            seen.add(index)
            value=nodes[index].args[0]
            if value[0]!='tensor':raise ValueError('Module gradient view lost its actual operand')
            index=value[1]
        if index in nodes and nodes[index].operator=='aten.mm.default':roles.append(role)
    return tuple(roles)
