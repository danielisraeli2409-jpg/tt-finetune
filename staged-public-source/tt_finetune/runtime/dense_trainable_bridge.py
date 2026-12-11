"""Actual module parameters on the existing dense optimizer/causal-edge seam.

This is an isolated integration candidate. It does not select a backend or
claim OriginalTT/Native acceptance. Full/tail embeddings and heads execute
their observed callables on the execution device from CURRENT packed pages.
The existing dense engine remains the sole optimizer and lifetime authority.
"""
from dataclasses import dataclass, replace
import hashlib
import json
import math

import torch
from torch import nn
from torch.nn import functional as F

from .dense_state import DenseCanonicalState, collect_dense_state
from .dense_input_edges import _isolated_modules
from .dense_trainable_modules import (
    TrainableModuleOwner, observe_trainable_module, trainable_parameter_inventory,
)
from .dense_global_causal_edges import DenseGlobalCausalDeviceEdges


@dataclass(frozen=True)
class DenseTrainableRoster:
    parameters: tuple

    @property
    def parameter_order(self):
        return tuple(item.name for item in self.parameters)

    def logical_state(self):
        return {item.name:item.value.detach() for item in self.parameters}

    @property
    def aliases(self):
        return {alias:item.name for item in self.parameters for alias in item.aliases}

    def provenance(self):
        rows=[dict(name=item.name,aliases=item.aliases,shape=item.shape,
                   dtype=str(item.dtype),stride=tuple(item.value.stride()))
              for item in self.parameters]
        digest=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
        return dict(contract='ACTUAL_DENSE_TRAINABLE_ROSTER_V1',parameters=rows,
                    source_global_parameter_order=self.parameter_order,sha256=digest,
                    parameter_bytes_are_NOT_source_identity=True,
                    numerical_accepted=False,physical_accepted=False)

    def observe_component(self,module,**metadata):
        """Resolve local wrapper names by real Parameter identity, not suffixes."""
        names={id(item.value):item.name for item in self.parameters}
        local=trainable_parameter_inventory(module)
        if (not local and metadata.get('allow_frozen')is not True)or any(id(item.value)not in names for item in local):
            raise ValueError('A component must own actual parameters from this exact source roster')
        observation=observe_trainable_module(module,**metadata)
        by_name={item.name:names[id(item.value)] for item in local}
        ports=tuple((role,by_name[name])for role,name in observation.parameter_ports)
        subset={name for _,name in ports}
        # The tape retains its true local argument/VJP order. Only published
        # optimizer names and the global reduction order are rebound.
        return replace(observation,parameter_ports=ports,
            source_parameter_order=tuple(name for name in self.parameter_order if name in subset))


@dataclass(frozen=True)
class DenseModuleCanonicalState(DenseCanonicalState):
    trainable_roster: DenseTrainableRoster | None = None
    additional_parameter_names: tuple = ()
    compact_bf16_joint_endpoints: bool = False
    geometry_discovery_model: object | None = None
    frozen_storage_policy: object | None = None
    source_norm_modules: tuple = ()

    def logical_state(self):
        if self.trainable_roster is None:
            raise ValueError('Module canonical state requires its actual source roster')
        return self.trainable_roster.logical_state()

    @property
    def decoder_module_parameter_names(self):
        return tuple(name for projection in self.projections
            if getattr(projection,'trainable_source_module',None)is not None
            for _,name in projection.source_module_parameter_names)


def _existing_adapter_parameter_ids(model):
    result=set()
    for module in model.modules():
        for attr in ('lora_A','lora_B','lora_magnitude_vector','ia3_l'):
            container=getattr(module,attr,None)
            if isinstance(container,(nn.Module,nn.ParameterDict)):
                result.update(id(value)for value in container.parameters()if value.requires_grad)
        if hasattr(module,'lora_A')or hasattr(module,'ia3_l'):
            base=module.get_base_layer()if hasattr(module,'get_base_layer')else getattr(module,'base_layer',module)
            bias=getattr(base,'bias',None)
            if bias is not None and bias.requires_grad:result.add(id(bias))
    return result


def requires_dense_module_state(model):
    """Actual trainables beyond existing adapter/bias ownership, no config guess."""
    owned=_existing_adapter_parameter_ids(model)
    trainables = tuple(value for value in model.parameters() if value.requires_grad)
    if any(id(value) not in owned for value in trainables):return True
    homogeneous_fp32_matrices = all(value.dtype == torch.float32 and value.ndim == 2
                                    for value in trainables)
    # Source PEFT may intentionally retain FP32 adapter roots beside BF16
    # base activations. Its actual casts/callable must be observed, not routed
    # into the older homogeneous BF16 factor owner or silently downcast.
    for module in model.modules():
        if not(hasattr(module,'lora_A')or hasattr(module,'ia3_l')):continue
        base=module.get_base_layer()if hasattr(module,'get_base_layer')else module.base_layer
        known_typed=set()
        if (homogeneous_fp32_matrices and base.weight.dtype == torch.bfloat16
                and hasattr(module, 'lora_A') and hasattr(module, 'lora_dropout')):
            from .packed_state import _active_adapter
            from .training_dropout import ExplicitMaskDropout

            adapter = _active_adapter(module)
            if (adapter in module.lora_A and adapter in module.lora_B and adapter in module.lora_dropout
                    and type(module.lora_dropout[adapter]) is ExplicitMaskDropout
                    and module.lora_dropout[adapter].mask.dtype == torch.float32
                    and not getattr(module, 'use_dora', {}).get(adapter, False)):
                a, b = module.lora_A[adapter].weight, module.lora_B[adapter].weight
                if all(value.requires_grad and value.device == base.weight.device for value in (a, b)):
                    # The original projection and packed matrix owners already
                    # cover both roots. Endpoint modules retain their own owners.
                    known_typed.update((id(a), id(b)))
        if hasattr(module,'ia3_l'):
            from .packed_state import _active_adapter
            adapter=_active_adapter(module)
            if adapter in module.ia3_l:
                scale=module.ia3_l[adapter]
                expected=((1,module.in_features)if module.is_feedforward else(module.out_features,1))
                # Existing IA3 already owns this exact active FP32 scale
                # beside BF16 weights. A dtype mismatch is intentional here;
                # it is not a new full-module trainable. Do not exempt other
                # slots, extra roots, changed dtypes, or arbitrary vectors.
                if (scale.requires_grad and scale.dtype==torch.float32
                        and base.weight.dtype==torch.bfloat16 and scale.device==base.weight.device
                        and tuple(scale.shape)==expected):
                    known_typed.add(id(scale))
        if any(p.requires_grad and p.dtype!=base.weight.dtype and id(p)not in known_typed
               for p in module.parameters()):return True
    return False


def collect_dense_module_state(model,*,allow_projection_expressions=False,allow_lora_input_dropout=False):
    """Collect decoder geometry while retaining every real trainable root.

    The isolated discovery view freezes EXTRA parameters for the historical
    geometry collector only. It shares their bytes and never changes the
    source model. These handles are NOT executable frozen substitutes: the
    returned state requires explicit module binding for every additional root.
    Existing adapter-only collection and admission remain unchanged.
    """
    roster=DenseTrainableRoster(trainable_parameter_inventory(model))
    if not roster.parameters:
        raise ValueError('A module training state needs actual trainable parameters')
    view=_isolated_modules(model)
    adapter_ids=_existing_adapter_parameter_ids(model)
    # The old collector already owns these real adapter/scale/bias roots.
    # Structural PEFT containers, never checkpoint identities, define them.
    replacements={}
    for module in view.modules():
        for name,value in tuple(module._parameters.items()):
            if value is not None and value.requires_grad and id(value)not in adapter_ids:
                module._parameters[name]=replacements.setdefault(id(value),nn.Parameter(value.detach(),requires_grad=False))
    actual_head=model.get_output_embeddings()
    discovery_head=view.get_output_embeddings()
    if (actual_head is not None and discovery_head is not None
            and not hasattr(discovery_head,'in_features')and not hasattr(discovery_head,'nf')
            and not hasattr(discovery_head,'base_layer')):
        # Row-training wrappers expose the original weight but sometimes omit
        # nn.Linear's geometry attributes. Prove the ACTUAL callable's full
        # input/output geometry before supplying discovery metadata; execution
        # continues to use the real wrapper and its observed residual math.
        weight=getattr(actual_head,'weight',None)
        if not isinstance(weight,torch.Tensor)or weight.ndim!=2:
            raise ValueError('Trainable output wrapper needs its actual matrix geometry')
        roster.observe_component(actual_head,input_shape=(1,1,weight.shape[1]),input_dtype=weight.dtype,
            output_shape=(1,1,weight.shape[0]),output_dtype=weight.dtype)
        discovery_head.in_features,discovery_head.out_features=weight.shape[1],weight.shape[0]
    from tt_finetune.architecture import describe_model
    _,mapping=describe_model(view,dtype='bfloat16')
    from .dense_source_modules import mapping_norm_paths,active_source_module,source_layer_norm
    trainable_norm_sources={}
    for path in mapping_norm_paths(mapping):
        selected=active_source_module(view.get_submodule(path))
        if selected.wrapper is not None:
            parent,_,name=path.rpartition('.')
            view.get_submodule(parent)._modules[name]=selected.module
        actual=source_layer_norm(model.get_submodule(path))
        if actual is not None and any(value.requires_grad for value in actual.module.parameters(recurse=False)):
            trainable_norm_sources[path]=actual.module
    names_by_identity={id(item.value):item.name for item in roster.parameters}
    full={}
    for role in tuple(role for layer in mapping.layers for role in layer.projections)+mapping.global_projections:
        actual=model.get_submodule(role.path)
        local=trainable_parameter_inventory(actual)
        # A projection's real base weights may be trainable alongside LoRA or
        # IA3. In that case the complete literal module owns all its roots;
        # never leave the new base root unbound or fabricate a frozen copy.
        base=actual.get_base_layer()if hasattr(actual,'get_base_layer')else getattr(actual,'base_layer',actual)
        from .dense_ia3_module_geometry import known_ia3_scale_ids
        known_typed_scales=known_ia3_scale_ids(actual)
        source_precision=any(item.dtype!=base.weight.dtype and id(item.value)not in known_typed_scales for item in local)
        extra_roots=any(id(item.value)not in adapter_ids for item in local)
        # The existing source-qualified coefficient-dropout projection already
        # owns original FP32 A/B plus frozen BF16 base math. Reuse it intact;
        # extra trainable base roots still require complete-callable ownership.
        from .training_dropout import ExplicitMaskDropout
        from .packed_state import _active_adapter
        mixed_dora_magnitude=(hasattr(actual,'lora_A')
            and bool(getattr(actual,'use_dora',{}).get(_active_adapter(actual),False))
            and actual.lora_magnitude_vector[_active_adapter(actual)].weight.dtype!=base.weight.dtype)
        typed_dropout=(allow_lora_input_dropout and hasattr(actual,'lora_A')
            and not extra_roots and not mixed_dora_magnitude
            and any(type(child)is ExplicitMaskDropout for child in actual.modules()))
        if local and (extra_roots or source_precision and not typed_dropout):
            full[role.path]=(actual,tuple((item.name,names_by_identity[id(item.value)])for item in local))
            # The whole observed callable, including real adapter roots, now
            # owns this projection. Freeze only the metadata discovery view
            # so the legacy collector cannot create a second adapter owner.
            for child in view.get_submodule(role.path).modules():
                for name,value in tuple(child._parameters.items()):
                    if value is not None and value.requires_grad:
                        child._parameters[name]=replacements.setdefault(id(value),nn.Parameter(value.detach(),requires_grad=False))
    base=collect_dense_state(view,allow_projection_expressions=allow_projection_expressions,
        **(dict(allow_lora_input_dropout=True)if allow_lora_input_dropout else {}),
        **(dict(full_module_projections=full)if full else {}),
        trainable_norm_modules=trainable_norm_sources)
    existing=base.logical_state()
    actual=roster.logical_state()
    if not set(existing).issubset(actual):
        raise ValueError('Geometry discovery changed the original trainable names')
    for name,value in existing.items():
        if value.shape!=actual[name].shape or value.dtype!=actual[name].dtype:
            raise ValueError('Geometry discovery changed an original parameter shape or precision')
    canonical=DenseModuleCanonicalState(**{**vars(base),'parameter_order':roster.parameter_order},
        trainable_roster=roster,
        geometry_discovery_model=view,source_norm_modules=tuple(trainable_norm_sources.items()),
        additional_parameter_names=tuple(name for name in roster.parameter_order if name not in existing))
    if getattr(model,'_tt_token_row_native_contract',None) is not None:
        from .native_token_rows import validate_token_row_roster

        compact=validate_token_row_roster(model,canonical)
        canonical=replace(canonical,compact_bf16_joint_endpoints=(
            compact['mode']=='joint' and all(item.dtype==torch.bfloat16 for item in roster.parameters)))
    return canonical


def dense_module_execution_geometry(canonical,*,sequence_length,batch_size=1):
    """Use the existing typed arena; preserve source dtypes and global order."""
    from .dense_packed_state import DenseAdapterGeometry
    from .dense_batch_geometry import compiled_dense_batch_candidate
    from .physical_geometry import RankGeometry
    if (not isinstance(canonical,DenseModuleCanonicalState)
            or type(sequence_length)is not int or sequence_length<=0 or sequence_length%32
            or not compiled_dense_batch_candidate(canonical,batch_size)):
        raise ValueError('Module state requires its actual represented physical decoder bucket')
    d=canonical.architecture
    ranks=tuple(p.logical_rank for p in canonical.projections if p.logical_rank is not None)
    shape=DenseAdapterGeometry(len(canonical.layers),batch_size,sequence_length,d.hidden_size,
        d.intermediate_size,d.attention_heads*d.head_dimension,d.kv_heads*d.head_dimension,
        RankGeometry(max(ranks)).physical_rank if ranks else None,ranks)
    return shape


def pack_dense_module_state(canonical,*,sequence_length,batch_size=1,
                            source_norm_parameter_order=None,source_identity=None):
    """Select actual dtype lanes without casting the source parameter roster."""
    from .dense_typed_state import pack_dense_parameters
    shape=dense_module_execution_geometry(canonical,sequence_length=sequence_length,batch_size=batch_size)
    values=canonical.logical_state()
    if len({value.dtype for value in values.values()})>1:
        from .dense_mixed_packed_state import pack_dense_module_lanes
        if source_norm_parameter_order is None or source_identity is None:
            raise ValueError('Mixed module packing requires its exact source identity and observed scalar-norm order')
        packed=pack_dense_module_lanes(canonical,execution_shape=shape,
            source_norm_parameter_order=source_norm_parameter_order,source_identity=source_identity)
        from .dense_ia3_module_geometry import bind_ia3_module_packed_roles
        return bind_ia3_module_packed_roles(packed,canonical)
    packed=pack_dense_parameters(values,parameter_order=canonical.parameter_order)
    packed=replace(packed,canonical=canonical,execution_shape=shape)
    from .dense_ia3_module_geometry import bind_ia3_module_packed_roles
    return bind_ia3_module_packed_roles(packed,canonical)


def merge_source_gradient_groups(packed,groups,*,accumulation_order=None):
    """Merge real roots once; tied roots require an explicit arrival authority.

    A repeated Parameter is not two optimizer states. Its source graph may
    round an addition differently, so never invent a tied-gradient order.
    The caller must provide the independently observed ordered group indices.
    """
    expected=packed.logical_state()
    arrivals={name:[]for name in packed.norm_parameter_order}
    for index,group in enumerate(groups):
        for name,value in group.items():
            if name not in expected or value.shape!=expected[name].shape or value.dtype!=expected[name].dtype:
                raise ValueError('Gradient group changes the actual parameter name/shape/precision')
            arrivals[name].append((index,value))
    result={}
    for name in packed.norm_parameter_order:
        items=arrivals[name]
        if not items:
            raise ValueError('Gradient groups omit an actual trainable parameter: '+name)
        if len(items)>1:
            plan=None if accumulation_order is None else accumulation_order.get(name)
            if plan is None or tuple(sorted(plan))!=tuple(index for index,_ in items) or len(plan)!=len(set(plan)):
                raise ValueError('Shared parameter requires its independently observed source arrival order: '+name)
            by_index=dict(items);ordered=[by_index[index]for index in plan]
            value=ordered[0]
            for other in ordered[1:]:value=value+other
        else:value=items[0][1]
        result[name]=value
    return packed.pack_logical_gradients(result)


def _source_parameter_layout(observation,current):
    """Recreate original contiguous roots on DEVICE, without precision casts."""
    strides=dict(observation.source_root_strides)
    result={}
    for role,name in observation.parameter_ports:
        value=current[name]
        if tuple(value.stride())!=strides[role]:
            candidate=value.contiguous()
            if tuple(candidate.stride())!=strides[role]:
                raise ValueError('Noncontiguous module parameter needs its actual source layout transport')
            value=candidate
        result[name]=value
    return result


class DenseTrainableNormBinding:
    """Existing native_norms forward/backward/lifetime interface, real affine VJP."""
    owns_source_module_parameters=True

    def __init__(self,observation,*,device,boundary=lambda values:values,frozen_pool=None):
        self.observation=observation
        self.owner=TrainableModuleOwner(observation,device=device,boundary=boundary,frozen_pool=frozen_pool)
        self.parameter_names=tuple(name for _,name in observation.parameter_ports)
        self._gradients=None
        self._caller_source_shape=None

    @property
    def pending(self):return self.owner.pending

    @property
    def generation(self):return self.owner.generation

    def refresh(self,logical):
        if self._gradients is not None:
            raise RuntimeError('Publish trainable normalization gradients before refresh')
        self.owner.refresh(_source_parameter_layout(self.observation,logical))

    def forward(self,source,*,save_backward=True):
        save_backward=save_backward and getattr(self,'_source_save_backward',True)
        if self._caller_source_shape is not None or self._gradients is not None:
            raise RuntimeError('Consume the previous trainable norm gradient generation first')
        expected=self.observation.expression.root_shapes[0]
        flat=(math.prod(expected[:-1]),expected[-1])
        if tuple(source.shape) not in(expected,flat):
            raise ValueError('Trainable norm input differs from its actual caller geometry')
        output=self.owner.forward(source.reshape(expected),save_backward=save_backward)
        if save_backward:self._caller_source_shape=tuple(source.shape)
        return output.reshape_as(source),self.owner.pending

    def backward(self,saved,gradient):
        pending=self.owner.pending
        if (pending is None or saved.expression_sha256!=pending.expression_sha256
                or saved.generation!=pending.generation or self._gradients is not None):
            raise RuntimeError('Trainable norm backward needs its saved unchanged module generation')
        # The layer boundary may have rebound its checkpoint independently.
        # Consume that explicitly saved authority rather than a stale alias.
        saved.require_unchanged_runtime_inputs()
        if self._caller_source_shape is None or tuple(gradient.shape)!=self._caller_source_shape:
            raise ValueError('Trainable norm gradient lost its actual flat/caller shape')
        self.owner.replay.pending=saved
        dx,self._gradients=self.owner.backward(gradient.reshape(self.observation.expression.root_shapes[0]))
        shape,self._caller_source_shape=self._caller_source_shape,None
        return dx.reshape(shape)

    def take_gradients(self):
        if self._gradients is None:
            raise RuntimeError('Trainable norm has no completed gradient contribution')
        values,self._gradients=self._gradients,None
        return values

    def provenance(self):
        return dict(self.owner.observation.provenance(),
            owner='actual_source_trainable_norm_module_v1',
            parameter_names=self.parameter_names,sole_optimizer_authority='existing_dense_engine',
            generation=self.owner.generation,pending=self.owner.pending is not None,
            numerical_accepted=False,physical_accepted=False)

    def boundary_tensors(self):
        values=self.owner.boundary_tensors()
        return values+(()if self._gradients is None else tuple(self._gradients.values()))

    def rebind_leaves(self,mapping):
        self.owner.rebind_leaves(mapping)
        if self._gradients is not None:
            self._gradients={name:mapping[id(value)]for name,value in self._gradients.items()}


def observe_decoder_trainable_norms(model,canonical,*,tokens,device,boundary=lambda values:values,
                                    tuple_result_dtypes_by_path=None,batch_size=1,input_dtype=None,frozen_pool=None):
    """Actual active module identity, canonical names and semantic norm ports."""
    from .dense_source_modules import active_source_module,source_layer_norm
    from .dense_source_norms import source_norm_ports,DenseSourceLayerNormBinding
    if input_dtype is None:input_dtype=canonical.embedding_weight.dtype
    if input_dtype not in(torch.bfloat16,torch.float32):raise ValueError('Actual decoder norm caller precision is unrepresented')
    result=[]
    for port in source_norm_ports(canonical,tokens=tokens,batch_size=batch_size):
        selected=active_source_module(model.get_submodule(port.norm.path))
        source=selected.module
        parameters=trainable_parameter_inventory(source)
        if not parameters:continue
        if source_layer_norm(model.get_submodule(port.norm.path)) is not None:
            binding=DenseSourceLayerNormBinding(source,
                parameter_names=selected.parameter_names(canonical.trainable_roster),
                input_shape=port.input_shape,input_dtype=input_dtype,
                device=device,boundary=boundary,frozen_pool=frozen_pool)
        else:
            observation=canonical.trainable_roster.observe_component(source,
                input_shape=port.input_shape,input_dtype=input_dtype,
                output_shape=port.input_shape,output_dtype=canonical.embedding_weight.dtype,
                tuple_result_dtypes=None if tuple_result_dtypes_by_path is None else tuple_result_dtypes_by_path.get(port.norm.path))
            binding=DenseTrainableNormBinding(observation,device=device,boundary=boundary,frozen_pool=frozen_pool)
        result.append((port.layer,port.slot,binding))
    return tuple(result)

class DenseModuleCausalDeviceEdges(DenseGlobalCausalDeviceEdges):
    """Trainable input/output modules on the SAME dense causal-edge protocol.

    The input callable includes all required embedding/position/prefix math;
    the output callable includes the real final norm and head. Their observed
    parameter names are rebound by source identity. No second optimizer,
    source-model refresh, CPU embedding arithmetic, or model-name dispatch.
    """
    owns_trainable_module_edges=True
    requires_native_module_input=True

    def __init__(self,canonical,*,packed,device,input_observation,output_observation,
                 ignored_index=-100,accumulation_order=None,decoder_norm_bindings=(),output_owner=None,input_owner=None,frozen_pool=None):
        from types import SimpleNamespace
        from .dense_trainable_layer_norm import SourceTTTrainableLayerNormBinding
        if (not isinstance(canonical,DenseModuleCanonicalState)or packed.canonical is not canonical
                or packed.abi_version not in('typed_matrix_parameters_v1','plural_typed_matrix_parameters_v1')):
            raise ValueError('Module edges require the exact canonical typed parameter authority')
        self.host=SimpleNamespace(canonical=canonical,sequence_buckets=(packed.shape.sequence_length,))
        self.packed,self.device=packed,torch.device(device)
        self.frozen_module_pool=frozen_pool
        from .dense_module_bucket_lifetime import CompletedModuleBucketBindings
        self.completed_module_bindings=CompletedModuleBucketBindings()
        self.ignored_index=ignored_index
        self.input_observation,self.output_observation=input_observation,output_observation
        self.vocabulary_size=output_observation.expression.root_shapes[-1][-1]
        if input_owner is not None:
            from .dense_module_input_owner import DenseSourceInputPrefixOwner
            if (not isinstance(input_owner,DenseSourceInputPrefixOwner)or input_owner.device!=self.device
                    or input_owner.observation is not input_observation):
                raise ValueError('Composed input requires its actual same-contract source prefix owner')
        self.inputs=(TrainableModuleOwner(input_observation,device=device,boundary=self._boundary,frozen_pool=frozen_pool)
            if input_owner is None else input_owner)
        if output_owner is not None:
            from .dense_module_causal_edges import DenseSourceNormHeadOwner
            from .native_source_storage_owner import OriginalTTSourceStorageModuleOwner
            same_storage=(isinstance(output_owner,OriginalTTSourceStorageModuleOwner)
                and canonical.frozen_storage_policy is not None
                and output_owner.frozen_storage_policy is canonical.frozen_storage_policy
                and self.device.type=='xla')
            if same_storage:canonical.frozen_storage_policy.validate()
            if (not (isinstance(output_owner,DenseSourceNormHeadOwner)or same_storage)or output_owner.device!=self.device
                    or output_owner.observation is not output_observation):
                raise ValueError('Composed output requires its actual same-contract source norm/head owner')
        self.outputs=(TrainableModuleOwner(output_observation,device=device,boundary=self._boundary,frozen_pool=frozen_pool)
            if output_owner is None else output_owner)
        shape=packed.shape
        if (input_observation.expression.root_shapes[0]!=(shape.batch_size,shape.sequence_length)
                or output_observation.expression.root_shapes[0]!=(shape.batch_size,shape.sequence_length,shape.hidden_features)):
            raise ValueError('Module causal observations differ from actual decoder geometry')
        endpoint_names={name for observation in (input_observation,output_observation)
                        for _,name in observation.parameter_ports}
        self.decoder_norm_bindings=tuple(decoder_norm_bindings)
        from .dense_source_norms import source_norm_ports
        actual_slots={(port.layer,port.slot)for port in source_norm_ports(canonical,
            tokens=shape.batch_size*shape.sequence_length,batch_size=shape.batch_size)}
        for index,slot,binding in self.decoder_norm_bindings:
            if (type(index)is not int or index<0 or index>=len(canonical.layers)
                    or (index,slot)not in actual_slots or not isinstance(binding,(DenseTrainableNormBinding,SourceTTTrainableLayerNormBinding))):
                raise ValueError('Decoder module binding needs its actual layer/native-norm port')
        norm_names={name for _,_,binding in self.decoder_norm_bindings for name in binding.parameter_names}
        decoder_names=set(canonical.decoder_module_parameter_names)
        if not set(canonical.additional_parameter_names).issubset(endpoint_names|norm_names|decoder_names):
            raise ValueError('Every additional module root requires an actual bound executable owner')
        if not endpoint_names.issubset(canonical.parameter_order):
            raise ValueError('Module edges cannot introduce foreign optimizer parameters')
        self.accumulation_order=accumulation_order
        self.engine=None
        self._active_sequence=shape.sequence_length
        self._pending_hidden=self._parameter_authority=self._output_gradients=None
        self._validation_hidden=self._validation_authority=None
        self._failed=False
        self._execution_shape=shape
        self._module_buckets={shape.sequence_length:(self.inputs,self.outputs,self.input_observation,
            self.output_observation,self.decoder_norm_bindings)}
        self._installed_norm_chains={}
        self.supports_dynamic_position_ids=False

    def module_bucket_memory_report(self):
        """Metadata sample only: no allocator read, peak or physical alias credit."""
        buckets=[]
        for sequence,(inputs,outputs,_,_,norms)in sorted(self._module_buckets.items()):
            unique={id(value):value for owner in(inputs,outputs,*(b for _,_,b in norms))
                    for value in owner.boundary_tensors()}
            buckets.append(dict(sequence_length=sequence,retained_tensor_wrappers=len(unique),
                wrapper_logical_bytes=sum(value.numel()*value.element_size()for value in unique.values()),
                wrapper_bytes_are_NOT_physical_allocation_or_peak=True))
        return dict(contract='ACTUAL_MODULE_BUCKET_RETAINED_WRAPPER_METADATA_SAMPLE_V1',
            buckets=buckets,root_retirement=self.completed_module_bindings.report(),
            frozen_source_pool=None if self.frozen_module_pool is None else self.frozen_module_pool.report(),
            private_geometry_workspaces_retained=True,physical_peak_bytes=None,
            physical_alias_credit_claimed=False)

    def _require_observed_geometry(self,batch_size,sequence):
        planned=getattr(self.host,'plan_for',None)
        if callable(planned):return planned(sequence,batch_size=batch_size)
        # Preserve explicitly constructed single-bucket owners. They provide
        # no authority for a different geometry without observed host plans.
        if (batch_size,sequence)!=(self.packed.shape.batch_size,self.packed.shape.sequence_length):
            raise ValueError('Module observations require the actual fixed physical geometry')

    def prepare_geometry(self,batch_size,sequence,*,materialize_frozen=False):
        if (self._failed or self.pending or self.validation_pending
                or type(materialize_frozen)is not bool):
            raise RuntimeError('Module geometry preparation requires healthy idle endpoint owners')
        self._require_observed_geometry(batch_size,sequence)
        if sequence not in self._module_buckets:
            bundle=self._module_bucket_factory(sequence)
            io,oo=bundle['input_observation'],bundle['output_observation']
            expected=(batch_size,sequence,self.packed.shape.hidden_features)
            if (io.expression.root_shapes[0]!=expected[:2] or oo.expression.root_shapes[0]!=expected
                    or io.parameter_ports!=self.input_observation.parameter_ports
                    or oo.parameter_ports!=self.output_observation.parameter_ports):
                raise ValueError('Module bucket changed its actual source parameter/geometry contract')
            inputs=bundle['input_owner']
            outputs=bundle['output_owner']
            if inputs is None:inputs=TrainableModuleOwner(io,device=self.device,boundary=self._boundary,frozen_pool=self.frozen_module_pool)
            if outputs is None:outputs=TrainableModuleOwner(oo,device=self.device,boundary=self._boundary,frozen_pool=self.frozen_module_pool)
            self._module_buckets[sequence]=(inputs,outputs,io,oo,tuple(bundle['decoder_norm_bindings']))
        bundle=self._module_buckets[sequence]
        if materialize_frozen:
            self._retire(bundle[0]);self._retire(bundle[1])
        return bundle

    def _install_bucket_norms(self,chain):
        if chain is None:
            if self.decoder_norm_bindings:raise ValueError('Actual decoder module norms require their real layer chain')
            return
        key=(chain.packed.shape.batch_size,chain.packed.shape.sequence_length)
        previous=self._installed_norm_chains.get(id(chain))
        if previous is not None:
            if previous!=key:raise ValueError('A decoder chain cannot change its installed module geometry')
            return
        for index,slot,binding in self.decoder_norm_bindings:
            layer=chain.layers[index]
            if not hasattr(layer,'native_norms'):
                raise NotImplementedError('Actual trainable decoder norm needs its source-qualified residual-arrival owner')
            if hasattr(layer,'source_joint_norm_slots'):
                from .dense_trainable_layer_norm import SourceTTTrainableLayerNormBinding
                if (slot not in layer.source_joint_norm_slots
                        or not isinstance(binding,SourceTTTrainableLayerNormBinding)
                        or binding.input_dtype!=torch.float32
                        or not callable(getattr(binding,'backward_with_residual',None))):
                    raise ValueError('Original ordinal trainable norm requires its actual typed joint Source VJP')
            if (layer.pending is not None or layer.generation
                    or getattr(layer,'compiled_replay_owner',None)is not None):
                raise RuntimeError('Actual module norms bind at initial idle ordinary-layer ownership only')
            from .dense_source_norms import install_source_norm_binding
            install_source_norm_binding(layer,slot,binding)
        self._installed_norm_chains[id(chain)]=key

    def bind_engine(self,engine):
        super().bind_engine(engine)
        self._install_bucket_norms(getattr(engine,'chain',None))

    def _boundary(self,values):
        if any(isinstance(value,tuple)for value in values):
            from .dense_mixed_packed_state import tensor_tree_boundary
            return tensor_tree_boundary(tuple(values),self._boundary)
        if self.device.type=='xla':
            from .segmented_resident_engine import _device_data_leaves
            return _device_data_leaves(tuple(values),allow_materialized_aliases=True)
        return tuple(values)

    def _current_pages(self):
        if self.packed.abi_version!='plural_typed_matrix_parameters_v1':return super()._current_pages()
        if self.engine is None or self._failed:
            raise RuntimeError('Mixed module edges require a healthy sole packed optimizer authority')
        pages=self.packed.parameter_pages(self.engine.optimizer_state)
        return self.engine.canonicalize_device_tensors(pages)[0]

    def _retire(self,owner,extra=()):
        unique=tuple({id(value):value for value in (*owner.boundary_tensors(),*extra)}.values())
        # A newly prepared all-trainable bucket has no frozen tensors or
        # materialized parameter aliases yet. There is no work to retire and
        # no authority tensor with which to establish a device boundary.
        if not unique:return ()
        leaves=tuple(self._boundary(unique))
        if len(leaves)!=len(unique)or any(a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device
                for a,b in zip(unique,leaves,strict=True)):
            raise ValueError('Module edge boundary changed a live physical tensor contract')
        mapping=dict(zip(map(id,unique),leaves,strict=True))
        owner.rebind_leaves(mapping)
        return tuple(mapping[id(value)]for value in extra)

    def validate_chain(self,packed,device):
        from dataclasses import replace
        shape=packed.shape
        if (packed.canonical is not self.packed.canonical or packed.abi_version!=self.packed.abi_version
                or torch.device(device)!=self.device
                or replace(packed.execution_shape,sequence_length=self.packed.shape.sequence_length,
                    batch_size=self.packed.shape.batch_size)!=self.packed.execution_shape):
            raise ValueError('Module decoder chain differs from its bound canonical parameter/device contract')
        self._require_observed_geometry(shape.batch_size,shape.sequence_length)

    def require_bucket_switch(self,sequence):
        super().require_bucket_switch(sequence)
        if sequence not in self.host.sequence_buckets:
            raise ValueError('Module observations require each actual planned physical bucket')

    def prepare_initial_hidden(self,input_ids,*,training=True,device_input_ids=None,
                               position_ids=None,device_position_ids=None):
        if (input_ids.device.type!='cpu'or input_ids.dtype!=torch.long or input_ids.ndim!=2
                or type(training)is not bool):
            raise ValueError('Module input requires actual CPU int64 batch/token data')
        if (self.pending or self.validation_pending or self._failed or self.engine is None
                or self.engine._pending_shape is not None or self.engine._pending_gradients is not None):
            raise RuntimeError('Module input requires its healthy idle sole optimizer authority')
        try:
            batch,sequence=map(int,input_ids.shape)
            self._require_observed_geometry(batch,sequence)
            select=getattr(self.engine,'select_geometry',None)
            if callable(select):select(batch,sequence)
            elif (batch,sequence)!=(self.packed.shape.batch_size,self.packed.shape.sequence_length):
                raise ValueError('Module engine lacks its actual selected physical geometry owner')
            self.inputs,self.outputs,self.input_observation,self.output_observation,self.decoder_norm_bindings=                self.prepare_geometry(batch,sequence)
            chain=getattr(self.engine,'chain',None)
            shape=getattr(chain,'packed',self.packed).shape
            self._execution_shape=shape;self._active_sequence=sequence
            self._install_bucket_norms(chain)
            prepare=getattr(self.engine,'prepare_stochastic_input_lifetime',None)
            if callable(prepare):prepare(sequence,training=training)
            logical=self.packed.logical_state(self._current_pages())
            for owner,observation in ((self.inputs,self.input_observation),(self.outputs,self.output_observation)):
                owner.refresh(_source_parameter_layout(observation,logical))
            if getattr(self.inputs,'dropouts',{}):
                frame=getattr(self.engine,'_active',None)
                if (frame is None or frame.sequence!=sequence or frame.training is not training
                        or getattr(frame,'frame',None)is None):
                    raise RuntimeError('Module stochastic prefix needs its existing prepared original ordinal input lifetime')
                self.inputs.bind_source_dropout(frame.frame,frame.values)
            # Actual integer ports only; evolving tables and all mathematical
            # embedding/position/norm operations execute on the chosen DEVICE.
            ids=input_ids.to(self.device)if device_input_ids is None else device_input_ids
            if (ids.device!=self.device or ids.dtype!=torch.int64
                    or tuple(ids.shape)!=(shape.batch_size,shape.sequence_length)):
                raise ValueError('Actual module input must reuse its original typed DEVICE ID transport')
            options={}
            position_slots=getattr(self.inputs,'position_lookups',{})
            if position_ids is not None:
                if (position_ids.device.type!='cpu'or position_ids.dtype!=torch.int64
                        or tuple(position_ids.shape)!=tuple(input_ids.shape)):
                    raise ValueError('Module positions require the matching actual CPU integer batch')
                if position_slots:
                    self.inputs.validate_positions(position_ids)
                    positions=position_ids.to(self.device)if device_position_ids is None else device_position_ids
                    if (positions.device!=self.device or positions.dtype!=torch.int64
                            or tuple(positions.shape)!=tuple(ids.shape)):
                        raise ValueError('Module positions must reuse the original typed DEVICE position-ID transport')
                    options['position_ids']=positions
            elif device_position_ids is not None:
                raise ValueError('DEVICE position IDs need their matching validated HOST source batch')
            hidden=self.inputs.forward(ids,save_backward=training,**options)
            hidden,=self._retire(self.inputs,(hidden,))
            if tuple(hidden.shape)!=(shape.batch_size,shape.sequence_length,shape.hidden_features):
                raise ValueError('Actual module input changed the physical decoder boundary')
            active=getattr(self.engine,'_active',None)
            if callable(prepare):
                if active is None or active.sequence!=sequence or active.training is not training:
                    raise RuntimeError('Module input lost its original ordinal preparation lifetime')
                active.hidden=hidden
            if training:self._pending_hidden,self._parameter_authority=hidden,self.engine.optimizer_state
            else:self._validation_hidden,self._validation_authority=hidden,self.engine.optimizer_state
            return hidden
        except Exception:
            self._failed=True
            raise

    embed=prepare_initial_hidden

    def project_logits(self,hidden):
        self._check_output_authority(hidden)
        logits=self.outputs.forward(hidden,save_backward=False)
        logits,=self._retire(self.outputs,(logits,))
        if self.validation_pending:self._validation_hidden=self._validation_authority=None
        return logits

    def _check_output_authority(self,hidden):
        shape=self._execution_shape
        authority=self._validation_authority if self.validation_pending else self._parameter_authority
        if (self._failed or self.engine is None or authority is None
                or self.engine.optimizer_state is not authority
                or tuple(hidden.shape)!=(shape.batch_size,shape.sequence_length,shape.hidden_features)):
            raise RuntimeError('Module output must consume its prepared unchanged optimizer generation')

    def loss_and_top_gradient(self,hidden,labels,*,loss_contract='hf_float32',backward_hidden=None,
                             compiled_backward_math=False,loss_divisor=1):
        from .loss_backward import loss_for_backward
        self._check_output_authority(hidden)
        if (not self.pending or self._output_gradients is not None or self.engine._pending_shape is None
                or loss_contract not in('hf_float32','public_logits')or backward_hidden is not None or compiled_backward_math):
            raise RuntimeError('Module loss requires its exact saved input/decoder/output lifetime')
        if labels.shape!=hidden.shape[:-1]or labels.device!=self.device:
            raise ValueError('Module labels differ from the actual physical hidden/device geometry')
        try:
            logits=self.outputs.forward(hidden)
            logits,=self._retire(self.outputs,(logits,))
            leaf=logits.detach().requires_grad_(True)
            if loss_contract=='public_logits':
                loss_logits=leaf[...,:-1,:].contiguous().reshape(-1,self.vocabulary_size)
                shifted=labels[...,1:].contiguous().reshape(-1)
            else:
                loss_logits=leaf.float().reshape(-1,self.vocabulary_size)
                shifted=F.pad(labels,(0,1),value=self.ignored_index)[...,1:].contiguous().reshape(-1)
            loss=F.cross_entropy(loss_logits,shifted,ignore_index=self.ignored_index,reduction='mean')
            dy,=torch.autograd.grad(loss_for_backward(loss,loss_divisor),leaf)
            loss,dy=self._boundary((loss,dy))
            top,named=self.outputs.backward(dy)
            leaves=self._retire(self.outputs,(top,*named.values()))
            self._output_gradients=dict(zip(named,leaves[1:],strict=True))
            active=getattr(self.engine,'_active',None)
            if active is not None:
                if active.final_hidden is not hidden or active.loss_done or not active.training:
                    raise RuntimeError('Module loss must retire its actual original ordinal decoder generation once')
                active.loss_done=True
            return loss,leaves[0]
        except Exception:
            self._failed=True
            raise

    def merge_backward(self,decoder_named,input_gradient):
        if not self.pending or self._output_gradients is None or self._failed:
            raise RuntimeError('Module backward requires the complete pending forward/loss generation')
        if self.engine.optimizer_state is not self._parameter_authority:
            raise RuntimeError('Module backward cannot consume changed optimizer state')
        try:
            dx,named=self.inputs.backward(input_gradient.reshape(self._execution_shape.batch_size,
                self._execution_shape.sequence_length,self._execution_shape.hidden_features))
            if dx is not None:
                raise ValueError('Integer token input cannot invent an input gradient')
            leaves=self._retire(self.inputs,tuple(named.values()))
            named=dict(zip(named,leaves,strict=True))
            arena=merge_source_gradient_groups(self.packed,(decoder_named,self._output_gradients,named),
                accumulation_order=self.accumulation_order)
            ticket=self.completed_module_bindings.capture(self._active_sequence,
                self._parameter_authority,(self.inputs,self.outputs,
                    *(binding for _,_,binding in self.decoder_norm_bindings)))
            arena,=self._boundary((arena,))
            self.completed_module_bindings.complete(ticket,authority=self.engine.optimizer_state,
                completed_gradient=arena,boundary_kind=(
                    "EXISTING_XLA_SYNC_MULTI_WAIT_DEVICE_DATA" if self.device.type=="xla" else "HOST_TEST_ONLY"))
            self._pending_hidden=self._parameter_authority=self._output_gradients=None
            return arena
        except Exception:
            self._failed=True
            raise
