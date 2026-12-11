"""Explicit preparation factory for original F32 dense source modules.

Uses DenseTrainingEngine, DenseLayerChain, the existing typed packed optimizer,
existing causal loss/backward/gradient merge, and existing Native capture.
Not public admission, not a second numerical engine, not an SDK FP32 oracle.
The caller supplies actual source prefix/head/position modules and source GQA
function; no model-name schedule or guessed outer-model mathematics is used.
"""
from dataclasses import replace
from copy import deepcopy
from types import SimpleNamespace
import hashlib
import inspect

import torch
from torch import nn

from .dense_source_functional import (
    DETERMINISTIC_SOURCE, SourceTensorPort as Port, SourceTensorRef as Ref,
    SourceTTFunctionalModuleOwner,
)
from .dense_source_precision import observe_fp32_source_precision
from .dense_source_fp32_attention import SourceFP32AttentionContract
from .dense_source_fp32_regions import (
    SourceFP32DecoderModuleOwner, SourceFP32DecoderLayerBinding, source_fp32_chain,
)

SOURCE_OUTER_CONTRACT = "EXPLICIT_ORIGINAL_SOURCE_INPUT_OUTPUT_POSITION_MODULES_V1"


class SourceFP32Endpoint:
    """Existing module-edge ABI with the actual high-level source callable."""
    safe_default = False

    def __init__(self, module, *, model, ports, call_args, call_kwargs, output_port, device, boundary):
        identities = {id(value):name for name,value in model.named_parameters() if value.requires_grad}
        names = {name:identities[id(value)] for name,value in module.named_parameters(remove_duplicate=False)
                 if value.requires_grad}
        self.owner = SourceTTFunctionalModuleOwner(module,parameter_names=names,ports=ports,
            call_args=call_args,call_kwargs=call_kwargs,output_port=output_port,device=device,
            boundary=boundary,deterministic_contract=DETERMINISTIC_SOURCE)
        self.parameter_names = self.owner.parameter_names
        self._completion_root_binding = None
        self.device = self.owner.device
        self.has_vjp = bool(self.owner.trainable_roots or any(port.differentiable for port in ports))

    @property
    def pending(self):
        return self.owner.pending

    @property
    def generation(self):
        return self.owner.generation

    @property
    def current(self):
        # Stable actual root identities for the existing completion ticket.
        # The generic helper intentionally RETAINS this source-functional
        # binding; it never clears a private source owner via pending=None.
        return self._completion_root_binding

    def _observe_completion_roots(self):
        current = self.owner.current
        self._completion_root_binding = (None if current is None else
            dict(zip(self.owner.root_names, current, strict=True)))

    def refresh(self, logical):
        from .dense_source_functional import _contiguous_stride
        current = dict(logical)
        for index in self.owner.trainable_roots:
            name = self.owner.names[index]
            value = current[name]
            shape,dtype,stride = self.owner.root_metadata[index]
            if tuple(value.stride()) != stride:
                if stride != _contiguous_stride(shape):
                    raise ValueError("Original F32 endpoint requires its actual source parameter layout")
                current[name] = value.contiguous()
        self.owner.refresh(current)
        self._observe_completion_roots()

    def forward(self, value, *, save_backward=True, **context):
        name = self.owner.ports[0].name
        return self.owner.forward({name:value,**context},save_backward=save_backward and self.has_vjp)

    def backward(self, gradient):
        if not self.has_vjp:
            return None,{}
        inputs,named = self.owner.backward(gradient)
        names = tuple(port.name for port in self.owner.ports if port.differentiable)
        if len(names) > 1 or set(inputs) != set(names):
            raise ValueError("Module endpoint needs the original shared-input gradient arrival owner")
        return inputs[names[0]] if names else None,named

    def boundary_tensors(self):
        return self.owner.boundary_tensors()

    def rebind_leaves(self, mapping):
        self.owner.rebind_leaves(mapping)
        self._observe_completion_roots()

    def provenance(self):
        return self.owner.provenance()


class SourceFP32PositionEndpoint:
    """Actual frozen source position callable with explicit readonly aliases.

    Some source modules expose an unregistered alias such as the original
    frequency table. Bind those aliases to their actual registered roots
    after device movement and every physical boundary. Never treat the old
    HOST alias as a changing numerical tensor or invent a replacement formula.
    """
    safe_default = False
    pending = None
    parameter_names = ()

    def __init__(self,module,*,device):
        self.device=torch.device(device)
        roots={id(value):(kind,name)for kind,iterator in (("parameter",module.named_parameters(remove_duplicate=False)),
            ("buffer",module.named_buffers(remove_duplicate=False)))for name,value in iterator}
        if any(value.requires_grad for value in module.parameters()):
            raise ValueError("Position source requires its actual trainable derivative owner")
        if any(value.is_floating_point()and value.dtype!=torch.float32
               for value in (*module.parameters(),*module.buffers())):
            raise ValueError("F32 source position roots cannot be narrowed or implicitly promoted")
        self.aliases=[]
        for path,child in module.named_modules(remove_duplicate=False):
            for name,value in vars(child).items():
                if isinstance(value,torch.Tensor):
                    if id(value)not in roots:
                        raise ValueError("Original position has an undeclared Tensor source, not a registered-root alias")
                    self.aliases.append((path,name,*roots[id(value)]))
        function=inspect.unwrap(type(module).forward)
        self.source_callable=dict(name=type(module).__module__+"."+type(module).__qualname__,
            forward_sha256=hashlib.sha256(inspect.getsource(function).encode()).hexdigest())
        self.view=deepcopy(module).to(self.device)
        self.root_names=tuple((kind,name)for kind,iterator in (("parameter",self.view.named_parameters(remove_duplicate=False)),
            ("buffer",self.view.named_buffers(remove_duplicate=False)))for name,_ in iterator)
        self._restore_aliases()
        self.static_source=self._static()
        self.generation=0

    def _static(self):
        from .dense_source_functional import _static_value
        skip={"_parameters","_buffers","_modules","_non_persistent_buffers_set"}
        return tuple((path,{name:_static_value(value)for name,value in vars(child).items()
            if name not in skip and not isinstance(value,torch.Tensor)
            and not name.startswith(("_forward_","_backward_","_state_dict_","_load_state_dict_"))})
            for path,child in self.view.named_modules(remove_duplicate=False))

    def _root(self,kind,name):
        return self.view.get_parameter(name)if kind=="parameter"else self.view.get_buffer(name)

    def _restore_aliases(self):
        for path,name,kind,root in self.aliases:
            setattr(self.view.get_submodule(path),name,self._root(kind,root))

    def refresh(self,logical):
        self.generation+=1

    @torch.no_grad()
    def forward(self,hidden,*,save_backward=False,positions):
        if save_backward or self.generation<1:
            raise ValueError("Frozen position source executes only at its actual refreshed readonly generation")
        if self._static()!=self.static_source:
            raise RuntimeError("Source position configuration changed after its original contract was pinned")
        values=(*self.boundary_tensors(),hidden,positions)
        versions=tuple(value._version for value in values)
        result=self.view(hidden,positions)
        if (not isinstance(result,tuple)or len(result)!=2 or any(value.dtype!=torch.float32
                or value.device!=self.device or value.shape[:2]!=hidden.shape[:2]for value in result)):
            raise ValueError("Actual source position changed its declared F32 B/S/D pair")
        if versions!=tuple(value._version for value in values)or self._static()!=self.static_source:
            raise RuntimeError("Source position mutates readonly input/state; requires its actual mutable-state owner")
        return torch.cat(result,dim=-1)

    def boundary_tensors(self):
        return tuple({id(value):value for value in (self._root(kind,name)for kind,name in self.root_names)}.values())

    def rebind_leaves(self,mapping):
        for kind,name in self.root_names:
            value=self._root(kind,name)
            replacement=mapping[id(value)]
            if (value.shape,value.dtype,value.device,value.stride())!=(replacement.shape,replacement.dtype,replacement.device,replacement.stride()):
                raise ValueError("Position boundary changed original root bytes/layout authority")
            parent,_,local=name.rpartition(".")
            table=self.view.get_submodule(parent)._parameters if kind=="parameter"else self.view.get_submodule(parent)._buffers
            table[local]=replacement
        self._restore_aliases()

    def provenance(self):
        return dict(contract="ACTUAL_FROZEN_SOURCE_POSITION_WITH_REGISTERED_ROOT_ALIASES_V1",
            source_callable=self.source_callable,root_aliases=self.aliases,
            static_source=self.static_source,
            source_dtype="torch.float32",original_source_math=True,new_position_formula=False,
            independent_TT_qualification=False)


class SourceNormHead(nn.Module):
    """Convenience source module only for an explicitly verified plain head."""
    def __init__(self, actual_norm, actual_head):
        super().__init__()
        self.actual_norm,self.actual_head = actual_norm,actual_head

    def forward(self, hidden):
        if self.actual_norm is not None:
            hidden = self.actual_norm(hidden)
        return self.actual_head(hidden)


from .dense_trainable_bridge import DenseModuleCausalDeviceEdges


class SourceFP32DeviceEdges(DenseModuleCausalDeviceEdges):
    """Same causal loss/merge/optimizer authority protocol, F32 source ports.

    The actual input, output and rotary modules are explicit source owners.
    No legacy BF16 expression tape or HOST embedding lookup is substituted.
    Only fixed prepared geometry is represented by this first factory.
    """
    safe_default = False
    requires_native_module_input = True
    source_input_plans = ()  # Actual source callable, no legacy/frozen lookup rows.

    def __init__(self, packed, *, inputs, outputs, positions, layers, device, ignored_index=-100):
        self.packed,self.device = packed,torch.device(device)
        self.inputs,self.outputs,self.positions,self.layers = inputs,outputs,positions,tuple(layers)
        from .dense_module_bucket_lifetime import CompletedModuleBucketBindings
        self.completed_module_bindings = CompletedModuleBucketBindings()
        self.frozen_module_pool = None
        self.ignored_index,self.accumulation_order = ignored_index,None
        self.vocabulary_size = packed.canonical.lm_head_weight.shape[0]
        shape = packed.shape
        self.host = SimpleNamespace(canonical=packed.canonical,sequence_buckets=(shape.sequence_length,))
        self.engine = None
        self._active_sequence = shape.sequence_length
        self._execution_shape = shape
        self._pending_hidden = self._parameter_authority = self._output_gradients = None
        self._validation_hidden = self._validation_authority = None
        self._failed = False
        self.decoder_norm_bindings = ()  # Actual original layer VJP owns every norm.
        # This first factory still owns one actually prepared source bucket.
        # Metadata slots do not invent an observation or a dynamic-bucket owner.
        self._module_buckets = {shape.sequence_length: (inputs, outputs, None, None, ())}
        self._installed_norm_chains = {}
        self.supports_dynamic_position_ids = True

    def _require_observed_geometry(self,batch_size,sequence):
        if (batch_size,sequence) != (self.packed.shape.batch_size,self.packed.shape.sequence_length):
            raise ValueError("F32 source factory requires its actual compiled B/S bucket")

    def prepare_initial_hidden(self,input_ids,*,training=True,device_input_ids=None,
                               position_ids=None,device_position_ids=None):
        shape = self.packed.shape
        if (self._failed or self.engine is None or self.pending or self.validation_pending
                or self.engine._pending_shape is not None or self.engine._pending_gradients is not None
                or type(training) is not bool or input_ids.device.type != "cpu"
                or input_ids.dtype != torch.int64 or tuple(input_ids.shape) != (shape.batch_size,shape.sequence_length)):
            raise RuntimeError("F32 source input requires its healthy idle optimizer/input authority")
        if position_ids is None:
            if device_position_ids is not None:
                raise ValueError("Device positions require their actual HOST data-plan identity")
            position_ids = torch.arange(shape.sequence_length,dtype=torch.int64).reshape(1,-1).expand(shape.batch_size,-1).contiguous()
        if (position_ids.device.type != "cpu" or position_ids.dtype != torch.int64
                or position_ids.shape != input_ids.shape):
            raise ValueError("Original F32 source positions require actual matched integer B/S")
        try:
            logical = self.packed.logical_state(self._current_pages())
            for endpoint in (self.inputs,self.outputs,self.positions):
                endpoint.refresh(logical)
            ids = input_ids.to(self.device) if device_input_ids is None else device_input_ids
            pos = position_ids.to(self.device) if device_position_ids is None else device_position_ids
            if any(t.dtype != torch.int64 or t.device != self.device or t.shape != input_ids.shape for t in (ids,pos)):
                raise ValueError("F32 input/position transport changed source dtype/device/shape")
            hidden = self.inputs.forward(ids,save_backward=training)
            hidden, = self._retire(self.inputs,(hidden,))
            packed_positions = self.positions.forward(hidden,save_backward=False,positions=pos)
            packed_positions, = self._retire(self.positions,(packed_positions,))
            dimension = self.packed.canonical.architecture.head_dimension
            cos,sin = (part.contiguous() for part in packed_positions.split(dimension,dim=-1))
            for layer in self.layers:
                layer.stage_context(dict(ids=pos,cos=cos,sin=sin))
            if training:
                self._pending_hidden,self._parameter_authority = hidden,self.engine.optimizer_state
            else:
                self._validation_hidden,self._validation_authority = hidden,self.engine.optimizer_state
            return hidden
        except BaseException:
            self._failed = True
            raise

    embed = prepare_initial_hidden

    def provenance(self):
        return dict(contract=SOURCE_OUTER_CONTRACT,source_dtype="torch.float32",
            input=self.inputs.provenance(),output=self.outputs.provenance(),positions=self.positions.provenance(),
            loss_backward_owner="UNCHANGED_DenseModuleCausalDeviceEdges.loss_and_top_gradient",
            gradient_merge_owner="UNCHANGED_DenseModuleCausalDeviceEdges.merge_backward",
            actual_device_embedding=True,source_original_position_module=True,
            native_full_model_qualified=False,actual_physical_memory_qualified=False,
            original_TT_FLOAT32_SDPA_reference="BLOCKED_UNSUPPORTED_DTYPE")

    def native_input_source_document(self):
        from .native_module_inputs import CONTRACT,validate_document
        shape=self.packed.shape
        values=self.packed.canonical.logical_state()
        names=set(self.inputs.parameter_names)
        return validate_document(dict(contract=CONTRACT,runtime_token_port="input_ids",input_dtype="torch.int64",
            input_shape=[shape.batch_size,shape.sequence_length],
            hidden_shape=[shape.batch_size,shape.sequence_length,shape.hidden_features],
            input_expression_sha256=self.inputs.owner.contract_sha256,
            source_parameter_order=list(self.packed.canonical.parameter_order),
            input_trainable_roots=[dict(name=name,shape=list(values[name].shape),dtype=str(values[name].dtype))
                for name in self.packed.canonical.parameter_order if name in names],
            parameter_authority="SOLE_DENSE_PACKED_OPTIMIZER_STATE",HOST_lookup_or_activation_export=False,
            device_source_module_preserved=True,numerical_or_physical_acceptance=False))


def build_source_fp32_training_engine(model, *, input_module, output_module, rotary_module,
        repeat_kv, batch_size, sequence_length, device, descriptor_bundle,
        outer_source_contract, ignored_index=-100,cache_root=None):
    """Explicit source-module assembly into the SAME existing Native engine.

    Outer modules must be the actual independently observed source prefix and
    head. SourceNormHead is appropriate only when that plain source composition
    is independently established. Public defaults/gates are unchanged.
    """
    if outer_source_contract != SOURCE_OUTER_CONTRACT:
        raise ValueError("F32 factory needs actual source-owned outer modules, not guessed head/prefix semantics")
    from .dense_state import collect_dense_state
    from .dense_typed_state import pack_dense_parameters
    from .dense_packed_state import DenseAdapterGeometry
    from .dense_projection import DenseDestinations
    from .dense_training_engine import DenseTrainingEngine
    from .physical_geometry import RankGeometry
    precision = observe_fp32_source_precision(model)
    from .dense_source_fp32_projection_contract import collect_source_projection_state
    canonical,projection_contract = collect_source_projection_state(model,precision)
    actual_names = {name for name,value in model.named_parameters() if value.requires_grad}
    if actual_names != set(canonical.logical_state()):
        raise ValueError("Source F32 factory must bind every actual trainable; additional modules need their complete roster")
    device = torch.device(device)
    ranks = tuple(p.logical_rank for p in canonical.projections if p.logical_rank is not None)
    if not ranks:
        raise ValueError("First F32 dense factory requires its actual existing adapter state")
    d = canonical.architecture
    packed = pack_dense_parameters(canonical.logical_state(),parameter_order=canonical.parameter_order)
    packed = replace(packed,canonical=canonical,execution_shape=DenseAdapterGeometry(len(canonical.layers),
        batch_size,sequence_length,d.hidden_size,d.intermediate_size,d.attention_heads*d.head_dimension,
        d.kv_heads*d.head_dimension,RankGeometry(max(ranks)).physical_rank,ranks))
    def boundary(values):
        if device.type == "cpu":
            return tuple(values)
        from .segmented_resident_engine import _device_data_leaves
        return _device_data_leaves(tuple(values),allow_materialized_aliases=True)
    b,s,h,hd = batch_size,sequence_length,d.hidden_size,d.head_dimension
    shape,position_shape = (b,s,h),(b,s,hd)
    global_names = {id(value):name for name,value in model.named_parameters() if value.requires_grad}
    layers = []
    for index,mapping in enumerate(canonical.mapping.layers):
        module = model.get_submodule(mapping.path)
        attention = model.get_submodule(mapping.attention_path)
        relative = mapping.attention_path.removeprefix(mapping.path+".")
        contract = SourceFP32AttentionContract(b,d.attention_heads,d.kv_heads,s,hd,
            float(attention.scaling),window=getattr(attention,"sliding_window",None))
        names = {name:global_names[id(value)] for name,value in module.named_parameters(remove_duplicate=False) if value.requires_grad}
        owner = SourceFP32DecoderModuleOwner(module,attention_path=relative,attention_contract=contract,
            destinations=DenseDestinations(device,namespace=0xF32000+index),repeat_kv=repeat_kv,
            parameter_names=names,
            ports=(Port("hidden",shape,torch.float32,True),Port("ids",(b,s),torch.int64),
                Port("cos",position_shape,torch.float32),Port("sin",position_shape,torch.float32)),
            call_args=(Ref("hidden"),),call_kwargs=dict(position_ids=Ref("ids"),
                position_embeddings=(Ref("cos"),Ref("sin")),attention_mask=None,use_cache=False),
            output_port=Port("out",shape,torch.float32),device=device,boundary=boundary,
            deterministic_contract=DETERMINISTIC_SOURCE)
        layers.append(SourceFP32DecoderLayerBinding(owner,hidden_port="hidden"))
    inputs = SourceFP32Endpoint(input_module,model=model,
        ports=(Port("ids",(b,s),torch.int64),),call_args=(Ref("ids"),),call_kwargs={},
        output_port=Port("hidden",shape,torch.float32),device=device,boundary=boundary)
    outputs = SourceFP32Endpoint(output_module,model=model,
        ports=(Port("hidden",shape,torch.float32,True),),call_args=(Ref("hidden"),),call_kwargs={},
        output_port=Port("logits",(b,s,canonical.lm_head_weight.shape[0]),torch.float32),device=device,boundary=boundary)
    positions = SourceFP32PositionEndpoint(rotary_module,device=device)
    edges = SourceFP32DeviceEdges(packed,inputs=inputs,outputs=outputs,positions=positions,
        layers=layers,device=device,ignored_index=ignored_index)
    chain = source_fp32_chain(packed,layers,device=device,global_edges=edges)
    if descriptor_bundle is None:
        if cache_root is None:raise ValueError("F32 Native engine requires its actual typed-state policy artifact root")
        from .dense_typed_state import typed_update_policy_bundle
        descriptor_bundle=typed_update_policy_bundle(cache_root,packed)
    engine = DenseTrainingEngine(packed,model=model,descriptor_bundle=descriptor_bundle,device=device,
        cosine=None,sine=None,global_edges=edges,prepared_source_chain=chain)
    return SimpleNamespace(model=model,canonical=canonical,packed=packed,engine=engine,
        output_edges=edges,input_edges=edges,source_precision=precision,projection_contract=projection_contract,
        source_chain=chain,accepted=False,provenance=edges.provenance)
