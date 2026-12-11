"""Public factory assembly for actual module-owned causal boundaries.

Uses existing prefix/head observations and the SAME dense training engine.
The structural discovery copy never substitutes for evolving source modules.
"""
from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn

from .dense_input_edges import _isolated_modules,observe_dense_input_edges
from .dense_scalar_causal_edges import observe_dense_head_output
from .dense_trainable_bridge import (
    DenseModuleCanonicalState,DenseModuleCausalDeviceEdges,observe_decoder_trainable_norms,_source_parameter_layout,
)
from .dense_trainable_modules import TrainableModuleOwner


class _ActualInputPrefix(nn.Module):
    def __init__(self,model,plan,source_dropout_sites=()):
        super().__init__()
        self.plan=plan
        if plan.dropout_sites:
            from .training_dropout import ExplicitMaskDropout
            if len(source_dropout_sites)!=len(plan.dropout_sites):
                raise ValueError('Actual input metadata requires its complete original stochastic source sites')
            self.dropouts=nn.ModuleList([ExplicitMaskDropout(row['probability'],row['shape'])
                for row in source_dropout_sites])
        else:self.dropouts=nn.ModuleList()
        self.lookups=nn.ModuleList([model.get_submodule(path)for path,_,_ in plan.lookups])
        self.norms=nn.ModuleList([model.get_submodule(path)for path,_,_,_,_ in plan.norms])
        for index,(_,_,indices)in enumerate(plan.lookups):
            if indices is not None:self.register_buffer(f'indices_{index}',indices)
        scalars=[]
        def collect(node):
            if node[0]=='mul_tensor':
                key=len(scalars);scalars.append(node)
                self.register_buffer(f'scalar_{key}',torch.tensor(node[2],dtype=node[3]))
            for item in node[1:]:
                if isinstance(item,tuple)and item and isinstance(item[0],str):collect(item)
        collect(plan.tree)
        self.scalar_nodes=tuple(scalars)

    def forward(self,ids,position_ids=None):
        def execute(node):
            op=node[0]
            if op=='lookup':
                index=node[1]
                fixed=self.plan.lookups[index][2]
                indices=ids if fixed is None else getattr(self,f'indices_{index}')
                if position_ids is not None and index in dict(self.plan.position_lookups):
                    from .dense_input_edges import evaluate_position_expression
                    indices=evaluate_position_expression(dict(self.plan.position_lookups)[index],position_ids)
                return self.lookups[index](indices)
            if op=='add':return execute(node[1])+execute(node[2])
            if op=='mul':return execute(node[1])*node[2]
            if op=='mul_tensor':return execute(node[1])*getattr(self,f'scalar_{self.scalar_nodes.index(node)}')
            if op=='reshape':return execute(node[1]).reshape(node[2])
            if op=='norm':return self.norms[node[1]](execute(node[2]))
            if op=='dropout':return self.dropouts[node[1]](execute(node[2]))
            raise ValueError('Actual input module needs its shared stochastic/position owner for '+str(op))
        return execute(self.plan.tree)


class _ActualOutputPrefix(nn.Module):
    def __init__(self,model,canonical,contract,*,include_norm=True):
        super().__init__();self.contract=contract
        self.norm=None if canonical.final_norm is None or not include_norm else model.get_submodule(canonical.final_norm.path)
        self.head=model.get_output_embeddings()
        if self.head is None:
            raise ValueError('Actual functional tied head needs its existing separately observed functional owner')

    def forward(self,hidden):
        if self.norm is not None:hidden=self.norm(hidden)
        def phases(value,sequence):
            for op,scalar,dtype in sequence:
                value=value.to(dtype)if op=='cast'else value*scalar if op=='mul'else value/scalar
            return value
        return phases(self.head(phases(hidden,self.contract.pre_head_phases)),self.contract.post_head_phases)


class DenseSourceNormHeadOwner:
    """Actual source high-level norm + independently observed head callable.

    Standard nn.LayerNorm must keep its TT high-level operation/VJP. A CPU
    metadata tape's raw native_layer_norm tuple is not that execution contract.
    This composition shares the existing packed authority and saved lifetimes.
    """
    def __init__(self,module,canonical,*,observation,head_observation,device,boundary,head_owner=None,frozen_pool=None):
        from .dense_trainable_layer_norm import SourceTTTrainableLayerNormBinding
        self.observation,self.head_observation=observation,head_observation
        self.device=torch.device(device);self.boundary=boundary
        from .dense_source_modules import source_layer_norm
        selected=source_layer_norm(module)
        if selected is None:raise ValueError('Composed source norm/head requires its actual high-level LayerNorm callable')
        names=selected.parameter_names(canonical.trainable_roster)
        self.norm=SourceTTTrainableLayerNormBinding(selected.module,parameter_names=names,
            input_shape=observation.expression.root_shapes[0],input_dtype=observation.expression.root_dtypes[0],
            device=device,boundary=boundary,allow_frozen=not names,frozen_pool=frozen_pool)
        self.head=(TrainableModuleOwner(head_observation,device=device,boundary=boundary,frozen_pool=frozen_pool)if head_owner is None else head_owner)
        self._saved=None

    @property
    def pending(self):return self._saved

    def refresh(self,logical):
        if self._saved is not None:raise RuntimeError('Consume the complete source norm/head generation first')
        self.norm.refresh(logical)
        self.head.refresh(_source_parameter_layout(self.head_observation,logical))

    def forward(self,source,*,save_backward=True):
        if self._saved is not None:raise RuntimeError('Source norm/head output already has a pending VJP')
        value,saved=self.norm.forward(source,save_backward=save_backward)
        result=self.head.forward(value,save_backward=save_backward)
        self._saved=saved
        return result

    def backward(self,gradient):
        if self._saved is None:raise RuntimeError('Source norm/head VJP requires its saved current generation')
        dy,named=self.head.backward(gradient)
        dx=self.norm.backward(self._saved,dy)
        norm_named=self.norm.take_gradients()
        if named.keys()&norm_named.keys():
            raise ValueError('Shared norm/head parameter requires independently observed gradient arrival order')
        self._saved=None
        return dx,{**named,**norm_named}

    def boundary_tensors(self):
        return self.norm.boundary_tensors()+self.head.boundary_tensors()+(()if self._saved is None else self._saved.tensors)

    def rebind_leaves(self,mapping):
        self.norm.rebind_leaves(mapping);self.head.rebind_leaves(mapping)
        if self._saved is not None:
            self._saved=self._saved.rebind(lambda values:tuple(mapping[id(value)]for value in values))

    def provenance(self):
        return dict(contract='ACTUAL_HIGHLEVEL_SOURCE_NORM_AND_OBSERVED_HEAD_V1',
            norm=self.norm.provenance(),head=self.head.observation.provenance(),
            raw_native_layer_norm_tuple_tape_is_NOT_executed=True,
            source_metadata_signature=self.observation.expression.sha256,
            numerical_accepted=False,physical_accepted=False)


def _actual_output_dtype(module,*,shape,dtype):
    """Actual callable type observation; no model data or numerical oracle."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    with torch.random.fork_rng(devices=[]),torch.no_grad(),FakeTensorMode(allow_non_fake_inputs=True):
        value=module(torch.empty(shape,dtype=dtype))
    if not isinstance(value,torch.Tensor)or value.dtype not in(torch.bfloat16,torch.float32):
        raise ValueError('Actual source output requires its represented BF16/FP32 tensor precision')
    return value.dtype


def _input_discovery_view(model,canonical):
    view=_isolated_modules(canonical.geometry_discovery_model)
    # Full/row wrappers are computational modules, not plain lookup tables.
    # The outer prefix observer needs the table's structural leaf only; the
    # actual callable is reinstated in _ActualInputPrefix and independently
    # replayed below. No original model flag/module/weight is changed.
    source=model.get_input_embeddings()
    path=canonical.mapping.embedding_path
    weight=source.weight
    if not isinstance(view.get_submodule(path),nn.Embedding):
        shadow=nn.Embedding(weight.shape[0],weight.shape[1],device='meta',dtype=weight.dtype)
        shadow.weight=nn.Parameter(weight.detach(),requires_grad=False)
        parent,_,name=path.rpartition('.')
        view.get_submodule(parent)._modules[name]=shadow
    return view


def _require_module_operator_coverage(observation):
    missing={node.operator for node in (*observation.expression.forward_nodes,*observation.expression.backward_nodes)
             if node.operator.startswith('aten.native_layer_norm')}
    if missing:
        raise NotImplementedError('ACTUAL_TRAINABLE_NORM_OWNER_REQUIRED: raw native_layer_norm tuple is not the actual high-level TT operation; reuse source-typed norm owners')


@dataclass
class DenseModuleCausalHostEdges:
    canonical:object
    model:object
    sequence_buckets:tuple
    plans:dict
    observations:dict
    ignored_index:int=-100
    output_contract:object=None
    head_observations:dict|None=None
    source_dropout_sites_by_sequence:dict|None=None

    def __post_init__(self):
        self.output_edges=SimpleNamespace(contract=self.output_contract)

    def plan_for(self,sequence,*,batch_size=None):
        if sequence not in self.plans:
            raise ValueError('Module causal source observations require the exact planned physical bucket')
        plan=self.plans[sequence]
        if batch_size is not None and batch_size!=plan.batch_size:
            raise ValueError('Module causal source observations require their actual physical batch')
        return plan

    def to(self,device,*,packed,dropout_controller=None):
        stochastic=any(plan.dropout_sites for plan in self.plans.values())
        if stochastic:
            from .dense_promoted_dropout import OrdinalFP32DropoutController
            if type(dropout_controller)is not OrdinalFP32DropoutController or self.source_dropout_sites_by_sequence is None:
                raise ValueError('Module causal stochastic input needs its same complete source-ordinal owner')
        elif dropout_controller is not None:
            from .dense_promoted_dropout import OrdinalFP32DropoutController
            if type(dropout_controller)is not OrdinalFP32DropoutController:
                raise ValueError('Module residual stochastic state needs the actual shared source ordinal controller')
        def boundary(values):
            if torch.device(device).type!='xla':return tuple(values)
            from .segmented_resident_engine import _device_data_leaves
            return _device_data_leaves(tuple(values),allow_materialized_aliases=True)
        from .dense_module_bucket_lifetime import FrozenModuleParameterPool
        frozen_pool=FrozenModuleParameterPool(device=device,boundary=boundary)
        def prepare_bucket(sequence):
            plan=self.plan_for(sequence,batch_size=packed.shape.batch_size)
            io,oo=self.observations[sequence]
            from .dense_source_modules import source_layer_norm
            source_input_norm=any(source_layer_norm(self.model.get_submodule(path))is not None
                for path,*_ in plan.norms)
            if torch.device(device).type=='xla':
                if not source_input_norm:_require_module_operator_coverage(io)
                if not self.head_observations:_require_module_operator_coverage(oo)
            norms=observe_decoder_trainable_norms(self.model,self.canonical,
                tokens=packed.shape.batch_size*sequence,device=device,boundary=boundary,batch_size=packed.shape.batch_size,
                frozen_pool=frozen_pool,
                input_dtype=io.expression.root_dtypes[io.expression.root_names.index('output_gradient')])
            if torch.device(device).type=='xla':
                from .dense_trainable_layer_norm import SourceTTTrainableLayerNormBinding
                for _,_,owner in norms:
                    if not isinstance(owner,SourceTTTrainableLayerNormBinding):_require_module_operator_coverage(owner.observation)
            output_owner=None
            storage_policy=self.canonical.frozen_storage_policy
            storage_head=None
            if storage_policy is not None and storage_policy.reduced:
                from .native_frozen_storage_plan import source_storage_module_owner
                source_output=_ActualOutputPrefix(self.model,self.canonical,self.output_contract,
                    include_norm=not bool(self.head_observations))
                head_observation=self.head_observations[sequence]if self.head_observations else oo
                if storage_policy.module_formats(source_output,head_observation):
                    storage_head=source_storage_module_owner(head_observation,source_output,storage_policy,
                        device=device,boundary=boundary)
                    if not self.head_observations:output_owner=storage_head
            if self.head_observations:
                output_owner=DenseSourceNormHeadOwner(self.model.get_submodule(self.canonical.final_norm.path),
                    self.canonical,observation=oo,head_observation=self.head_observations[sequence],
                    device=device,boundary=boundary,head_owner=storage_head,frozen_pool=frozen_pool)
            input_owner=None
            if source_input_norm or plan.position_lookups or plan.dropout_sites:
                from .dense_module_input_owner import DenseSourceInputPrefixOwner
                input_owner=DenseSourceInputPrefixOwner(self.model,self.canonical,plan,
                    observation=io,device=device,boundary=boundary,frozen_pool=frozen_pool,
                    **(dict(dropout_controller=dropout_controller,
                        source_dropout_sites=self.source_dropout_sites_by_sequence[sequence])if plan.dropout_sites else{}))
            return dict(input_observation=io,output_observation=oo,decoder_norm_bindings=norms,
                output_owner=output_owner,input_owner=input_owner)
        sequence=packed.shape.sequence_length
        bundle=prepare_bucket(sequence)
        result=DenseModuleCausalDeviceEdges(self.canonical,packed=packed,device=device,
            ignored_index=self.ignored_index,frozen_pool=frozen_pool,**bundle)
        result.host=self
        result.owns_native_module_position_inputs=any(plan.position_lookups for plan in self.plans.values())
        result.supports_dynamic_position_ids=(result.owns_native_module_position_inputs
            and not self.canonical.architecture.rope.uses_rope)
        result._module_bucket_factory=prepare_bucket
        result.source_input_plans=tuple(self.plans.values())
        self._actual_output_owner=None if bundle['output_owner'] is None else bundle['output_owner'].provenance()
        self._actual_input_owner=None if bundle['input_owner'] is None else bundle['input_owner'].provenance()
        return result

    def provenance(self):
        return dict(contract='ACTUAL_TRAINABLE_CAUSAL_MODULE_BINDINGS_V1',
            roster=self.canonical.trainable_roster.provenance(),
            per_physical_bucket={sequence:dict(input=io.provenance(),output=oo.provenance())
                for sequence,(io,oo)in self.observations.items()},
            **(dict(actual_output_execution_owner=self._actual_output_owner)
               if getattr(self,'_actual_output_owner',None)is not None else {}),
            **(dict(actual_input_execution_owner=self._actual_input_owner)
               if getattr(self,'_actual_input_owner',None)is not None else {}),
            sole_optimizer_authority='existing_dense_engine',numerical_accepted=False,physical_accepted=False)


def dense_module_causal_host_edges(canonical,model,*,sequence_buckets,initial_sequence,batch_size,ignored_index=-100,
                                   dynamic_positions=False,source_dropout_sites_by_sequence=None):
    if not isinstance(canonical,DenseModuleCanonicalState):
        raise ValueError('Actual module causal binding needs the complete real source trainable roster')
    if type(dynamic_positions)is not bool:raise ValueError('Dynamic module positions require an explicit source observation flag')
    # Resolve the same observer at call time so the existing source-input
    # preparation wrapper can request actual dynamic position ports.
    from .dense_input_edges import observe_dense_input_edges
    buckets=tuple(sorted(set(sequence_buckets)))
    if initial_sequence not in buckets:
        raise ValueError('Module observations must include the actual initial physical sequence')
    discovery=_input_discovery_view(model,canonical)
    contract=observe_dense_head_output(canonical.geometry_discovery_model,canonical,allow_module_head=True)
    output=_ActualOutputPrefix(model,canonical,contract)
    plans={};observations={};head_observations={}
    for sequence in buckets:
        plan=observe_dense_input_edges(discovery,canonical,sequence_length=sequence,batch_size=batch_size,
            **(dict(dynamic_positions=True)if dynamic_positions else{}),
            **(dict(dropout_namespace='module.source.input')if source_dropout_sites_by_sequence is not None else{}))
        sites=()if source_dropout_sites_by_sequence is None else source_dropout_sites_by_sequence[sequence]
        if plan.dropout_sites and not sites:
            raise ValueError('Actual module input dropout needs its existing complete source stochastic roster')
        from .dense_source_modules import source_layer_norm
        source_input_norm=any(source_layer_norm(model.get_submodule(path))is not None
            for path,*_ in plan.norms)
        final=None if canonical.final_norm is None else model.get_submodule(canonical.final_norm.path)
        source_final_norm=final is not None and source_layer_norm(final)is not None
        prefix=_ActualInputPrefix(model,plan,sites)
        io=canonical.trainable_roster.observe_component(prefix,
            input_shape=(batch_size,sequence),input_dtype=torch.long,
            output_shape=(batch_size,sequence,canonical.architecture.hidden_size),
            output_dtype=torch.float32 if sites else torch.bfloat16,allow_frozen=True,
            allow_abstract_tuple_metadata=source_input_norm)
        caller_dtype=torch.float32 if sites else torch.bfloat16
        dtype=_actual_output_dtype(output,shape=(batch_size,sequence,canonical.architecture.hidden_size),dtype=caller_dtype)
        oo=canonical.trainable_roster.observe_component(output,
            input_shape=(batch_size,sequence,canonical.architecture.hidden_size),input_dtype=caller_dtype,
            output_shape=(batch_size,sequence,contract.vocabulary_size),output_dtype=dtype,allow_frozen=True,
            allow_abstract_tuple_metadata=source_final_norm)
        if source_final_norm:
            head_observations[sequence]=canonical.trainable_roster.observe_component(
                _ActualOutputPrefix(model,canonical,contract,include_norm=False),
                input_shape=(batch_size,sequence,canonical.architecture.hidden_size),input_dtype=caller_dtype,
                output_shape=(batch_size,sequence,contract.vocabulary_size),output_dtype=dtype,allow_frozen=True)
        # Prefix replay is derived from the observed outer tree and executes
        # the actual full/row modules. Independent module tapes retain the
        # original source parameters and all changing-parameter VJPs.
        plans[sequence]=plan;observations[sequence]=(io,oo)
    return DenseModuleCausalHostEdges(canonical,model,buckets,plans,observations,ignored_index,contract,
        head_observations,source_dropout_sites_by_sequence)
