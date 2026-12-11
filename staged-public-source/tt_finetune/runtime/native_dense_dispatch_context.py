"""Actual generic Dense dispatch facts, not numerical-family acceptance.

Observe only selected Python owners, source functions and tensor metadata in
cold Source preparation. No Tensor arithmetic, values, gradients, compiler
resolve, device client or mutable model traversal is performed.
"""
import hashlib
import inspect
from pathlib import Path

ENGINE_CLASSES={('tt_finetune.runtime.dense_training_engine','DenseTrainingEngine'),
    ('tt_finetune.runtime.dense_buckets','BucketedDenseTrainingEngine')}


def source_generic_dense_dispatch_context(executor,*,package_root,execution_context=None):
    from .native_owner_families import _metadata,_python_class_descriptor,sha
    engine=executor.engine
    if(type(engine).__module__,type(engine).__qualname__)not in ENGINE_CLASSES:return None
    root=Path(package_root).resolve(strict=True);chain=engine.chain
    def owner(value):
        return None if value is None else _python_class_descriptor(type(value),str(root))
    def function(fn):
        fn=getattr(fn,'__func__',fn);wrappers=[]
        while inspect.isfunction(fn)and getattr(fn,'__wrapped__',None)is not None:
            closed=dict(zip(fn.__code__.co_freevars,fn.__closure__ or ()))
            factory=closed.get('ctx_factory');inner=closed.get('func')
            context=None if factory is None else getattr(factory.cell_contents,'__self__',None)
            if (fn.__code__.co_name!='decorate_context'or set(closed)!={'ctx_factory','func'}
                    or type(context).__module__!='torch.autograd.grad_mode'
                    or type(context).__qualname__!='no_grad'
                    or inner.cell_contents is not fn.__wrapped__):
                raise ValueError('Actual Dense callable has an unrepresented numerical wrapper')
            wrappers.append(dict(contract='ORIGINAL_TORCH_NO_GRAD_PHASE_WRAPPER_ONLY',
                source_module='torch.utils._contextlib',source_sha256=sha(inspect.getsourcefile(fn))))
            fn=inner.cell_contents
        file=inspect.getsourcefile(fn)
        if not file:raise ValueError('Actual selected Dense callable has no preserved source')
        path=Path(file).resolve(strict=True)
        if not path.is_relative_to(root):raise ValueError('Actual selected Dense callable escaped its source package')
        return dict(module=fn.__module__,qualname=fn.__qualname__,source=str(path.relative_to(root)),
            source_sha256=sha(path),function_source_sha256=hashlib.sha256(inspect.getsource(fn).encode()).hexdigest(),
            original_nonnumerical_phase_wrappers=wrappers)
    def tensor(value):
        return None if value is None else dict(shape=list(value.shape),dtype=str(value.dtype))
    def activation(layer):
        if layer.gated_mlp is not None:
            return dict(route='gated_mlp_child',owner=owner(layer.gated_mlp),ordinary_activation_executed=False)
        if layer.numerical_contract=='architecture_safe_compiled_tt_affine_pre_norm_replay':
            from .dense_compiled_affine_replay import compiled_gelu_forward,compiled_gelu_backward
            functions=(compiled_gelu_forward,compiled_gelu_backward);route='original_compiled_gelu_new'
        elif layer.mlp_activation_contract is None:
            from .dense_activation import ordinary_activation_forward,ordinary_activation_backward
            functions=(ordinary_activation_forward,ordinary_activation_backward);route='ordinary_activation_source'
        else:
            expression=layer.mlp_activation_contract.expression
            return dict(route='actual_observed_activation_expression',owner=owner(expression),
                expression_provenance=_metadata(expression.provenance()),ordinary_activation_executed=False)
        result=dict(route=route,actual_kind=layer.descriptor.mlp_activation,
            forward=function(functions[0]),backward=function(functions[1]),ordinary_activation_executed=True)
        if route=='original_compiled_gelu_new':
            up=layer.projections['mlp_up'].projection;down=layer.projections['mlp_down'].projection
            result['actual_compiled_GELU_caller']=dict(batch_size=layer.batch_size,
                sequence_length=layer.sequence_length,tokens=layer.tokens,
                hidden=up.weight_out_in.shape[1],intermediate=up.weight_out_in.shape[0],
                projection_roles=['mlp_up','mlp_down'],projection_paths=[up.path,down.path],
                projection_weight_shapes=[list(up.weight_out_in.shape),list(down.weight_out_in.shape)],
                input_dtype_guard='torch.bfloat16',forward_input_shape=[layer.tokens,up.weight_out_in.shape[0]],
                backward_gradient_shape=[layer.tokens,up.weight_out_in.shape[0]],
                source_guard_origin='ACTUAL_SELECTED_COMPILED_GELU_RUNTIME_CHECKS')
        if (route=='ordinary_activation_source'and layer.numerical_contract=='architecture_safe_compiled_tt_parallel_affine_replay'
                and layer.descriptor.mlp_activation=='gelu'):
            up=layer.projections['mlp_up'];down=layer.projections['mlp_down']
            result['actual_parallel_erf_GELU_caller']=dict(batch_size=layer.batch_size,
                actual_sequence_length=layer.sequence_length,tokens=layer.tokens,
                hidden=up.inputs,intermediate=up.outputs,
                projection_roles=['mlp_up','mlp_down'],projection_paths=[up.projection.path,down.projection.path],
                projection_owner_classes=[[type(p).__module__,type(p).__qualname__]for p in(up,down)],
                projection_weight_shapes=[list(p.projection.weight_out_in.shape)for p in(up,down)],
                projection_bound_root_dtypes=[{name:str(getattr(p,name).dtype)if getattr(p,name,None)is not None else None
                    for name in('weight','bias','a','b')}for p in(up,down)],
                source_guard_origin='ACTUAL_SELECTED_BF16_PROJECTION_AND_ORDINARY_ERF_ACTIVATION_RUNTIME_GUARDS')
        return result
    layers=[]
    for index,layer in enumerate(chain.layers):
        projections=[]
        for role,value in layer.projections.items():
            actual=value.projection
            projections.append(dict(role=role,owner=owner(value),weight=tensor(actual.weight_out_in),
                bias=tensor(actual.bias),lora_a=tensor(actual.lora_a),lora_b=tensor(actual.lora_b),
                source_storage_layout=actual.source_storage_layout,logical_rank=actual.logical_rank,
                physical_rank=getattr(value,'physical_rank',None),lora_scale=actual.lora_scale,
                reference_base_width=getattr(value,'reference_base_width',None),
                reference_rank_width=getattr(value,'reference_rank_width',None),
                actual_bound_A=tensor(getattr(value,'a',None)),actual_bound_B=tensor(getattr(value,'b',None))))
        norms=[]
        for slot,value in layer.native_norms.items():
            row=dict(slot=slot,route='actual_native_norm_owner',owner=owner(value))
            from .native_compiled_affine_child_family import source_compiled_affine_metadata,decoder_compiled_affine_context
            affine=source_compiled_affine_metadata(value,decoder_compiled_affine_context(layer,slot))
            if affine is not None:row['actual_compiled_affine_norm']=_metadata(affine)
            norms.append(row)
        if layer.norms:
            from .dense_layer_norm import frozen_layer_norm_forward,frozen_layer_norm_backward
            for slot,(weight,bias,epsilon)in layer.norms.items():
                norms.append(dict(slot=slot,route='literal_frozen_layer_norm_functions',weight=tensor(weight),
                    bias=tensor(bias),epsilon=epsilon,forward=function(frozen_layer_norm_forward),
                    backward=function(frozen_layer_norm_backward)))
        attention=(getattr(layer,'eager_attention',None)or getattr(layer,'logical_head_attention',None))
        if attention is None:
            if layer.descriptor.rope.uses_rope:
                from ..kernels.native_partial_attention_autograd import NativePartialStreamedAttentionFunction
                attention=NativePartialStreamedAttentionFunction
            else:
                from .dense_ordinary_layer import _UnrotatedAttention
                attention=_UnrotatedAttention
            attention=dict(owner=_python_class_descriptor(attention,str(root)),
                forward=function(attention.forward),backward=function(attention.backward))
        else:attention=dict(owner=owner(attention))
        layers.append(dict(ordinal=index,owner=owner(layer),batch_size=layer.batch_size,
            actual_sequence_length=layer.sequence_length,projection_rows=layer.tokens,
            numerical_contract=layer.numerical_contract,post_norm=layer.post_norm,
            parallel_residual=layer.contract.parallel,
            block_contract=_metadata(layer.contract),fused_QKV_layout=_metadata(layer.layout),
            partial_QKV_selected=layer.partial_words is not None,
            activation=activation(layer),attention=attention,
            attention_contract=_metadata(layer.attention_execution_contract),
            projection_roster=projections,norm_roster=norms,
            residual_dropout_present=bool(layer.residual_dropout),projection_dropout_present=bool(layer.output_dropout)))
    replay=getattr(engine,'compiled_replay_owner',None)
    return dict(schema='ACTUAL_GENERIC_DENSE_DISPATCH_COMPOSITION_V1',origin='LIVE_SOURCE_SELECTED_OBJECTS_METADATA',
        execution_context=execution_context,engine=owner(engine),chain=owner(chain),
        actual_geometry=_metadata(chain.packed.shape),packed_ABI=chain.packed.abi_version,
        numerical_contract=getattr(engine,'numerical_contract',None),compiled_replay=owner(replay),
        compiled_replay_bound_to_same_engine=(None if replay is None else getattr(replay,'engine',None)is engine),
        compiled_backward_recompute=getattr(engine,'compiled_backward_recompute',False),layers=layers,
        parent_class_hash_IS_NOT_numerical_qualification=True,
        typed_children_and_independent_source_authorities_still_required=True,
        no_tensor_values_gradients_RNG_or_parameters_read=True,exact_physical_peak='UNKNOWN')
