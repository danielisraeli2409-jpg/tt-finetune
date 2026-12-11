"""Observed deterministic input prefix using actual module lifetime owners.

This composes existing embedding/expression and source LayerNorm operations on
the same execution device. It is not another training backend. The enclosing
dense engine alone owns optimizer state, update epochs and Native capture.
"""
import math

import torch
from torch import nn

from .dense_trainable_modules import TrainableModuleOwner
from .dense_trainable_bridge import _source_parameter_layout
from .dense_trainable_layer_norm import SourceTTTrainableLayerNormBinding


class DenseSourceInputPrefixOwner:
    def __init__(self,model,canonical,plan,*,observation,device,boundary,
                 dropout_controller=None,source_dropout_sites=(),frozen_pool=None):
        self.observation,self.plan,self.device,self.boundary=observation,plan,torch.device(device),boundary
        self.position_lookups=dict(plan.position_lookups)
        self.dropout_controller=dropout_controller
        self.source_dropout_sites=()
        if plan.dropout_sites:
            from .dense_source_ordinal_input import source_input_sites
            self.source_dropout_sites=source_input_sites(plan,dropout_controller,source_dropout_sites)
        elif dropout_controller is not None or source_dropout_sites:
            raise ValueError('A deterministic module prefix cannot invent stochastic consumers')
        self.dropouts={};self.dtypes={};self._source_frame_generation=None
        roster=canonical.trainable_roster
        self.lookups={};self.norms={};self.fixed={};self.scalars={};self.shapes={};self._norm_saved={}
        self._pending=None;self.generation=0
        self.parameter_names=tuple(name for _,name in observation.parameter_ports)
        self._names_by_identity={id(item.value):item.name for item in roster.parameters}
        self._roster=roster

        def shape(tree):
            op=tree[0]
            if op=='lookup':
                index=tree[1];path,weight,indices=plan.lookups[index]
                dims=(plan.batch_size,plan.sequence_length)if indices is None else tuple(indices.shape)
                result=(*dims,weight.shape[1])
                if index not in self.lookups:
                    source=model.get_submodule(path)
                    tape=roster.observe_component(source,input_shape=dims,input_dtype=torch.int64,
                        output_shape=result,output_dtype=weight.dtype,allow_frozen=True)
                    self.lookups[index]=TrainableModuleOwner(tape,device=self.device,boundary=boundary,frozen_pool=frozen_pool)
                    if indices is not None:self.fixed[index]=indices.to(self.device)
            elif op=='add':result=torch.broadcast_shapes(shape(tree[1]),shape(tree[2]))
            elif op in('mul','mul_tensor'):
                result=shape(tree[1])
                if op=='mul_tensor'and tree not in self.scalars:
                    self.scalars[tree]=torch.tensor(tree[2],dtype=tree[3]).to(self.device)
            elif op=='reshape':
                previous=shape(tree[1]);result=tuple(tree[2])
                if math.prod(previous)!=math.prod(result):raise ValueError('Actual prefix view changes tensor extent')
            elif op=='dropout':
                result=shape(tree[2]);index=tree[1]
                if index not in self.dropouts:
                    from .dense_source_ordinal_input import SourceOrdinalInputProduct
                    site=self.source_dropout_sites[index]
                    actual_dtype=self.dtypes[tree[2]]
                    if site.get('original_consumer_dtype',str(actual_dtype))!=str(actual_dtype):
                        raise ValueError('Module dropout caller precision differs from its actual Source consumer')
                    self.dropouts[index]=SourceOrdinalInputProduct(site=site,controller=dropout_controller,
                        input_dtype=actual_dtype,device=self.device,boundary=boundary)
            elif op=='norm':
                result=shape(tree[2]);index=tree[1]
                if index not in self.norms:
                    from .dense_source_modules import active_source_module,source_layer_norm
                    original=model.get_submodule(plan.norms[index][0])
                    selected=active_source_module(original)
                    source=selected.module
                    names=selected.parameter_names(roster)
                    if source_layer_norm(original)is not None:
                        owner=SourceTTTrainableLayerNormBinding(source,parameter_names=names,
                            input_shape=result,input_dtype=self.dtypes[tree[2]],
                            device=self.device,boundary=boundary,allow_frozen=not names,frozen_pool=frozen_pool)
                        kind='source_norm'
                    else:
                        tape=roster.observe_component(source,input_shape=result,
                            input_dtype=self.dtypes[tree[2]],output_shape=result,
                            output_dtype=self.dtypes[tree[2]],allow_frozen=True)
                        if any(node.operator.startswith('aten.native_layer_norm')for node in
                                (*tape.expression.forward_nodes,*tape.expression.backward_nodes)):
                            raise NotImplementedError('Custom native norm needs its actual source high-level owner')
                        owner=TrainableModuleOwner(tape,device=self.device,boundary=boundary,frozen_pool=frozen_pool)
                        kind='module'
                    self.norms[index]=(kind,owner)
            else:raise ValueError('Actual deterministic prefix does not represent '+str(op))
            self.shapes[tree]=tuple(result)
            if op=='lookup':dtype=plan.lookups[tree[1]][1].dtype
            elif op=='add':dtype=torch.promote_types(self.dtypes[tree[1]],self.dtypes[tree[2]])
            elif op=='dropout':dtype=torch.float32
            elif op=='mul_tensor':
                dtype=torch.result_type(torch.empty(self.shapes[tree[1]],device='meta',dtype=self.dtypes[tree[1]]),
                    torch.empty((),device='meta',dtype=tree[3]))
            else:dtype=self.dtypes[tree[2]if op=='norm'else tree[1]]
            self.dtypes[tree]=dtype
            return tuple(result)
        actual=shape(plan.tree)
        expected=observation.expression.root_shapes[-1]
        if actual!=expected:raise ValueError('Actual prefix tree differs from the observed physical hidden boundary')
        if self.dtypes[plan.tree]!=observation.expression.root_dtypes[-1]:
            raise ValueError('Actual prefix promotion differs from its observed Source output precision')
        if self.fixed or self.scalars:
            keys=[('fixed',key)for key in self.fixed]+[('scalar',key)for key in self.scalars]
            values=[self.fixed[key]if kind=='fixed'else self.scalars[key]for kind,key in keys]
            changed=tuple(boundary(tuple(values)))
            if len(changed)!=len(values):raise ValueError('Prefix immutable inputs changed boundary arity')
            for(kind,key),value in zip(keys,changed,strict=True):
                (self.fixed if kind=='fixed'else self.scalars)[key]=value

    @property
    def pending(self):return self._pending

    def refresh(self,logical):
        if self._pending is not None:raise RuntimeError('Consume the complete input-prefix generation before refresh')
        for owner in self.lookups.values():owner.refresh(_source_parameter_layout(owner.observation,logical))
        for kind,owner in self.norms.values():
            owner.refresh(logical if kind=='source_norm'else _source_parameter_layout(owner.observation,logical))
        self.generation+=1
        self._source_frame_generation=None

    def bind_source_dropout(self,frame,coefficients):
        if self._pending is not None or not self.generation or not self.dropouts:
            raise RuntimeError('Module prefix coefficients require a refreshed idle actual Source generation')
        expected={site['path']for site in self.source_dropout_sites}
        if not expected.issubset(coefficients):
            raise ValueError('Actual shared ordinal frame omitted a module input coefficient')
        for index,owner in self.dropouts.items():owner.bind(coefficients[self.source_dropout_sites[index]['path']],frame)
        self._source_frame_generation=self.generation

    def validate_positions(self,positions):
        """Validate real HOST input bounds before its existing DEVICE transport.

        Only integer source indexing is evaluated; model rows/activations stay
        on the DEVICE and remain owned by their current trainable Parameters.
        """
        from .dense_input_edges import evaluate_position_expression
        if (positions.device.type!='cpu' or positions.dtype!=torch.int64
                or tuple(positions.shape)!=(self.plan.batch_size,self.plan.sequence_length)):
            raise ValueError('Module positions require actual HOST int64 physical B/S')
        for index,expression in self.position_lookups.items():
            indices=evaluate_position_expression(expression,positions)
            original=self.plan.lookups[index][2]
            if tuple(indices.shape)!=tuple(original.shape):
                raise ValueError('Module position expression changes its observed lookup geometry')
            if indices.numel()and(bool((indices<0).any())or bool((indices>=self.plan.lookups[index][1].shape[0]).any())):
                raise ValueError('Module position index is outside its actual source table')

    def forward(self,ids,*,save_backward=True,position_ids=None):
        if (self._pending is not None or not self.generation or type(save_backward)is not bool
                or ids.dtype!=torch.int64 or ids.device!=self.device
                or tuple(ids.shape)!=(self.plan.batch_size,self.plan.sequence_length)):
            raise RuntimeError('Actual input prefix needs an idle current generation and original DEVICE IDs')
        if position_ids is not None and (position_ids.device!=self.device
                or position_ids.dtype!=torch.int64
                or tuple(position_ids.shape)!=(self.plan.batch_size,self.plan.sequence_length)):
            raise ValueError('Actual module positions need the original typed DEVICE position-ID port')
        # Bounds on DEVICE IDs are validated from the matching HOST batch by
        # the public edge before transport; never add a hidden DEVICE readback.
        # If no prefix parameter is trainable there is no mathematical VJP to
        # integer IDs. Do not invent an embedding/norm gradient computation.
        retain=save_backward and bool(self.parameter_names)
        if self.dropouts and self._source_frame_generation!=self.generation:
            raise RuntimeError('Module input needs its actually staged shared original ordinal coefficients')
        self._norm_saved={}
        def execute(tree):
            op=tree[0]
            if op=='lookup':
                index=tree[1]
                indices=ids if index not in self.fixed else self.fixed[index]
                if index in self.position_lookups and position_ids is not None:
                    from .dense_input_edges import evaluate_position_expression
                    indices=evaluate_position_expression(self.position_lookups[index],position_ids)
                return self.lookups[index].forward(indices,save_backward=retain)
            if op=='add':return execute(tree[1])+execute(tree[2])
            if op=='mul':return execute(tree[1])*tree[2]
            if op=='mul_tensor':return execute(tree[1])*self.scalars[tree]
            if op=='reshape':return execute(tree[1]).reshape(tree[2])
            if op=='dropout':return self.dropouts[tree[1]].forward(execute(tree[2]),save_backward=retain)
            if op=='norm':
                index=tree[1];kind,owner=self.norms[index];value=execute(tree[2])
                if kind=='source_norm':
                    result,saved=owner.forward(value,save_backward=retain)
                else:
                    result=owner.forward(value,save_backward=retain);saved=owner.pending
                if retain:self._norm_saved[index]=saved
                return result
            raise ValueError('Unrepresented prefix node')
        result=execute(self.plan.tree)
        if save_backward:self._pending=object()
        return result

    def backward(self,gradient):
        if self._pending is None:raise RuntimeError('Input-prefix VJP requires its saved unchanged generation')
        if tuple(gradient.shape)!=self.shapes[self.plan.tree]:raise ValueError('Prefix gradient differs from its actual boundary')
        if not self.parameter_names:
            self._pending=None
            return None,{}
        groups=[]
        def reduce_to(dy,shape):
            actual=tuple(dy.shape)
            if actual==shape:return dy
            padded=(1,)*(len(actual)-len(shape))+tuple(shape)
            axes=tuple(index for index,(old,new)in enumerate(zip(actual,padded,strict=True))if old!=new)
            if any(padded[index]!=1 for index in axes):raise ValueError('Prefix broadcast VJP changes a nonbroadcast axis')
            return dy.sum(axes,keepdim=True).reshape(shape)
        def derivative(tree,dy):
            op=tree[0]
            if op=='lookup':
                dx,named=self.lookups[tree[1]].backward(dy)
                if dx is not None:raise ValueError('Integer lookup indices cannot have a gradient')
                groups.append(named);return
            if op=='add':
                derivative(tree[1],reduce_to(dy,self.shapes[tree[1]]))
                derivative(tree[2],reduce_to(dy,self.shapes[tree[2]]));return
            if op=='mul':derivative(tree[1],dy*tree[2]);return
            if op=='mul_tensor':derivative(tree[1],dy*self.scalars[tree]);return
            if op=='reshape':derivative(tree[1],dy.reshape(self.shapes[tree[1]]));return
            if op=='dropout':
                derivative(tree[2],self.dropouts[tree[1]].backward(dy));return
            if op=='norm':
                index=tree[1];kind,owner=self.norms[index]
                if kind=='source_norm':
                    dx=owner.backward(self._norm_saved[index],dy);named=owner.take_gradients()
                else:dx,named=owner.backward(dy)
                groups.append(named);derivative(tree[2],dx);return
            raise ValueError('Unrepresented prefix derivative')
        derivative(self.plan.tree,gradient)
        named={}
        for group in groups:
            if named.keys()&group.keys():
                raise ValueError('Shared input-prefix Parameter needs its independently observed gradient arrival owner')
            named.update(group)
        if set(named)!=set(self.parameter_names):raise ValueError('Input-prefix VJP omitted or added an actual trainable')
        self._pending=None;self._norm_saved={}
        return None,named

    def boundary_tensors(self):
        result=list(self.fixed.values())+list(self.scalars.values())
        for owner in self.lookups.values():result.extend(owner.boundary_tensors())
        for owner in self.dropouts.values():result.extend(owner.boundary_tensors())
        for _,owner in self.norms.values():result.extend(owner.boundary_tensors())
        return tuple({id(value):value for value in result}.values())

    def rebind_leaves(self,mapping):
        self.fixed={key:mapping[id(value)]for key,value in self.fixed.items()}
        self.scalars={key:mapping[id(value)]for key,value in self.scalars.items()}
        for owner in self.lookups.values():owner.rebind_leaves(mapping)
        for owner in self.dropouts.values():owner.rebind_leaves(mapping)
        for index,(_,owner)in self.norms.items():
            owner.rebind_leaves(mapping)
            if index in self._norm_saved:self._norm_saved[index]=owner.pending

    def provenance(self):
        return dict(contract='ACTUAL_SOURCE_MODULE_INPUT_TREE_OWNERS_V1',
            source_metadata_signature=self.observation.expression.sha256,
            parameter_names=self.parameter_names,
            original_ordinal_input_owners={index:owner.provenance()for index,owner in self.dropouts.items()},
            dynamic_position_lookups={index:dict(source_table=self.plan.lookups[index][0],
                indices_expression=expression,actual_module_parameter_identity=True,
                DEVICE_integer_indexing_and_embedding_VJP=True)
                for index,expression in self.position_lookups.items()},
            norm_owners={index:owner.provenance()if kind=='source_norm'else owner.observation.provenance()
                         for index,(kind,owner)in self.norms.items()},
            raw_native_layer_norm_tuple_tape_is_NOT_executed=True,
            numerical_accepted=False,physical_accepted=False)
