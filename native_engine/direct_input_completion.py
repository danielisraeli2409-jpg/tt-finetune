"""Compile the existing phased input owner's local completions and batch marker."""

from contextlib import contextmanager

import torch


class PhasedInputCompletion:
    def __init__(self, builder, *, enabled):
        self.builder = builder
        self.trace = builder.trace
        self.enabled = enabled
        self.engine = None
        self.owner = None
        self.published = {}
        self.markers = []

    @contextmanager
    def preparing(self, engine, sequence):
        """Enable the original functional input-dropout completion."""
        if not self.enabled:
            yield
            return
        from tt_finetune.runtime.dense_phased_sequential_engine import PhasedSequentialTrainingEngine

        if isinstance(engine, PhasedSequentialTrainingEngine):
            site = engine.profile.phased_plans[sequence].sites[0]
            if site.api == 'functional_dropout' and site.torch_dtype == torch.bfloat16:
                self.engine, self.sequence, self.site = engine, sequence, site
        try:
            yield
            if self.engine is not None:
                raise ValueError("Phased input did not complete its batch marker")
        finally:
            self.engine = self.owner = None

    def observe_frame(self, name):
        if self.engine is None:
            return
        actual = self.engine._input_dropout[self.sequence]
        if self.owner is not None or actual.site != self.site or name != self.site.identity:
            raise ValueError("Phased input reached a different stochastic owner or frame")
        self.owner = actual
        self.calls = 0
        self.local_advances = []
        self.last_writers = None

    @property
    def xlac(self):
        import torch_xla

        return torch_xla._XLAC

    def _leaf(self, value):
        from tt_finetune.runtime.segmented_resident_engine import _is_single_device_data_root

        return _is_single_device_data_root(self.xlac._get_xla_tensors_text([value]))

    def _publish(self, value, role):
        """Preserve the mutable caller while binding its exact new IR leaf."""
        xlac = self.xlac
        caller = xlac._xla_get_tensor_id(value)
        leaf = self.trace.input(role, value.shape, value.dtype)
        leaf_id = xlac._xla_get_tensor_id(leaf)
        value.copy_(leaf)
        ids, _ = xlac._get_tensors_xla_device_data_node([value])
        if (xlac._xla_get_tensor_id(value) != caller or not self._leaf(value)
                or list(ids) != [leaf_id] or leaf_id == caller or leaf_id in self.published):
            raise ValueError("Phased mutable result lost its original caller or backing data")
        self.trace._current_wrapper_roles[caller] = role
        self.published[leaf_id] = caller, role

    def boundary(self, tensors):
        if self.owner is None:
            return self.builder.boundary(tensors)
        from tt_finetune.kernels.tt_lang_threefry_logical_uniform import logical_geometry

        if self.last_writers is not None or len(tensors) != 3 or self.calls >= len(self.owner.uniform_shapes):
            raise ValueError("Unpaired or unexpected phased input ThreeFry boundary")
        rows, cols, _, _ = logical_geometry(self.owner.uniform_shapes[self.calls])
        expected = [((32, 32), torch.int32), ((rows, cols), torch.float32), ((32, 32), torch.int32)]
        if [(tuple(t.shape), t.dtype) for t in tensors] != expected:
            raise ValueError("ThreeFry input changed its key, uniform or destination ABI")
        xlac = self.xlac
        need = xlac._check_tensor_need_materialization(list(tensors))
        pending = [v for v, dirty in zip(tensors,need,strict=True) if dirty]
        if pending:
            if len(pending) != 1 or pending[0] is not tensors[0] or self.calls == 0:
                raise ValueError("Unexpected local ThreeFry completion root")
            outputs = self.builder.record_boundary(pending)
            self.local_advances.append(next(reversed(self.builder.regions)))
            for role, value in outputs.items():
                self._publish(value, role)
        elif self.calls:
            raise ValueError("Missing preceding ThreeFry advance at its next consumer")
        ids, values = xlac._get_tensors_xla_device_data_node(list(tensors))
        by_id = {}
        for data_id, wrapper in zip(map(int,ids),values,strict=True):
            logical = data_id
            publication = self.published.get(data_id)
            if publication is not None:
                logical, role = publication
                if self.trace._roles.get(data_id) != role or self.trace._wrapper_role(logical) != role:
                    raise ValueError("Stale phased input destination generation")
            if logical in by_id:
                raise ValueError("Aliased phased input publication has two backing owners")
            by_id[logical] = wrapper
        chosen = []
        for value in tensors:
            caller = xlac._xla_get_tensor_id(value)
            writer = by_id.get(caller)
            if writer is None:
                if not self._leaf(value):
                    raise ValueError("Phased alias references an unfinished producer")
                writer = value
            # Calling GetIrValue on a newly wrapped BackendData here changes
            # its TensorID. Let the original TT-Lang owner demand its IR first.
            role = self.trace.input_name(value)
            writer_id = xlac._xla_get_tensor_id(writer)
            if writer_id != caller:
                if self.trace._roles.get(writer_id, role) != role:
                    raise ValueError("Phased resolved wrapper already names a different backing owner")
                self.trace._roles[writer_id] = role
            self.trace._current_wrapper_roles[writer_id] = role
            chosen.append(writer)
        self.last_writers = tuple(xlac._xla_get_tensor_id(v) for v in chosen[1:])
        self.calls += 1
        return tuple(chosen)

    def written(self, results):
        if self.owner is None:
            return self.builder.defer_auxiliary_outputs(results)
        if tuple(self.xlac._xla_get_tensor_id(v) for v in results) != self.last_writers:
            raise ValueError("ThreeFry did not write the declared uniform and seed destinations")
        self.last_writers = None

    def complete(self, hidden):
        if self.engine is None:
            return
        from tt_finetune.runtime.dense_fp32_rank_lora import FP32RankLoRAProjection

        xlac = self.xlac
        if (self.owner is None or self.last_writers is not None
                or self.calls != len(self.owner.uniform_shapes)
                or hidden.requires_grad or hidden.dtype != torch.bfloat16):
            raise ValueError("Phased input batch has an incomplete writer or unexpected hidden result")
        biases = [p for b in self.engine.chain.layers for p in b.projections.values()
                  if isinstance(p, FP32RankLoRAProjection) and p.bias is not None]
        roots = [(p.bias,p) for p in biases]
        roots.extend((v,None) for v in self.owner.destinations.values.values())
        roots.append((hidden,None))
        roots.sort(key=lambda pair: xlac._xla_get_tensor_id(pair[0]))
        if len({xlac._xla_get_tensor_id(v) for v,_ in roots}) != len(roots):
            raise ValueError("Unexpected duplicate batch root")
        need = xlac._check_tensor_need_materialization([v for v,_ in roots])
        selected = [item for item,dirty in zip(roots,need,strict=True) if dirty]
        if not selected or selected[-1][0] is not hidden:
            raise ValueError("Phased input product did not end the ordered batch roots")
        outputs = self.builder.record_boundary([v for v,_ in selected])
        frozen_outputs = {}
        for (role, value), (_, projection) in zip(outputs.items(),selected,strict=True):
            if projection is None:
                self._publish(value,role)
            else:
                ids,_ = xlac._get_tensors_xla_device_data_node([value])
                old = self.trace._roles.get(int(ids[0])) if len(ids)==1 else None
                recipe = self.builder.initializers.get(old,{})
                if (recipe.get('literal_initializer_role') != 'dense.fp32_rank.bias'
                        or value.requires_grad or value.dtype != torch.float32
                        or tuple(value.shape) != (1, projection.outputs)
                        or xlac._get_xla_tensors_text([value]).count('aten::view') != 1):
                    raise ValueError("Phased frozen bias lacks its original immutable initializer/view")
                frozen_outputs[role] = old
                projection.bias = self.trace.input(role,value.shape,value.dtype)
                if not self._leaf(projection.bias):
                    raise ValueError("Phased frozen projection did not bind its completed bias")
        self.markers.append(dict(generation=self.builder.step_index+1, local_advances=self.local_advances,
                                 region=next(reversed(self.builder.regions)),
                                 site=self.site.identity, outputs=list(outputs), frozen_outputs=frozen_outputs))
        self.engine = self.owner = None
