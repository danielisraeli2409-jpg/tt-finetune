"""Owned ordered logical-gradient accumulation before one packed AdamW update.

This owner does not weaken engine lifetime checks. It copies/re-packs completed
logical gradients before retiring the raw DPS generation, and it never adds
scratch/padding as though those words were mathematical gradients.
"""
from __future__ import annotations


class PackedGradientWindow:
    def __init__(self, engine, *, microbatches):
        if type(microbatches) is not int or microbatches < 2:
            raise ValueError('Accumulation owner requires at least two actual microbatches')
        if (getattr(engine, '_gradient_window', None) is not None
                or getattr(engine, '_pending_shape', None) is not None
                or getattr(engine, '_pending_gradients', None) is not None):
            raise RuntimeError('Selected engine needs its explicit accumulated-microbatch lifetime')
        stochastic = getattr(engine, 'dropout_controller', None) is not None or hasattr(engine, '_active')
        validate = getattr(engine, 'validate_accumulation_window', None)
        if stochastic and not callable(validate):
            raise RuntimeError('Selected engine needs its explicit accumulated-microbatch lifetime')
        self.microbatch_lifetime = validate() if stochastic else None
        self.engine, self.packed = engine, engine.packed
        self.initial_optimizer_state = engine.optimizer_state
        self.plural=getattr(self.packed,'abi_version',None)=='plural_typed_matrix_parameters_v1'
        if self.plural:
            if self.packed.validate_lanes(self.initial_optimizer_state,planes=3)!=engine.device:
                raise ValueError('Accumulation optimizer lanes changed their original execution device')
        # The existing LoRA coefficient owner advances from actual source
        # microbatches at input preparation, separately from optimizer steps.
        self.source_ordinal_runtime=getattr(engine,'lora_input_dropout_runtime',None)
        self.source_ordinal_controller=None;self.initial_source_microstep=None
        if self.source_ordinal_runtime is not None:
            self.source_ordinal_runtime.validate_idle()
            self.source_ordinal_controller=self.source_ordinal_runtime.controller
            self.initial_source_microstep=self.source_ordinal_controller.state_dict()['microstep']
        self.microbatches, self.completed = microbatches, 0
        self.arena = None
        self.bound = self.closed = self.failed = False
        self.optimizer_consumed = False
        engine._gradient_window = self

    def require_owner(self):
        if (self.closed or self.failed or self.engine._gradient_window is not self
                or self.engine.packed is not self.packed
                or self.engine.optimizer_state is not self.initial_optimizer_state):
            raise RuntimeError('Gradient window lost its canonical optimizer generation')

    def require_next_microbatch(self, engine):
        """Allow a geometry handoff only between completed gradient publications."""
        self.require_owner()
        if (self.engine is not engine or self.bound or self.optimizer_consumed
                or not 0 <= self.completed < self.microbatches
                or (self.completed == 0) != (self.arena is None)
                or engine._pending_shape is not None or engine._pending_gradients is not None):
            raise RuntimeError('Geometry handoff requires an idle accumulator before its next microbatch')

    def accumulate(self, raw):
        self.require_owner()
        if self.bound or self.completed >= self.microbatches:
            raise RuntimeError('Gradient window received an extra microbatch')
        if self.engine._pending_gradients is not raw or self.engine._pending_shape is not None:
            raise RuntimeError('Gradient window must consume its actual completed backward')
        try:
            if self.plural and self.packed.validate_lanes(raw,planes=1)!=self.engine.device:
                raise ValueError('Accumulated raw gradient lanes changed their actual execution device')
            runtime=self.source_ordinal_runtime
            if runtime is not None:
                active=runtime._active
                expected=self.initial_source_microstep+self.completed
                if (getattr(self.engine,'lora_input_dropout_runtime',None)is not runtime
                        or runtime.controller is not self.source_ordinal_controller
                        or runtime.controller.state_dict()['microstep']!=expected
                        or active is None or active.training is not True
                        or active.frame.microstep!=expected):
                    raise RuntimeError('Accumulated gradient lost its actual Source ordinal microbatch generation')
                runtime.validate_idle()
            logical = self.packed.logical_gradients(raw)
            if self.completed == 0:
                # Preserve signed zero: copying the first value is not zero+g.
                values = {name: value.clone() for name, value in logical.items()}
            else:
                previous = self.packed.logical_gradients(self.arena)
                if tuple(previous) != tuple(logical):
                    raise RuntimeError('Accumulation changed its logical parameter set')
                values = {name: previous[name] + logical[name] for name in previous}
            arena = self.packed.pack_logical_gradients(values)
            arena, = self.engine.canonicalize_device_tensors(arena)
            if self.plural and self.packed.validate_lanes(arena,planes=1)!=self.engine.device:
                raise ValueError('Accumulation publication changed original physical gradient lanes')
            # The new owning arena is complete before the engine may reuse
            # a raw backward destination. No wait(tensor)/missing-event claim.
            self.arena = arena
            self.completed += 1
            self.engine.retire_accumulation_microbatch(raw, self)
            if self.completed == self.microbatches:
                self.engine.bind_accumulated_gradients(arena, self)
                self.bound = True
                return arena
            return None
        except BaseException:
            self.failed = True
            raise

    def finish_update(self):
        # The existing real update path must acknowledge actual consumption.
        if (self.closed or self.failed or not self.bound
                or not self.optimizer_consumed
                or self.completed != self.microbatches
                or self.engine._gradient_window is not self
                or self.engine._pending_gradients is not None):
            raise RuntimeError('Gradient window cannot close before its actual optimizer consumption')
        runtime=self.source_ordinal_runtime
        if runtime is not None:
            if (runtime.controller is not self.source_ordinal_controller
                    or runtime.controller.state_dict()['microstep']!=self.initial_source_microstep+self.microbatches-1):
                raise RuntimeError('Accumulated optimizer completed with an incorrect Source microbatch clock')
            runtime.validate_idle()
        self.engine._gradient_window = None
        self.arena = None
        self.closed = True
