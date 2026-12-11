"""Observed linear coefficient ports for the existing source-functional owner.

The original census/controller/generator and input stager remain authorities.
No random equation, attention probability matrix, numerical kernel or backend.
"""
from dataclasses import dataclass
from types import MappingProxyType, SimpleNamespace
import torch
from .dense_promoted_dropout import OrdinalFP32DropoutController
from .training_dropout import ExplicitMaskDropout
from .dense_promoted_stochastic_inputs import StochasticInputStager

@dataclass(frozen=True)
class SourceOrdinalPreparedFrame:
    controller: object
    sequence: int
    training: bool
    frame: object
    values: object
    generation: int

class SourceOrdinalModulePorts:
    def __init__(self,module,*,source_prefix,observation,controller,sequence):
        if type(controller)is not OrdinalFP32DropoutController or sequence not in controller.sites_by_sequence:
            raise ValueError("Source coefficient ports require the actual original ordinal controller/bucket")
        self.controller,self.sequence,self.source_prefix=controller,sequence,source_prefix
        from .dense_joint_stochastic import JointSourceObservation
        if type(observation)is not JointSourceObservation:
            raise ValueError("Source coefficient ports require the actual joint source census")
        observed=tuple(observation.sites)
        controlled=controller.sites_by_sequence[sequence]
        if len(observed)!=len(controlled):
            raise ValueError("Source coefficient census omits original ordinal consumers")
        rows=[]
        for ordinal,(source,actual)in enumerate(zip(observed,controlled,strict=True)):
            if (source["original_ordinal"]!=ordinal or
                    any(source[key]!=actual[key]for key in("path","probability","elements","packed_start"))or
                    tuple(source["shape"])!=actual["shape"]):
                raise ValueError("Source coefficient census differs from actual original ordinal order")
            path=source["path"]
            if not path.startswith(source_prefix+"."):
                continue
            relative=path.removeprefix(source_prefix+".")
            if source["role"]=="probability":
                raise ValueError("Probability dropout requires its bounded original MT-state port,not a dense buffer")
            child=module.get_submodule(relative)
            if (type(child)is not ExplicitMaskDropout or child.p!=source["probability"]
                    or child.mask.dtype!=torch.float32 or child.mask.requires_grad
                    or tuple(child.mask.shape)!=tuple(source["shape"])):
                raise ValueError("Source coefficient port needs its actual explicit FP32 source buffer")
            rows.append(dict(path=path,buffer=relative+".mask",port="ordinal_site_"+format(ordinal,"06d"),
                shape=tuple(source["shape"]),probability=source["probability"],ordinal=ordinal,
                original_buffer=child.mask,training=bool(child.training)))
        if not rows:
            raise ValueError("Source module has no observed original ordinal coefficient ports")
        self.rows=tuple(rows)
        self.parameter_identity=tuple((name,id(value))for name,value in module.named_parameters(remove_duplicate=False))
        self.validate_module(module)

    def validate_module(self,module):
        if tuple((name,id(value))for name,value in module.named_parameters(remove_duplicate=False))!=self.parameter_identity:
            raise ValueError("Source coefficient module changed actual Parameter identity")
        actual={name:child for name,child in module.named_modules()if type(child)is ExplicitMaskDropout and child.p>0}
        if set(actual)!={row["buffer"].removesuffix(".mask")for row in self.rows}:
            raise ValueError("Every actual explicit source coefficient consumer requires a live port")
        for row in self.rows:
            child=actual[row["buffer"].removesuffix(".mask")]
            if (child.mask is not row["original_buffer"]or child.p!=row["probability"]
                    or child.training!=row["training"]):
                raise ValueError("Source coefficient callable/buffer/mode changed")
        return self

    def input_ports(self):
        from .dense_source_functional import SourceTensorPort
        return tuple(SourceTensorPort(row["port"],row["shape"],torch.float32)for row in self.rows)

    def require_frame(self,packet,*,device):
        if (type(packet)is not SourceOrdinalPreparedFrame or packet.controller is not self.controller
                or packet.sequence!=self.sequence or packet.frame!=self.controller.frame(training=packet.training)):
            raise ValueError("Source coefficient frame/controller/clock authority differs")
        values=[]
        for row in self.rows:
            value=packet.values.get(row["path"])
            if (packet.training!=row["training"]or not isinstance(value,torch.Tensor)
                    or tuple(value.shape)!=row["shape"]or value.dtype!=torch.float32
                    or value.device!=torch.device(device)or value.requires_grad):
                raise ValueError("Source coefficient frame differs from actual mode/dtype/geometry")
            values.append(value)
        return tuple(values)

    def document(self):
        return dict(contract="SOURCE_FUNCTIONAL_ORIGINAL_ORDINAL_BUFFER_PORTS_V1",
            controller=self.controller.provenance(),source_prefix=self.source_prefix,
            bindings=[{key:value for key,value in row.items()if key!="original_buffer"}for row in self.rows],
            initial_buffer_words_are_NOT_captured_inputs=True,
            numerical_or_physical_acceptance=False)

class SourceFunctionalOrdinalInputs:
    """Once-per-input-generation preparation; same Native capture runtime ABI."""
    def __init__(self,owners,*,observation,controller,sequence,device):
        self.owners=tuple(owners);self.controller=controller;self.sequence=sequence;self.device=torch.device(device)
        if (not self.owners or self.device.type not in ("cpu","xla")
                or type(controller)is not OrdinalFP32DropoutController
                or sequence not in controller.sites_by_sequence
                or any(owner.ordinal_ports is None or owner.ordinal_ports.sequence!=sequence
                    or owner.device!=self.device for owner in self.owners)):
            raise ValueError("Source ordinal input runtime needs its actual typed owners, bucket and device")
        controlled=controller.sites_by_sequence[sequence]
        paths=[row["path"]for owner in self.owners for row in owner.ordinal_ports.rows]
        if len(paths)!=len(set(paths))or set(paths)!={row["path"]for row in controlled}:
            raise ValueError("Source functional owners must cover the COMPLETE original ordinal roster once")
        if any(owner.ordinal_ports.controller is not controller for owner in self.owners):
            raise ValueError("Source functional owners cannot use separate RNG controllers")
        self.profile=SimpleNamespace(sites_by_sequence={sequence:tuple(observation.sites)})
        def stage(values):
            if self.device.type=="cpu":return values
            from .segmented_resident_engine import _device_data_leaves
            return _device_data_leaves(tuple(value.to(self.device)for value in values),allow_materialized_aliases=True)
        self.stager=StochasticInputStager(controlled,device=self.device,stage=stage)
        self._active=None

    def validate_idle(self):
        for owner in self.owners:owner.require_ordinal_completed_boundary()

    def prepare(self,*,sequence,batch_size,microstep,training):
        self.validate_idle()
        if (sequence!=self.sequence or type(batch_size)is not int or batch_size<1
                or type(microstep)is not int or microstep<0 or type(training)is not bool
                or any(row["shape"][0]!=batch_size for row in self.controller.sites_by_sequence[sequence])):
            raise ValueError("Source original ordinal input geometry/clock changed")
        expected=(self.controller.microstep if self._active is None else
                  self._active.frame.microstep+int(self._active.training))
        if microstep!=expected:
            raise ValueError("Source original ordinal clock must follow actual completed microbatch order")
        self.controller.set_microstep(microstep)
        prepared=self.stager.prepare_generated(self.controller.host_inputs(sequence,training=training))
        values=self.stager.consume(prepared)
        packet=SourceOrdinalPreparedFrame(self.controller,sequence,training,
            self.controller.frame(training=training),MappingProxyType(dict(values)),prepared.generation)
        for owner in self.owners:owner.ordinal_ports.require_frame(packet,device=owner.device)
        for owner in self.owners:owner.bind_original_ordinal_inputs(packet)
        self._active=packet
        return packet
