"""Source-proven live CPU frozen vectors, never inferred from constant bytes.

References keep the real parameter storage alive through the entire capture.
The compiler uses pointer provenance AND typed bytes AND an unchanged final
owner seal; it grants no physical-device alias or writable-lifetime credit.
"""
import hashlib

CONTRACT='SOURCE_LIVE_FROZEN_PARAMETER_VECTOR_V1'


def _record(name,value,*,dimensions=1):
    import torch
    if (value.requires_grad or value.device.type!='cpu' or value.ndim!=dimensions
            or value.dtype not in(torch.bfloat16,torch.float32)or not value.is_contiguous()):
        raise ValueError('Frozen source vector needs an actual immutable contiguous CPU parameter')
    words=value.detach().view(torch.uint8).numpy().reshape(-1)
    checksum=hashlib.sha256();block=1024*1024
    for start in range(0,words.size,block):checksum.update(memoryview(words[start:start+block]))
    return dict(name=name,shape=list(value.shape),stride=list(value.stride()),
        bytes=value.numel()*value.element_size(),itemsize=value.element_size(),
        data_type_enum=2 if value.dtype==torch.bfloat16 else 0,
        host_source_pointer_PROVENANCE_ONLY=value.data_ptr(),storage_offset=value.storage_offset(),
        sha256=checksum.hexdigest(),requires_grad=False,
        storage_retained_without_copy=True,device_alias_or_retirement_credit=False)


class SourceFrozenParameters:
    def __init__(self,model,*,storage_policy=None):
        import torch
        self.model=model;self.storage_policy=storage_policy
        self.matrix_values=()
        if storage_policy is not None:
            from .native_frozen_storage_plan import SourceFrozenStoragePlan
            if not isinstance(storage_policy,SourceFrozenStoragePlan)or storage_policy.model is not model:
                raise ValueError('Frozen matrix provenance requires the actual original model storage policy')
            storage_policy.validate()
            self.matrix_values=tuple((name,value,storage_policy.overrides[name])
                for name,value in storage_policy.eligible.items()
                if storage_policy.overrides.get(name)in('bfp_bf8','bfp_bf4'))
        self.before_matrices=self._matrices()
        self.values=tuple((name,value)for name,value in model.named_parameters()
            if not value.requires_grad and value.device.type=='cpu'and value.ndim==1
            and value.dtype in(torch.bfloat16,torch.float32)and value.is_contiguous())
        self.before=[_record(name,value)for name,value in self.values]

    def _matrices(self):
        if self.storage_policy is not None:self.storage_policy.validate()
        return [dict(_record(name,value,dimensions=2),requested_storage_format=fmt,
            provenance_scope='UNCHANGED_ORIGINAL_CPU_PARAMETER_NOT_PACKED_BFP_WORDS',
            grants_new_initializer_or_device_alias_admission=False)
            for name,value,fmt in self.matrix_values]

    def completed(self):
        matrices=self._matrices()
        if matrices!=self.before_matrices:
            raise ValueError('Annotated frozen source matrix storage or words changed during capture')
        after=[_record(name,value)for name,value in self.values]
        if after!=self.before:
            raise ValueError('Frozen source parameter storage or words changed during capture')
        return dict(contract=CONTRACT,parameters=self.before,
            **(dict(source_storage_annotated_matrices=matrices)if matrices else{}),
            captured_before_first_optimizer_update=True,
            original_owners_retained_until_capture_completed=True,
            every_parameter_identity_and_word_unchanged_after_training=True,
            trained_parameters_or_activations_not_admitted=True)


def frozen_parameter_initializer(document,event,payload,raw):
    if document is None:return None
    if (document.get('contract')!=CONTRACT
            or document.get('captured_before_first_optimizer_update')is not True
            or document.get('original_owners_retained_until_capture_completed')is not True
            or document.get('every_parameter_identity_and_word_unchanged_after_training')is not True
            or document.get('trained_parameters_or_activations_not_admitted')is not True):
        raise ValueError('Frozen source parameter receipt lacks its live unchanged owners')
    if event['kind']!='create_borrowed_host':return None
    pointer=event.get('host_source_pointer_PROVENANCE_ONLY',0)
    if type(pointer)is not int or pointer<=0:return None
    matches=[row for row in document['parameters']
        if row.get('host_source_pointer_PROVENANCE_ONLY')==pointer
        and row.get('requires_grad')is False and row.get('storage_retained_without_copy')is True
        and row.get('device_alias_or_retirement_credit')is False
        and all(row.get(key)==payload.get(key)for key in('shape','stride','bytes','itemsize','data_type_enum'))
        and row.get('sha256')==hashlib.sha256(raw).hexdigest()]
    if not matches:return None
    return dict(role=CONTRACT,bytes_verified=len(raw),source_producer=matches[0],
                original_payload_and_conversion_preserved=True)
