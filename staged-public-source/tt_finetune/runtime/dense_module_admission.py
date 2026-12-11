"""Source-roster/owner proof for public module admission, never acceptance."""

def observe_module_public_admission(model,canonical,*,sequence,batch_size,source_dropout_sites=None):
    from .dense_trainable_bridge import (DenseModuleCanonicalState,DenseTrainableRoster,
        observe_decoder_trainable_norms)
    from .dense_trainable_modules import trainable_parameter_inventory
    if not isinstance(canonical,DenseModuleCanonicalState):
        raise ValueError('Public module admission requires the actual module canonical state')
    roster=canonical.trainable_roster
    actual=trainable_parameter_inventory(model)
    if (type(roster)is not DenseTrainableRoster or not actual
            or len(actual)!=len(roster.parameters)
            or any((a.name,a.aliases,id(a.value),a.shape,a.dtype)!=(b.name,b.aliases,id(b.value),b.shape,b.dtype)
                   for a,b in zip(actual,roster.parameters))
            or canonical.parameter_order!=roster.parameter_order):
        raise ValueError('Public module admission lost its actual complete source parameter roster')
    from .dense_module_causal_edges import dense_module_causal_host_edges
    host=dense_module_causal_host_edges(canonical,model,sequence_buckets=(sequence,),
        initial_sequence=sequence,batch_size=batch_size,
        **(dict(source_dropout_sites_by_sequence={sequence:source_dropout_sites})
           if source_dropout_sites is not None else {}))
    io,oo=host.observations[sequence]
    caller=io.expression.root_dtypes[io.expression.root_names.index('output_gradient')]
    norms=observe_decoder_trainable_norms(model,canonical,tokens=batch_size*sequence,
        batch_size=batch_size,input_dtype=caller,device='cpu')
    endpoint_names={name for observation in(io,oo)for _,name in observation.parameter_ports}
    norm_names={name for _,_,binding in norms for name in binding.parameter_names}
    decoder_names=set(canonical.decoder_module_parameter_names)
    owned=endpoint_names|norm_names|decoder_names
    if not set(canonical.additional_parameter_names).issubset(owned):
        raise ValueError('Every additional public module root requires an observed actual executable owner')
    if not owned.issubset(roster.parameter_order):
        raise ValueError('Public module admission introduced foreign optimizer roots')
    return dict(contract='ACTUAL_DENSE_MODULE_PUBLIC_ADMISSION_V1',
        roster=roster.provenance(),endpoint_parameters=sorted(endpoint_names),
        decoder_norm_parameters=sorted(norm_names),decoder_module_parameters=sorted(decoder_names),
        source_causal_edges=host.provenance(),numerical_accepted=False,physical_accepted=False)
