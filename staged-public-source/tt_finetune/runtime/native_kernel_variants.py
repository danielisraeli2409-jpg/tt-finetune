"""Select already qualified Native programs by exact numerical input image.

This is kernel selection inside the existing compiler. It has no model names,
API permissions or runtime scheduling loop. Unmatched programs remain literal.
"""
from copy import deepcopy
import json
from pathlib import Path

from .native_input_tape import digest
from .native_compiler_tools import compiler_resources


# Shared Python/C++ record ABI. Each selection owner verifies its own proof.
RUNTIME_VARIANT_CONTRACT = 'EXACT_SOURCE_IMAGE_TO_ACCEPTED_NUMERICALLY_EQUIVALENT_NATIVE_PROGRAM_V1'


def _pin(path):
    return dict(path=str(path),sha256=digest(path))


def _resources():
    root=compiler_resources()/'variants'
    path=root/'manifest.json';manifest=json.loads(path.read_text())
    if manifest.get('schema')!='tt-native-qualified-program-variants-v1':
        raise ValueError('Native program variant resource schema differs')
    for name,item in manifest['files'].items():
        file=root/name
        if Path(name).name!=name or file.stat().st_size!=item['bytes']or digest(file)!=item['sha256']:
            raise ValueError('Qualified Native program variant resource changed')
    evidence=manifest['acceptance']
    if manifest['files'][evidence['file']]['sha256']!=evidence['sha256']:
        raise ValueError('Native program variant acceptance artifact differs')
    accepted=json.loads((root/evidence['file']).read_text())
    if (accepted.get('all24_FP32_source_loss_bytes_exact')!=96
            or type(accepted.get('entire_physical_terminal_adapter_AdamW_padding_bytes_exact'))is not int
            or accepted['entire_physical_terminal_adapter_AdamW_padding_bytes_exact']<=0
            or accepted.get('source_RNG_and_owner_guards_preserved')is not True):
        raise ValueError('Native program variant lacks its completed numerical/owner evidence')
    from .native_runtime_artifact import NativeRuntimeSource
    sdk=NativeRuntimeSource.packaged().manifest()
    if 'qualified_kernel_program_variants_v1'not in sdk.get('runtime_capabilities',[]):
        raise ValueError('Native runtime cannot bind qualified kernel program variants')
    runtime=next(row for row in sdk['files']if row['root']=='runtime_root'and row['path']=='lib64/libTTMLIRRuntime.so')
    if runtime['sha256']!=manifest['qualified_sdk_runtime_sha256']:
        raise ValueError('Native kernel variant belongs to a different SDK contract')
    entries={row['source_image_sha256']:row for row in manifest['entries']}
    if len(entries)!=len(manifest['entries']):raise ValueError('Ambiguous qualified Native program variant')
    return root,path,entries


def _verify_interface(before,after):
    if before['schema_hash']!=after['schema_hash']or len(before['programs'])!=len(after['programs']):
        raise ValueError('Native variant changes its source module ABI')
    for source,target in zip(before['programs'],after['programs'],strict=True):
        if any(source[k]!=target[k]for k in ('private','inputs','outputs')):
            raise ValueError('Native variant changes source input/output ports')
        if len(source['operations'])!=len(target['operations']):
            raise ValueError('Native variant changes the source operation sequence')
        for left,right in zip(source['operations'],target['operations'],strict=True):
            left=deepcopy(left);right=deepcopy(right)
            for item in(left,right):
                item.pop('debug_info',None);item.pop('loc_info',None)
                if item['type_type']=='GenericOp':item['type'].pop('program')
            if left!=right:raise ValueError('Native variant changes numerical operands or non-Generic operations')


def select_qualified_kernel_variants(program,*,directory=None):
    root,manifest,entries=_resources();selected=[]
    probabilities=set()
    ordinal=program.get('ordinal_inputs')
    if ordinal is not None:
        if digest(ordinal['path'])!=ordinal['sha256']:raise ValueError('Source ordinal input contract changed')
        document = json.loads(Path(ordinal['path']).read_text())
        from .native_ordinal_inputs import DIRECT_INPUTS, direct_ordinal_sites

        if document.get('schema') == DIRECT_INPUTS:
            if document['geometry'] != program['geometry']:
                raise ValueError('Direct ordinal kernel selection changes its input geometry')
            controllers = [document['controller']]
            direct_ordinal_sites(controllers[0], document['geometry'])
        else:
            controllers = [frame['controller'] for frame in document['frames']]
        for controller in controllers:
            for bucket in controller['buckets'].values():
                probabilities.update(row['probability']for row in bucket)
    probabilities=sorted(probabilities)
    for module in program['modules']:
        original=module['image'];entry=entries.get(original['sha256'])
        if entry is None:
            if directory is not None and probabilities:
                from .native_output_row_variants import select
                record=select(module, probabilities=probabilities, directory=directory,
                              qualified_resources=(root, manifest, entries))
                if record is not None:selected.append(record)
            continue
        if digest(original['path'])!=original['sha256']:raise ValueError('Captured Native module changed')
        image=root/entry['image']['file'];metadata=root/entry['metadata']['file']
        source_metadata=json.loads((root/entry['source_metadata']['file']).read_text())
        _verify_interface(source_metadata,json.loads(metadata.read_text()))
        record=dict(binary_id=original['binary_id'],source_image=deepcopy(original),
                    contract=entry['contract'],
                    resource_manifest=_pin(manifest),selected_image=_pin(image),selected_metadata=_pin(metadata))
        module['image']=dict(binary_id=original['binary_id'],**record['selected_image'])
        module['metadata']=record['selected_metadata'];selected.append(record)
    if selected:
        program['qualified_kernel_variants']=selected
        program['numerical_images_modified']=True
    return program


def verify_qualified_kernel_variant(module,source,record):
    if record.get('selection_owner')=='original_bounded_batched_publication_v1':
        from native_engine.original_batched_publication import verify_variant
        return verify_variant(module,source,record)
    if record.get('selection_owner')=='original_bounded_private_backward_mask_v1':
        from native_engine.original_backward_mask_cache import verify_variant
        return verify_variant(module,source,record)
    if record.get('selection_owner')=='original_independent_output_rows_v1':
        from .native_output_row_variants import verify
        return verify(module,source,record)
    root,manifest,entries=_resources();entry=entries.get(digest(source))
    if entry is None or record['resource_manifest']!=_pin(manifest):
        raise ValueError('Native numerical variant has no exact qualified source image')
    image=_pin(root/entry['image']['file']);metadata=_pin(root/entry['metadata']['file'])
    if (record.get('contract')!=entry['contract']
            or module['image']['sha256']!=image['sha256']or digest(module['image']['path'])!=image['sha256']
            or module['metadata']!=metadata or record['selected_image']!=image
            or record['selected_metadata']!=metadata or record['source_image']['sha256']!=digest(source)
            or record['binary_id']!=module['image']['binary_id']):
        raise ValueError('Native numerical variant differs from its qualified program')
    before=json.loads((root/entry['source_metadata']['file']).read_text())
    _verify_interface(before,json.loads(Path(metadata['path']).read_text()))
    return dict(continuity='EXACT_SOURCE_IMAGE_TO_EXISTING_QUALIFIED_NUMERICAL_VARIANT',
                resource_manifest=_pin(manifest),qualified_component_scope_preserved=True)
