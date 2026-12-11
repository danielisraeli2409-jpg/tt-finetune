"""Reconnect the existing qualified complete-output-row scheduler.

Recognize literal source renderer output, then reuse its original physical
schedule. Module ports, arithmetic/reductions, RNG coordinates and CBs remain
unchanged. Selection depends on geometry and exact source, never model names.
"""
from copy import deepcopy
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile

from .native_input_tape import digest
from .native_compiler_tools import compiler_resources

OWNER='original_independent_output_rows_v1'
CONTRACT='EXACT_SOURCE_IMAGE_TO_ACCEPTED_NUMERICALLY_EQUIVALENT_NATIVE_PROGRAM_V1'


def pin(path):
    return dict(path=str(path),sha256=digest(path))


def resources():
    root=compiler_resources()/'output_rows';path=root/'manifest.json'
    manifest=json.loads(path.read_text())
    if manifest['schema']!='ORIGINAL_QUALIFIED_OUTPUT_ROW_SCHEDULER_V1':
        raise ValueError('Output-row scheduler resource contract differs')
    for name,row in manifest['files'].items():
        if Path(name).name!=name or (root/name).stat().st_size!=row['bytes']or digest(root/name)!=row['sha256']:
            raise ValueError('Qualified output-row scheduler resource changed')
    package=Path(__file__).resolve().parents[2]
    for name,checksum in manifest['definitions'].items():
        if digest(package/name)!=checksum:raise ValueError('Qualified output-row renderer changed')
    from .native_runtime_artifact import NativeRuntimeSource
    sdk=NativeRuntimeSource.packaged().manifest()
    runtime=next(x for x in sdk['files']if x['root']=='runtime_root'and x['path']=='lib64/libTTMLIRRuntime.so')
    if runtime['sha256']!=manifest['SDK_runtime_sha256']:
        raise ValueError('Output-row scheduler belongs to a different SDK')
    review=json.loads((root/'NATIVE24_REVIEW.json').read_text())
    if review['all24_loss_and_whole_terminal_adapter_AdamW_padding_and_source_RNG_pass']is not True:
        raise ValueError('Output-row scheduler lacks its existing numerical evidence')
    return root,path


def _render_schedule(descriptor,probabilities):
    kernels=descriptor['kernels']
    if descriptor.get('semaphores')or [x['config_type']for x in kernels]!=[
            'ReaderKernelConfig','ComputeKernelConfig','WriterKernelConfig']:
        return None
    single=dict(core_ranges=[dict(start_coord=dict(x=0,y=0),end_coord=dict(x=0,y=0))])
    if (any(x['core_ranges']!=single for x in kernels)
            or any(cb['core_range']!=single for cb in descriptor['cbs'])):return None
    source=kernels[0]['source'];compute=kernels[1]['source']
    if 'prepare_ordinal_probability('not in source:return None
    match=re.search(r'constexpr uint32_t st=(\d+),dt=(\d+),capacity=\d+,bh=(\d+);',source)
    marker=compute.find('// FLATTENED_WHERE_ADD_SCORE_BEGIN')
    if match is None or marker<0:return None
    scalar=re.search(r'fill_tile_bitcast\(1,(\d+)u\)',compute[marker:])
    if scalar is None:return None
    divisor=struct.unpack('<f',struct.pack('<I',int(scalar[1])))[0]
    st,dt,bh=map(int,match.groups())
    import torch
    from ..kernels.tt_lang_two_axis_flattened_mqa import FlattenedMQAGeometry
    from ..kernels.tt_lang_two_axis_ordinal_mqa import OrdinalMQAForwardPlan,OrdinalMQABackwardPlan
    from ..kernels.tt_lang_two_axis_output_schedule import scheduled_program,grid
    geometry=FlattenedMQAGeometry(batch_size=bh,heads=1,tokens=st*32,dimension=dt*32,
        mask_fill=torch.finfo(torch.bfloat16).min)
    if grid(geometry)==(1,1):return None
    for probability in probabilities:
        for phase in ('forward','row_correction','dq','dkdv'):
            for training in (True,False):
                kwargs=dict(geometry=geometry,qkv_dtype=torch.float32,
                    probability=probability,divisor=divisor,training=training)
                original=(OrdinalMQAForwardPlan(**kwargs)if phase=='forward'else
                          OrdinalMQABackwardPlan(**kwargs,phase=phase)).program()
                if any(a['source']!=b['cpp_source']for a,b in zip(kernels,original['kernels'],strict=True)):
                    continue
                if phase!='forward':
                    reader=original['kernels'][0]
                    literal=f'for (uint32_t group=0;group<{bh}u;++group) {{'
                    symbolic='for (uint32_t group=0;group<bh;++group) {'
                    if literal in reader['cpp_source']:
                        assert reader['cpp_source'].count(literal)==1
                        reader['cpp_source']=reader['cpp_source'].replace(literal,symbolic,1)
                    else:assert reader['cpp_source'].count(symbolic)==1
                scheduled=scheduled_program(original,geometry,forward=phase=='forward')
                result=deepcopy(descriptor);end=scheduled['core_range']['end']
                for target,rendered in zip(result['kernels'],scheduled['kernels'],strict=True):
                    target['source']=rendered['cpp_source']
                    target['core_ranges']=dict(core_ranges=[dict(start_coord=dict(x=0,y=0),
                        end_coord=dict(x=end[0],y=end[1]))])
                # Match the original TT-Lang factory's per-core CB ownership,
                # not only its kernel placement. Sizes/formats remain literal.
                for cb in result['cbs']:
                    cb['core_range']=deepcopy(result['kernels'][0]['core_ranges'])
                return result,dict(phase=phase,probability=probability,divisor=divisor,
                    batch_head_groups=bh,tokens=st*32,dimension=dt*32,cores=(end[0]+1)*(end[1]+1),
                    literal_renderer_match=True,inner_reduction_and_RNG_coordinates_unchanged=True,
                    every_CB_has_the_same_complete_worker_grid=True,per_core_CB_sizes_and_formats_unchanged=True)
    return None


def _escaped(source):
    return ''.join(('\\%02X'%ord(c))if c in('"','\\')or ord(c)<32 else c for c in source)


def _render_independent_ordinal_rows(descriptor):
    """Reuse original7187 for shared-KV phases the MHA renderer leaves literal.

    The original transform owns every source match, inverse rewrite, reduction
    and RNG-preservation check, per-core CB size and exclusive output-tile
    proof. A declined pure HOST applicability proof leaves the source intact.
    """
    kernels=descriptor.get('kernels',[])
    if (descriptor.get('semaphores') or len(kernels)!=3
            or [k.get('config_type')for k in kernels]!=[
                'ReaderKernelConfig','ComputeKernelConfig','WriterKernelConfig']):
        return None
    reader=kernels[0]['source']
    if ('prepare_ordinal_probability('not in reader
            or 'ordinal_next_state('not in reader or 'threefry('in reader):
        return None
    import inspect
    from native_engine.original_optimizer_loader import original_module

    original_transform = original_module("compile_independent_ordinal_rows_7187").transform
    result=deepcopy(descriptor)
    try:
        proof=original_transform(result,8,8)
    except AssertionError:
        return None
    # Original7187 records literal edit pairs as tuples. Persist and regenerate
    # the same JSON-native proof so loading its receipt cannot change equality.
    proof=json.loads(json.dumps(proof))
    proof['original_schedule_transform']=pin(Path(inspect.getfile(original_transform)))
    proof['selection']='ORIGINAL_7187_EXCLUSIVE_OUTPUT_TILE_OWNERSHIP'
    return result,proof


def _qualified_descriptor(document, resources):
    """Reuse a qualified descriptor when the complete typed source matches."""
    from .native_kernel_variants import _verify_interface

    root, _, entries = resources
    # The full FlatBuffer decode exposes these default fields, which the
    # runtime metadata view omits. Keep them in the fresh container.
    defaults = dict(dylibs=[], mesh_shape=dict(x=1, y=1), semaphore_inputs=[],
                    debug_info=dict(mlir_stages=[], golden_info=dict(golden_map=[])))
    def numerical_programs(programs):
        normalized = []
        for program in programs:
            fields = {key: value for key, value in program.items()
                      if key not in defaults or value != defaults[key]}
            # The FlatBuffer marks these two per-operation strings as
            # diagnostics. Keep every typed operation, operand and owner.
            fields['operations'] = [
                {key: value for key, value in operation.items() if key not in ('debug_info', 'loc_info')}
                for operation in program['operations']
            ]
            normalized.append(fields)
        return normalized

    actual = numerical_programs(document['programs'])
    exact = lambda value: json.dumps(value, sort_keys=True, allow_nan=False)
    for entry in entries.values():
        original = root / entry['source_metadata']['file']
        before = json.loads(original.read_text())
        if document['schema_hash'] != before['schema_hash']:
            continue
        qualified = numerical_programs(before['programs'])
        if actual != qualified or exact(actual) != exact(qualified):
            continue
        target = root / entry['metadata']['file']
        after = json.loads(target.read_text())
        _verify_interface(before, after)
        result = deepcopy(document)
        for current, qualified in zip(result['programs'], after['programs'], strict=True):
            for operation, accepted in zip(current['operations'], qualified['operations'], strict=True):
                if operation['type_type'] == 'GenericOp':
                    operation['type']['program'] = deepcopy(accepted['type']['program'])
                    operation['debug_info'] = accepted['debug_info']
        proof = dict(selection='ORIGINAL_QUALIFIED_DESCRIPTOR_EXACT_TYPED_SOURCE',
                     role=entry['role'], qualified_source_metadata=pin(original),
                     qualified_target_metadata=pin(target), qualified_image=entry['image'],
                     complete_typed_source_and_signed_literals_exact=True,
                     fresh_container_fields_and_original_tensor_ports_preserved=True)
        return result, [proof]
    return None


def transform(document, probabilities, *, qualified_resources=None):
    if qualified_resources is not None:
        qualified = _qualified_descriptor(document, qualified_resources)
        if qualified is not None:
            return qualified
    candidate=deepcopy(document);matches=[]
    for program in candidate['programs']:
        for op in program['operations']:
            if op['type_type']!='GenericOp':continue
            before=op['type']['program'];selected=_render_schedule(before,probabilities)
            if selected is None:
                selected=_render_independent_ordinal_rows(before)
            if selected is None:continue
            after,proof=selected
            debug=op['debug_info']
            for old,new in zip(before['kernels'],after['kernels'],strict=True):
                literal=_escaped(old['source']);assert debug.count(literal)==1
                debug=debug.replace(literal,_escaped(new['source']),1)
            op['type']['program']=after;op['debug_info']=debug;matches.append(proof)
    return (candidate,matches)if matches else None


def _private_flatc(root,output):
    # Match the existing normalization.resources tool preparation: wheel data
    # permissions need not be executable, and installed resources stay intact.
    directory=Path(output)/'host-tools'
    directory.mkdir(exist_ok=True)
    target=directory/'flatc';source=root/'flatc'
    if target.is_symlink():raise ValueError('Output-row compiler tool cannot redirect its owner')
    if not target.exists():shutil.copy2(source,target)
    if digest(target)!=digest(source):raise ValueError('Output-row compiler tool bytes changed')
    target.chmod(0o755)
    return target


def _decode(root,image,output):
    subprocess.run([str(_private_flatc(root,output)),'--json','--strict-json','--defaults-json',
        '--size-prefixed','-o',str(output),str(root/'qualified_schema.bfbs'),'--',str(image)],
        check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    return json.loads((output/(Path(image).stem+'.json')).read_text())


def select(module, *, probabilities, directory, qualified_resources):
    original=json.loads(Path(module['metadata']['path']).read_text())
    selected=transform(original, probabilities, qualified_resources=qualified_resources)
    if selected is None:return None
    target_metadata,proof=selected;root,manifest=resources()
    folder=Path(directory)/('output-rows-'+module['image']['sha256'])
    image=folder/'output-rows.ttnn';metadata=folder/'module.json'
    if folder.exists():
        if not image.is_file()or not metadata.is_file()or json.loads(metadata.read_text())!=target_metadata:
            raise ValueError('Incomplete or incompatible output-row artifact remains preserved')
    else:
        folder.mkdir(exist_ok=False)
        raw=_decode(root,module['image']['path'],folder)
        changed=transform(raw, probabilities, qualified_resources=qualified_resources)
        assert changed is not None and changed[1]==proof
        target=folder/'output-rows.json';target.write_text(json.dumps(changed[0],indent=2)+'\n')
        subprocess.run([str(_private_flatc(root,folder)),'--binary','--size-prefixed','--filename-ext','ttnn',
            '-o',str(folder),str(root/'qualified_schema.bfbs'),str(target)],
            check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        assert _decode(root,image,folder)==changed[0]
        metadata.write_text(json.dumps(target_metadata,indent=2)+'\n')
    from .native_kernel_variants import _verify_interface
    _verify_interface(original,target_metadata)
    record=dict(binary_id=module['image']['binary_id'],source_image=deepcopy(module['image']),
        source_metadata=deepcopy(module['metadata']),selection_owner=OWNER,contract=CONTRACT,
        resource_manifest=pin(manifest),selected_image=pin(image),selected_metadata=pin(metadata),
        probabilities=list(probabilities),schedule=proof)
    module['image']=dict(binary_id=record['binary_id'],**record['selected_image'])
    module['metadata']=record['selected_metadata']
    return record


def verify(module,source,record):
    root,manifest=resources()
    if (record['contract']!=CONTRACT or record['resource_manifest']!=pin(manifest)
            or record['binary_id']!=module['image']['binary_id']
            or record['source_image']['binary_id']!=record['binary_id']
            or record['source_image']['sha256']!=digest(source)
            or pin(record['source_metadata']['path'])!=record['source_metadata']
            or pin(module['image']['path'])!=record['selected_image']
            or module['metadata']!=record['selected_metadata']
            or pin(module['metadata']['path'])!=record['selected_metadata']):
        raise ValueError('Qualified output-row source/program identity changed')
    original=json.loads(Path(record['source_metadata']['path']).read_text())
    from .native_kernel_variants import _resources as qualified_variants
    qualified_resources = qualified_variants()
    expected=transform(original, record['probabilities'], qualified_resources=qualified_resources)
    if expected is None or expected[1]!=record['schedule']or expected[0]!=json.loads(Path(module['metadata']['path']).read_text()):
        raise ValueError('Output-row schedule differs from its literal original renderer')
    with tempfile.TemporaryDirectory(prefix='native-output-row-verify-')as temporary:
        raw=_decode(root,source,Path(temporary))
        changed=transform(raw, record['probabilities'], qualified_resources=qualified_resources)
        if changed is None or _decode(root,module['image']['path'],Path(temporary))!=changed[0]:
            raise ValueError('Native output-row executable differs from its qualified schedule')
    return dict(continuity='LITERAL_SOURCE_WITH_EXISTING_QUALIFIED_OUTPUT_ROW_SCHEDULE',
        resource_manifest=pin(manifest),original_arithmetic_reduction_RNG_and_ports_preserved=True)
