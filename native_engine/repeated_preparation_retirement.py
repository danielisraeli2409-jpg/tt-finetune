"""Find equivalent preparation sites after two measured stock allocation failures."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

from .structural import pin


def _checked(identity):
    payload = Path(identity['path']).read_bytes()
    if hashlib.sha256(payload).hexdigest() != identity['sha256']:
        raise ValueError('Repeated preparation evidence changed')
    return json.loads(payload)


def _stock_submit_failure(report, template):
    from .ownership import _stock_compile_load_runtime

    worker = report.get('prepared_program_worker', {})
    error = report.get('error', '')
    leases = worker.get('inherited_hardware_leases')
    if (report.get('worker_status') != 'failed' or not isinstance(error, str) or not isinstance(leases, list)
            or worker.get('program', {}).get('template') != template
            or 'tt::tt_metal::tensor_impl::allocate_device_buffer' not in error
            or 'tt::runtime::ttnn::submit' not in error):
        return None
    owners = {(lease.get('path'), lease.get('mode')) for lease in leases
              if type(lease.get('inherited_fd')) is int and lease['inherited_fd'] > 2 and lease.get('path')}
    if {'READ', 'WRITE'} - {mode for _, mode in owners}:
        return None
    runtime = _stock_compile_load_runtime(report)
    if runtime is None:
        return None
    return runtime, owners


def repeated_stock_submit_sites(program, failure, template, block, event):
    """Return only exact typed-window matches in the active preparation plan."""
    from .ownership import _stock_dram_boundary

    retry_key = next((key for key in reversed(program)
                      if key.startswith('original_') and key.endswith('_retirement_retry')), '')
    witness = _stock_submit_failure(failure, template)
    if not re.fullmatch(r'original_metadata-allocation-[1-9][0-9]*_retirement_retry', retry_key) or witness is None:
        return None
    retry = program[retry_key]
    old_report = _checked(retry['failed_prelaunch_report'])
    if _stock_submit_failure(old_report, retry['prior_template']) != witness:
        return None
    words = retry['empty_observation_stream']
    if Path(words['path']).stat().st_size or pin(words['path']) != words:
        raise ValueError('Repeated preparation requires an empty earlier update stream')
    prior = _checked(retry['prior_template'])
    old_boundary = _stock_dram_boundary(prior, old_report)
    if (old_boundary is None or old_boundary[0] != block or old_boundary[1] >= event
            or any(prior[key] != program[key] for key in (
                'blocks', 'variant_schedule', 'modules', 'layouts', 'initializers', 'original_optimization_composition'))):
        return None
    previous_event = old_boundary[1]
    policy = program['experimental_compile_load_lifetimes']['owner_policy']['points']
    existing = {(point['block'], point['before_event']) for point in policy}
    if (block, previous_event) not in existing:
        return None

    modules = {row['image']['binary_id']: row for row in program['modules']}
    layouts = {row['label']: row for row in program['layouts']}
    active = dict.fromkeys(['first', *(row['block'] for part in ('startup', 'cycle')
                                      for row in program['variant_schedule'][part])])
    owner_transitions = {name: [point['before_event'] for point in policy
                               if point['block'] == name and point['reason'] == 'streamed_source_owner_transition']
                         for name in active}

    @lru_cache(maxsize=None)
    def decoded_module(binary_id):
        return _checked(modules[binary_id]['metadata'])

    @lru_cache(maxsize=None)
    def port(layout_id):
        layout = layouts[layout_id]
        decoded = decoded_module(layout['binary_id'])
        direction = 'inputs' if layout.get('direction', 'inputs') in ('in', 'input', 'inputs') else 'outputs'
        return decoded['programs'][layout['program']][direction][layout['port']]['desc']

    def image(op):
        module = modules[op['binary_id']]
        return module['image']['sha256'], module['metadata']['sha256'], op['program']

    def window(name, end):
        starts = [index for index in owner_transitions[name] if index < end]
        if not starts:
            return None
        start = max(starts)
        local, external, signature = {}, {}, []
        for index, op in enumerate(program['blocks'][name][start:end + 1]):
            fields = {key: value for key, value in op.items()
                      if key not in ('kind', 'source_call', 'inputs', 'outputs')}
            kind = op['kind']
            if kind == 'submit':
                del fields['binary_id']
                fields['executable'] = image(op)
            elif kind == 'toLayout':
                fields['layout'] = port(fields['layout'])
            elif kind in ('create_borrowed_host', 'create_owned_host'):
                initializer = program['initializers'].get(fields.pop('initializer', None), {})
                fields['initializer_kind'] = initializer.get('kind')
            else:
                return None
            inputs = tuple(local[cell] if cell in local else ('external', external.setdefault(cell, len(external)))
                           for cell in op['inputs'])
            output_labels = {}
            outputs = tuple(output_labels.setdefault(cell, position) for position, cell in enumerate(op['outputs']))
            input_labels = {cell: position for position, cell in enumerate(op['inputs'])}
            aliases = tuple(input_labels.get(cell) for cell in op['outputs'])
            local.update((cell, (index, position)) for cell, position in output_labels.items())
            signature.append((kind, fields, inputs, outputs, aliases))
        return signature

    sequence = program['blocks'][block]
    if sequence[previous_event]['kind'] != 'submit' or image(sequence[previous_event]) != image(sequence[event]):
        return None
    signature = window(block, event)
    if signature is None or window(block, previous_event) != signature:
        return None
    executable = image(sequence[event])
    sites = []
    for name in active:
        for index, op in enumerate(program['blocks'][name]):
            if ((name != block or index > event) and (name, index) not in existing
                    and op['kind'] == 'submit' and image(op) == executable and window(name, index) == signature):
                sites.append((name, index))
    if not sites:
        return None
    return dict(previous_failure=retry['failed_prelaunch_report'], previous_template=retry['prior_template'],
                previous_empty_updates=words,
                previous_observed_events=[[block, previous_event], [block, event]],
                matched_sites=[list(site) for site in sites], implementation=pin(__file__))
