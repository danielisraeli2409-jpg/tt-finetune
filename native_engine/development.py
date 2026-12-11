"""Bind an existing development controller to the extracted orchestration.

Controllers supply their existing prepared-program checks and worker hooks.
This adapter does not choose numerical owners, kernels, schedules or runtimes.
"""

import copy
import importlib
from pathlib import Path
from types import SimpleNamespace


def controller_context(name, *, prepared_execution=None):
    if not name.startswith('native_') or not all(c.isalnum() or c == '_' for c in name):
        raise ValueError('Expected an original Native development controller module')
    controller = importlib.import_module(name)
    entry = None
    for key in ('namespace', 'scope'):
        namespace = getattr(controller, key, None)
        if isinstance(namespace, dict) and callable(namespace.get('main')):
            entry = namespace['main']
            break
    if entry is None:
        entry = getattr(controller, 'main', None)
    if entry is None:
        entry = controller.base.main
    context = SimpleNamespace(**entry.__globals__)
    from .hardware import bind_current_devices
    bind_current_devices(context.topology)
    context.original_controller = controller
    context.controller_name = name
    context.prepared_execution = prepared_execution
    probes = [value for value in entry.__code__.co_consts
              if isinstance(value, str) and value.endswith('.py') and 'allocator' in value]
    if len(probes) != 1:
        raise ValueError('Original controller must identify its actual allocator preflight')
    context.allocator_probe = context.R/probes[0]
    original_inputs = context.selected_inputs
    paths = [Path(__file__).resolve(), *sorted(Path(__file__).parent.glob('*.py')),
             Path(__file__).resolve().parents[1]/'native_training.py']

    prepared = None
    if prepared_execution is not None:
        root = Path(prepared_execution).resolve()
        contract, execution, result = [context.read(root/name) for name in
                                      ('CONTRACT.json', 'EXECUTION.json', 'RESULT.json')]
        if (execution['observed']['exit_code'] != 0
                or execution['observed']['safety_event'] is not None
                or execution['source_runtime_inputs_unchanged'] is not True
                or result.get('device_closed') is not True):
            raise ValueError('Prepared development request must come from completed unchanged execution')
        if context.sha(context.SCRIPT) != context.sha(root/'executed_controller.py'):
            raise ValueError('Prepared execution belongs to a different original controller')
        prepared = contract['inputs']
        prepared_files = {str(root/name): context.sha(root/name) for name in
                          ('CONTRACT.json', 'EXECUTION.json', 'RESULT.json', 'executed_controller.py')}

    def inputs(authority, stage, card, phases):
        if prepared is None:
            value = copy.deepcopy(original_inputs(authority, stage, card, phases))
        else:
            # A prepared request has already passed its original compiler and
            # development checks. Reuse it without reopening an expired research
            # clock. This is exact artifact reuse, not new numerical acceptance.
            if context.pin(authority) != prepared['prepared_owned_program']:
                raise ValueError('Prepared request differs from the requested original program')
            if phases != prepared['profile_phases']:
                raise ValueError('Prepared request differs from the original phase-profiling policy')
            value = copy.deepcopy(prepared)
            for path, checksum in {**value['source_files'], **prepared_files}.items():
                if context.sha(path) != checksum:
                    raise ValueError('Prepared original engine input changed: '+path)
            if context.verify_source() != value['source_sha256']:
                raise ValueError('Prepared original engine source changed')
            binding = context.read(authority)
            if (context.pin(binding['program']['path']) != binding['program']
                    or binding['program'] != value['compact_program']):
                raise ValueError('Prepared original program changed')
            value['physical_card'] = context.topology.lane(card)['card']
            value['source_files'].update(prepared_files)
        value['source_files'].update({str(path): context.sha(path) for path in paths})
        return value

    context.selected_inputs = inputs
    return context
