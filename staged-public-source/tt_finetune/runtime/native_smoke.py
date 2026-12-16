"""Discarded real Native training prefixes, without changing user training state.

Reuse the prepared numerical program and existing leased launch. Each launch
creates a new model/optimizer/RNG owner (or independently reloads its pinned
resume checkpoint). Smoke is not a numerical reference qualification.
"""
from __future__ import annotations

from copy import copy, deepcopy
import ctypes
from dataclasses import replace
import json
import math
from pathlib import Path
import uuid

from ..text_data.core import DataContractError, write_json
from .native_input_tape import NativeInputTape, digest


def _launch(**kwargs):
    from .native_launch import launch_training
    return launch_training(**kwargs)


def display_native_runtime_log(args, result):
    """Detailed saved output; normal mode retains the same complete log file.

    This is deliberately a completed-log replay, not a claim of live progress.
    Works for fresh isolated workers and persistent workers' per-job fd logs.
    """
    if getattr(args, 'verbose', False):
        path = Path(result.run_log)
        print(f'tt-finetune | completed Native runtime log: {path}', flush=True)
        with path.open(errors='replace') as stream:
            for line in stream:
                print(line, end='', flush=True)


def _steps(backend, binding, prepared_data, stop_after):
    from ..native_public import invocation_steps
    return invocation_steps(backend, binding, stop_after, prepared_data)[2]


def _recorded_tape(result, *, binding, prepared_data, steps, resume):
    """Require an actual completed job and its immutable current-data snapshot."""
    metrics = json.loads(Path(result.metrics_path).read_text())
    request_path = Path(result.run_log).parent / 'request.json'
    request = json.loads(request_path.read_text())
    expected_binding = dict(path=str(binding.path), sha256=digest(binding.path))
    if (request['binding'] != expected_binding or request['resume'] != resume
            or metrics.get('status') != 'completed'
            or metrics.get('invocation_steps') != steps
            or len(metrics.get('train_losses', ())) != steps
            or any(type(loss) not in (int, float) or not math.isfinite(loss)
                   for loss in metrics.get('train_losses', ()))
            or metrics.get('device_closed') is not True
            or metrics.get('execution', {}).get('fallback') is not None
            or metrics.get('execution', {}).get('actual_executor')
               not in ('native_device_owned', 'native_bounded_resident_regions')
            or metrics.get('execution', {}).get('all_evolving_updates_complete') is not True):
        raise DataContractError('Native smoke needs actual completed current-binding updates')
    tape = NativeInputTape(request['inputs'])
    if (tape.metadata['steps'] != steps
            or tape.metadata.get('discarded_compilation_probe', False)
            or tape.metadata['initial_state']['data_plan'] != prepared_data.fingerprint
            or tape.metadata['initial_state']['completed_optimizer_updates']
               != binding.manifest.get('initial_optimizer_step', 0)):
        raise DataContractError('Native smoke did not snapshot the actual current data and initial state')
    if metrics['prepared_data_state'] != tape.metadata['speculative_terminal_state']:
        raise DataContractError('Native smoke did not complete its exact prepared input snapshot')
    return request, request_path, tape


def run_native_smoke(backend, *, binding, prepared_data, tokenizer, steps, resume=False,
                     launch=None):
    """Run a separate bounded fresh execution; never shorten the LR horizon."""
    if type(steps) is not int or steps < 1:
        raise ValueError('Native smoke_steps must be a positive optimizer-update count')
    if not prepared_data.dataset.replayable:
        raise DataContractError('Native smoke requires the existing bounded one-shot data archive before compilation')
    actual_steps = _steps(backend, binding, prepared_data, steps)
    output = Path(backend.args.output_dir).expanduser().absolute()
    smoke_output = output.with_name(output.name + '-smoke-' + uuid.uuid4().hex)
    smoke_backend = copy(backend)
    smoke_backend.args = replace(backend.args, output_dir=str(smoke_output), auto_smoke=False,
        run_name=((backend.args.run_name or output.name) + '-smoke'))
    smoke_backend._native_discarded_smoke = True
    launch = launch or _launch
    print(f'tt-finetune | Native smoke | {actual_steps} discarded updates', flush=True)
    result = launch(backend=smoke_backend, binding=binding, prepared_data=prepared_data,
        tokenizer=tokenizer, resume=resume, stop_after=actual_steps)
    request, request_path, tape = _recorded_tape(result, binding=binding,
        prepared_data=prepared_data, steps=actual_steps, resume=resume)
    receipt = dict(schema='tt-native-real-smoke-v1', status='COMPLETED_NATIVE_PREFIX',
        requested_steps=steps, completed_steps=actual_steps,
        binding=request['binding'], inputs=request['inputs'],
        request=dict(path=str(request_path), sha256=digest(request_path)),
        metrics=dict(path=str(result.metrics_path), sha256=digest(result.metrics_path)),
        data_plan=prepared_data.fingerprint, initial_state=deepcopy(tape.metadata['initial_state']),
        initial_optimizer_step=binding.manifest.get('initial_optimizer_step', 0),
        full_training_max_steps=backend.args.max_steps,
        full_training_num_epochs=backend.args.num_train_epochs,
        training_seed=backend.args.seed, resume_checkpoint=resume,
        independent_fresh_model_optimizer_rng_owner=True,
        user_training_state_advanced=False, reused_compiler_probe=False,
        numerical_reference_qualification=False)
    path = Path(result.output_dir) / 'NATIVE_SMOKE.json'
    write_json(path, receipt, overwrite=False)
    result.artifacts['native_smoke'] = str(path)
    display_native_runtime_log(backend.args, result)
    return result


class _SmokeCheckedPlan:
    """Compare the real launch's actual ABI prefix BEFORE its device is opened.

    The existing launch serializes all input frames before acquiring a card.
    This proxy only checks bytes and metadata; it never creates numerical input
    values, changes cursors, acknowledges updates, or touches device memory.
    """
    def __init__(self, plan, tape):
        self._plan, self._tape = plan, tape
        self.prefix_verified = False

    def __getattr__(self, name):
        return getattr(self._plan, name)

    def native_inputs(self, contract, *, steps, **kwargs):
        from contextlib import contextmanager

        @contextmanager
        def checked():
            metadata = self._tape.metadata
            if contract.fingerprint != metadata['contract'] or steps < metadata['steps']:
                raise DataContractError('Real Native training differs from its smoke input contract or prefix extent')
            with self._plan.native_inputs(contract, steps=steps, **kwargs) as inputs:
                if inputs.state_dict() != metadata['initial_state']:
                    raise DataContractError('Real Native training does not start from the untouched smoke initial data state')
                provider = inputs.provider
                original = provider._prepare
                with self._tape.native_inputs(contract, steps=metadata['steps']) as expected:
                    def compare(step):
                        frame = original(step)
                        if step <= metadata['steps']:
                            recorded = expected.provider._prepare(step)
                            if frame.roles != recorded.roles:
                                raise DataContractError('Real Native smoke input port order changed')
                            for actual_port, saved_port in zip(frame.frame.ports[:frame.frame.port_count],
                                    recorded.frame.ports[:recorded.frame.port_count], strict=True):
                                if (actual_port.data_type_enum != saved_port.data_type_enum
                                        or actual_port.itemsize != saved_port.itemsize
                                        or actual_port.bytes != saved_port.bytes
                                        or actual_port.rank != saved_port.rank
                                        or tuple(actual_port.shape) != tuple(saved_port.shape)
                                        or tuple(actual_port.stride) != tuple(saved_port.stride)
                                        or ctypes.string_at(actual_port.data, actual_port.bytes)
                                           != ctypes.string_at(saved_port.data, saved_port.bytes)):
                                    raise DataContractError('Actual user input/RNG/LR prefix changed after Native smoke')
                            if step == metadata['steps']:
                                self.prefix_verified = True
                        return frame
                    provider._prepare = compare
                    try:
                        yield inputs
                    finally:
                        provider._prepare = original
        return checked()


def train_with_native_smoke(backend, *, binding, prepared_data, tokenizer, resume, stop_after,
                            launch=None):
    """Public controller boundary; compiler/worker paths never recursively enter."""
    launch = launch or _launch
    count = _steps(backend, binding, prepared_data, stop_after)
    smoke = None
    checked = prepared_data
    if getattr(backend.args, 'auto_smoke', False) and count > backend.args.smoke_steps:
        output = Path(backend.args.output_dir).expanduser().absolute()
        if output.exists() and not resume:
            raise FileExistsError('Native output already exists; previous results were preserved: ' + str(output))
        from .._terminal import diagnostic_run
        with diagnostic_run("Running optional smoke test"):
            smoke = run_native_smoke(backend, binding=binding, prepared_data=prepared_data,
                tokenizer=tokenizer, steps=backend.args.smoke_steps, resume=resume, launch=launch)
        request = json.loads((Path(smoke.run_log).parent / 'request.json').read_text())
        checked = _SmokeCheckedPlan(prepared_data, NativeInputTape(request['inputs']))
    result = launch(backend=backend, binding=binding, prepared_data=checked,
        tokenizer=tokenizer, resume=resume, stop_after=stop_after)
    if smoke is not None:
        if not checked.prefix_verified:
            raise DataContractError('Real Native training did not verify its actual smoke input prefix')
        receipt = dict(schema='tt-native-smoke-prefix-reuse-v1',
            smoke_receipt=dict(path=smoke.artifacts['native_smoke'], sha256=digest(smoke.artifacts['native_smoke'])),
            same_actual_initial_state_and_typed_input_prefix=True,
            real_training_started_from_untouched_state=True,
            smoke_steps_counted_as_user_training=False)
        path = Path(result.output_dir) / 'NATIVE_SMOKE_PREFIX.json'
        write_json(path, receipt, overwrite=False)
        result.artifacts['pre_training_smoke'] = str(path)
    display_native_runtime_log(backend.args, result)
    return result
