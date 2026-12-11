"""Opt-in public diagnostics over existing completed Native observations.

No training kernels, numerical schedule, device reads, gradients or optimizer
updates are added. Memory logging uses the old worker's SDK hook before device
opening. Completion reports never promote snapshots/reservations to a measured
runtime peak, or Source initializer proofs to actual initial device digests.
"""
import importlib
import os
from pathlib import Path

_REPORT_SESSION = None
_ACTIVE_REPORT_DEVICE = None
_ACTIVE_OBSERVER_PREVIOUS = None
_ALLOCATOR_OBSERVER_ENV = "TT_FINETUNE_NATIVE_ALLOCATOR_OBSERVATION"


def enable_native_memory_reports(enabled,*,output,runtime_mode):
    global _REPORT_SESSION, _ACTIVE_REPORT_DEVICE, _ACTIVE_OBSERVER_PREVIOUS
    if not enabled:return None
    if runtime_mode not in ('isolated','persistent'):
        raise ValueError('Unknown Native memory observation process lifetime')
    if _ACTIVE_REPORT_DEVICE is not None:
        raise RuntimeError('Native allocator observation already belongs to an unfinished job')
    from .native_runtime_artifact import NativeRuntimeSource
    from .._runtime_bootstrap import activate_bundled_runtime
    source=NativeRuntimeSource.packaged();identity=source.verify()
    protected=('TT_METAL_HOME','TT_METAL_RUNTIME_ROOT','TT_PJRT_PLUGIN_DIR','LD_PRELOAD')
    before={name:os.environ.get(name)for name in protected}
    activate_bundled_runtime()
    requested_root=Path(os.environ.get('TT_METAL_LOGS_PATH',str(Path(output)/'tt_metal_logs'))).resolve()
    # The SDK's MemoryReporter owns open process-lifetime ofstreams. Changing
    # an environment variable cannot move those streams to a later job. Keep
    # their original root and label the reports cumulative, while the Native
    # runtime's explicit ready/terminal allocator snapshots remain per job.
    log_root=Path(_REPORT_SESSION['log_root']) if _REPORT_SESSION is not None else requested_root
    log_root.mkdir(parents=True,exist_ok=True);os.environ['TT_METAL_LOGS_PATH']=str(log_root)
    ttnn=importlib.import_module('ttnn')
    module=Path(ttnn.__file__).resolve()
    if not module.is_relative_to(source.runtime_root.parent.resolve()):
        raise RuntimeError('Native allocator logging imported a different TTNN SDK')
    if any(value is not None and os.environ.get(name)!=value for name,value in before.items()):
        raise RuntimeError('Native allocator logging changed a bound runtime environment')
    if _REPORT_SESSION is not None and _REPORT_SESSION['ttnn_module']!=str(module):
        raise RuntimeError('Native memory report session cannot replace its loaded SDK')
    cursors={str(path.relative_to(log_root)):dict(bytes=path.stat().st_size,
        inode=path.stat().st_ino) for path in log_root.rglob('*.csv') if path.is_file()}
    # This toggles only the SDK report flag. A persistent process may already
    # own a device; it does not reopen, reset or release that device here.
    ttnn.device.EnableMemoryReports()
    _ACTIVE_REPORT_DEVICE=ttnn.device
    _ACTIVE_OBSERVER_PREVIOUS=os.environ.get(_ALLOCATOR_OBSERVER_ENV)
    os.environ[_ALLOCATOR_OBSERVER_ENV]="1"
    if _REPORT_SESSION is None:
        _REPORT_SESSION=dict(log_root=str(log_root),ttnn_module=str(module))
    return dict(enabled=True,hook='ttnn.device.EnableMemoryReports',
        enabled_before_device_open=runtime_mode=='isolated',log_root=str(log_root),ttnn_module=str(module),
        runtime_source=identity,actual_device_memory_peak_bytes=None,
        runtime_mode=runtime_mode,requested_log_root=str(requested_root),
        compile_report_scope='PROCESS_SESSION_CUMULATIVE_NOT_PER_JOB',
        compile_report_start_cursors=cursors,
        SDK_stream_flush_and_exact_job_row_attribution=False,
        scope='SDK_REPORT_FLAG_PER_JOB;PROCESS_LIFETIME_REPORT_STREAMS;ACTUAL_CURRENT_JOB_ALLOCATOR_SNAPSHOTS',
        optional_passive_allocator_event_observation=True,
        passive_observer_is_NOT_an_exact_peak_or_clean_performance_run=True,
        persistent_job_enable_disable_and_log_cursor_qualified=False,
        hook_is_NOT_independent_physical_qualification=True)


def disable_native_memory_reports():
    """End an optional job's observation without touching device ownership."""
    global _ACTIVE_REPORT_DEVICE, _ACTIVE_OBSERVER_PREVIOUS
    if _ACTIVE_REPORT_DEVICE is not None:
        try:
            _ACTIVE_REPORT_DEVICE.DisableMemoryReports()
        finally:
            _ACTIVE_REPORT_DEVICE=None
            if _ACTIVE_OBSERVER_PREVIOUS is None:os.environ.pop(_ALLOCATOR_OBSERVER_ENV,None)
            else:os.environ[_ALLOCATOR_OBSERVER_ENV]=_ACTIVE_OBSERVER_PREVIOUS
            _ACTIVE_OBSERVER_PREVIOUS=None


def completed_native_memory_report(capture,report,*,runtime_report):
    from ..memory import parse_tt_metal_memory_reports
    if capture is None:raise ValueError('Requested allocator summary has no enabled capture receipt')
    snapshots=report.get('absolute_allocator_views_outside_execution_window',[])
    observed=[]
    for snapshot in snapshots:
        if not isinstance(snapshot,dict)or not isinstance(snapshot.get('pools'),list):
            raise ValueError('Actual Native allocator snapshot metadata is malformed')
        for pool in snapshot['pools']:
            if pool.get('pool')!='DRAM':continue
            banks=pool.get('num_banks');allocated=pool.get('allocated_bytes_per_bank')
            if type(banks)is not int or banks<=0 or type(allocated)is not int or allocated<0:
                raise ValueError('Actual interleaved DRAM snapshot has invalid physical bank counts')
            observed.append(dict(phase=snapshot.get('phase'),allocated_bytes=allocated*banks,
                allocated_bytes_per_bank=allocated,banks=banks,
                free_bytes_per_bank=pool.get('free_bytes_per_bank'),
                largest_free_per_bank=pool.get('largest_free_per_bank')))
    from .native_allocator_observation import completed_allocator_observation
    allocator_events=completed_allocator_observation(report.get('passive_allocator_observation'))
    workspace=report.get('physical_workspace')or{}
    return dict(capture=capture,passive_allocator_events=allocator_events,allocator_compile_reports=parse_tt_metal_memory_reports(capture['log_root']),
        allocator_compile_reports_scope=capture.get('compile_report_scope','PROCESS_SESSION_CUMULATIVE_NOT_PER_JOB'),
        actual_allocator_snapshots_outside_execution=observed,
        allocator_snapshots_scope='CURRENT_COMPLETED_NATIVE_INVOCATION',
        maximum_observed_snapshot_DRAM_allocated_bytes=max((row['allocated_bytes']for row in observed),default=None),
        physical_workspace=dict(reserved_global_bytes=workspace.get('reserved_global_bytes'),
            peak_live_routed_workspace_bytes_NOT_total_device_peak=workspace.get('peak_live_routed_workspace_bytes_NOT_total_device_peak'),
            receipt_scope=workspace.get('receipt_scope')),
        private_L1_workspace=report.get('private_L1_workspace'),
        actual_device_memory_peak_bytes=None,is_exact_runtime_high_water_mark=False,
        limitation='Compile/ready/terminal snapshots, workspace reservations and passive concurrent allocator samples do not establish an exact execution or invocation peak.',
        raw_runtime_report=str(runtime_report),independent_memory_or_ownership_acceptance=False)


def completed_native_state_audit(*,state,payload,checkpoint,program,state_identity,
                                initial_state_directory=None):
    import torch
    from ..worker import _tensor_digest,_tensor_finiteness
    from ..native_public import _digest
    states=state if isinstance(state,tuple)else(state,)
    if (not states or any(not isinstance(value,torch.Tensor)or value.device.type!='cpu'for value in states)
            or not isinstance(payload,dict)or not isinstance(payload.get('model_state_dict'),dict)):
        raise ValueError('Native state audit requires actual completed CPU exports, never live device tensors')
    physical=[('lane_'+str(index),value)for index,value in enumerate(states)]
    parameters=list(payload['model_state_dict'].items())
    proofs=program.get('source_initial_optimizer_owner_proofs_by_lane')
    if proofs is None:proofs=program.get('source_initial_optimizer_owner_proof')
    initial=dict(status='INITIAL_FULL_DEVICE_DIGEST_UNKNOWN',
        actual_initial_owner_proof=proofs,trainable=None,device_initial_state_exact=None,
        missing_observation='Full actual initialized-device parameter/state digest is not exported by this prepared program.',
        source_probe_or_future_terminal_samples_are_NOT_initial_device_state=True)
    if 'public_initial_state_audit' in program:
        if initial_state_directory is None:
            raise ValueError('Requested initial-device audit has no actual execution output directory')
        from .native_initial_audit import stream_initial_state_digests
        observation=stream_initial_state_digests(initial_state_directory,program)
        initial=dict(status='COMPLETED_ACTUAL_INITIAL_DEVICE_PHYSICAL_STATE',
            actual_initial_owner_proof=proofs,physical_state=observation,
            trainable=None,device_initial_state_exact=None,
            digest_scope='ALL_PHYSICAL_PARAMETER_FIRST_MOMENT_SECOND_MOMENT_WORDS_INCLUDING_PADDING',
            independent_numerical_acceptance=False)
    first_gradient=None
    if 'public_first_gradient_audit'in program:
        if initial_state_directory is None:raise ValueError('First gradient audit requires its actual execution output directory')
        from .native_first_gradient_audit import stream_first_gradient_digests
        first_gradient=stream_first_gradient_digests(initial_state_directory,program)
    return dict(initial_training_state=initial,
        final_training_state=dict(status='COMPLETED_ACTUAL_NATIVE_STATE',
            trainable=_tensor_digest(torch,parameters),trainable_finiteness=_tensor_finiteness(torch,parameters),
            optimizer_physical=_tensor_digest(torch,physical),
            optimizer_physical_finiteness=_tensor_finiteness(torch,physical),
            physical_word_export=state_identity,checkpoint_sha256=_digest(checkpoint),
            optimizer_digest_scope='ALL_PHYSICAL_PARAMETER_FIRST_MOMENT_SECOND_MOMENT_WORDS_INCLUDING_PADDING',
            independent_numerical_or_lifecycle_acceptance=False),
        gradient_audit=(dict(first_gradient,per_step_full_gradient_dumps_are_NOT_requested_or_required=True)
            if first_gradient is not None else dict(status='NOT_CAPTURED_BY_PREPARED_NUMERICAL_PROGRAM',
            first_preclip_finite_or_nonzero_observation=None,
            per_step_full_gradient_dumps_are_NOT_requested_or_required=True)),
        audit_training_state_scope=('COMPLETED_INITIAL_FIRST_PRECLIP_GRADIENT_AND_FINAL_PHYSICAL_EXPORT_AUDIT'if first_gradient is not None else
            'COMPLETED_INITIAL_AND_FINAL_PHYSICAL_EXPORT_AUDIT;FIRST_GRADIENT_OBSERVATION_UNAVAILABLE'
            if 'public_initial_state_audit' in program else
            'COMPLETED_FINAL_EXPORT_AUDIT;INITIAL_DEVICE_AND_FIRST_GRADIENT_OBSERVATIONS_EXPLICITLY_UNAVAILABLE'))
