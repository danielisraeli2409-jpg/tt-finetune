"""Real training horizon, distinct from discarded compiler preparation length."""
from __future__ import annotations


def training_horizon(args, prepared_data):
    from ..training_control import planned_optimizer_steps

    maximum = args.max_steps
    if maximum is not None:
        if type(maximum) is not int or maximum < 1:
            raise ValueError('Training horizon must be a positive optimizer-update count')
        return maximum

    def count(epoch):
        with prepared_data.batches(epoch=epoch) as cursor:
            return sum(1 for _ in cursor)

    return planned_optimizer_steps(num_epochs=args.num_train_epochs,
        accumulation=args.gradient_accumulation_steps, max_steps=None,
        batches_per_epoch=0, epoch_batch_count=count)


def discarded_probe_steps(binding, tape, *, preparation, resume, stop_after, declared=None):
    """Private verification authority cannot change a public training horizon.

    The length is pinned by the actual capture and exact input tape, rather
    than trusted from an environment flag or a replacement public max_steps.
    """
    from .native_input_tape import NativeInputTape
    if not isinstance(tape, NativeInputTape):
        raise ValueError('Discarded probe must use its verified Native input tape')
    manifest = binding.manifest
    if manifest.get("initial_optimizer_step",0):
        return _resumed_discarded_probe_steps(binding,tape,preparation=preparation,resume=resume,stop_after=stop_after,declared=declared)
    count = manifest.get('compilation_capture', {}).get('discarded_preparation_updates')
    if (preparation is not True or resume or stop_after is not None
            or manifest.get('initial_optimizer_step', 0) != 0
            or type(count) is not int or count < 1
            or tape.metadata.get('discarded_compilation_probe') is not True
            or tape.metadata.get('steps') != count
            or (declared is not None and (type(declared) is not int or declared != count))):
        raise ValueError('Discarded probe length requires its actual initial capture and input tape')
    return count


def _resumed_discarded_probe_steps(binding,tape,*,preparation,resume,stop_after,declared):
    """Separate authority for an actual checkpoint-bound discarded capture."""
    from pathlib import Path
    from .native_resume import validate_resume
    from .native_input_tape import digest
    manifest=binding.manifest
    capture=manifest.get("compilation_capture",{})
    identity=validate_resume(manifest.get("resume_identity"))
    count=capture.get("discarded_preparation_updates")
    frames=tape.metadata.get("original_source_frames",{})
    source=Path(capture.get("source_result",{}).get("path","/")).parent/"batches.pt"
    if (preparation is not True or identity is None or str(resume)!=identity["checkpoint"]["path"]
            or stop_after is not None or type(count)is not int or count<1
            or manifest["initial_optimizer_step"]!=identity["initial_optimizer_step"]
            or capture.get("resume_identity")!=identity or tape.metadata.get("resume_identity")!=identity
            or tape.metadata.get("discarded_compilation_probe")is not True
            or tape.metadata.get("steps")!=count or (declared is not None and (type(declared)is not int or declared!=count))
            or frames.get("path")!=str(source) or frames.get("sha256")!=digest(source)):
        raise ValueError("Resumed probe needs its pinned checkpoint, actual Source capture and exact discarded tape")
    return count
