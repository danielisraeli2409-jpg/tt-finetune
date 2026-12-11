"""Legacy pipeline orchestration using the one public Native training API.

Only CPU preparation, serialization, and stage boundaries live here. Numerical
execution, source qualification, leases, checkpoint clocks, and data resume are
owned by SFTTrainer and its existing backend.
"""
from __future__ import annotations

from dataclasses import fields, replace
import hashlib
import json
from pathlib import Path

from .api_config import evolve
from .config import DataConfig, IA3Config, LoRAConfig, TokenRowsConfig, TrainingArguments
from .model import FastTTModel, TokenizerHandle
from .text_data.core import atomic_file, plain, write_json
from .text_data.sources import concatenate, load_dataset


def _sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            result.update(chunk)
    return result.hexdigest()


def _artifact_files(path):
    """Pin standard exported files, never package-private paths or mere flags."""
    path = Path(path)
    return {str(p.relative_to(path)): _sha(p) for p in sorted(path.rglob('*'))
            if p.is_file()}


def _public_data(pipeline):
    override = getattr(pipeline, '_public_data_config', None)
    if override is not None:
        return override
    section = pipeline.spec.get('public_api', {})
    if section.get('formatting_callback_required'):
        raise ValueError('This manifest needs its original in-process DataConfig formatting callback')
    raw = dict(section.get('data', pipeline.spec['data']))
    for key in ('stages', 'do_eval'):
        raw.pop(key, None)
    if 'dataloader_drop_last' in raw:
        raw.setdefault('drop_last', raw.pop('dataloader_drop_last'))
    # These historical defaults delegated to the tokenizer's template. A
    # custom fallback remains explicitly represented by a template, never lost.
    separator = raw.pop('fallback_role_separator', '\n')
    assistant = raw.pop('fallback_assistant_prefix', 'Assistant:')
    if separator != '\n' or assistant != 'Assistant:':
        if raw.get('chat_template'):
            raise ValueError('Pass a chat_template or a legacy fallback, not both')
        raw['chat_template'] = ("{% for message in messages %}{{ "
            + json.dumps(assistant) + " if message['role'] == 'assistant' else message['role'] + ':' }}"
            + "{{ message['content'] }}{{ " + json.dumps(separator) + " }}{% endfor %}")
        raw['template_override'] = True
    raw.setdefault('seed', pipeline.spec.get('seed', 3407))
    return DataConfig.from_object(raw)


# Translation of the old YAML vocabulary only. Canonical Python callers carry
# their complete actual TrainingArguments/adapter configuration instead.
_TRAINING = {
    'learning_rate': 'learning_rate', 'batch_size': 'per_device_train_batch_size',
    'gradient_accumulation_steps': 'gradient_accumulation_steps',
    'gradient_checkpointing': 'gradient_checkpointing', 'num_epochs': 'num_train_epochs',
    'max_steps_per_stage': 'max_steps', 'max_steps': 'max_steps', 'dtype': 'dtype',
    'optim': 'optim', 'optimizer_layout': 'optimizer_layout', 'optimizer_pack_bytes': 'optimizer_pack_bytes',
    'optimizer_packing_strategy': 'optimizer_packing_strategy', 'execution_graph_layout': 'execution_graph_layout',
    'weight_decay': 'weight_decay', 'adam_beta1': 'adam_beta1', 'adam_beta2': 'adam_beta2',
    'adam_epsilon': 'adam_epsilon', 'max_grad_norm': 'max_grad_norm', 'lr_scheduler_type': 'lr_scheduler_type',
    'warmup_steps': 'warmup_steps', 'warmup_ratio': 'warmup_ratio', 'steps_freq': 'logging_steps',
    'val_steps_freq': 'eval_steps', 'eval_strategy': 'eval_strategy', 'eval_on_start': 'eval_on_start',
    'run_final_validation': 'eval_on_end', 'max_eval_batches': 'max_eval_batches',
    'save_strategy': 'save_strategy', 'save_steps': 'save_steps', 'save_optim': 'save_optimizer_state',
    'keep_last_n': 'keep_last_checkpoints', 'memory_mode': 'memory_mode',
    'profile_device_memory': 'profile_device_memory', 'dataloader_drop_last': 'dataloader_drop_last',
}


def _training(pipeline, values, *, output, length, warmup=False, stage=None):
    section = pipeline.spec.get('public_api', {})
    original = getattr(pipeline, '_public_training_args', None)
    if original is None and section.get('training'):
        original = TrainingArguments.from_object(section['training'])
    if warmup or original is None:
        raw = {new: values[old] for old, new in _TRAINING.items() if old in values}
        raw.update(output_dir=str(output), max_seq_length=length,
                   seed=pipeline.spec.get('seed', 3407))
        args = TrainingArguments.from_object(raw)
    else:
        updates = {new: stage[old] for old, new in _TRAINING.items() if stage is not None and old in stage}
        args = evolve(original, **updates, output_dir=str(output), max_seq_length=length)
    return args


def _adapter(pipeline, stage):
    from .public_contract import adapter_from_dict
    original = getattr(pipeline, '_public_adapter_config', None)
    section = pipeline.spec.get('public_api', {})
    if original is None and section.get('adapter'):
        original = adapter_from_dict(section['adapter'])
    names = {'rank': 'r', 'alpha': 'lora_alpha', 'targets': 'target_modules',
             'dropout': 'lora_dropout', 'init_weights': 'init_lora_weights'}
    if original is not None:
        accepted = {f.name for f in fields(original) if f.init}
        updates = {names.get(k, k): v for k, v in stage.items() if names.get(k, k) in accepted}
        return replace(original, **updates) if updates else original
    raw = {**pipeline.spec['adapters'], **stage}
    if raw.get('adapter_type') == 'token_rows':
        return TokenRowsConfig(str(pipeline.container_to_host(raw['token_contract_path'])),
                               token_row_mode=raw.get('token_row_mode', 'joint'),
                               token_contract_sha256=raw.get('token_contract_sha256'))
    if raw.get('adapter_type') == 'ia3':
        return IA3Config(target_modules=raw['targets'],
            feedforward_modules=raw.get('feedforward_modules', raw.get('ia3_feedforward_modules', 'ia3_feedforward')),
            init_ia3_weights=raw.get('init_ia3_weights', True), backend=raw.get('backend', 'auto'),
            modules_to_save=raw.get('modules_to_save'), layers_to_transform=raw.get('layers_to_transform'),
            layers_pattern=raw.get('layers_pattern'))
    names = {'rank': 'r', 'alpha': 'lora_alpha', 'targets': 'target_modules',
             'dropout': 'lora_dropout', 'init_weights': 'init_lora_weights'}
    accepted = {f.name for f in fields(LoRAConfig) if f.init}
    values = {names.get(k, k): v for k, v in raw.items() if names.get(k, k) in accepted}
    return LoRAConfig(**values)


def _source(pipeline, stages, split, limit, *, stage_limits=True):
    datasets = []
    for stage in stages:
        value = stage.get(f'{split}_file')
        if not value:
            continue
        dataset = load_dataset(pipeline.container_to_host(value), split='train' if split == 'train' else 'validation')
        n = stage.get(f'{split}_samples', limit) if stage_limits else limit
        if n is not None:
            dataset = dataset.take(n)
        datasets.append(dataset)
    return concatenate(*datasets) if datasets else None


def create_trainer(pipeline, *, stage=None, preflight=False):
    """Construct the ordinary public trainer, with a real rank-free warmup."""
    from .trainer import SFTTrainer
    warmup = stage is None
    if warmup:
        foundation = pipeline.spec['foundation']
        values = dict(foundation['warmup'])
        output = pipeline.container_to_host(foundation['warmup_project_dir'])
        length = values['max_length']
        base = pipeline.container_to_host(foundation['initialized_path'])
        selected = pipeline.spec['data']['stages']
        adapter = TokenRowsConfig(str(pipeline.container_to_host(foundation['token_contract'])),
                                  token_row_mode=values.get('token_row_mode', 'joint'))
    else:
        values = {**pipeline.spec['adapters'], **stage}
        output = pipeline.container_to_host(pipeline.stage_project_dir(stage))
        length = stage['max_length']
        base = pipeline.adapter_base_model
        if preflight and pipeline.foundation_enabled and not Path(base).is_dir():
            base = pipeline.spec['foundation']['initialized_path']
        if str(base).startswith(pipeline.container_workspace + '/'):
            base = pipeline.container_to_host(base)
        selected = [stage]
        adapter = _adapter(pipeline, stage)
    args = _training(pipeline, values, output=output, length=length, warmup=warmup, stage=stage)
    data = evolve(_public_data(pipeline), max_seq_length=length)
    train = _source(pipeline, selected, 'train', values.get('train_samples_per_stage'), stage_limits=not warmup)
    evaluation = (_source(pipeline, selected, 'eval', values.get('eval_samples_per_stage'), stage_limits=not warmup)
                  if pipeline.spec['data'].get('do_eval', True) else None)
    # The legacy coordinator accepted absent validation files. Preserve that
    # spelling without claiming evaluation was performed.
    if evaluation is None:
        args = evolve(args, eval_strategy='none', eval_on_start=False, eval_on_end=False)
    settings = pipeline.spec.get('model', {})
    model = FastTTModel.from_pretrained(str(base), dtype=args.dtype, max_seq_length=length,
        **{k: settings[k] for k in ('revision', 'trust_remote_code', 'attn_implementation', 'use_fast_tokenizer') if k in settings})
    if not warmup and settings.get('initial_adapter_path'):
        initial = settings['initial_adapter_path']
        if str(initial).startswith(pipeline.container_workspace + '/'):
            initial = pipeline.container_to_host(initial)
        model = model.load_adapter(initial, adapter_name=settings.get('initial_adapter_name', 'default'),
                                   revision=settings.get('initial_adapter_revision'))
        actual = model.adapter_config
        if type(actual) is not type(adapter):
            raise ValueError('Initial adapter kind differs from this stage')
        # The saved parameter bytes own initialization. Backend scheduling
        # hints are not PEFT mathematics; every other configured field must
        # still match the artifact's real source expression.
        excluded = {'init_lora_weights', 'backend', 'resident_full_mlp_backward',
                    'resident_output_attention_backward', 'scalable_full_projection', 'scalable_projection_strict'}
        differences = [f.name for f in fields(actual) if f.name not in excluded
                       and getattr(actual, f.name) != getattr(adapter, f.name)]
        if differences:
            raise ValueError('Initial adapter conflicts with configured stage: ' + ', '.join(differences))
        adapter = None
    tokenizer = None
    if settings.get('tokenizer_name_or_path'):
        tokenizer = TokenizerHandle(settings['tokenizer_name_or_path'],
            revision=settings.get('tokenizer_revision'), trust_remote_code=settings.get('tokenizer_trust_remote_code', False),
            use_fast=settings.get('tokenizer_use_fast', True))
    return SFTTrainer(model=model, adapter_config=adapter, args=args, data_config=data,
        train_dataset=train, eval_dataset=evaluation, tokenizer=tokenizer, workspace=pipeline.workspace)



def _receipt_path(pipeline, name):
    return pipeline.generated_dir / f'{name}_public_completion.json'


def _completed(pipeline, name, output, *, resume):
    receipt = _receipt_path(pipeline, name)
    if not receipt.is_file():
        return False
    if not resume:
        raise FileExistsError(f'Completed pipeline output already exists: {output}; use resume=True')
    document = json.loads(receipt.read_text())
    if (document.get('manifest_fingerprint') != pipeline.manifest_fingerprint
            or document.get('artifact_files') != _artifact_files(output)):
        raise ValueError('Pipeline completion receipt or saved artifact changed')
    pipeline.write_log(name, 'skipped', {'reason': 'exact completed public artifact receipt'})
    return True


def _record(pipeline, name, output, trainer):
    write_json(_receipt_path(pipeline, name), dict(schema='tt-public-stage-completion-v1',
        manifest_fingerprint=pipeline.manifest_fingerprint, artifact_files=_artifact_files(output),
        execution=trainer.execution_report()))
    phase = 'adapter:' + name.removeprefix('adapter_') if name.startswith('adapter_') else name
    pipeline.mark_state(phase, 'completed', artifact=str(output), executor='canonical_public_SFTTrainer')


def _train(pipeline, trainer, *, resume):
    output = Path(trainer.args.output_dir)
    checkpoint = output / 'checkpoints' / 'final_model.pth'
    if output.exists() and not resume:
        raise FileExistsError(f'Training output already exists: {output}; use resume=True')
    if resume and checkpoint.is_file():
        # SFTTrainer validates the actual optimizer, RNG and consumed-data
        # clocks. A file's existence alone is never a completed-stage receipt.
        from .runtime.native_resume import checkpoint_identity
        horizon = trainer.args.max_steps
        if horizon is None:
            from .training_control import planned_optimizer_steps
            plan = trainer.prepare_data()
            def batches(epoch):
                with plan.batches(epoch=epoch) as cursor:
                    return sum(1 for _ in cursor)
            horizon = planned_optimizer_steps(num_epochs=trainer.args.num_train_epochs,
                accumulation=trainer.args.gradient_accumulation_steps, max_steps=None,
                batches_per_epoch=0, epoch_batch_count=batches)
        from .runtime.native_model_export_boundary import is_model_only_checkpoint,completed_model_export_identity
        model_only=is_model_only_checkpoint(checkpoint)
        if model_only:
            from .native_public import request_contract
            plan=trainer.prepare_data()
            identity=completed_model_export_identity(checkpoint,horizon=horizon,
                expected_request=request_contract(trainer.model,trainer.args,trainer.data_config),
                data_plan=plan.fingerprint)
        else:
            identity=checkpoint_identity(checkpoint,accumulation=trainer.args.gradient_accumulation_steps)
        if identity['initial_optimizer_step'] >= horizon:
            if identity['initial_optimizer_step'] != horizon:
                raise ValueError('Saved stage exceeds its requested training horizon')
            # A completed stateful checkpoint still needs the current request
            # and data-plan identity before export. Internal AdamW clocks alone
            # cannot authorize recovery after a manifest/data/config change.
            if not model_only:
                from .runtime.native_model_export_boundary import completed_stateful_export_identity
                from .native_public import request_contract
                plan=trainer.prepare_data()
                identity=completed_stateful_export_identity(checkpoint,horizon=horizon,
                    expected_request=request_contract(trainer.model,trainer.args,trainer.data_config),
                    data_plan=plan.fingerprint,accumulation=trainer.args.gradient_accumulation_steps)
            # Interrupted after the final commit but before export: reuse the
            # canonical public exporter rather than advance another update.
            from .native_public import _export
            adapter = output / ('token_rows' if isinstance(trainer.model.adapter_config, TokenRowsConfig) else 'peft_adapter')
            from .runtime.native_model_export_boundary import completed_export_paths
            export_log,preserved=completed_export_paths(output,adapter)
            _export(trainer.model, replace(trainer.tokenizer), checkpoint, adapter,export_log,dtype=trainer.args.dtype)
            from types import SimpleNamespace
            trainer._last_result = SimpleNamespace(adapter_dir=adapter)
            trainer._execution_report = dict(status='restored_completed_checkpoint_without_new_device_launch',
                selected_path=None, fallback=None, checkpoint=str(checkpoint),
                export_log=str(export_log),preserved_previous_export=None if preserved is None else str(preserved),
                optimizer_resume_performed=False)
            return trainer._last_result
        return trainer.train(resume_from_checkpoint=str(checkpoint))
    if resume and output.exists():
        # Let the existing public worker handle a fresh source candidate only
        # when no user model files can be overwritten.
        if any(output.iterdir()):
            raise ValueError(f'Partial stage has no durable resume checkpoint: {output}')
        output.rmdir()
    return trainer.train()


def run_foundation(pipeline, *, resume=False):
    if not pipeline.foundation_enabled:
        pipeline.write_log('Foundation token warmup', 'skipped', {'reason': 'disabled'})
        return
    foundation = pipeline.spec['foundation']
    warmed = pipeline.container_to_host(foundation['warmed_path'])
    if _completed(pipeline, 'foundation', warmed, resume=resume):
        return
    if warmed.exists():
        raise FileExistsError(f'Warmed foundation exists without its exact completion receipt: {warmed}')
    trainer = create_trainer(pipeline)
    result = _train(pipeline, trainer, resume=resume)
    from .foundation import merge_token_row_foundation
    merge_token_row_foundation(result.adapter_dir, warmed)
    _record(pipeline, 'foundation', warmed, trainer)


def run_adapters(pipeline, paths, *, resume=False):
    for stage in pipeline.spec['data']['stages']:
        if stage['name'] not in paths:
            continue
        output = pipeline.container_to_host(pipeline.stage_project_dir(stage)) / 'peft_adapter'
        if _completed(pipeline, 'adapter_' + stage['name'], output, resume=resume):
            continue
        trainer = create_trainer(pipeline, stage=stage)
        result = _train(pipeline, trainer, resume=resume)
        if Path(result.adapter_dir).resolve() != output.resolve():
            trainer.save_pretrained(output)
        if not pipeline.valid_peft_adapter(output):
            raise RuntimeError(f'Public training did not export its standard PEFT adapter: {output}')
        _record(pipeline, 'adapter_' + stage['name'], output, trainer)
