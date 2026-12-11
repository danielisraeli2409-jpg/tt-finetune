"""CPU training schedule, validation policy and plain progress formatting.

No accelerator is imported here. Device numerical evaluation remains owned by
the existing backend's inference/forward operation at optimizer boundaries.
"""

from __future__ import annotations

import math
import random
import sys
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from time import perf_counter


@dataclass(frozen=True)
class EpochSchedule:
    records: int
    batch_size: int
    gradient_accumulation_steps: int
    num_train_epochs: int
    microbatches_per_epoch: int
    optimizer_steps_per_epoch: int
    total_optimizer_steps: int
    tail_batch_size: int
    dropped_records_per_epoch: int
    max_steps: int | None

    @classmethod
    def build(
        cls,
        records,
        *,
        batch_size=1,
        gradient_accumulation_steps=1,
        num_train_epochs=1,
        max_steps=None,
        drop_last=False,
    ):
        if type(drop_last) is not bool:
            raise ValueError("drop_last must be boolean")
        for name, value in (
            ("records", records),
            ("batch_size", batch_size),
            ("gradient_accumulation_steps", gradient_accumulation_steps),
            ("num_train_epochs", num_train_epochs),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
            raise ValueError("max_steps must be a positive integer or None")
        batches = (
            records // batch_size if drop_last else math.ceil(records / batch_size)
        )
        if batches == 0:
            raise ValueError("drop_last removes every training sample")
        updates = math.ceil(batches / gradient_accumulation_steps)
        return cls(
            records,
            batch_size,
            gradient_accumulation_steps,
            num_train_epochs,
            batches,
            updates,
            max_steps if max_steps is not None else updates * num_train_epochs,
            0 if drop_last else records % batch_size,
            records % batch_size if drop_last else 0,
            max_steps,
        )

    def to_dict(self):
        return {
            **asdict(self),
            "scope": "CPU arithmetic before packing/bucketing; worker uses actual epoch batches",
            "max_steps_overrides_epochs": self.max_steps is not None,
        }


def effective_eval_strategy(strategy, *, has_eval_dataset):
    strategy = getattr(strategy, "value", strategy)
    if strategy == "none": strategy = "no"
    if strategy not in {"auto", "no", "steps", "epoch"}:
        raise ValueError("eval_strategy must be auto, no, steps or epoch")
    if strategy == "auto":
        return "steps" if has_eval_dataset else "no"
    if strategy != "no" and not has_eval_dataset:
        raise ValueError("eval_strategy requires a separate eval_dataset")
    return strategy


def planned_optimizer_steps(
    *, num_epochs, accumulation, max_steps, batches_per_epoch, epoch_batch_count=None
):
    """Use actual epoch pack counts; an explicit step cap takes precedence."""
    if max_steps is not None:
        return max_steps
    counts = (
        epoch_batch_count(epoch) if epoch_batch_count else batches_per_epoch
        for epoch in range(num_epochs)
    )
    total = 0
    for count in counts:
        if count <= 0:
            raise ValueError("training epoch has zero batches")
        total += math.ceil(count / accumulation)
    return total



@dataclass(frozen=True)
class TrainingUpdatePrefix:
    """Metadata for the actual evolving update; never an RNG or state owner.

    Existing counters remain authoritative. This small prefix verifies that
    G2/tail-G1 windows complete exactly their real microbatches before updating
    AdamW once. It changes no tensor expression, loss scaling or RNG algorithm.
    """
    optimizer_step:int
    initial_microstep:int
    microbatches:int
    completed:int=0

    def __post_init__(self):
        if (any(type(value)is not int for value in (self.optimizer_step,self.initial_microstep,self.microbatches,self.completed))
                or self.optimizer_step<0 or self.initial_microstep<self.optimizer_step
                or self.microbatches<1 or not 0<=self.completed<=self.microbatches):
            raise ValueError('Training update prefix requires actual optimizer/microbatch clocks')

    @property
    def completed_microstep(self):return self.initial_microstep+self.completed

    def require_position(self,*,optimizer_step,completed_microstep):
        if (type(optimizer_step)is not int or type(completed_microstep)is not int
                or optimizer_step!=self.optimizer_step or completed_microstep!=self.completed_microstep):
            raise RuntimeError('Training update prefix differs from actual optimizer/microbatch progress')

    def complete_backward(self,*,optimizer_step,completed_microstep):
        if type(completed_microstep)is not int:
            raise ValueError('Completed backward needs its actual integer microbatch clock')
        if self.completed>=self.microbatches:
            raise RuntimeError('Training update prefix received an extra backward')
        self.require_position(optimizer_step=optimizer_step,completed_microstep=completed_microstep-1)
        return type(self)(self.optimizer_step,self.initial_microstep,self.microbatches,self.completed+1)

    def require_complete(self,*,optimizer_step,completed_microstep):
        self.require_position(optimizer_step=optimizer_step,completed_microstep=completed_microstep)
        if self.completed!=self.microbatches:
            raise RuntimeError('Optimizer requires every actual backward in this update prefix')

@dataclass(frozen=True)
class EvaluationResult:
    loss: float
    supervised_tokens: int
    batches: int
    skipped_empty_batches: int
    seconds: float


def _tolist(value):
    if hasattr(value, "detach"):
        value = value.detach()
        device = getattr(value, "device", None)
        if device is not None and getattr(device, "type", "cpu") != "cpu":
            value = value.cpu()
    return value.tolist() if hasattr(value, "tolist") else value


def supervised_token_count(batch, ignored_index=-100):
    """Count actual next-token targets, excluding the unpredicted first label."""
    if not isinstance(batch, Mapping) or "labels" not in batch:
        raise ValueError("Token-weighted evaluation requires unshifted labels")
    labels = _tolist(batch["labels"])
    if not isinstance(labels, (list, tuple)):
        raise TypeError("Evaluation labels must be rank 1 or 2")
    rows = (
        [labels] if not labels or not isinstance(labels[0], (list, tuple)) else labels
    )
    return sum(sum(value != ignored_index for value in row[1:]) for row in rows)


def evaluate_batches(
    batches,
    *,
    forward_loss,
    loss_value=float,
    sync=lambda: None,
    max_batches=None,
    ignored_index=-100,
):
    if max_batches is not None and (type(max_batches) is not int or max_batches < 1):
        raise ValueError("max_eval_batches must be a positive integer or None")
    import itertools

    started = perf_counter()
    weighted = 0.0
    tokens = used = empty = 0
    source = iter(batches)
    try:
        for batch in itertools.islice(source, max_batches):
            count = supervised_token_count(batch, ignored_index)
            if not count:
                empty += 1
                continue
            loss = forward_loss(batch)
            sync()
            value = float(loss_value(loss))
            if not math.isfinite(value):
                raise FloatingPointError("Non-finite evaluation loss")
            weighted += value * count
            tokens += count
            used += 1
    finally:
        close = getattr(source, "close", None)
        if close:
            close()
    if not tokens:
        raise ValueError("Evaluation dataset has no supervised next-token targets")
    return EvaluationResult(
        weighted / tokens, tokens, used, empty, perf_counter() - started
    )


@contextmanager
def evaluation_context(model=None, *, torch_module=None, operations=None):
    """Restore CPU RNG and all module modes, including heterogeneous modes.

    No CUDA or other device enumeration occurs. Backend stochastic execution
    remains controlled by its existing inference/training=False contract.
    """
    python_state = random.getstate()
    np = sys.modules.get("numpy")
    numpy_state = np.random.get_state() if np is not None else None
    torch_state = (
        torch_module.random.get_rng_state() if torch_module is not None else None
    )
    modules = (
        list(model.modules())
        if model is not None and hasattr(model, "modules")
        else ([model] if model is not None else [])
    )
    flags = [(module, module.training) for module in modules]
    # Eval forwards must not become the last *training* batch or consume the
    # training profiler's warmup/capture ordinal. No numerical state is edited.
    operation_state = {
        name: getattr(operations, name)
        for name in (
            "last_host_batch_signature",
            "last_device_batch_signature",
            "_forward_invocations",
            "profile_phases",
            "ttnn_forward_graph_path",
        )
        if operations is not None and hasattr(operations, name)
    }
    try:
        if "profile_phases" in operation_state:
            operations.profile_phases = False
        if "ttnn_forward_graph_path" in operation_state:
            operations.ttnn_forward_graph_path = None
        if model is not None:
            model.eval()
        if torch_module is None:
            yield
        else:
            with torch_module.no_grad():
                yield
    finally:
        # Do not zero gradients or touch optimizer/scheduler state here.
        for module, flag in flags:
            module.training = flag
        for name, value in operation_state.items():
            setattr(operations, name, value)
        random.setstate(python_state)
        if np is not None:
            np.random.set_state(numpy_state)
        if torch_module is not None:
            torch_module.random.set_rng_state(torch_state)


def require_fixed_batch_size(report, batch_size, *, split):
    """Fail at CPU preflight if a fixed-B owner cannot consume a short tail."""
    sizes = report.get("batching", {}).get("batch_sizes", [])
    if any(size != batch_size for size in sizes):
        raise ValueError(
            f"{split} has physical batch sizes {sizes}; the selected fixed-batch "
            f"Native owner requires B{batch_size}. No samples were silently dropped. "
            "Choose a batch size dividing every planned bucket, disable bucketing, "
            "or explicitly use dataloader_drop_last=True for training only. "
            "Short validation batches require a compatible execution owner."
        )


def epoch_progress(record, state=None, batches_in_epoch=None):
    total = getattr(record, "batches_in_epoch", 0) or batches_in_epoch or 0
    done = getattr(record, "batch_in_epoch", 0) or (
        state.batch_in_epoch if state is not None else 0
    )
    return float(record.epoch) + (min(done, total) / total if total else 0.0)


def format_training_progress(
    *,
    step,
    total_steps,
    epoch,
    total_epochs,
    train_loss,
    seconds=None,
    tokens_per_second=None,
    eval_loss=None,
):
    train = "--" if train_loss is None else f"{train_loss:.4f}"
    evaluation = "--" if eval_loss is None else f"{eval_loss:.4f}"
    epoch_text = f"{epoch:.2f}" + (
        f"/{total_epochs}" if total_epochs is not None else ""
    )
    text = (
        f"tt-finetune step {step}/{total_steps} | epoch {epoch_text} | "
        f"train_loss {train} | eval_loss {evaluation}"
    )
    if seconds is not None:
        text += f" | {seconds:.3f}s"
    if tokens_per_second is not None:
        text += f" | {tokens_per_second:.1f} tokens/s"
    return text


def training_progress(record, state, *, total_steps, total_epochs, evaluation=None):
    return {
        "step": record.step,
        "total_steps": total_steps,
        "epoch": epoch_progress(record, state),
        "total_epochs": total_epochs,
        "train_loss": record.loss,
        "eval_loss": evaluation["eval_loss"] if evaluation else None,
        "seconds": record.seconds,
        "tokens_per_second": record.useful_tokens / record.seconds
        if record.seconds > 0
        else 0.0,
    }


def format_evaluation_progress(event):
    return (
        f"tt-finetune eval | step {event['step']} | epoch {event['epoch']:.2f} | "
        f"eval_loss {event['eval_loss']:.4f} | {event['batches']} batches | "
        f"{event['supervised_tokens']} targets | {event['seconds']:.3f}s"
    )


class MetricsProgressDisplay:
    """Deduplicated progress for a persistent worker's atomic metrics file."""

    def __init__(self):
        self._seen_events = set()
        self._last_progress = None

    def lines(self, metrics):
        progress = metrics.get("training_progress")
        lines = []
        for event in metrics.get("evaluation_events", []):
            key = (event["step"], event["reason"])
            if key in self._seen_events:
                continue
            self._seen_events.add(key)
            # Periodic evaluation is already paired with train loss below.
            if not (
                progress
                and progress["step"] == event["step"]
                and progress.get("eval_loss") is not None
            ):
                lines.append(format_evaluation_progress(event))
        if progress and progress != self._last_progress:
            lines.append(format_training_progress(**progress))
            self._last_progress = dict(progress)
        return lines


class EvaluationController:
    """One shared HOST policy for both existing numerical execution paths."""

    def __init__(
        self,
        *,
        strategy="auto",
        steps=250,
        has_eval_dataset=False,
        on_start=True,
        on_end=True,
        max_batches=None,
        evaluate: Callable | None = None,
        source_epoch_boundaries=None,
    ):
        self.strategy = effective_eval_strategy(
            strategy, has_eval_dataset=has_eval_dataset
        )
        if type(steps) is not int or steps < 1:
            raise ValueError("eval_steps must be positive")
        self.steps, self.on_start, self.on_end, self.max_batches = (
            steps,
            on_start,
            on_end,
            max_batches,
        )
        if source_epoch_boundaries is not None and(not isinstance(source_epoch_boundaries,dict)
                or any(type(step)is not int or step<1 or type(value)is not bool
                       for step,value in source_epoch_boundaries.items())):
            raise ValueError('Source epoch boundaries need actual absolute update clocks and Boolean data proofs')
        self.source_epoch_boundaries=None if source_epoch_boundaries is None else dict(source_epoch_boundaries)
        self.evaluate = evaluate
        self.periodic_enabled = True
        self.history = []
        self.events = []
        self.last_step = None
        self.last_result = None

    @classmethod
    def from_config(cls, config, *, has_eval_dataset, evaluate):
        strategy = getattr(config, "eval_strategy", "auto") if config.do_eval else "no"
        controller = cls(
            strategy=strategy,
            steps=max(1, config.val_steps_freq),
            has_eval_dataset=has_eval_dataset,
            on_start=getattr(config, "eval_on_start", True),
            on_end=getattr(config, "run_final_validation", True),
            max_batches=getattr(config, "max_eval_batches", None),
            evaluate=evaluate,
            source_epoch_boundaries=getattr(config,'_tt_native_source_epoch_boundaries',None),
        )
        # Frozen internal configs use zero to disable only periodic eval.
        controller.periodic_enabled = (
            config.val_steps_freq > 0 or controller.strategy == "epoch"
        )
        return controller

    def _run(self, step, epoch, reason, train_loss=None):
        if self.strategy == "no":
            return None
        if step == self.last_step:
            return self.events[-1]
        if self.evaluate is None:
            raise ValueError("Evaluation callback is missing")
        result = self.evaluate()
        if not isinstance(result, EvaluationResult):
            raise TypeError("Expected a token-weighted EvaluationResult")
        event = {
            "step": step,
            "epoch": epoch,
            "loss": result.loss,
            "eval_loss": result.loss,
            "train_loss": train_loss,
            "reason": reason,
            **{k: v for k, v in asdict(result).items() if k != "loss"},
        }
        self.last_step, self.last_result = step, result
        self.events.append(event)
        if reason in {"steps", "epoch"}:
            self.history.append(event)
        return event

    def start(self, step=0, epoch=0.0):
        return self._run(step, epoch, "start") if self.on_start else None

    def after_step(self, record, state):
        complete = (
            getattr(record, "batches_in_epoch", 0) > 0
            and record.batch_in_epoch >= record.batches_in_epoch
        )
        if self.strategy=='epoch'and self.source_epoch_boundaries is not None:
            if record.step not in self.source_epoch_boundaries:
                raise ValueError('Source evaluation update has no actual prepared epoch-boundary proof')
            complete=self.source_epoch_boundaries[record.step]
        due = self.periodic_enabled and (
            (self.strategy == "steps" and record.step % self.steps == 0)
            or (self.strategy == "epoch" and complete)
        )
        return (
            self._run(
                record.step, epoch_progress(record, state), self.strategy, record.loss
            )
            if due
            else None
        )

    def finish(self, step, epoch, train_loss=None):
        return self._run(step, epoch, "end", train_loss) if self.on_end else None


def require_batch_geometry(report,batch_size,*,split,supports_smaller_batches=False):
    """Validate actual rows against an explicitly selected geometry owner.

    The legacy fixed-B check remains unchanged. A typed bucket engine may
    accept smaller real batches; its per-view numerical and memory admission
    must still run before constructing or executing those actual owners.
    """
    if type(supports_smaller_batches) is not bool or type(batch_size) is not int or batch_size<=0:
        raise ValueError('batch geometry preflight requires explicit positive configuration')
    sizes=report.get('batching',{}).get('batch_sizes',[])
    if any(type(size)is not int or not 0<size<=batch_size for size in sizes):
        raise ValueError(f'{split} has invalid physical batch sizes {sizes} for configured B{batch_size}')
    if not supports_smaller_batches:require_fixed_batch_size(report,batch_size,split=split)
