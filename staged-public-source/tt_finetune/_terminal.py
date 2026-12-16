"""Public training display. Only consumes information already produced by training."""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import textwrap
from time import monotonic

from . import __version__

_current = ContextVar("tt_finetune_display", default=None)
_PALETTE = {
    "heading": "1;38;2;255;171;76", "good": "38;2;69;211;151",
    "muted": "38;2;140;156;180", "line": "38;2;81;99;121",
    "error": "1;38;2;255;108;107",
}
_MODES = {"full_step_resident": "Full Resident", "bounded_resident_regions": "Bounded Resident",
          "original_layerwise": "Layerwise", "native_device_owned": "Resident"}
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def clean(value):
    return _CONTROL.sub(" ", str(value))


def clock(seconds):
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return (f"{hours:02d}:" if hours else "") + f"{minutes:02d}:{secs:02d}"


def rate(value):
    return re.sub(r"e([+-])0+", r"e\1", f"{value:.2e}")


def current():
    return _current.get()


def stage(message):
    if (display := current()) is not None:
        display.stage(message)


@contextmanager
def diagnostic_run(label):
    """Keep optional probes out of the actual optimizer clock."""
    stage(label)
    token = _current.set(None)
    try:
        yield
    finally:
        _current.reset(token)


class Console:
    def __init__(self, stream=None, *, verbose=False):
        self.stream = sys.stderr if stream is None else stream
        self.live = (not verbose and self.stream.isatty()
                     and os.environ.get("TERM") != "dumb")
        self.color = self.live and "NO_COLOR" not in os.environ
        self.unicode = (getattr(self.stream, "encoding", None) or "utf-8").lower().replace("-", "") == "utf8"
        self.last_size = None
        self.height = 0
        self.disabled = False

    def paint(self, text, style):
        return f"\033[{_PALETTE[style]}m{text}\033[0m" if self.color else text

    def size(self):
        try:
            width, height = os.get_terminal_size(self.stream.fileno())
        except (AttributeError, OSError, ValueError):
            width, height = 100, 40
        return (min(100, width - 1) if width > 1 else 80), height or 24

    def write(self, text):
        if self.disabled:
            return
        if not self.unicode:
            text = text.translate(str.maketrans({"✓": "OK", "✗": "x", "·": "|", "—": "-",
                "│": "|", "─": "-", "━": "=", "╭": "+", "╮": "+", "╰": "+", "╯": "+",
                "┬": "+", "┴": "+", "├": "+", "┤": "+", "┼": "+"}))
            text = text.encode("ascii", "replace").decode()
        try:
            self.stream.write(text)
            self.stream.flush()
        except (OSError, ValueError):
            # Losing the display must never interrupt a leased device worker.
            self.disabled = True
            self.live = False

    def frame(self, lines, *, keep=False):
        """Replace only our own live rows, never clear the scrollback."""
        size = self.size()
        if self.height and self.last_size == size:
            self.write(f"\033[{self.height}A" + "\033[J")
        if lines:
            self.write("\n".join(lines) + "\n")
        self.last_size = size
        # Never rewind through wrapped output, especially after a terminal resize.
        fits = all(len(re.sub(r"\033\[[\d;]*m", "", s)) <= size[0] for s in lines)
        self.height = len(lines) if self.live and not keep and fits and len(lines) < size[1] else 0


def _quantity(n, noun):
    return f"{n:,} {noun}" + ("" if n == 1 else "s")


def _dataset_label(trainer):
    """Describe source rows, never infer their count from padded optimizer batches."""
    source = getattr(trainer, "_data_source", trainer.train_dataset)
    original = getattr(trainer, "_original_train_dataset", source)
    count = getattr(source, "count", None)
    label = None
    if isinstance(source, Path):
        label = source.name
        # Only the plain local JSONL handoff is a path. Do not iterate lazy
        # datasets, activate transforms, or scan an arbitrarily large file.
        try:
            if (source.suffix.lower() in {".jsonl", ".ndjson"} and source.is_file()
                    and source.stat().st_size <= 32 * 1024**2):
                with source.open(encoding="utf-8") as stream:
                    count = sum(1 for row in stream if row.strip())
        except (OSError, UnicodeError):
            pass  # The data loader owns input validation and diagnostics.
    elif isinstance(source, (list, tuple)):
        count = len(source)
    else:
        name = getattr(original, "source", original)
        if isinstance(name, (str, Path)):
            label = Path(name).name if isinstance(name, Path) or Path(name).is_absolute() else name
        if type(count) is not int:
            count = getattr(source, "num_rows", None)
    if type(count) is int:
        return _quantity(count, "example") + (f"  ·  {label}" if label else "")
    if getattr(original, "streaming", False) is True:
        return f"{label} (streaming)" if label else "Streaming dataset"
    return label or "Iterable dataset"


def _evaluating(trainer):
    return trainer.eval_dataset is not None and trainer.args.eval_strategy not in {"no", "none"}


def _options(trainer):
    args, model = trainer.args, trainer.model
    adapter = model.adapter_config
    method = {"lora": "LoRA", "ia3": "IA3", "token_rows": "Token rows"}.get(
        adapter.adapter_type, adapter.adapter_type)
    if getattr(adapter, "use_dora", False):
        method = "DoRA"
    if getattr(adapter, "use_rslora", False):
        method = "rsLoRA" if method == "LoRA" else method + " + rsLoRA"
    if getattr(adapter, "lora_plus_lr_ratio", None):
        method += "+"
    b, g = args.per_device_train_batch_size, args.gradient_accumulation_steps
    rank = f"R{adapter.r}  " if hasattr(adapter, "r") else ""
    targets = getattr(adapter, "target_modules", None)
    if isinstance(targets, (list, tuple)):
        targets = ", ".join(targets)
    dataset = [_dataset_label(trainer)]
    if args.max_steps is None:
        dataset.append(_quantity(args.num_train_epochs, "epoch"))
    else:
        dataset.append(_quantity(args.max_steps, "update"))
    optimizer = {"adamw_torch": "AdamW"}.get(args.optim, args.optim)
    evaluation = "Evaluation off"
    if _evaluating(trainer):
        evaluation = ("Evaluation each epoch" if args.eval_strategy == "epoch"
                      else "Evaluation every step" if args.eval_steps == 1
                      else f"Evaluation every {args.eval_steps} steps")
    logging = "Every step" if args.logging_steps == 1 else f"Every {args.logging_steps} steps"
    return {
        "Model": model.name_or_path, "Config": f"{method}  |  {rank}B{b}  S{trainer.max_seq_length}  G{g}",
        "Trainable": None, "Targets": targets, "Dataset": "  |  ".join(dataset),
        "Optimizer": f"{optimizer}  |  LR {rate(args.learning_rate)}  |  Effective batch {b*g}",
        "Logging": f"{logging}  |  {evaluation}",
    }


class TrainingDisplay:
    """One instance per invocation, including resumed or nested invocations."""

    def __init__(self, trainer, *, stream=None):
        self.console = Console(stream, verbose=trainer.args.verbose)
        self.fields = _options(trainer)
        self.show_eval = _evaluating(trainer)
        self.dataset = self.fields["Dataset"]
        self.epoch_schedule = trainer.args.max_steps is None
        self.precision = {"bfloat16": "BF16", "float32": "FP32"}.get(trainer.args.dtype, trainer.args.dtype)
        self.constant_lr = (trainer.args.learning_rate if trainer.args.lr_scheduler_type == "constant"
                            and not (trainer.args.warmup_steps or trainer.args.warmup_ratio) else None)
        self.device = "Blackhole"
        self.mode = None
        self.checkpoint = None
        self.log = None
        self.started = self.since = monotonic()
        self.phase = "Preparing model and dataset"
        self.frequency = trainer.args.logging_steps
        self.timing = None
        self.peak = None
        self.elapsed = 0
        self.coverage = 0
        self.seen = 0
        self.header_pinned = False
        self.completed = []
        self.rows = deque(maxlen=5)
        self.evaluation = None
        self.last_step = 0
        self.last_seconds = deque(maxlen=5)
        self.tokens_per_second = None
        self.metrics_stamp = None
        self.layerwise_job = self.metrics_path = None
        self.initial_step = 0
        self.table_bottom = None
        self.last_tick = -1
        self.display_problem = False

    def header(self):
        c = self.console
        width = c.size()[0]
        lines = [c.paint(f"TT-Finetune {__version__}", "heading"),
                 c.paint(f"{self.device}  ·  {platform.system()}  ·  {self.precision}", "muted"),
                 c.paint("─" * width, "line")]
        for key, value in self.fields.items():
            if value:
                for i, part in enumerate(textwrap.wrap(clean(value), max(12, width - 15))):
                    lines.append(c.paint(f"{'' if i else key:<14}", "muted") + part)
        return lines + [""]

    def start(self):
        if not self.console.live:
            self.console.frame(self.header() + [self.phase + "..."], keep=True)
        else:
            self.tick()

    def tick(self):
        c = self.console
        elapsed = monotonic() - self.since
        if not c.live or self.rows or int(elapsed) == self.last_tick:
            return
        self.last_tick = int(elapsed)
        lines = [] if self.header_pinned else self.header() + self.completed
        status = c.paint("· ", "heading") + self.phase + c.paint(f"  {elapsed:.0f}s", "muted")
        if len(lines) + 1 >= c.size()[1]:
            c.frame(lines, keep=True)
            self.header_pinned = True
            lines = []
        c.frame(lines + [status if len(self.phase) + 12 <= c.size()[0] else self.phase[:c.size()[0]]])

    def stage(self, message):
        if self.rows:
            return
        c = self.console
        elapsed = monotonic() - self.since
        timing = f"{elapsed:.1f}s"
        line = (c.paint("✓ ", "good") + self.phase.ljust(max(0, c.size()[0] - len(timing) - 2))
                + c.paint(timing, "muted"))
        self.completed.append(line)
        self.phase, self.since, self.last_tick = message, monotonic(), -1
        if not c.live:
            c.frame([line, message + "..."], keep=True)
        else:
            if self.header_pinned:
                c.frame([line], keep=True)
            self.tick()

    def on_device(self, lane):
        index = Path(lane["device"]).name
        try:
            board = (Path("/sys/class/tenstorrent") / ("tenstorrent!" + index) / "tt_card_type").read_text().strip()
        except OSError:
            board = ""
        self.device = "Blackhole" + (" " + clean(board).capitalize() if board else "") + f" [{clean(index)}]"

    def selection(self, mode, total, *, lane=None):
        if lane:
            self.on_device(lane)
        self.mode = _MODES.get(mode, clean(mode).replace("_", " "))
        if total and self.epoch_schedule:
            self.fields["Dataset"] = self.dataset + "  |  " + _quantity(total, "update")
        if not self.console.live or self.header_pinned:
            self.console.frame([f"{self.device}  |  {self.mode}  |  " + _quantity(total, "update")], keep=True)

    def _targets(self, paths):
        # Keep module order from the actual binding. Shared layers often
        # report the same leaf hundreds of times.
        modules = dict.fromkeys(clean(name.rsplit(".", 1)[-1]) for name in paths
                                if isinstance(name, str) and name)
        targets = ", ".join(modules)
        if targets and targets != self.fields["Targets"]:
            self.fields["Targets"] = targets
            if not self.console.live or self.header_pinned:
                self.console.frame(["Targets       " + targets], keep=True)

    def binding(self, manifest):
        """Display logical trainable weights, excluding optimizer slots and tile padding."""
        state = manifest.get("state_layout", {})
        if not isinstance(state, dict) or not state.get("path"):
            return
        try:
            layout = json.loads(Path(state["path"]).read_bytes())
            regions = layout.get("regions")
            if not regions or not all("parameter_name" in r and "logical_shape" in r for r in regions):
                return
            sizes = {r["parameter_name"]: math.prod(r["logical_shape"]) for r in regions}
            if len(sizes) != len(regions):
                return
            self.fields["Trainable"] = f"{sum(sizes.values()):,}"
            if all(".lora_" in name for name in sizes):
                self._targets(name.split(".lora_", 1)[0] for name in sizes)
            if not self.console.live or self.header_pinned:
                self.console.frame([f"Trainable     {self.fields['Trainable']} parameters"], keep=True)
        except (OSError, ValueError, TypeError, AttributeError):
            return  # The actual binding verifier owns admission.

    def watch_layerwise(self, job, path, initial):
        self.layerwise_job, self.metrics_path = job, Path(path) / "training_metrics.json"
        self.initial_step = initial
        self.metrics_stamp = self._stamp()

    def _stamp(self):
        try:
            stat = self.metrics_path.stat()
            return stat.st_ino, stat.st_mtime_ns, stat.st_size
        except OSError:
            return None

    def poll(self, job):
        self.tick()
        if job != self.layerwise_job:
            return  # Dry runs, rotary initialization and verification have separate outputs.
        stamp = self._stamp()
        if stamp is None or stamp == self.metrics_stamp:
            return
        try:
            metrics = json.loads(self.metrics_path.read_bytes())
        except (OSError, ValueError):
            return  # A publication may be in progress. Retry on the next supervisor tick.
        self.metrics_stamp = stamp
        if isinstance(metrics, dict) and metrics.get("status") != "failed":
            self.observe(metrics)

    def observe(self, metrics):
        # Optional worker telemetry is never a training or checkpoint authority.
        # A presentation problem must not terminate a leased worker.
        if not isinstance(metrics, dict) or self.display_problem:
            return
        try:
            self._metrics(metrics)
        except (KeyError, AttributeError, TypeError, IndexError, ValueError, OverflowError) as exc:
            self.display_problem = True
            self.console.frame(["Additional progress unavailable. " + clean(exc)], keep=True)

    def _metrics(self, metrics):
        """Use the worker's existing HOST publication, never issue accelerator reads."""
        if isinstance(metrics.get("checkpoint"), str):
            self.checkpoint = metrics["checkpoint"]
        architecture = metrics.get("architecture")
        if isinstance(architecture, dict):
            self._targets(name for key in ("selected_lora_paths", "selected_expert_lora_paths")
                          if isinstance(architecture.get(key), (list, tuple))
                          for name in architecture[key])
        accounting = metrics.get("memory_accounting") or {}
        trained, total = accounting.get("trainable_parameters"), accounting.get("total_parameters")
        if type(trained) is int and type(total) is int and total > 0:
            description = f"{trained:,} / {total:,} ({trained / total:.2%})"
            if description != self.fields["Trainable"]:
                self.fields["Trainable"] = description
                if not self.console.live or self.header_pinned:
                    self.console.frame(["Trainable     " + description], keep=True)
        progress = metrics.get("training_progress") or {}
        events = metrics.get("evaluation_events") or []
        evaluations = {e["step"]: e.get("eval_loss", e.get("loss")) for e in events}
        step = progress.get("step")
        if step and step > max(self.initial_step, self.last_step):
            norms = {e["step"]: e.get("pre_clip_l2_norm")
                     for e in (metrics.get("gradient_clipping") or {}).get("history", ())}
            rates = metrics.get("step_learning_rates") or []
            losses = metrics.get("step_losses") or []
            seconds = metrics.get("step_e2e_seconds") or []
            # Atomic publications can cover multiple logged updates. Only consume
            # histories that line up with this invocation's actual optimizer clock.
            if len(losses) == len(seconds) == step - self.initial_step:
                for previous in range(max(self.last_step, self.initial_step) + 1, step):
                    if previous % self.frequency and previous not in evaluations:
                        continue
                    index = previous - self.initial_step - 1
                    self.update(previous, progress["total_steps"], losses[index], seconds[index],
                                evaluation=evaluations.get(previous), norm=norms.get(previous),
                                lr=rates[index] if len(rates) == len(losses) else None)
            self.update(step, progress["total_steps"], progress.get("train_loss"),
                        progress.get("seconds"), evaluation=evaluations.get(step, progress.get("eval_loss")),
                        norm=norms.get(step),
                        lr=rates[-1] if rates else None, tokens=progress.get("tokens_per_second"))
        for e in events:
            if not self.evaluation or e["step"] >= self.evaluation[0]:
                self.eval(e["step"], evaluations[e["step"]], e.get("seconds"))
        if metrics.get("diagnostic_useful_tokens_per_second") is not None:
            self.tokens_per_second = metrics["diagnostic_useful_tokens_per_second"]
        timings = metrics.get("step_seconds") or metrics.get("step_e2e_seconds")
        if timings and all(type(t) in (int, float) and t > 0 for t in timings):
            self.elapsed = sum(timings)
            self.coverage = self.seen = len(timings)
        placement = (metrics.get("execution") or {}).get("recording_placement") or {}
        dram = placement.get("domains", {}).get("dram", {})
        peak = placement.get("before_close", {}).get("peak_per_bank")
        if peak and dram.get("banks") and dram.get("capacity"):
            factor = dram["banks"] / 2**30
            self.peak = f"Peak DRAM {peak[0]*factor:.2f}/{dram['capacity']*factor:.2f} GiB allocatable"

    def eval(self, step, loss, seconds=None):
        if not self.show_eval or loss is None or (self.evaluation and self.evaluation[:2] == (step, loss)):
            return
        self.evaluation = step, loss, seconds
        inline = False
        for row in self.rows:
            if row[0] == step:
                inline = row[3] == loss
                row[3] = loss
        if self.console.live and self.rows:
            self.render()
        elif not inline:
            # Redirected output cannot edit a row already emitted. Keep late
            # evaluation receipts visible, even between two logging steps.
            if self.table_bottom:
                self.console.frame([self.table_bottom], keep=True)
                self.table_bottom = None
            self.console.frame([self.eval_line()], keep=True)

    def eval_line(self):
        step, loss, seconds = self.evaluation
        suffix = f"  |  {seconds:.1f}s" if seconds is not None else ""
        return f"Last evaluation  ·  Step {step}  |  Eval loss {loss:.4f}" + suffix

    def update(self, step, total, loss, seconds, *, evaluation=None, norm=None, lr=None, tokens=None):
        if step <= self.last_step:
            return
        if not self.rows:
            ready = self.console.paint("Ready", "good") + f"  |  {self.mode or self.device}"
            lines = self.header() + self.completed if self.console.live and not self.header_pinned else []
            lines.extend([ready, "", self.console.paint("Training", "heading")])
            self.console.frame(lines, keep=True)
        self.phase = "Training"
        self.rows.append([step, total, loss, evaluation, norm, self.constant_lr if lr is None else lr, seconds])
        self.seen += step - (self.last_step or self.initial_step)
        self.last_step = step
        if seconds is not None and seconds > 0:
            self.last_seconds.append(seconds)
            self.elapsed += seconds
            self.coverage += 1
        self.tokens_per_second = tokens
        self.render()

    def render(self, *, final=False):
        c = self.console
        width, height = c.size()
        step, total = self.rows[-1][:2]
        columns = ["Step", "Train loss", "Eval loss", "Grad norm", "LR", "s/step"]
        sizes = [max(7, len(f"{total}/{total}")), 10, 9, 9, 8, 6]
        visible = [0, 1, 2, 3, 4, 5] if self.show_eval else [0, 1, 3, 4, 5]
        for drop in [3, 4, 2]:
            if drop in visible and sum(sizes[i] + 3 for i in visible) + 1 > width:
                visible.remove(drop)
        # Give the longer headings proportionately more space.
        room = width - 1 - sum(sizes[i] + 3 for i in visible)
        weight = sum(sizes[i] for i in visible)
        for i in visible:
            extra = max(0, round(room * sizes[i] / weight))
            weight -= sizes[i]
            sizes[i] += extra
            room -= extra

        def rule(chars):
            a, b, d = chars
            return c.paint(a + b.join("─" * (sizes[i]+2) for i in visible) + d, "line")

        def line(cells, title=False):
            bar = c.paint("│", "line")
            parts = []
            for i in visible:
                field = f"{cells[i]:>{sizes[i]}}"
                style = "heading" if title else "good" if i == 2 and cells[i] != "—" else None
                parts.append(" " + (c.paint(field, style) if style else field) + " ")
            return bar + bar.join(parts) + bar

        lines = []
        if width < 40 or room < 0:
            if not final or c.live:
                loss = self.rows[-1][2]
                text = f"{step}/{total}  Loss " + ("—" if loss is None else f"{loss:.4f}")
                compact = [text]
                if self.evaluation:
                    compact.append(f"Eval {self.evaluation[0]}  Loss {self.evaluation[1]:.4f}")
                c.frame(compact, keep=final)
            return
        bottom = rule("╰┴╯")
        if c.live or (not final and self.table_bottom != bottom):
            if not c.live and self.table_bottom:
                lines.append(self.table_bottom)
            lines.extend([rule("╭┬╮"), line(columns, True), rule("├┼┤")])
            if not c.live:
                self.table_bottom = bottom
        count = max(1, min(5, height - 9)) if c.live else 1
        if c.live or not final:
            for s, n, loss, ev, norm, lr, timing in list(self.rows)[-count:]:
                values = [f"{s}/{n}", *("—" if v is None else f"{v:.4f}" for v in (loss, ev, norm)),
                          rate(lr) if lr is not None else "—", f"{timing:.3f}" if timing is not None else "—"]
                lines.append(line(values))
        if c.live or final:
            if c.live or self.table_bottom:
                lines.append(bottom if c.live else self.table_bottom)
                self.table_bottom = None
            pct = f"{step*100//total}%"
            position = f"{step}/{total}"
            length = max(0, width - len(position) - len(pct) - 4)
            filled = step * length // total
            lines.append(c.paint(pct + "  " + "━"*filled, "heading") +
                         c.paint("─"*(length-filled), "line") + "  " + position)
            speed = ([f"{clock(self.elapsed)} elapsed"] if self.coverage == self.seen
                     else [f"{clock(monotonic()-self.started)} total"])
            if self.last_seconds:
                mean = sum(self.last_seconds) / len(self.last_seconds)
                if not final or step == total:
                    speed.append(f"ETA {clock((total-step)*mean)}")
                speed.append(f"{mean:.3f}s/step")
            if self.tokens_per_second is not None:
                speed.append(f"{self.tokens_per_second:,.0f} input tokens/s")
            if speed:
                lines.append(c.paint("  |  ".join(speed), "muted"))
            if self.evaluation:
                lines.append(c.paint(self.eval_line(), "muted"))
        if c.live:
            # Compact the footer on narrow terminals so cursor movement stays local.
            compact = []
            for line in lines:
                plain = re.sub(r"\033\[[\d;]*m", "", line)
                if len(plain) > width and "  |  " in plain:
                    compact.extend(c.paint(chunk, "muted") for chunk in textwrap.wrap(plain, width))
                else:
                    compact.append(line)
            lines = compact
        c.frame(lines, keep=final)

    def finish(self, result, report):
        c = self.console
        if self.rows:
            self.render(final=True)
        else:
            c.frame([], keep=True)
        state = "Training complete"
        if self.rows and self.last_step < self.rows[-1][1]:
            state = "Invocation complete"
        lines = ["", c.paint("✓ " + state, "good") + "  |  " + clock(monotonic()-self.started) + " total"]
        summary = []
        if self.timing is not None:
            summary.append(f"Setup {clock(self.timing)}")
        if self.peak:
            summary.append(self.peak)
        if not c.live and self.tokens_per_second is not None and not self.rows:
            summary.append(f"{self.tokens_per_second:,.0f} input tokens/s")
        if summary:
            lines.append("  |  ".join(summary))
        if report.get("fallback") not in (None, False, "not_reported"):
            lines.append("Fallback  " + clean(report["fallback"]))
        for label, name in (("Adapter", "adapter_dir"), ("Metrics", "metrics_path")):
            path = getattr(result, name, None)
            if path:
                lines.append(f"{label:<10}" + clean(path))
        if self.checkpoint:
            lines.append("Checkpoint  " + clean(self.checkpoint))
        c.frame(lines, keep=True)


@contextmanager
def training_display(trainer):
    display = TrainingDisplay(trainer)
    token = _current.set(display)
    try:
        display.start()
        yield display
    finally:
        _current.reset(token)
