"""Connect NEXT's CPU data owner to the existing Native input ABI.

The data contract describes an already prepared program; it is not hardware or
numerical admission. In particular, a data capability flag cannot qualify an
attention implementation. Unsupported positions, masks, tails and accumulation
are rejected instead of being removed from a batch.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

from ..text_data.core import DataContractError, EngineIntegrationError, identity
from ..text_data.planning import segment_isolation_required
from ..text_data.tokenization import padding_token_id
from .native_input_provider import SequentialHostInputProvider, prepare_host_frame
from .native_update_contract import NativeUpdateContracts, microbatch_role


_BATCH_ROLES = frozenset({
    "input_ids", "labels", "attention_mask", "position_ids", "segment_ids",
})
_MASK_CONTRACTS = frozenset({"all_tokens", "right_padding_causal", "explicit"})
_DERIVED_ROLES=frozenset({'attention_context'})


def physical_native_batch(batch, *, pad_id, logical_ceiling):
    """Add only ignored physical tile padding; preserve every requested token.

    PreparedData owns semantic truncation/packing. Native owns the final tile
    envelope, including when the public collator uses a non-tile multiple.
    This function never joins examples or changes existing data/position bytes.
    """
    from dataclasses import replace
    rows = batch.input_ids
    if (type(logical_ceiling) is not int or logical_ceiling < 2 or not rows
            or not rows[0] or any(len(row) != len(rows[0]) for row in rows)):
        raise EngineIntegrationError('Native physical geometry needs consistent actual rows')
    length = len(rows[0])
    for field in _BATCH_ROLES:
        values = getattr(batch, field)
        if len(values) != len(rows) or any(len(row) != length for row in values):
            raise EngineIntegrationError('Native physical fields disagree before tile preparation')
    if length > logical_ceiling and any(
            live or label != -100
            for masks, labels in zip(batch.attention_mask, batch.labels, strict=True)
            for live, label in zip(masks[logical_ceiling:], labels[logical_ceiling:], strict=True)):
        raise EngineIntegrationError('Physical padding cannot extend supervised logical context')
    target = (length + 31) // 32 * 32
    if target == length:
        return batch
    if type(pad_id) is not int or pad_id < 0:
        raise EngineIntegrationError('Native tile padding requires an existing tokenizer PAD or EOS token ID')
    padding = dict(input_ids=pad_id, labels=-100, attention_mask=0, position_ids=0, segment_ids=0)
    return replace(batch, **{name: [list(row) + [value] * (target - length)
                                   for row in getattr(batch, name)]
                             for name, value in padding.items()})


def native_geometry_envelope(plan, *, rank):
    """Configured capacity, distinct from the literal per-frame execution ABI."""
    from .physical_geometry import physical_sequence_envelope

    physical = physical_sequence_envelope(plan.max_seq_length, plan.config.pad_to_multiple_of)
    return dict(R=rank, B=plan.batch_size, S=physical)


def observed_fixed_padded_sequence(plan, requirements, cadence):
    """Use a fixed tile envelope proved for the prepared invocation."""
    if requirements != ("physical_geometry_variants_v1",) or cadence is None:
        return None
    sequence = native_geometry_envelope(plan, rank=None)["S"]
    shapes = cadence["shapes"]
    expected = [plan.batch_size, sequence]
    # The input planner enumerates all frames of a finite invocation. Its
    # prefix needs no recurrence inference when every frame has this ABI.
    if (sequence > plan.max_seq_length and cadence["scope"] in {"finite_prefix", "observed_period"}
            and shapes and all(shape == expected for shape in shapes)):
        return sequence
    return None


@dataclass(frozen=True)
class NativeDataContract:
    """Immutable typed ports and explicit semantics of one prepared program."""

    ports: tuple
    batch_size: int
    sequence_length: int
    attention_mask: str
    capabilities: frozenset[str] = frozenset()
    input_value_ranges: tuple = ()

    @classmethod
    def from_program(cls, program, *, attention_mask, capabilities=()):
        if 'input_window_variants'in program:
            from .native_update_contract import NativeUpdateContracts
            return NativeUpdateContracts.from_program(program,attention_mask=attention_mask,capabilities=capabilities)
        if 'geometry_variants'in program:
            return NativeGeometryContracts.from_program(program,attention_mask=attention_mask,capabilities=capabilities)
        if attention_mask not in _MASK_CONTRACTS:
            raise EngineIntegrationError("Native attention-mask contract is required")
        geometry = program["geometry"]
        batch, sequence = geometry["B"], geometry["S"]
        if (type(batch) is not int or type(sequence) is not int
                or batch < 1 or sequence < 2):
            raise EngineIntegrationError("Invalid prepared Native geometry")
        ports, names, ranges = [], set(), []
        for item in program["ports"]:
            name = item["role"]
            shape, stride = tuple(item["shape"]), tuple(item["stride"])
            if (not isinstance(name, str) or not name.isascii() or "\0" in name
                    or not 0 < len(name) < 64 or name in names
                    or len(shape) != len(stride) or len(shape) > 8
                    or any(type(n) is not int or not 0 < n < 2**32 for n in shape)):
                raise EngineIntegrationError("Invalid prepared Native input ports")
            expected_stride, running = [], 1
            for size in reversed(shape):
                expected_stride.insert(0, running)
                running *= size
            code, width = item["data_type_enum"], item["itemsize"]
            if (stride != tuple(expected_stride)
                    or (code, width) not in {(0, 4), (2, 2), (12, 4), (14, 8)}
                    or item["bytes"] != running * width):
                raise EngineIntegrationError("Native input precision/layout differs")
            if name in _BATCH_ROLES and (
                shape != (batch, sequence) or code not in (12, 14)
            ):
                raise EngineIntegrationError("Native batch port is not exact integer B/S")
            if name=='attention_context' and (
                shape!=(batch*sequence,32) or code!=0 or width!=4
                or 'compact_attention_context_v1'not in capabilities):
                raise EngineIntegrationError('Compact attention needs its sequence-linear typed input capability')
            if "value_range" in item:
                bounds = item["value_range"]
                if (name not in {"input_ids", "labels"} or not isinstance(bounds, (tuple, list))
                        or len(bounds) != 2 or any(type(value) is not int for value in bounds)
                        or not (-2**31 <= bounds[0] <= bounds[1] < 2**31)
                        or bounds[0] != (-100 if name == "labels" else 0)):
                    raise EngineIntegrationError("Invalid Native vocabulary or integer narrowing bound")
                ranges.append((name, *bounds))
            names.add(name)
            ports.append((name, code, width, shape, stride, item["bytes"]))
        if not {"input_ids", "labels", "attention_mask"} <= names:
            raise EngineIntegrationError("Native program needs IDs, labels and mask")
        if attention_mask == "explicit" and "attention_mask_v1" not in capabilities:
            raise EngineIntegrationError("Explicit attention masks need their engine capability")
        return cls(tuple(ports), batch, sequence, attention_mask, frozenset(capabilities), tuple(ranges))

    @property
    def fingerprint(self):
        contract = {
            "ports": self.ports, "B": self.batch_size, "S": self.sequence_length,
            "attention_mask": self.attention_mask,
            "capabilities": sorted(self.capabilities),
        }
        if self.input_value_ranges:
            contract["input_value_ranges"] = self.input_value_ranges
        return identity(contract)

    def validate_batch(self, batch):
        names = {port[0] for port in self.ports}
        segments_represented=('segment_ids'in names or 'attention_context'in names)
        if segment_isolation_required(batch) and not (
            segments_represented
            and "block_causal_segments_v1" in self.capabilities
        ):
            raise EngineIntegrationError("Native packed segments need a block-causal owner")
        for field in _BATCH_ROLES:
            rows = getattr(batch, field)
            if len(rows) != self.batch_size or any(
                len(row) != self.sequence_length for row in rows
            ):
                raise EngineIntegrationError("Actual physical B/S differs from Native program")
            if any(type(value) is not int for row in rows for value in row):
                raise EngineIntegrationError("Native batch fields must be exact integers")
        for field, minimum, maximum in self.input_value_ranges:
            if any(value < minimum or value > maximum or (-100 < value < 0)
                   for row in getattr(batch, field) for value in row):
                raise EngineIntegrationError(f"Native {field} exceeds the compiled vocabulary or integer range")
        for mask, positions, segments, labels in zip(
            batch.attention_mask, batch.position_ids, batch.segment_ids, batch.labels,
            strict=True,
        ):
            if any(value not in (0, 1) for value in mask):
                raise EngineIntegrationError("Native attention mask must be Boolean integers")
            if any(not live and label != -100 for live, label in zip(mask, labels, strict=True)):
                raise EngineIntegrationError("Masked padding must not contribute to loss")
            if self.attention_mask == "all_tokens" and not all(mask):
                raise EngineIntegrationError("Prepared Native program has no padding-mask owner")
            if self.attention_mask == "right_padding_causal" and mask != sorted(mask, reverse=True):
                raise EngineIntegrationError("Native causal owner requires right padding")
            if "position_ids" not in names and any(
                live and position != index
                for index, (live, position) in enumerate(zip(mask, positions, strict=True))
            ):
                raise EngineIntegrationError("Native program cannot consume custom positions")
            if (batch.boundary != "continuous" and not segments_represented and len({
                segment for live, segment in zip(mask, segments, strict=True) if live
            }) > 1):
                raise EngineIntegrationError("Native program cannot discard segment boundaries")


@dataclass(frozen=True)
class NativeGeometryContracts:
    """Strict ABI variants, not permission to execute an unqualified schedule."""
    batch_size:int
    sequence_length:int
    contracts:tuple

    @classmethod
    def from_program(cls,program,*,attention_mask,capabilities=()):
        envelope=program['geometry'];variants=program['geometry_variants']
        if not isinstance(variants,list)or not variants:
            raise EngineIntegrationError('Native geometry variants must be explicit and nonempty')
        contracts=[];keys=set();roles=None
        for row in variants:
            if set(row)!={'geometry','ports'}:
                raise EngineIntegrationError('Native variant needs its exact geometry and typed ports')
            geometry=row['geometry'];key=(geometry.get('B'),geometry.get('S'))
            if (key in keys or geometry.get('R')!=envelope.get('R')
                    or type(key[0])is not int or type(key[1])is not int
                    or not 0<key[0]<=envelope['B']or not 0<key[1]<=envelope['S']):
                raise EngineIntegrationError('Native geometry variant is duplicate or outside its actual envelope')
            contract=NativeDataContract.from_program(row,attention_mask=attention_mask,capabilities=capabilities)
            names=tuple(port[0]for port in contract.ports)
            if roles is not None and names!=roles:
                raise EngineIntegrationError('Native variants must preserve explicit input role order')
            keys.add(key);roles=names;contracts.append(contract)
        return cls(envelope['B'],envelope['S'],tuple(contracts))

    @property
    def attention_mask(self):
        return self.contracts[0].attention_mask

    @property
    def capabilities(self):
        return self.contracts[0].capabilities

    @property
    def fingerprint(self):
        return identity(dict(contract='EXACT_NATIVE_GEOMETRY_ABI_VARIANTS_V2_CANONICAL_ROSTER',
            batch_envelope=self.batch_size,sequence_envelope=self.sequence_length,
            variants=sorted(item.fingerprint for item in self.contracts)))

    def for_geometry(self,batch,sequence):
        found=[item for item in self.contracts if(item.batch_size,item.sequence_length)==(batch,sequence)]
        if len(found)!=1:
            raise EngineIntegrationError('Actual Native B/S has no compiled geometry variant')
        return found[0]

    def for_batch(self,batch):
        rows=batch.input_ids
        if not rows or any(len(row)!=len(rows[0])for row in rows):
            raise EngineIntegrationError('Actual Native batch has inconsistent physical rows')
        return self.for_geometry(len(rows),len(rows[0]))


class PreparedNativeInputs:
    """One bounded invocation with a separate committed data checkpoint.

    Native preparation may request every input before any device update. Its
    private cursor is speculative until the worker observes successful terminal
    completion of the whole invocation. A failed invocation never publishes its
    advanced cursor. This does not implement partial-step recovery or streaming.
    """

    def __init__(self, plan, contract, *, steps, auxiliary_inputs=None, epoch=0, state=None):
        if not isinstance(contract,(NativeDataContract,NativeGeometryContracts,NativeUpdateContracts)):
            raise TypeError("Native data needs its prepared program contract")
        if isinstance(contract,NativeUpdateContracts):
            if plan.accumulation != contract.accumulation:
                raise EngineIntegrationError('CPU and Native optimizer-window accumulation differ')
        elif plan.accumulation != 1:
            raise EngineIntegrationError("Native prepared-input accumulation is not integrated")
        if plan.batch_size != contract.batch_size:
            raise EngineIntegrationError("CPU and Native physical batch sizes differ")
        if not plan.dataset.replayable:
            raise EngineIntegrationError("Native exact data resume requires a replayable source")
        if type(epoch) is not int or epoch < 0:
            raise DataContractError("Invalid Native input epoch")
        self.plan, self.contract = plan, contract
        self.auxiliary_inputs = auxiliary_inputs
        self.plan_fingerprint = plan.fingerprint
        self.contract_fingerprint = contract.fingerprint
        self._initial_update_clock = self._initial_micro_clock = 0
        if state is not None:
            if (state.get("schema") != "tt-native-prepared-data-v1"
                    or state.get("data_plan") != self.plan_fingerprint
                    or state.get("input_contract") != self.contract_fingerprint):
                raise DataContractError("Native data checkpoint identity changed")
            self._committed = deepcopy(state["cursor"])
            self._initial_update_clock=state.get('completed_optimizer_updates',
                self._committed.get('optimizer_step',0) if not isinstance(contract,NativeUpdateContracts) else None)
            self._initial_micro_clock=state.get('completed_microbatches',
                self._initial_update_clock if not isinstance(contract,NativeUpdateContracts) else None)
            if (type(self._initial_update_clock)is not int or self._initial_update_clock<0
                    or type(self._initial_micro_clock)is not int
                    or self._initial_micro_clock<self._initial_update_clock):
                raise DataContractError('Native checkpoint needs its actual update/microbatch clocks')
            epoch = self._committed["epoch"]
        else:
            self._committed = None
        self.cursor = plan.batches(epoch=epoch, state=self._committed)
        if self._committed is None:
            self._committed = self.cursor.state_dict()
        self._closed, self._completed = False, False
        self._prepared_updates = self._prepared_microbatches = 0
        self._token_counts = dict(useful_tokens=0, physical_tokens=0, supervised_targets=0)
        try:
            self.provider = SequentialHostInputProvider(self._prepare, steps=steps)
        except BaseException:
            self.cursor.close()
            raise

    def _ports_for_batch(self, batch, active,*,optimizer_update=None,microbatch_index=0):
        import torch
        active.validate_batch(batch)
        if self.auxiliary_inputs is None:auxiliary={}
        elif hasattr(self.auxiliary_inputs, 'for_microbatch'):
            # Count actual prepared frames. A short epoch tail advances by
            # its observed length, never by the configured maximum window.
            auxiliary = dict(self.auxiliary_inputs.for_microbatch(batch, active,
                optimizer_update=optimizer_update, microbatch_index=microbatch_index,
                completed_microbatches=self._initial_micro_clock + self._prepared_microbatches))
        elif hasattr(self.auxiliary_inputs,'for_update'):
            auxiliary=dict(self.auxiliary_inputs.for_update(batch,active,
                optimizer_update=optimizer_update,microbatch_index=microbatch_index))
        else:auxiliary=dict(self.auxiliary_inputs.for_contract(batch,active)
            if hasattr(self.auxiliary_inputs,'for_contract')else self.auxiliary_inputs(batch))
        names = {port[0] for port in active.ports}
        if set(auxiliary) != names - _BATCH_ROLES - _DERIVED_ROLES:
            raise EngineIntegrationError("Native auxiliary inputs must match all declared ports")
        dtypes = {0: torch.float32, 2: torch.bfloat16, 12: torch.int32, 14: torch.int64}
        inputs = []
        for name, code, width, shape, stride, size in active.ports:
            if name in _BATCH_ROLES:
                rows = getattr(batch, name)
                bound = 2**(width * 8 - 1)
                if any(not -bound <= value < bound for row in rows for value in row):
                    raise EngineIntegrationError("Native integer input overflows its source precision")
                value = torch.tensor(rows, dtype=dtypes[code])
            elif name=='attention_context':
                from .native_batch_context import compact_attention_context
                value=compact_attention_context(batch)
            else:
                value = auxiliary[name]
            if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape
                    or tuple(value.stride()) != stride or value.dtype != dtypes[code]
                    or value.numel() * value.element_size() != size):
                raise EngineIntegrationError("Actual Native port differs from its prepared ABI")
            inputs.append((name, value))
        self._token_counts["physical_tokens"] += sum(len(row) for row in batch.input_ids)
        self._token_counts["useful_tokens"] += sum(sum(row) for row in batch.attention_mask)
        self._token_counts["supervised_targets"] += sum(
            sum(value != -100 for value in row[1:]) for row in batch.labels
        )
        self._prepared_microbatches += 1
        return inputs

    def _physical_batch(self, batch, contracts):
        actual=(len(batch.input_ids),len(batch.input_ids[0]))
        if actual[1]>self.plan.max_seq_length or not any(
                (item.batch_size,item.sequence_length)==actual for item in contracts):
            return physical_native_batch(batch,pad_id=padding_token_id(self.plan.tokenizer),
                logical_ceiling=self.plan.max_seq_length)
        return batch

    def _prepare(self, step):
        from ..text_data.tokenization import tokenizer_identity
        if (self._closed or self._completed or self.plan.fingerprint != self.plan_fingerprint
                or tokenizer_identity(self.plan.tokenizer) != self.plan._tokenizer_identity):
            raise DataContractError("Native data invocation is closed or its identity changed")
        if isinstance(self.contract,NativeUpdateContracts):
            from itertools import islice
            batches=tuple(islice(self.cursor,self.plan.accumulation))
            if not batches:
                epoch=self.cursor.epoch+1;self.cursor.close()
                self.cursor=self.plan.batches(epoch=epoch)
                batches=tuple(islice(self.cursor,self.plan.accumulation))
            if not batches:
                raise EngineIntegrationError('Native training source has no complete batch')
            micros=tuple(micro for window in self.contract.contracts for micro in window.microbatches)
            batches=tuple(self._physical_batch(batch,micros)for batch in batches)
            active=self.contract.for_window(batches)
            inputs=[]
            for index,(batch,micro)in enumerate(zip(batches,active.microbatches,strict=True)):
                inputs.extend((microbatch_role(index,name),value)
                    for name,value in self._ports_for_batch(batch,micro,
                        optimizer_update=self._initial_update_clock+step-1,microbatch_index=index))
        else:
            try:
                batch = next(self.cursor)
            except StopIteration:
                epoch = self.cursor.epoch + 1
                self.cursor.close()
                self.cursor = self.plan.batches(epoch=epoch)
                try:
                    batch = next(self.cursor)
                except StopIteration as error:
                    raise EngineIntegrationError("Native training source has no complete batch") from error
            contracts=(self.contract.contracts if isinstance(self.contract,NativeGeometryContracts)else(self.contract,))
            batch=self._physical_batch(batch,contracts)
            active=(self.contract.for_batch(batch)if isinstance(self.contract,NativeGeometryContracts)else self.contract)
            inputs=self._ports_for_batch(batch,active,optimizer_update=self._initial_update_clock+step-1,microbatch_index=0)
        frame=prepare_host_frame(step,inputs)
        self._prepared_updates+=1
        return frame

    def speculative_state_dict(self):
        """Preparation metadata only; never a published completion checkpoint."""
        value=self.state_dict();value['cursor']=deepcopy(self.cursor.state_dict())
        value.update(completed_optimizer_updates=self._initial_update_clock+self._prepared_updates,
                completed_microbatches=self._initial_micro_clock+self._prepared_microbatches)
        return value

    def commit_completed_run(self, report):
        """Called only after the worker's actual successful runtime return."""
        if self._closed or self._completed:
            raise DataContractError("Native data invocation cannot be committed twice")
        self.provider.require_all_inputs_prepared()
        count = report.get("model_training_steps", report.get("completed_steps"))
        if (report.get("device_closed") is not True or type(count) is not int
                or count != self.provider.steps
                or report.get("device_close_failure_owners_quarantined", False)):
            raise DataContractError("Native data commit requires actual completed updates")
        if "model_training_steps" in report and report.get("device_epoch_counter_after_execution") != count:
            raise DataContractError("Native device completion counter differs from prepared inputs")
        self._committed = self.cursor.state_dict()
        self._completed = True

    def state_dict(self):
        value = {
            "schema": "tt-native-prepared-data-v1", "data_plan": self.plan_fingerprint,
            "input_contract": self.contract_fingerprint, "cursor": deepcopy(self._committed),
        }
        value.update(completed_optimizer_updates=self._initial_update_clock+(self._prepared_updates if self._completed else 0),
                completed_microbatches=self._initial_micro_clock+(self._prepared_microbatches if self._completed else 0))
        return value

    def completed_token_counts(self):
        if not self._completed:
            raise DataContractError("Prepared token counts are not completed training progress")
        return dict(self._token_counts)

    def close(self):
        if not self._closed:
            self.cursor.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
