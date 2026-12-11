"""Price literal module substitutions using observed local allocation traces.

This is a planning model, never a device admission or ownership permission.
Only generations born and retired inside the replaced call receive elision
credit. Every escaping old generation remains charged, earlier than before;
incoming retirements are delayed until after the witnessed replacement trace.
Actual changed-plan allocation, numerics and performance still need a trial.
"""
from collections import defaultdict
from dataclasses import dataclass
from types import SimpleNamespace

from allocation_lifetime_replay_5155 import Timeline


class UnprovedProfile(ValueError):
    pass


def aliases(bindings):
    """Compare actual generations, not addresses reused in different epochs."""
    result = []
    for i, a in enumerate(bindings):
        for j in range(i + 1, len(bindings)):
            b = bindings[j]
            if a is None or b is None:
                continue
            _, ga, aa, sa = a
            _, gb, ab, sb = b
            same_arena_generation = ga != 0 and ga == gb
            external = ga == gb == 0
            if (same_arena_generation or external) and aa < ab + sb and ab < aa + sa:
                result.append((i, j, ab - aa))
    return tuple(None if b is None else b[3] for b in bindings), tuple(result)


@dataclass(frozen=True)
class Profile:
    key: tuple
    start: int
    end: int
    binary: int
    local_generations: frozenset
    local_requests: tuple
    escaping_outputs: tuple
    input_aliases: tuple

    @property
    def signature(self):
        return self.binary, self.local_requests, self.escaping_outputs, self.input_aliases


class ModuleProfiles:
    def __init__(self, timeline, program):
        self.timeline, self.program = timeline, program
        self.slots = {cell: i for i, cell in enumerate(program['cell_labels'])}
        self.groups = defaultdict(list)
        self.starts = {}
        for index, row in enumerate(timeline.rows):
            self.groups[tuple(row[1:4])].append(index)
        for key, indices in self.groups.items():
            assert indices == list(range(indices[0], indices[-1] + 1)), 'NONCONTIGUOUS_CALL_RECEIPTS'
            self.starts[indices[0]] = key

    def event(self, key):
        block, step, event = key
        return self.program['blocks'][self.timeline.blocks[block]][event]

    def binding(self, key, cell):
        return self.timeline.binding.get((*key, self.slots[cell]))

    def profile(self, key):
        t = self.timeline
        event = self.event(key)
        if event['kind'] != 'submit':
            raise UnprovedProfile('PROFILE_REQUIRES_A_LITERAL_SUBMIT')
        indices = self.groups[key]
        start, end = indices[0], indices[-1] + 1
        born = [t.rows[i][6] for i in indices if t.rows[i][0] == 0]
        local = frozenset(g for g in born if t.life[g].end is not None and t.life[g].end < end)
        names, sequence = {}, []
        for i in indices:
            row = t.rows[i]
            kind, g = row[0], row[6]
            if kind < 2 and g in local:
                if kind == 0:
                    names[g] = len(names)
                    sequence.append((0, names[g], row[8], row[10]))
                else:
                    sequence.append((1, names[g], 0, 0))
        assert len(names) == len(local)
        outputs = []
        for g in born:
            if g in local:
                continue
            life = t.life[g]
            ports = []
            for port, cell in enumerate(event['outputs']):
                binding = self.binding(key, cell)
                if binding and binding[1] == g:
                    ports.append((port, binding[2] - life.address, binding[3]))
            if not ports:
                raise UnprovedProfile('ESCAPING_GENERATION_HAS_NO_OUTPUT_PORT')
            outputs.append((life.size, life.alignment, tuple(ports)))
        return Profile(key, start, end, event['binary_id'], local, tuple(sequence),
                       tuple(outputs), aliases([self.binding(key, c) for c in event['inputs']]))

    def prove_replacement(self, old, template, *, proposed_input_bindings, proposed_output_cells):
        """Bind the recorded module's actual ABI and outgoing backing coverage.

        The caller separately seals image/runtime/geometry and literal port
        lowering. A fit here remains a source-bound forecast, not execution.
        """
        if aliases(proposed_input_bindings) != template.input_aliases:
            raise UnprovedProfile('PROPOSED_INPUT_EXTENTS_OR_ALIAS_TOPOLOGY_DIFFER')
        if any(b is None for b in proposed_input_bindings):
            raise UnprovedProfile('UNOBSERVED_INPUT_BACKING')
        old_births = {self.timeline.rows[i][6] for i in self.groups[old.key]
                      if self.timeline.rows[i][0] == 0}
        covered = set()
        for size, alignment, ports in template.escaping_outputs:
            bindings = [self.binding(old.key, proposed_output_cells[port]) for port, off, extent in ports]
            if not bindings or any(b is None for b in bindings):
                raise UnprovedProfile('UNOBSERVED_REPLACEMENT_OUTPUT')
            generations = {b[1] for b in bindings}
            if len(generations) != 1 or 0 in generations:
                raise UnprovedProfile('REPLACEMENT_OUTPUT_BACKING_NOT_ONE_KNOWN_GENERATION')
            g, = generations
            if g in covered:
                raise UnprovedProfile('DISTINCT_REPLACEMENT_ESCAPES_CANNOT_SHARE_ONE_OLD_BACKING')
            covered.add(g)
            if g not in old_births or g in old.local_generations:
                raise UnprovedProfile('REPLACEMENT_ESCAPE_NOT_COVERED_BY_OLD_ESCAPING_ALLOCATION')
            life = self.timeline.life[g]
            if life.size < size or life.alignment < alignment:
                raise UnprovedProfile('REPLACEMENT_OUTPUT_NEEDS_LARGER_STORAGE_OR_ALIGNMENT')
            for binding, (port, offset, extent) in zip(bindings, ports, strict=True):
                if binding[2] - life.address != offset or binding[3] != extent:
                    raise UnprovedProfile('REPLACEMENT_OUTPUT_VIEW_DIFFERS')
        return dict(observed_template_binary=template.binary,
                    input_alias_topology_and_extents_equal=True,
                    all_replacement_escaping_generations_covered_by_retained_old_backings=True,
                    original_local_generations_elided=len(old.local_generations),
                    replacement_local_allocations=sum(row[0] == 0 for row in template.local_requests),
                    source_runtime_and_literal_module_identity_must_be_sealed_separately=True,
                    actual_candidate_capture_still_required=True)

    def replay(self, replacements, holds):
        """Replay observed segments with conservative call-boundary overlap.

        Mapping is old call key -> (old profile, witnessed replacement profile).
        All nonlocal old births are moved before replacement temporaries. Old
        incoming frees are delayed until afterward. No unrecorded alias credit.
        """
        t = self.timeline
        rows, cut = [], {}
        next_generation = max(t.life, default=0) + 1
        replaced = {old.start: (old, template) for old, template in replacements.values()}
        if len(replaced) != len(replacements):
            raise UnprovedProfile('OVERLAPPING_REPLACEMENT_CALLS')
        for key, (old, template) in replacements.items():
            if key != old.key or old != self.profile(key) or template != self.profile(template.key):
                raise UnprovedProfile('REPLACEMENT_MUST_USE_ACTUAL_CALL_PROFILES_FROM_THIS_TIMELINE')
        index = 0
        while index < len(t.rows):
            cut[index] = len(rows)
            pair = replaced.get(index)
            if pair is None:
                row = t.rows[index]
                if row[0] < 2:
                    rows.append(row)
                index += 1
                continue
            old, template = pair
            if any(t.life[g].end is not None and holds.get(g, 0) > t.life[g].end
                   for g in old.local_generations):
                raise UnprovedProfile('CANNOT_ELIDE_A_NEWLY_RETAINED_GENERATION')
            observed = t.rows[old.start:old.end]
            # Preserve escaping original output allocations, even those which
            # might really become aliases of retained forward inputs.
            rows.extend(row for row in observed if row[0] == 0 and row[6] not in old.local_generations)
            new_names = {}
            for kind, name, size, alignment in template.local_requests:
                if kind == 0:
                    new_names[name] = next_generation
                    next_generation += 1
                raw = [0] * 13
                raw[0], raw[6], raw[8], raw[10] = kind, new_names[name], size, alignment
                # The original-address comparison is intentionally false for
                # new requests; only the simulated fit and peak are forecasts.
                rows.append(raw)
            rows.extend(row for row in observed if row[0] == 1 and row[6] not in old.local_generations)
            for old_index in range(old.start + 1, old.end + 1):
                cut[old_index] = len(rows)
            index = old.end
        cut[len(t.rows)] = len(rows)
        ends = {g: cut[end] for g, end in holds.items()
                if t.life[g].end is not None and t.life[g].end < end}
        proxy = SimpleNamespace(rows=rows, segments=t.segments, banks=t.banks)
        result = Timeline.replay(proxy, ends)
        result.update(scope='SOURCE_BOUND_OBSERVED_MODULE_LOCAL_TRACE_SUBSTITUTION;CONSERVATIVE_OLD_ESCAPES_AND_FREE_DELAY;ACTUAL_CAPTURE_REQUIRED',
                      changed_module_calls=len(replacements),
                      retained_generation_extensions=len(ends),
                      simulated_allocate_and_retire_requests=len(rows),
                      original_receipts=len(t.rows),
                      actual_fit_numerical_or_performance_acceptance=False)
        return result
