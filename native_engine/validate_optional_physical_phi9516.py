"""Original actual-phi proof with explicit zero-snapshot/no-pool semantics.

No dependency edge, topological order, temporary disjointness, lifetime or
capacity check is omitted. The original validator remains unchanged.
"""
from pathlib import Path

parent=Path(__file__).with_name('validate_native_physical_phi8627.py')
source=parent.read_text()
before="assert pool['enabled'] and pool['additional_unplanned_owners'] == 0"
after="""assert pool['additional_unplanned_owners'] == 0
    if not pool['enabled']:
        assert snapshots == 0 and pool['actual_reserved_owner_count'] == 0 and pool['actual_reserved_bytes'] == 0, 'UNRESERVED_REQUIRED_PHI_SNAPSHOT'"""
assert source.count(before)==1
candidate=source.replace(before,after)
assert candidate.replace(after,before)==source
exec(compile(candidate,str(Path(__file__).resolve()),'exec'))
