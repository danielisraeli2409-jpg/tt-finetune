"""One passive six-field norm record, dependent on an actually reviewed parent.

No general dataclass exemption, independent numerical rule, source rewrite,
physical alias claim, or permission for an unqualified norm implementation.
"""
import ast
import hashlib
import inspect

STATE=('tt_finetune.runtime.dense_state','DenseNormState')
PARENT=('tt_finetune.runtime.dense_compiled_affine_norm','DenseCompiledAffineNorm')
SOURCE='runtime/dense_state.py'
SCHEMA_SOURCE="""@dataclass(frozen=True)
class DenseNormState:
    path: str
    kind: str
    weight: torch.Tensor | None
    bias: torch.Tensor | None
    epsilon: float
    native_caller: object | None = None
"""


def passive_state_source(source):
    """The exact reviewed field schema has no method or executable property."""
    tree=ast.parse(source)
    expected=ast.parse(SCHEMA_SOURCE)
    return ast.dump(tree,include_attributes=False)==ast.dump(expected,include_attributes=False)


def dependent_compiled_norm_state(owner,document,rules,*,current_source_files,verify_parent):
    if(owner.get('module'),owner.get('qualname'))!=STATE:return None
    from .native_owner_families import fail,identity
    def need(value,message):
        if not value:fail('NATIVE_OWNER_CAPABILITY_PENDING',message)
    from .dense_state import DenseNormState
    source=inspect.getsource(DenseNormState)
    need(passive_state_source(source),'DenseNormState is no longer the exact frozen passive six-field record')
    class_sha=hashlib.sha256(source.encode()).hexdigest()
    row=dict(module=STATE[0],qualname=STATE[1],source=SOURCE,
        source_sha256=current_source_files.get(SOURCE),class_source_sha256=class_sha)
    need(row['source_sha256']is not None and all(owner.get(k)==v for k,v in row.items())
        and owner.get('implementation_mro')==[row]and owner.get('selector')=={},
        'Actual passive norm record source/class/MRO/empty-selector binding changed')
    need(set(owner)==set(row)|{'implementation_mro','role','selector'},
        'Passive norm record carries unreviewed numerical/runtime semantics')
    role=owner.get('role')
    need(isinstance(role,str)and role.startswith('input_output.')and role.endswith('.norm'),
        'Passive norm record has no actual direct compiled-norm child ancestry')
    parent_role=role[:-len('.norm')]
    # The source observer obtains this precise child through getattr(parent,
    # 'norm'), not a shape-based or arbitrary object-state traversal. Cached
    # wrappers may share this role; ALL must independently pass, and expose
    # the same source record metadata. No physical identity is inferred.
    parents=[p for p in document['owners']if p.get('role')==parent_role]
    need(parents and all((p.get('module'),p.get('qualname'))==PARENT for p in parents),
        'Passive norm record has no unique semantic compiled-affine parent type')
    from .native_compiled_affine_child_family import compiled_affine_norm_relation
    typed=[compiled_affine_norm_relation(p)for p in parents]
    sources=[p['actual_compiled_affine_norm']['source_norm']for p in parents]
    need(all(identity(v)==identity(sources[0])for v in sources),
        'Ambiguous passive norm record under different actual source norm metadata')
    parent_document=dict(schema='ACTUAL_SOURCE_PYTHON_NUMERICAL_IMPLEMENTATIONS_V1',owners=parents)
    reviewed=verify_parent(parent_document,rules,current_source_files=current_source_files)
    need(len(reviewed['owners'])==len(parents)and all(v.get('matched_owner_families')for v in reviewed['owners']),
        'Passive norm record parent lacks independent reviewed numerical-family acceptance')
    return dict(actual_owner=owner,matched_owner_families=[],
        passive_data_only_NOT_an_independent_numerical_owner=True,
        dependent_parent_relation=dict(schema='PASSIVE_FROZEN_NORM_RECORD_OF_REVIEWED_COMPILED_AFFINE_PARENT_V1',
            direct_source_attribute='norm',parent_role=parent_role,
            parent_descriptor_identities=[identity(p)for p in parents],
            parent_numerical_families=sorted({f for v in reviewed['owners']for f in v['matched_owner_families']}),
            source_norm=sources[0],actual_parent_typed_relations=typed,
            six_frozen_fields=['path','kind','weight','bias','epsilon','native_caller'],
            new_numerical_or_physical_alias_or_memory_ownership_authority=False))
