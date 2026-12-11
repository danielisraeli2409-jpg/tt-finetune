"""Evaluate original10639's literal shared-consumer ABI precondition."""
import ast
import hashlib
import json
from pathlib import Path
from .original_optimizer_loader import original_namespace


def compatible_consumer_pairs(pairs, modules, original_path):
    path=Path(original_path).resolve(strict=True)
    source=path.read_bytes();checksum=hashlib.sha256(source).hexdigest()
    original=original_namespace(path)
    main=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)and n.name=='main')
    # Reuse the original statement unchanged, including its surviving-frontier
    # and deleted-definition assertions. Evaluate each actual consumer call in
    # isolation, then require one identical ABI for every use of its binary.
    loops=[n for n in main.body if isinstance(n,ast.For)
           and ast.unparse(n.target)=='((block, index), rows)'
           and ast.unparse(n.iter)=='grouped.items()']
    if len(loops)!=1:raise ValueError('Original shared-reuse selection loop changed')
    code=compile(ast.Module(body=loops,type_ignores=[]),str(path),'exec')
    docs={m['image']['binary_id']:json.loads(Path(m['metadata']['path']).read_text())for m in modules}
    grouped={}
    for pair in pairs:grouped.setdefault((pair['block'],pair['consumer_event']),[]).append(pair)
    signatures={}
    for key,rows in grouped.items():
        scope=dict(original,docs=docs,grouped={key:rows},producer_exports={},
                   consumer_specs={},selections=[])
        exec(code,scope)
        for bid,value in scope['consumer_specs'].items():
            signatures.setdefault(bid,set()).add(json.dumps(value,sort_keys=True,separators=(',',':')))
    conflicts={bid for bid,values in signatures.items()if len(values)!=1}
    selected=[row for row in pairs if row['consumer_binary']not in conflicts]
    if hashlib.sha256(path.read_bytes()).hexdigest()!=checksum:
        raise ValueError('Original shared-reuse selection source changed')
    return selected,dict(original_source=dict(path=str(path),sha256=checksum),
        original_selection_loop_executed_without_rewrite=True,
        required_precondition='ONE_IDENTICAL_EXTRA_INPUT_AND_DROP_OP_ABI_PER_CONSUMER_BINARY',
        conflicting_consumer_binary_ids=sorted(conflicts),
        consumer_ABI_variant_counts={str(k):len(v)for k,v in signatures.items()},
        excluded_pairs=len(pairs)-len(selected),selected_pairs=len(selected),
        actual_linker_effect_writer_and_negative_guards_still_required=True)
