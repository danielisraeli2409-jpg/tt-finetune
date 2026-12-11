"""Build the single-reader specialization of the accepted reflection cloner."""
import json
from pathlib import Path
import subprocess
from qualify_reporting_followup import save, sha

R = Path(__file__).resolve().parent
M = R/'modular-compiled-training-20261028-001'
pin = lambda p: dict(path=str(p), sha256=sha(p))


def main():
    parent_path = M/'query-attention-schedule-tool-2970/BUILD.json'
    parent = json.loads(parent_path.read_text())
    source = R/'rewrite_attention_reader_3002.cpp'
    target = M/'attention-reader-tool-3009'
    assert not target.exists()
    for key in ('source','helper','schema','raw_clone','header'):
        assert pin(parent[key]['path']) == parent[key]
    target.mkdir()
    helper = target/'rewrite_attention_reader'
    command = [str(source) if x == parent['source']['path'] else
               str(helper) if x == parent['helper']['path'] else x for x in parent['command']]
    with (target/'BUILD.log').open('x') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    save(target/'BUILD.json',dict(parent,source=pin(source),helper=pin(helper),
        command=command,parent_build=pin(parent_path),producer=pin(Path(__file__)),
        only_one_exact_reader_string_may_change=True,no_grid_or_CB_field_changes=True))
    print('RAW_PRESERVING_READER_TOOL_BUILT;NOT_NUMERICAL_ACCEPTANCE')


if __name__ == '__main__':
    main()
