"""Original preparation-driver body, extracted without changing its commands.

Origin: prepare_native_command_bundle8789.py::main, after argument parsing.
Only CLI arguments and the source-root location become explicit parameters.
No compiler, scheduler, numerical or runtime implementation is copied here.
"""
import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

from .host import guard


def read(path):
    return json.loads(Path(path).read_text())


def pin(path):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def prepare_native_program(*, commands, run, binding, output, source_root):
    args = SimpleNamespace(commands=Path(commands), run=Path(run),
                           binding=Path(binding), output=Path(output))
    root = source_root
    guard()
    available = next(int(row.split()[1]) / 1024**2
        for row in Path('/proc/meminfo').read_text().splitlines()
        if row.startswith('MemAvailable:'))
    assert available >= 14, 'HOST_RESOURCE_LIMIT;4GiB_PREPARATION_AND10GiB_HEADROOM'
    source_pin = pin(args.run)
    source = read(args.run)
    capture = Path(source['candidate_capture']['path']).parent
    assert pin(capture / 'RESULT.json') == source['candidate_capture']
    args.output.mkdir()
    manifest = read(args.commands)
    for index, command in enumerate(manifest['commands']):
        # Guard the source arguments that were formerly fragile copy/paste
        # points. Later dependency bindings are checked by the preparers.
        for flag, expected in [('--run', args.run),
                               ('--native-stage', capture),
                               ('--capture', capture / 'LINEAGE_EVENTS_013.json')]:
            if flag in command:
                assert Path(command[command.index(flag) + 1]).resolve() == expected.resolve(), flag
        log = args.output / (str(index) + '-' + Path(command[2]).name + '.log')
        with log.open('x') as stream:
            completed = subprocess.run(command, cwd=root, stdout=stream,
                stderr=subprocess.STDOUT, timeout=240)
        print(index, Path(command[2]).name, completed.returncode, flush=True)
        if completed.returncode:
            print(log.read_text(errors='replace')[-4500:], flush=True)
            raise SystemExit(completed.returncode)
        assert pin(args.run) == source_pin, 'SOURCE_RUN_CHANGED_DURING_PREPARATION'
    binding = read(args.binding)
    assert binding['source_run'] == source_pin
    for key in ('source', 'model', 'geometry'):
        assert binding[key] == source[key], key
    assert binding['source_native_result'] == source['candidate_capture']
    guard()
    result = dict(status='EXISTING_SOURCE_NATIVE_HOST_PLAN_READY;NO_HARDWARE_ACCEPTANCE',
        run=source_pin, binding=pin(args.binding), model=source['model'],
        geometry=source['geometry'], commands=pin(args.commands), producer=pin(__file__))
    with (args.output / 'RESULT.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')

    return result
