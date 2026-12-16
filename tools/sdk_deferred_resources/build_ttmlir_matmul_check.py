"""Restore and compare the real TTMLIR matmul argument boundary on SDK mock."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shlex
import shutil
import subprocess
import time


def pin(path):
    path = Path(path).resolve(strict=True)
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {'path': str(path), 'sha256': digest}


def table_block(text, name):
    start = text.index('struct ' + name + 'T : public ::flatbuffers::NativeTable {')
    after = re.search(r'\nstruct \w+T : public ::flatbuffers::NativeTable \{', text[start + 1:])
    if after is None:
        raise ValueError('Missing next generated table boundary for ' + name)
    return text[start:start + 1 + after.start()].strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe', type=Path, required=True, help='Verified existing TTMLIR component RESULT.json')
    parser.add_argument('--ttmlir-source-root', type=Path, required=True)
    parser.add_argument('--flatc', type=Path, required=True)
    parser.add_argument('--qualified-schema', type=Path, required=True)
    parser.add_argument('--native-library-manifest', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    tool = Path(__file__).resolve().parent
    contract = json.loads((tool / 'ttmlir-matmul-source-contract.json').read_bytes())
    recipe = json.loads(args.recipe.read_bytes())
    if recipe.get('result', {}).get('status') != 'PASS':
        raise ValueError('Compiler recipe must come from a verified actual TTMLIR boundary check')
    if pin(args.qualified_schema)['sha256'] != contract['qualified_schema']['sha256']:
        raise ValueError('Qualified schema identity changed')
    available = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines()
                         if x.startswith('MemAvailable:'))) * 1024
    if available < 10 * 1024**3 or shutil.disk_usage(args.output.parent).free < 12 * 1024**3:
        raise RuntimeError('Required HOST10GiB/disk12GiB reserve unavailable')
    output = args.output.absolute()
    output.mkdir()
    inputs = output / 'inputs'
    inputs.mkdir()
    for name in ['build_ttmlir_matmul_check.py', 'ttmlir_matmul_bindings.cpp',
                 'ttmlir-matmul.patch', 'ttmlir-matmul-source-contract.json']:
        shutil.copy2(tool / name, inputs / name)
    source = inputs / 'source'
    for row in contract['changes']:
        original = args.ttmlir_source_root / row['path']
        if pin(original)['sha256'] != row['original_sha256']:
            raise ValueError('Upstream TTMLIR input differs: ' + row['path'])
        target = source / row['path']
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, target)
    patch_command = ['patch', '--batch', '--forward', '-p1', '-i', str(inputs / 'ttmlir-matmul.patch')]
    subprocess.run(patch_command, cwd=source, check=True, capture_output=True)
    for row in contract['changes']:
        if pin(source / row['path'])['sha256'] != row['patched_sha256']:
            raise ValueError('Reconstructed source differs: ' + row['path'])
    generated = output / 'generated/include'
    generated_matmul = generated / 'ttmlir/Target/TTNN/operations'
    generated_matmul.mkdir(parents=True)
    schema_command = [str(args.flatc), '-I', str(args.ttmlir_source_root / 'include'),
        '--bfbs-gen-embed', '--cpp', '--cpp-std', 'c++17', '--scoped-enums', '--warnings-as-errors',
        '--keep-prefix', '--gen-name-strings', '--gen-object-api', '-o', str(generated_matmul),
        str(source / 'include/ttmlir/Target/TTNN/operations/matmul.fbs')]
    subprocess.run(schema_command, check=True, capture_output=True)
    header = generated_matmul / 'matmul_generated.h'
    qualified = args.qualified_schema.read_text()
    schema_proofs = []
    for name in ['MatmulOp', 'LinearOp']:
        actual, expected = table_block(header.read_text(), name), table_block(qualified, name)
        if actual != expected:
            import difflib
            (output / ('SCHEMA-' + name + '.diff')).write_text(''.join(difflib.unified_diff(
                expected.splitlines(True), actual.splitlines(True))))
            raise ValueError('Generated class/builders differ from qualified schema: ' + name)
        schema_proofs.append({'table': name, 'class_and_builders_byte_identical': True,
                             'sha256': hashlib.sha256(actual.encode()).hexdigest()})
    restored = source / 'runtime/lib/ttnn/operations/matmul/matmul.cpp'
    namespace = 'namespace tt::runtime::ttnn::operations::matmul {'
    text = restored.read_text()
    if text.count(namespace) != 1:
        raise ValueError('Unexpected original namespace boundary')
    comparison_source = inputs / 'restored_matmul.cpp'
    comparison_source.write_text(text.replace(namespace,
        'namespace tt::runtime::ttnn::operations::matmul_restored {', 1))
    command = recipe['command']
    cpp = next(i for i, x in enumerate(command) if x.endswith('.cpp'))
    before = command[:cpp]
    flags = []
    i = 0
    while i < len(before):
        value = before[i]
        if value in ['-MD', '-MMD']:
            i += 1
            continue
        if value in ['-MF', '-MT', '-MQ']:
            i += 2
            continue
        if value.startswith('-DTTMLIR_REFERENCE_GENERIC_SOURCE=') or value.startswith('-DTTMLIR_DEFERRED_GENERIC_SOURCE='):
            i += 1
            continue
        flags.append(value)
        i += 1
    link = command[cpp + 1:-2]
    sdk_source = Path(command[command.index('-I') + 1]).parents[1]
    runtime = Path(recipe['runtime_library']['path']).parent
    if pin(runtime / 'libTTMLIRRuntime.so')['sha256'] != contract['baseline_runtime_sha256']:
        raise ValueError('Original numerical runtime changed')
    # This boundary uses ordinary allocated tensors and the actual numerical
    # selector, with no deferred-storage API calls. No old interposition overlay
    # belongs in either the original-SDK or rebuilt-SDK numerical comparison.
    overlay_directory = str(Path(recipe['sdk_overlay']['path']).parent)
    link = [x for x in link if 'tt_deferred_buffer' not in x and
            not (x.startswith(('-L', '-Wl,-rpath,')) and overlay_directory in x)]
    manifest = None
    if args.native_library_manifest:
        manifest = json.loads(args.native_library_manifest.read_bytes())
        for row in manifest.values():
            if pin(row['candidate'])['sha256'] != row['candidate_sha256']:
                raise ValueError('Native library changed')
        libraries = Path(manifest['libtt_metal.so']['candidate']).parent
        native_source = libraries.parent / 'tt-metal'
        flags = [x.replace(str(sdk_source), str(native_source)) for x in flags]
        sdk_source = native_source
        link = [f'-L{libraries}', f'-Wl,-rpath,{libraries}', f'-Wl,-rpath-link,{libraries}', *link, '-ltracy']
    selector_sdk = (Path(manifest['_ttnncpp.so']['candidate']) if manifest else runtime / '_ttnncpp.so')
    run_differential(args, recipe, output, inputs, sdk_source, selector_sdk, runtime, manifest,
                     flags, link, comparison_source, generated, header, patch_command, schema_command, schema_proofs)


def run_differential(args, recipe, output, inputs, sdk_source, selector_sdk, runtime, manifest,
                     flags, link, comparison_source, generated, header, patch_command, schema_command, schema_proofs):
    def find_symbol(library, fragment):
        names = subprocess.check_output(['nm', '-D', '--defined-only', str(library)], text=True).splitlines()
        symbols = [x.split()[-1] for x in names]
        demangled = subprocess.check_output(['c++filt'], input='\n'.join(symbols) + '\n', text=True).splitlines()
        matches = [name for name, readable in zip(symbols, demangled) if readable.startswith(fragment)]
        if len(matches) != 1:
            raise ValueError('Original method is missing/ambiguous: ' + fragment)
        return matches[0]
    symbols = {'TTMLIR_ORIGINAL_MATMUL_SYMBOL': find_symbol(runtime / 'libTTMLIRRuntime.so',
        'tt::runtime::ttnn::operations::matmul::run(tt::target::ttnn::MatmulOp const*'),
        'TTMLIR_ORIGINAL_LINEAR_SYMBOL': find_symbol(runtime / 'libTTMLIRRuntime.so',
        'tt::runtime::ttnn::operations::matmul::run(tt::target::ttnn::LinearOp const*'),
        'TTMLIR_ORIGINAL_SELECTOR_SYMBOL': find_symbol(selector_sdk,
        'ttnn::operations::matmul::get_reference_dram_program_config(')}
    executable = output / 'ttmlir_matmul_bindings'
    deps = output / 'headers.d'
    generated_types = [Path(x['path']).parent for x in recipe['headers']
                       if x['path'].endswith('/ttmlir/Target/TTNN/types_generated.h')]
    if len(generated_types) != 1:
        raise ValueError('Original private TTNN generated-header include is ambiguous')
    invocation = [flags[0], '-I', str(generated), '-I', str(generated_types[0]), *flags[1:], '-rdynamic',
        f'-DTTMLIR_RESTORED_MATMUL_SOURCE="{comparison_source}"',
        *[f'-D{name}="{value}"' for name, value in symbols.items()], '-MD', '-MF', str(deps),
        str(inputs / 'ttmlir_matmul_bindings.cpp'), *link, '-ldl', '-o', str(executable)]
    receipt = {'scope': 'ORIGINAL_RUNTIME_VS_RECONSTRUCTED_GLUE;FINAL_NUMERICAL_CALL_CAPTURED',
        'recipe': pin(args.recipe), 'contract': pin(inputs / 'ttmlir-matmul-source-contract.json'),
        'compiler': pin(invocation[0]), 'command': invocation, 'patch_command': patch_command,
        'schema_command': schema_command, 'schema_compiler': pin(args.flatc),
        'qualified_schema': pin(args.qualified_schema), 'schema_proofs': schema_proofs,
        'generated_schema_header': pin(header), 'original_runtime': pin(runtime / 'libTTMLIRRuntime.so'),
        'selector_sdk': pin(selector_sdk), 'symbols': symbols, 'native_mode': bool(manifest),
        'physical_devices_opened': 0, 'training_updates': 0, 'status': 'OPEN'}
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    for name in ['CPATH', 'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH', 'LIBRARY_PATH', 'LD_PRELOAD', 'LD_LIBRARY_PATH', 'TT_METAL_HOME']:
        env.pop(name, None)
    env['LD_LIBRARY_PATH'] = ':'.join(x[len('-Wl,-rpath,'):] for x in invocation if x.startswith('-Wl,-rpath,'))
    env['TT_METAL_RUNTIME_ROOT'] = str(sdk_source)
    env['TT_METAL_KERNEL_PATH'] = str(sdk_source)
    env['TT_METAL_CACHE'] = str(output / 'kernel-cache')
    def no_core():
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    started = time.monotonic()
    try:
        with (output / 'BUILD.log').open('wb') as log:
            result = subprocess.run(invocation, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=180)
        receipt['build_exit_code'] = result.returncode
        if result.returncode:
            raise RuntimeError('Matmul boundary did not compile; see BUILD.log')
        receipt['executable'] = pin(executable)
        paths = shlex.split(deps.read_text().replace('\\\n', ' ').split(':', 1)[1])
        receipt['headers'] = [pin(x) for x in sorted(set(paths))]
        env['LD_DEBUG'] = 'libs,files'
        env['LD_DEBUG_OUTPUT'] = str(output / 'LOADER')
        with (output / 'RUN.log').open('wb') as log:
            result = subprocess.run([str(executable)], cwd=output, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=120, preexec_fn=no_core)
        receipt['run_exit_code'] = result.returncode
        origins = []
        for loader in output.glob('LOADER.*'):
            origins.extend(re.findall(r'calling init: (.+)', loader.read_text()))
        origins = sorted(set(x.strip() for x in origins))
        receipt['loaded_library_origins'] = [pin(x) for x in origins if Path(x).is_file()]
        if any('tt_deferred_buffer' in x for x in origins):
            raise ValueError('Numerical boundary comparison loaded an SDK interposition overlay')
        expected_sdk = ({name: Path(row['candidate']).resolve() for name, row in manifest.items()}
                        if manifest else {'_ttnncpp.so': selector_sdk.resolve(),
                                          'libtt_metal.so': (runtime / 'libtt_metal.so').resolve()})
        seen = set()
        for origin in origins:
            path = Path(origin)
            if path.name in expected_sdk:
                if path.resolve() != expected_sdk[path.name]:
                    raise ValueError('Another SDK implementation was loaded: ' + origin)
                seen.add(path.name)
        if not {'libtt_metal.so', '_ttnncpp.so'} <= seen:
            raise ValueError('Required actual SDK library origins were not observed')
        receipt['sdk_origins_verified'] = sorted(seen)
        payloads = []
        for line in (output / 'RUN.log').read_text().splitlines():
            try:
                value = json.loads(line)
                if isinstance(value, dict) and value.get('status') == 'PASS': payloads.append(value)
            except json.JSONDecodeError:
                pass
        receipt['result'] = payloads[-1] if payloads else None
        if result.returncode or not payloads:
            raise RuntimeError('Original/reconstructed HOST differential failed; see RUN.log')
        cases = json.loads((output / 'DIFFERENTIALS.json').read_bytes())
        collision_counts = {}
        for linear, label in [(False, 'matmul'), (True, 'linear')]:
            expected_collisions = 2 * sum(x['mode'] == 2 and x['linear'] == linear for x in cases)
            diagnostic = 'reference DRAM schedule marker cannot be combined with an explicit ' + label + ' program config'
            actual_collisions = (output / 'RUN.log').read_text().count(diagnostic)
            if actual_collisions != expected_collisions:
                raise ValueError('Exact original ' + label + ' collision diagnostics were not observed for both implementations')
            collision_counts[label] = actual_collisions
        receipt['exact_collision_diagnostics'] = collision_counts
        for case in cases:
            origin = case['calls'].get('selector', {}).get('implementation_origin')
            if origin and Path(origin).resolve() != selector_sdk.resolve():
                raise ValueError('Original selector call did not reach the declared actual SDK implementation')
        receipt['status'] = 'PASS'
        print(json.dumps(receipt['result']))
    except BaseException as error:
        receipt['status'] = 'FAILED'
        receipt['failure'] = {'type': type(error).__name__, 'message': str(error)}
        raise
    finally:
        receipt['wall_seconds'] = time.monotonic() - started
        (output / 'RESULT.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
