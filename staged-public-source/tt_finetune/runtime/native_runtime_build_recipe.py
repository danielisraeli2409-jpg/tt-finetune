"""Exact portable HOST build recipe; local ELF proof remains instance-specific.

Historical build paths explain the command and are not runtime dependencies.
This validates provenance, not compilation success or new physical acceptance.
"""
import hashlib
import json
import os
from pathlib import Path

# Pin the portable CPython distribution to the pre-GLIBC_ABI_GNU2_TLS
# calling convention on x86_64. This does not change the device compiler.
HOST_PORTABLE_FLAGS = ("-mtls-dialect=gnu",)
RECIPE='TT_NATIVE_EXACT_SOURCE_SDK_COMPILER_RECIPE_V1'
RECEIPT='TT_NATIVE_LOCAL_HOST_BUILD_RECIPE_RECEIPT_V1'
SANITIZED_TOOLCHAIN_VARIABLES=('CPATH','CPLUS_INCLUDE_PATH','C_INCLUDE_PATH','OBJC_INCLUDE_PATH','LIBRARY_PATH','COMPILER_PATH','GCC_EXEC_PREFIX')


def identity(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def normalized_recipe(source,compiler,source_manifest):
    command=source.manifest()['command']
    if not isinstance(command,list)or not command or not all(isinstance(x,str)for x in command):
        raise ValueError('Native build source has no exact command template')
    return dict(contract=RECIPE,runtime_source_manifest_sha256=source_manifest,
        HOST_compiler_sha256=compiler['sha256'],environment_policy='EXPLICIT_COMMAND_AND_SCRUBBED_TOOLCHAIN_SEARCH_V1',command_template=['{qualified_HOST_compiler}',*command[1:]])


def _roots(source,output):
    output=Path(output).absolute()
    runtime=source.runtime_root.resolve();native=(source.bundle/'source').resolve()
    return dict(native_source=str(native),runtime_root=str(runtime),output=str(output),
        runtime_library_rpath='$ORIGIN/'+os.path.relpath(runtime/'lib64',output.parent.resolve()))


def _render(recipe,roots,compiler_path,*,portable=False):
    if set(roots)!={'native_source','runtime_root','runtime_library_rpath','output'}:
        raise ValueError('Native build recipe has unexpected path substitutions')
    if any(not isinstance(roots[key],str)or not Path(roots[key]).is_absolute()
           for key in ('native_source','runtime_root','output')):
        raise ValueError('Native recorded source/SDK/output paths must be absolute provenance')
    expected=('$ORIGIN' if portable else
              '$ORIGIN/'+os.path.relpath(Path(roots['runtime_root'])/'lib64',Path(roots['output']).parent))
    if roots['runtime_library_rpath']!=expected:
        raise ValueError('Native recorded relative runtime search path differs')
    values={**roots,'qualified_HOST_compiler':compiler_path}
    command = [item.format_map(values) for item in recipe["command_template"]]
    return command + list(HOST_PORTABLE_FLAGS) if portable else command


def record_build_recipe(source,compiler,source_manifest,command,output,*,reviewed_environment=False,
                        portable=False):
    recipe=normalized_recipe(source,compiler,source_manifest);roots=_roots(source,output)
    if portable:
        roots['runtime_library_rpath']='$ORIGIN'
    actual=_render(recipe,roots,compiler['path'],portable=portable)
    if list(command)!=actual:raise ValueError('Actual Native compiler command differs from its reviewed recipe')
    return dict(contract=RECEIPT,normalized_recipe=recipe,normalized_recipe_sha256=identity(recipe),
        actual_command=actual,actual_command_sha256=identity(actual),recorded_roots=roots,
        historical_build_paths_are_provenance_only=True,
        reviewed_toolchain_environment_enforced=reviewed_environment,
        new_numerical_or_physical_acceptance=False)


def verify_build_recipe(record,*,source,compiler,source_manifest,expected_sha256,portable=False):
    recipe=normalized_recipe(source,compiler,source_manifest)
    if (record.get('contract')!=RECEIPT or record.get('normalized_recipe')!=recipe
            or record.get('normalized_recipe_sha256')!=identity(recipe)
            or identity(recipe)!=expected_sha256
            or record.get('historical_build_paths_are_provenance_only')is not True
            or record.get('reviewed_toolchain_environment_enforced')is not True
            or record.get('new_numerical_or_physical_acceptance')is not False):
        raise ValueError('Native local build recipe differs from its exact source/SDK/compiler authority')
    actual=_render(recipe,record['recorded_roots'],compiler['path'],portable=portable)
    if (record.get('actual_command')!=actual or record.get('actual_command_sha256')!=identity(actual)):
        raise ValueError('Actual Native build command changed flags, source inputs or output binding')
    return dict(contract=RECEIPT,normalized_recipe_sha256=identity(recipe),
        actual_command_sha256=record['actual_command_sha256'],
        historical_build_paths_are_provenance_only=True,new_numerical_or_physical_acceptance=False)


def reviewed_toolchain_environment(environment):
    result=dict(environment)
    for name in SANITIZED_TOOLCHAIN_VARIABLES:result.pop(name,None)
    return result
