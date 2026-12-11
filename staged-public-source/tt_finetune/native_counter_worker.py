"""Private cold scalar qualification component; no model training arithmetic."""
from pathlib import Path
import ctypes,json,os,sys


def run(path):
    from .runtime.native_runtime_artifact import NativeRuntimeSource,require_inherited_native_lease
    from .runtime.native_counter_qualification import _check,_save,review_signed_output
    request=json.loads(Path(path).read_text());directory=Path(path).parent
    require_inherited_native_lease(request['lease_descriptors'],request['lease_paths'])
    _check(request['definition']);_check(request['runtime'])
    sdk=NativeRuntimeSource.packaged()
    if sdk.verify()!=request['SDK']:raise ValueError('Source scalar component selected another SDK')
    if os.environ.get('LD_PRELOAD')!=request['runtime']['path']:raise ValueError('Source scalar component runtime was not startup-bound')
    definition=json.loads(Path(request['definition']['path']).read_text())
    for row in definition['original_schedule_variants']:_check(row['binary']);_check(row['metadata'])
    plugin=sdk.runtime_root/'pjrt_plugin_tt.so'
    ctypes.CDLL(str(plugin),mode=os.RTLD_NOW|os.RTLD_LOCAL)
    library=ctypes.CDLL(request['runtime']['path'],mode=os.RTLD_NOW|os.RTLD_LOCAL)
    component=library.tt_source_counter_rebind_component;component.argtypes=[ctypes.c_char_p]*3;component.restype=ctypes.c_int
    report=library.tt_modular_training_program_report;report.argtypes=[];report.restype=ctypes.c_char_p
    words=directory/'SCALAR_WORDS.bin'
    code=component(os.fsencode(request['definition']['path']),os.fsencode(request['device']),os.fsencode(words))
    result=json.loads(report());_save(directory/'raw_result.json',result)
    if code:raise RuntimeError('Actual Source scalar component failed; raw result retained')
    review_signed_output(result,words,definition)
    from .native_worker import verify_loaded_runtime_paths,loaded_file_paths
    maps=loaded_file_paths();resolved=verify_loaded_runtime_paths(plugin,request['runtime']['path'],maps)
    _save(directory/'loaded-runtime.json',dict(resolved=resolved,SDK=request['SDK'],
        actual_component_runtime=request['runtime'],inherited_card_reset_leases_held=True,
        loaded_libraries=[p for p in maps if any(s in p for s in('libTTMLIR','libtt_metal','pjrt_plugin_tt','unified_native'))]))


if __name__=='__main__':run(sys.argv[1])
