"""Same source scheduler, materializing only the explicit schema private=False default."""
import inspect
from pathlib import Path
import prepare_native_singlecore_attention_output10695 as extension
inherited=extension.inherited
scheduled=extension.scheduled

def main():
    source=inspect.getsource(inherited.main)
    marker="        actual=json.loads(lib.tt_modular_program_metadata_report());assert signed_json(actual['programs'])==signed_json(expected['programs'])"
    assert source.count(marker)==1
    source=source.replace(marker,"        for root in expected['programs']:root.setdefault('private',False)\n"+marker)
    marker="    rp=a.output/'ATTENTION_SCHEDULE_REVIEW.json'";assert source.count(marker)==1
    extra="    review['schema_default_materialization']={'Program.private':False}\n    review['scheduling_dependencies']=[pin(R/'prepare_native_attention_outer10521.py'),pin(R/'prepare_native_singlecore_attention_output10695.py'),pin(inspect.getsourcefile(extension._head_parallel_program))]\n"
    source=source.replace(marker,extra+marker)
    scope=dict(vars(inherited),__file__=str(Path(__file__).resolve()),scheduled=scheduled,inspect=inspect,extension=extension)
    exec(compile(source,str(Path(__file__).resolve()),'exec'),scope);scope['main']()
if __name__=='__main__':main()
