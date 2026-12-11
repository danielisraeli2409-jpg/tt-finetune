"""Use the existing raw-preserving private-ABI exporter on tested KV modules."""
from pathlib import Path
R=Path(__file__).resolve().parent


def main():
    source=(R/'export_guarded_KV_prefix_4806.py').read_text()
    source=source.replace('guarded-KV-prefix-regions-4806','column-KV-regions-4992')
    source=source.replace('((0,4804),(1,4805))','((0,4990),(1,4991))')
    source=source.replace("f'guarded-KV-consumed-columns-card{card}-{n}'","f'column-KV-card{card}-{n}'")
    source=source.replace('GUARDED_CAUSAL_KV_PREFIX_NATIVE_COMPONENT_WORD_PASS;FULL_STEP_GAIN_UNKNOWN','COLUMN_PACKET_KV_NATIVE_COMPONENT_WORD_PASS;FULL_STEP_GAIN_UNKNOWN')
    source=source.replace("('guarded_causal_KV_prefix_4799.py','guarded_KV_prefix_builder_4800.py','resident_two_key_query_packet_4091.py')",
        "('guarded_causal_KV_prefix_4799.py','guarded_KV_prefix_builder_4800.py','resident_two_key_query_packet_4091.py','collapsed_causal_KV_prefix_4978.py','column_packet_KV_4986.py')")
    source=source.replace("if spec['S']!=4096:continue","if spec['S']!=4096 or spec['generation']!=0:continue")
    source=source.replace('EXACT_COMPONENT_GUARDED_KV_PRIVATE_ABI_EXPORTED;FULL_MODEL_PENDING','EXACT_COMPONENT_COLUMN_KV_PRIVATE_ABI_EXPORTED;FULL_MODEL_PENDING')
    source=source.replace("producer=pin(Path(__file__))","producer=pin(Path(__file__)),wrapper=pin(R/'prepare_column_KV_export_4992.py')")
    output=R/'export_column_KV_4992.py';compile(source,str(output),'exec')
    with output.open('x')as f:f.write(source)
    print('COLUMN_KV_EXPORTER_READY',output)


if __name__=='__main__':main()
