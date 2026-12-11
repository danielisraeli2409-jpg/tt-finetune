"""Export the actually tested private ABI using the existing raw-preserving tool."""
from pathlib import Path
import runpy
R=Path(__file__).resolve().parent


def main():
    s=(R/'export_column_KV_4992.py').read_text()
    for old,new in [('column-KV-regions-4992','streamed-bound-regions-5032'),
                    ('((0,4990),(1,4991))','((0,5021),(1,5022))'),
                    ("f'column-KV-card{card}-{n}'","f'streamed-bound-card{card}-{n}'"),
                    ('COLUMN_PACKET_KV_NATIVE_COMPONENT_WORD_PASS;FULL_STEP_GAIN_UNKNOWN','STREAMED_BOUND_SCAN_KV_NATIVE_COMPONENT_WORD_PASS;FULL_STEP_GAIN_UNKNOWN'),
                    ('EXACT_COMPONENT_COLUMN_KV_PRIVATE_ABI_EXPORTED;FULL_MODEL_PENDING','EXACT_COMPONENT_STREAMED_BOUND_PRIVATE_ABI_EXPORTED;FULL_MODEL_PENDING'),
                    ('prepare_column_KV_export_4992.py','prepare_bound_scan_regions_5032.py')]:
        assert old in s,old;s=s.replace(old,new)
    marker="'collapsed_causal_KV_prefix_4978.py','column_packet_KV_4986.py'"
    assert marker in s;s=s.replace(marker,marker+",'streamed_bound_scan_5018.py'")
    path=R/'export_streamed_bound_5032.py';compile(s,str(path),'exec')
    with path.open('x')as f:f.write(s)
    runpy.run_path(str(path),run_name='__main__')


if __name__=='__main__':main()
