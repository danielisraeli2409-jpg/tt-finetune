"""Actual compiler election for the frozen biased final-norm/head grammar.

No shape cutoff or model-name table. Warm just the exact graph-keyed executable
without executing its head, then retain metadata only. Rounded BF16 widened to
FP32 is deliberately rejected as an unrounded affine caller.
"""
import hashlib
import io
import os
from pathlib import Path
import re

import torch

from .dense_compiled_head_contract import _geometry,_loaded_compiler_identity,graph_cache_path,FRONTEND

CONTRACT='actual_compiler_affine_biased_head_caller_election_v1'


def select_biased_head_caller_from_ttnn(text,*,rows,width,vocabulary):
    _geometry(rows,width,vocabulary)
    if not isinstance(text,str) or text.count('func.func @main(')!=1:
        raise ValueError('biased head election needs one actual compiled main program')
    nodes={}
    for line in text[text.index('func.func @main('):].splitlines():
        match=re.match(r'\s*(%\w+) = "(ttnn\.[\w.]+)"\(([^)]*)\)',line)
        if match:nodes[match[1]]=(match[2],re.findall(r'%\w+',match[3]),line.strip())
    heads=[n for n in nodes.values() if n[0] in ('ttnn.linear','ttnn.matmul')]
    norms=[n for n in nodes.values() if n[0]=='ttnn.rms_norm']
    if len(heads)!=1 or len(norms)!=1 or heads[0][0]!='ttnn.linear':
        raise NotImplementedError('biased head compiler changed the represented norm/linear grammar')
    head,=heads
    expected=(r': \(tensor<'+str(rows)+'x'+str(width)+r'x(bf16|f32), [^>]+>, '
        +r'tensor<'+str(vocabulary)+'x'+str(width)+r'xbf16, [^>]+>, '
        +r'tensor<'+str(vocabulary)+r'xbf16, [^>]+>\) -> '
        +r'tensor<'+str(rows)+'x'+str(vocabulary)+r'xbf16, [^>]+>')
    typed=re.search(expected,head[2])
    if (typed is None or len(head[1])!=3 or 'transpose_a = false, transpose_b = true' not in head[2]
            or 'math_fidelity = hifi4, fp32_dest_acc_en = true' not in head[2]):
        raise NotImplementedError('biased head changed actual matrix/bias/dtype/precision semantics')
    chain=[];node=head;seen=set()
    while node[0]!='ttnn.add':
        caller=node[1][0]
        if caller not in nodes or caller in seen:
            raise NotImplementedError('biased head caller is not its represented affine result')
        seen.add(caller);node=nodes[caller];chain.append(node)
        if node[0] not in ('ttnn.add','ttnn.typecast','ttnn.reshape'):
            raise NotImplementedError('biased head caller contains a new numerical primitive')
    output=r'-> tensor<'+str(rows)+'x'+str(width)+r'xf32, '
    wanted=['ttnn.add'] if typed[1]=='f32' else ['ttnn.typecast','ttnn.add']
    if not re.search(output,chain[-1][2]) or [n[0] for n in chain]!=wanted:
        raise NotImplementedError('biased head has unrepresented narrowing/widening boundaries')
    return dict(caller_dtype=typed[1],head_line=head[2],affine_caller_chain=[n[2] for n in chain],
        frozen_bias_dtype='bf16',head_operation='ttnn.linear',ttnn_sha256=hashlib.sha256(text.encode()).hexdigest())


def inspect_biased_head_executable(path,*,rows,width,vocabulary):
    path=Path(path)
    if not path.is_file() or path.is_symlink() or not 56<=path.stat().st_size<=(16<<20):
        raise RuntimeError('exact biased head graph executable is missing or not bounded/regular')
    raw=path.read_bytes();offset=raw.find(b'TTSERv00')
    if offset<0 or raw.count(b'TTSERv00')!=1:
        raise RuntimeError('biased head executable lacks unambiguous TT serialization')
    from ttxla_tools.serialization import parse_executable
    _,ttnn,_=parse_executable(io.BytesIO(raw[offset:]))
    return dict(select_biased_head_caller_from_ttnn(ttnn,rows=rows,width=width,vocabulary=vocabulary),
        executable_sha256=hashlib.sha256(raw).hexdigest(),executable_path=str(path))


def compile_biased_head_caller(edges,bias,*,rows,batch_size):
    width,vocabulary=edges.lm_head_weight.shape[1],edges.lm_head_weight.shape[0]
    _geometry(rows,width,vocabulary)
    if type(batch_size) is not int or batch_size<=0 or rows%batch_size or rows//batch_size%32:
        raise ValueError('biased head election requires actual tiled batch/sequence geometry')
    device=edges.lm_head_weight.device
    tensors=(edges.lm_head_weight,edges.final_norm_weight,edges.final_norm_bias,bias)
    if (device.type!='xla' or edges.final_norm_kind!='layer_norm'
            or any(not isinstance(t,torch.Tensor) or t.device!=device or t.dtype!=torch.bfloat16
                   or t.requires_grad for t in tensors)
            or edges.final_norm_weight.shape!=(width,) or edges.final_norm_bias.shape!=(width,)
            or bias.shape!=(vocabulary,)):
        raise ValueError('biased head election requires its actual frozen BF16 XLA owners; no CPU fallback')
    root=os.environ.get('XLA_PERSISTENT_CACHE_PATH')
    if not root:raise RuntimeError('biased head election needs the initialized persistent cache')
    import torch_xla
    import torch.nn.functional as F
    from ..integration.stable_layer_norm import StableLayerNorm
    from .segmented_resident_engine import _device_data_leaves, stream_initialized_input
    identity=_loaded_compiler_identity()
    class HeadGrammar(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm=StableLayerNorm(width,eps=edges.final_norm_epsilon,
                weight=torch.nn.Parameter(edges.final_norm_weight,requires_grad=False),
                bias=torch.nn.Parameter(edges.final_norm_bias,requires_grad=False))
            self.head=torch.nn.Parameter(edges.lm_head_weight,requires_grad=False)
            self.bias=torch.nn.Parameter(bias,requires_grad=False)
        def forward(self,hidden):
            return F.linear(self.norm(hidden),self.head,self.bias).to(torch.float32)
    probe = stream_initialized_input('dense.biased_head_election',
        torch.zeros(batch_size, rows//batch_size, width, dtype=torch.bfloat16), device)
    hidden, = _device_data_leaves((probe,), allow_materialized_aliases=True)
    with torch.enable_grad():
        hidden.requires_grad_(True)
        graph=torch.compile(HeadGrammar(),backend='tt',dynamic=False,fullgraph=True,options=FRONTEND)
        logits=graph(hidden);key=torch_xla._XLAC._get_graph_hash([logits])
        torch_xla._XLAC._xla_warm_up_cache([logits],[])
        path=graph_cache_path(root,key)
        result=inspect_biased_head_executable(path,rows=rows,width=width,vocabulary=vocabulary)
    del logits,graph,hidden
    return dict(result,contract=CONTRACT,physical_rows=rows,physical_batch_size=batch_size,
        physical_sequence=rows//batch_size,hidden_width=width,vocabulary=vocabulary,
        graph_hash_hex=key.hex(),runtime_identity=identity,frontend=dict(FRONTEND),
        compiler_options='inherited_worker_options_unchanged_bound_into_actual_graph_hash',
        shared_BF16_frozen_head_and_bias=True,FP32_weight_duplicate_bytes=0,
        head_probe_executed=False,no_training_reference_replacement=True,
        numerical_or_lifecycle_accepted=False,physical_peak='UNKNOWN')
