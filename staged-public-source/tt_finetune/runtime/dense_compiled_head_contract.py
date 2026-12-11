"""Compiler-elected affine-norm/head caller precision, never a shape lookup.

Compile the unchanged norm/head grammar at the actual admitted geometry; inspect
the exact graph-keyed executable without executing its head. Training remains
in the selected native BF16 or FP32-caller owner. A missing/changed contract is
an explicit admission error, not a guessed precision or a generic fallback.
"""
from functools import lru_cache
import hashlib
import io
import os
from pathlib import Path
import re

import torch

CONTRACT = 'actual_compiler_affine_frozen_head_caller_election_v1'
FRONTEND = dict(tt_legacy_compile=True, tt_use_aot_autograd=False,
    tt_enable_torch_fx_fusion_pass=False, enable_const_eval=False, tt_lazy_execution=True)


def _geometry(rows, width, vocabulary):
    if any(type(n) is not int or n <= 0 or n % 32 for n in (rows, width, vocabulary)):
        raise ValueError('head caller election needs actual positive tiled B1 matrix geometry')


def select_head_caller_from_ttnn(text, *, rows, width, vocabulary):
    """Verify the actual def-use chain; widening rounded BF16 is NOT raw FP32."""
    _geometry(rows, width, vocabulary)
    if not isinstance(text, str) or text.count('func.func @main(') != 1:
        raise ValueError('head election needs one actual compiled main program')
    body = text[text.index('func.func @main('):]
    nodes = {}
    for line in body.splitlines():
        match = re.match(r'\s*(%\w+) = "(ttnn\.[\w.]+)"\(([^)]*)\)', line)
        if match:
            nodes[match[1]] = (match[2], re.findall(r'%\w+', match[3]), line.strip())
    heads = [value for value in nodes.values() if value[0] == 'ttnn.matmul']
    norms = [value for value in nodes.values() if value[0] == 'ttnn.rms_norm']
    if len(heads) != 1 or len(norms) != 1:
        raise NotImplementedError('compiler head election changed the represented norm/matmul grammar')
    head, = heads
    expected = (r': \(tensor<' + str(rows) + 'x' + str(width) + r'x(bf16|f32), [^>]+>, '
        + r'tensor<' + str(vocabulary) + 'x' + str(width) + r'xbf16, [^>]+>\) -> '
        + r'tensor<' + str(rows) + 'x' + str(vocabulary) + r'xbf16, [^>]+>')
    typed = re.search(expected, head[2])
    if (typed is None or 'transpose_a = false, transpose_b = true' not in head[2]
            or 'math_fidelity = hifi4, fp32_dest_acc_en = true' not in head[2]):
        raise NotImplementedError('compiler head election changed actual matrix/dtype/precision semantics')
    chain, node = [], head
    seen = set()
    while node[0] != 'ttnn.add':
        caller = node[1][0]
        if caller not in nodes or caller in seen:
            raise NotImplementedError('compiler head caller is not the represented affine result')
        seen.add(caller)
        node = nodes[caller]
        chain.append(node)
        if node[0] not in ('ttnn.add', 'ttnn.typecast', 'ttnn.reshape'):
            raise NotImplementedError('compiler head caller contains a new numerical primitive')
    output = r'-> tensor<' + str(rows) + 'x' + str(width) + r'xf32, '
    if not re.search(output, chain[-1][2]):
        raise NotImplementedError('compiler head affine producer changed precision or geometry')
    operations = [node[0] for node in chain]
    wanted = ['ttnn.add'] if typed[1] == 'f32' else ['ttnn.typecast', 'ttnn.add']
    if operations != wanted:
        raise NotImplementedError('compiler head has unrepresented narrowing/widening boundaries')
    return dict(caller_dtype=typed[1], head_line=head[2], affine_caller_chain=[n[2] for n in chain],
        ttnn_sha256=hashlib.sha256(text.encode()).hexdigest())


def graph_cache_path(root, graph_hash):
    if (not isinstance(root, (str, Path)) or not str(root)
            or not isinstance(graph_hash, bytes) or len(graph_hash) != 16):
        raise ValueError('head election requires its actual 128-bit graph cache key')
    return Path(root) / str(int.from_bytes(graph_hash, 'little'))


def inspect_head_executable(path, *, rows, width, vocabulary):
    """Read only the exact warmup graph, not any similarly shaped cache entry."""
    path = Path(path)
    if not path.is_file() or path.is_symlink() or not 56 <= path.stat().st_size <= (16 << 20):
        raise RuntimeError('exact head graph executable is missing or not a bounded regular file')
    raw = path.read_bytes()
    offset = raw.find(b'TTSERv00')
    if offset < 0 or raw.count(b'TTSERv00') != 1:
        raise RuntimeError('exact head executable lacks its unambiguous TT serialization')
    from ttxla_tools.serialization import parse_executable
    _, ttnn, _ = parse_executable(io.BytesIO(raw[offset:]))
    return dict(select_head_caller_from_ttnn(ttnn, rows=rows, width=width, vocabulary=vocabulary),
        executable_sha256=hashlib.sha256(raw).hexdigest(), executable_path=str(path))


@lru_cache(maxsize=1)
def _loaded_compiler_identity():
    names = ('pjrt_plugin_tt.so', 'libTTMLIRCompiler.so', 'libTTMLIRRuntime.so')
    maps = Path('/proc/self/maps').read_text().splitlines()
    paths = {name: sorted({line.split()[-1] for line in maps if line.split()[-1].endswith('/' + name)}) for name in names}
    if any(len(values) != 1 for values in paths.values()):
        raise RuntimeError('head election requires one actually loaded PJRT/compiler/runtime identity')
    result = {}
    for name, values in paths.items():
        path, = values
        digest = hashlib.sha256()
        with Path(path).open('rb') as stream:
            for block in iter(lambda: stream.read(4 << 20), b''):digest.update(block)
        result[name] = dict(path=path, sha256=digest.hexdigest())
    return result


def compile_frozen_head_caller(edges, *, rows,batch_size=1):
    """Startup-only metadata compilation; shared weights, no evolving inputs."""
    width, vocabulary = edges.lm_head_weight.shape[1], edges.lm_head_weight.shape[0]
    _geometry(rows, width, vocabulary)
    if type(batch_size) is not int or batch_size<=0 or rows%batch_size or rows//batch_size%32:
        raise ValueError('head election requires actual tiled batch/sequence geometry')
    device = edges.lm_head_weight.device
    tensors = (edges.lm_head_weight, edges.final_norm_weight, edges.final_norm_bias)
    if (device.type != 'xla' or edges.final_norm_kind != 'layer_norm'
            or any(not isinstance(t, torch.Tensor) or t.device != device or t.dtype != torch.bfloat16
                or t.requires_grad for t in tensors)
            or edges.final_norm_weight.shape != (width,) or edges.final_norm_bias.shape != (width,)):
        raise ValueError('head election requires actual frozen BF16 affine/head XLA owners; no CPU fallback')
    root = os.environ.get('XLA_PERSISTENT_CACHE_PATH')
    if not root:
        raise RuntimeError('head election needs the worker initialized persistent compilation cache')
    import torch_xla
    import torch.nn.functional as F
    from tt_finetune.integration.stable_layer_norm import StableLayerNorm
    from .segmented_resident_engine import _device_data_leaves, stream_initialized_input
    runtime_identity = _loaded_compiler_identity()
    class HeadGrammar(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = StableLayerNorm(width, eps=edges.final_norm_epsilon,
                weight=torch.nn.Parameter(edges.final_norm_weight, requires_grad=False),
                bias=torch.nn.Parameter(edges.final_norm_bias, requires_grad=False))
            self.head = torch.nn.Parameter(edges.lm_head_weight, requires_grad=False)
        def forward(self, hidden):
            return F.linear(self.norm(hidden), self.head)
    # Retire just the linear dummy input. Do not clear global pending IR,
    # reconfigure the cache/options, reset Dynamo or execute the head program.
    probe = stream_initialized_input('dense.head_election',
        torch.zeros(batch_size, rows//batch_size, width, dtype=torch.bfloat16), device)
    hidden, = _device_data_leaves((probe,), allow_materialized_aliases=True)
    with torch.enable_grad():
        hidden.requires_grad_(True)
        graph = torch.compile(HeadGrammar(), backend='tt', dynamic=False, fullgraph=True, options=FRONTEND)
        logits = graph(hidden)
        graph_hash = torch_xla._XLAC._get_graph_hash([logits])
        torch_xla._XLAC._xla_warm_up_cache([logits], [])
        path = graph_cache_path(root, graph_hash)
        result = inspect_head_executable(path, rows=rows, width=width, vocabulary=vocabulary)
    # No graph/module/logit tensor survives; metadata cannot influence losses
    # or evolving state. Subsequent training uses native owners exclusively.
    del logits, graph, hidden
    return dict(result, contract=CONTRACT, physical_rows=rows, hidden_width=width, vocabulary=vocabulary,
        graph_hash_hex=graph_hash.hex(), runtime_identity=runtime_identity,
        compiler_options='inherited_worker_options_unchanged_bound_into_actual_graph_hash',
        frontend=dict(FRONTEND), shared_BF16_frozen_head=True, FP32_weight_duplicate_bytes=0,
        head_probe_executed=False, no_training_reference_replacement=True,
        numerical_or_lifecycle_accepted=False, physical_peak='UNKNOWN')
