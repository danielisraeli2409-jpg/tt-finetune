"""Relocate hardware CB references at typed API boundaries only.

Current native attention kernels use literal/local logical IDs. The historical
resident composer separately remaps compile-arg, tensor and common-arg ports.
This adapter never replaces arbitrary integer literals or floating arithmetic.
"""
import hashlib
import re

ARGUMENTS = {
    'cb_wait_front': (0,), 'cb_pop_front': (0,),
    'cb_reserve_back': (0,), 'cb_push_back': (0,),
    'compute_kernel_hw_startup': 'all',
    'binary_op_init_common': 'all', 'unary_op_init_common': 'all',
    'matmul_block_init': (0, 1), 'matmul_block': (0, 1),
    'copy_tile_to_dst_init_short_with_dt': (0, 1),
    'copy_tile_to_dst_init_short': (0,), 'copy_block_matmul_partials': (0,),
    'copy_tile': (0,), 'pack_reconfig_data_format': (0,), 'pack_tile': (1,),
    'reconfig_data_format': 'all', 'reconfig_data_format_srca': 'all',
    'reconfig_data_format_srcb': 'all',
    'sub_bcast_cols_init_short': (0, 1), 'sub_tiles_bcast_cols': (0, 1),
    'mul_bcast_cols_init_short': (0, 1), 'mul_tiles_bcast': (0, 1),
    'unary_bcast_init': (0, 1), 'unary_bcast': (0,),
    'reduce_init': 'all', 'reduce_uninit': (0,),
    'transpose_init': (0,), 'transpose_tile': (0,),
}

def specialize_literal_conditionals(source):
    """Evaluate only the literal phase guards already fixed by the generator.

    Inactive branches can name intentionally absent common arguments. Keeping
    their line count while removing them lets the old composer stay fail closed.
    Active C++ lines, including every floating operation, are unchanged.
    """
    frames=[];active=True;output=[];guards=[]
    for line in source.splitlines(keepends=True):
        blank=''.join('\n'if c=='\n'else' 'for c in line)
        m=re.fullmatch(r'\s*#\s*(if|elif)\s+(\d+)\s*(==|!=)\s*(\d+)\s*',line)
        if m:
            truth=(int(m[2])==int(m[4]));truth=truth if m[3]=='=='else not truth
            if m[1]=='if':frames.append(dict(parent=active,taken=truth));active=active and truth
            else:
                if not frames:raise ValueError('LITERAL_ELIF_WITHOUT_IF')
                frame=frames[-1];active=frame['parent']and not frame['taken']and truth;frame['taken']|=truth
            guards.append(line.strip());output.append(blank);continue
        if re.fullmatch(r'\s*#\s*else\s*',line):
            if not frames:raise ValueError('LITERAL_ELSE_WITHOUT_IF')
            frame=frames[-1];active=frame['parent']and not frame['taken'];frame['taken']=True;output.append(blank);continue
        if re.fullmatch(r'\s*#\s*endif\s*',line):
            if not frames:raise ValueError('LITERAL_ENDIF_WITHOUT_IF')
            active=frames.pop()['parent'];output.append(blank);continue
        if re.match(r'\s*#\s*(if|ifdef|ifndef|elif)\b',line):raise ValueError('NONLITERAL_CPP_CONDITION_REQUIRES_OWNED_SPECIALIZER')
        output.append(line if active else blank)
    if frames:raise ValueError('UNTERMINATED_LITERAL_PHASE_GUARD')
    result=''.join(output);assert result.count('\n')==source.count('\n')
    return result,dict(literal_guards=guards,active_CPP_lines_byte_unchanged=True,line_count_preserved=True)

def code_mask(source):
    pattern = r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\x27(?:\\.|[^\x27\\])*\x27'
    return re.sub(pattern, lambda m: ''.join('\n' if c == '\n' else ' ' for c in m[0]),
                  source, flags=re.S)

def closing(text, opening, left='(', right=')'):
    depth = 0
    for i in range(opening, len(text)):
        if text[i] == left: depth += 1
        elif text[i] == right:
            depth -= 1
            if depth == 0: return i
    raise ValueError('UNBALANCED_CPP_BOUNDARY')

def parts(text, begin, end):
    result = []; start = begin; depth = 0
    for i in range(begin, end):
        if text[i] in '([{<': depth += 1
        elif text[i] in ')]}>': depth -= 1
        elif text[i] == ',' and depth == 0:
            result.append((start, i)); start = i + 1
    if text[start:end].strip(): result.append((start, end))
    return result

def relocate(source, offset, *, original_max_CB=31):
    if type(offset) is not int or not 0 <= offset or offset + original_max_CB >= 64:
        raise ValueError('CB_RELOCATION_OUTSIDE_DECLARED_64_SLOT_PROTOTYPE')
    if offset == 0: return source, dict(offset=0, edits=[], inverse_exact=True)
    masked = code_mask(source); edits = []
    def shift(span, reason):
        a, b = span
        while a < b and source[a].isspace(): a += 1
        while b > a and source[b-1].isspace(): b -= 1
        old = source[a:b]
        if not old: raise ValueError('EMPTY_CB_ARGUMENT')
        if re.fullmatch(r'\d+[uU]?', old) and int(old.rstrip('uU')) > original_max_CB:
            raise ValueError('CB_LITERAL_EXCEEDS_SOURCE_DESCRIPTOR')
        edits.append((a, b, '((' + old + ')+' + str(offset) + 'u)', reason))
    names = set(ARGUMENTS) | {'reduce', 'calculate_and_prepare_reduce_scaler', 'at'}
    pattern = r'\b(' + '|'.join(sorted(names, key=len, reverse=True)) + r')\b'
    for match in re.finditer(pattern, masked):
        name = match[1]; at = match.end()
        while at < len(masked) and masked[at].isspace(): at += 1
        template = None
        if at < len(masked) and masked[at] == '<':
            end = closing(masked, at, '<', '>'); template = parts(masked, at+1, end); at = end+1
            while at < len(masked) and masked[at].isspace(): at += 1
        if at >= len(masked) or masked[at] != '(': continue
        end = closing(masked, at); args = parts(masked, at+1, end)
        if name == 'reduce':
            if not masked[:match.start()].rstrip().endswith('compute_kernel_lib::'): continue
            if template is None or len(template) < 5: raise ValueError('UNKNOWN_REDUCE_TEMPLATE')
            for pos in (2, 3, 4): shift(template[pos], 'vendor_reduce_template_CB')
        elif name == 'calculate_and_prepare_reduce_scaler':
            if template is None or not template: raise ValueError('UNKNOWN_SCALER_TEMPLATE')
            shift(template[0], 'reader_reduce_scaler_CB')
        elif name == 'at':
            if not masked[:match.start()].rstrip().endswith('compute_kernel_lib::Accumulate::'): continue
            shift(args[0], 'vendor_accumulator_CB')
        else:
            positions = range(len(args)) if ARGUMENTS[name] == 'all' else ARGUMENTS[name]
            if not args: raise ValueError('UNKNOWN_EMPTY_CB_API:' + name)
            for pos in positions:
                if pos >= len(args): raise ValueError('UNKNOWN_CB_API_ARITY:' + name)
                shift(args[pos], name + ':CB_argument_' + str(pos))
    for match in re.finditer(r'\bCircularBuffer\s+', masked):
        end = masked.index(';', match.end())
        for a, b in parts(masked, match.end(), end):
            declaration = masked[a:b]; opened = declaration.find('(')
            if opened < 0: raise ValueError('UNREPRESENTED_CB_DECLARATOR')
            opened += a; closed = closing(masked, opened)
            if masked[closed+1:b].strip(): raise ValueError('CB_DECLARATOR_SUFFIX')
            shift((opened+1, closed), 'CircularBuffer_constructor')
    edits.sort(); cursor = 0; output = []; shifted = []; length = 0
    for start, end, new, reason in edits:
        if start < cursor: raise ValueError('OVERLAPPING_CB_RELOCATION')
        prefix = source[cursor:start]; output.extend((prefix, new)); length += len(prefix)
        shifted.append(dict(start=length, end=length+len(new), original=source[start:end], replacement=new, reason=reason))
        length += len(new); cursor = end
    output.append(source[cursor:]); result = ''.join(output); restored = result
    for row in reversed(shifted):
        assert restored[row['start']:row['end']] == row['replacement']
        restored = restored[:row['start']] + row['original'] + restored[row['end']:]
    assert restored == source
    return result, dict(offset=offset, edits=shifted, inverse_exact=True,
        source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        result_sha256=hashlib.sha256(result.encode()).hexdigest(),
        only_typed_CB_API_arguments_and_vendor_CB_templates_changed=True,
        no_floating_expression_reduction_order_or_K_phase_change=True)
