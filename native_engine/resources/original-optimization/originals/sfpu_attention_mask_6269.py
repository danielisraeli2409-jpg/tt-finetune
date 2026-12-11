"""Exact tile-local integer RNG moved from a Reader into the existing Math actor.

This isolated transformation changes no attention/dropout arithmetic. It copies
the qualified counter-coordinate expressions literally, adds five bounded raw
UInt32 tiles, and materializes the SAME Float32 keep mask on its existing CB.
"""
import copy,re
from sfpu_threefry_uniform_6189 import sources

NEW_CBS=tuple(range(32,37))

def extract(reader):
    start=reader.index('void prepare_dropout(CircularBuffer& keep,')
    end=reader.index('\n}',start)+2;old=reader[start:end]
    pattern=r'''void prepare_dropout\(CircularBuffer& keep,uint32_t k0,uint32_t k1,uint64_t base,uint32_t head,uint32_t qi,uint32_t ki\)\{
    keep.reserve_back\(1\);
    volatile tt_l1_ptr uint32_t\* words=reinterpret_cast<volatile tt_l1_ptr uint32_t\*>\(keep.get_write_ptr\(\)\);
    for\(uint32_t r=0;r<32;\+\+r\)for\(uint32_t c=0;c<32;\+\+c\)\{
(?P<counter>(?:        const uint64_t [^\n]+;\n){5})        uint32_t a,b;threefry\(k0,k1,uint32_t\(counter\),uint32_t\(counter>>32\),a,b\);
        const uint32_t uniform=uniform_f32_bits\(\(coordinate&1u\)\?b:a\);
        const uint32_t face=\(r/16\)\*512\+\(c/16\)\*256\+\(r%16\)\*16\+c%16;
        words\[face\]=uniform<(?P<keep>\d+)u\?0x3f800000u:0u;
    \}
    keep.push_back\(1\);
\}'''
    match=re.fullmatch(pattern,old);assert match,'NOT_THE_QUALIFIED_RANDOM_ACCESS_KEEP_MASK'
    counter=match['counter'];assert [x.split()[2].split('=')[0]for x in counter.splitlines()]==['row','flat','prefix','coordinate','counter']
    keep=int(match['keep']);assert 0<keep<0x3f800000
    return old,counter,keep

def counter_function(counter):
    return '''void prepare_dropout(CircularBuffer& keep,uint32_t k0,uint32_t k1,uint64_t base,uint32_t head,uint32_t qi,uint32_t ki){
    (void)keep;
    for(uint32_t cb=32;cb<37;++cb)cb_reserve_back(cb,1);
    volatile tt_l1_ptr uint32_t* lo=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(32));
    volatile tt_l1_ptr uint32_t* hi=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(33));
    volatile tt_l1_ptr uint32_t* ka=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(34));
    volatile tt_l1_ptr uint32_t* kb=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(35));
    volatile tt_l1_ptr uint32_t* odd=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(36));
    for(uint32_t r=0;r<32;++r)for(uint32_t c=0;c<32;++c){
'''+counter+'''        const uint32_t face=(r/16)*512+(c/16)*256+(r%16)*16+c%16;
        lo[face]=uint32_t(counter);hi[face]=uint32_t(counter>>32);
        ka[face]=k0;kb[face]=k1;odd[face]=coordinate&1u;
    }
    for(uint32_t cb=32;cb<37;++cb)cb_push_back(cb,1);
}'''

def compute_prefix(keep):
    inherited=sources(32,32)['compute']
    marker='\n#ifdef TRISC_MATH\nnamespace ckernel::sfpu {\ntemplate<int Iterations>\ninline void select_and_uniform6189()'
    assert inherited.count(marker)==1
    prefix=inherited[:inherited.index(marker)]
    return prefix+'''
#ifdef TRISC_MATH
namespace ckernel::sfpu {
template<int Iterations>
inline void select_and_keep_mask6269(){
 for(int i=0;i<Iterations;++i){
  const sfpi::vInt raw_a=sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
  const sfpi::vInt raw_b=sfpi::dst_reg[32].mode<sfpi::DataLayout::I32>();
  const sfpi::vInt odd=sfpi::dst_reg[64].mode<sfpi::DataLayout::I32>();
  sfpi::vUInt a=sfpi::as<sfpi::vUInt>(raw_a);
  v_if(odd!=0){a=sfpi::as<sfpi::vUInt>(raw_b);}v_endif;
  const sfpi::vUInt one_plus=(a>>9)|0x3f800000u;
  const sfpi::vFloat uniform=sfpi::as<sfpi::vFloat>(one_plus)-1.0f;
  const sfpi::vUInt bits=sfpi::as<sfpi::vUInt>(uniform);
  sfpi::vUInt mask=0u;
  v_if(bits<@KEEP@u){mask=0x3f800000u;}v_endif;
  sfpi::dst_reg[0]=sfpi::as<sfpi::vFloat>(mask);
  sfpi::dst_reg++;
 }
}
}
#endif
ALWI void keep_mask_tile6269(uint32_t idst){
 MATH(SFPU_UNARY_CALL(DST_SYNC_MODE,DST_ACCUM_MODE,select_and_keep_mask6269,(8),idst,VectorMode::RC));
}
template<uint32_t MaskCB>
ALWI void prepare_sfpu_keep_mask6269(){
 for(uint32_t cb=32;cb<37;++cb)cb_wait_front(cb,1);
 compute_kernel_hw_startup(32,32,MaskCB);
 cb_reserve_back(MaskCB,1);tile_regs_acquire();
 copy_tile_to_dst_init_short_with_dt(32,32);
 for(uint32_t cb=32;cb<36;++cb)copy_tile(cb,0,cb-32);
 threefry_words6169(0);
 copy_tile_to_dst_init_short_with_dt(36,36);copy_tile(36,0,2);
 keep_mask_tile6269(0);
 tile_regs_commit();tile_regs_wait();pack_reconfig_data_format(MaskCB);pack_tile<true>(0,MaskCB,0);
 tile_regs_release();
 for(uint32_t cb=32;cb<37;++cb)cb_pop_front(cb,1);
 cb_push_back(MaskCB,1);
}
'''.replace('@KEEP@',str(keep))

def recognize(op):
    if op['type_type']!='GenericOp':return None
    p=op['type'];program=p['program'];ks=program['kernels']
    if len(ks)!=3 or 'void prepare_dropout(CircularBuffer& keep,'not in ks[0]['source']:return None
    old,counter,keep=extract(ks[0]['source'])
    masks=set(map(int,re.findall(r'dropout_mask\((\d+)\)',ks[0]['source'])))
    assert len(masks)==1;mask=masks.pop()
    cbs=program['cbs'];formats={f['buffer_index']:f for cb in cbs for f in cb['formats']}
    assert not(set(NEW_CBS)&set(formats))and max(formats)<32
    assert formats[mask]['dtype']=='Float32'and formats[mask]['page_size']==4096
    config=ks[1]['config'];assert config['fp32_dest_acc_en']and config['math_approx_mode']
    st=re.search(r'constexpr uint32_t st=(\d+),',ks[1]['source']);assert st
    if mask==(6 if int(st[1])%2 else 7):return None # Explicit incompatible overlapping-CB contract, not a model-name rule.
    reader=ks[0]['source'].replace(old,counter_function(counter))
    compute=ks[1]['source'];pattern=r'cb_wait_front\((\d+),1\);cb_wait_front\('+str(mask)+r',1\);'
    matches=list(re.finditer(pattern,compute));calls=ks[0]['source'].count('prepare_dropout(dropout_mask,')
    assert len(matches)==calls and calls in (1,2),'MASK_PRODUCER_CONSUMER_COUNTS_DIFFER'
    for match in matches:
        tail=compute[match.end():match.end()+700]
        assert 'mul_binary_tile(0,1,0)'in tail and f'cb_pop_front({mask},1)'in tail
    compute=re.sub(pattern,lambda m:f'prepare_sfpu_keep_mask6269<{mask}>();\n    '+m[0],compute)
    prefix=compute_prefix(keep);compute=prefix+compute
    assert reader.replace(counter_function(counter),old)==ks[0]['source']
    inverse=compute[len(prefix):].replace(f'prepare_sfpu_keep_mask6269<{mask}>();\n    ','')
    assert inverse==ks[1]['source']
    return dict(reader=reader,compute=compute,writer=ks[2]['source'],old_function=old,counter=counter,
        keep_bits=keep,mask_cb=mask,mask_tiles_per_pair=calls,added_CB_indices=list(NEW_CBS),
        existing_precision_config_preserved=True,inverse_non_RNG_attention_source_exact=True)

def expected_program(op,spec):
    result=copy.deepcopy(op);program=result['type']['program']
    for kernel,role in zip(program['kernels'],('reader','compute','writer'),strict=True):kernel['source']=spec[role]
    modes=program['kernels'][1]['config']['unpack_to_dest_modes'];assert len(modes)<=37
    modes.extend(['Default']*(37-len(modes)))
    for cb in NEW_CBS:
        row=copy.deepcopy(program['cbs'][0]);row.update(total_size=4096)
        row['formats']=[dict(buffer_index=cb,dtype='UInt32',page_size=4096)];program['cbs'].append(row)
    return result
