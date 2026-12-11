"""Reseal only the substituted SFPI tree. Preserve all historical evidence."""
import base64,copy,csv,hashlib,io,json,os,shutil,sys,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from build_local_wheels import sdk_inventory,make_sdk_stream,elf_identity,PAYLOAD_BYTES
from runtime_resolver import canonical,validate_manifest,verify_tree,ensure_bundle
f,gate,out=map(Path,sys.argv[1:]);sdk=out/'sdk'
def read(p):return json.loads(Path(p).read_text())
def enc(v):return (json.dumps(v,indent=2,sort_keys=True)+'\n').encode()
def sha(p):
    with Path(p).open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def digest(b):return hashlib.sha256(b).hexdigest()
def rec(h):return 'sha256='+base64.urlsafe_b64encode(h.digest()).decode().rstrip('=')
old=read(out/'predecessor-manifest.json');old_id=hashlib.sha256(canonical(old)).hexdigest();validate_manifest(old,old_id)
assert old_id=='1e8fb878444f9853424d6cb5737e544956e93fe2bc7b51e328a07dd0fec4ae5f'
receipt=read(out/'sfpi-replacement.json');assert receipt['same_four_source_revisions'] and receipt['target_text_exact_for_two_probes']
entries=sdk_inventory(sdk);prefix=old['qualified_runtime']['sfpi_root']
previous_audit=read(gate/'abi-final.json')
assert previous_audit['count']==previous_audit['passed']==149 and not previous_audit['failures'] and not previous_audit['soname_conflicts']
assert len(previous_audit['nonbaseline_ISA_notes'])==47 and all('/'+prefix+'/' in x['path'] for x in previous_audit['nonbaseline_ISA_notes'])
expected_non_sfpi=sum('/'+prefix+'/' not in x['path'] for x in previous_audit['rows'])
(out/'expected-elf-inventory.json').write_bytes(enc(dict(non_sfpi=expected_non_sfpi,sfpi=receipt['host_elf_count'],total=expected_non_sfpi+receipt['host_elf_count'])))
def is_sfpi(n):return n==prefix or n.startswith(prefix+'/')
def non(rows):return {r['path']:{k:v for k,v in r.items() if k!='mtime_ns'} for r in rows if not is_sfpi(r['path'])}
assert non(entries)==non(old['entries'])
verify_tree(sdk,{'entries':entries},receipt=False)
archive,s=make_sdk_stream(sdk,entries,out/'stream');assert sdk_inventory(sdk)==entries
parts=[];partpaths={}
# Keep the same six package names. Choose equal bounded sizes if the compression
# changes sufficiently to require a different partition width.
n=len(old['parts']);size=(s['bytes']+n-1)//n;assert 0<size<=PAYLOAD_BYTES
with archive.open('rb') as h:
    for prior in old['parts']:
        p=out/('part-%03d.bin'%prior['index']);data=h.read(size);assert data
        p.write_bytes(data);parts.append(dict(prior,bytes=len(data),sha256=sha(p)));partpaths[prior['package']]=p
    assert not h.read(1)
q=copy.deepcopy(old['qualified_runtime']);g=sdk/q['sfpi_compiler'];q['sfpi_compiler_sha256']=sha(g)
assert q['sfpi_compiler_sha256']==receipt['compiler_checks']['debian']['compiler_sha256']
q['sfpi_version']=receipt['compiler_checks']['debian']['version'];q['selected_ELF_dependency_evidence']['private_SFPI_compiler']=elf_identity(g)
manifest=copy.deepcopy(old);manifest.update(entries=entries,unpacked_file_bytes=sum(x.get('bytes',0) for x in entries),parts=parts,archive_bytes=s['archive_bytes'],compressed_bytes=s['bytes'],source_sdk_inventory_sha256=s['inventory_sha256'],qualified_runtime=q)
manifest['sfpi_substitution']=dict(predecessor_bundle_id=old_id,receipt_sha256=sha(out/'sfpi-replacement.json'),scope='SFPI_ONLY; bounded host target-code comparison',manylinux_certified=False)
new_id=digest(canonical(manifest));validate_manifest(manifest,new_id)
(out/'SDK_MANIFEST.json').write_bytes(enc(manifest));(out/'SDK_IDENTITY.json').write_bytes(enc({'bundle_id':new_id}))
# Preserve the old derivation document and old release receipts bit-for-bit.
engine,=(f/'wheels').glob('tt_finetune_engine-*.whl');root='tt_finetune/';dp=root+'_resources/portable-elf-derivation.json';pre=root+'_resources/portable-elf-derivation-predecessor.json';rp=root+'_resources/sfpi-substitution.json';py=root+'runtime/native_portable_elf_derivation.py';pol=root+'runtime/native_portable_release_policy.py'
with zipfile.ZipFile(engine) as z:
    raw=z.read(dp);h=digest(raw);assert h=='312f65ef806a03ef5b1a16f9e1cc7631a3277bf1302eb01177ef9575bf9eea41'
    d=json.loads(raw);assert d['derived_bundle_id']==old_id
    d['rows']={k:v for k,v in d['rows'].items() if not k.startswith('sdk/'+prefix+'/')}
    d['derived_bundle_id']=new_id
    d['sfpi_substitution']={'predecessor_derivation_sha256':h,'predecessor_bundle_id':old_id,'receipt_sha256':sha(out/'sfpi-replacement.json'),'receipt_path':rp[len(root):]}
    # The earlier report hashes continue to refer to the earlier stage only.
    d['historical_elf_report_scope']='PREDECESSOR_BUNDLE; all non-SFPI ELF bytes unchanged'
    nr=enc(d);nh=digest(nr);s1=z.read(py).decode();assert s1.count(h)==1;s1=s1.replace(h,nh)
    # Verify the separate substitution receipt in the normal live authority.
    seam='    if os.environ.get(FLAG) != "1":'
    assert s1.count(seam)==1
    s1=s1.replace(seam,'''    transition = result["sfpi_substitution"]
    prior = root / "_resources/portable-elf-derivation-predecessor.json"
    receipt = root / transition["receipt_path"]
    if (sha(prior) != transition["predecessor_derivation_sha256"]
            or json.loads(prior.read_bytes())["derived_bundle_id"] != transition["predecessor_bundle_id"]
            or sha(receipt) != transition["receipt_sha256"]
            or json.loads(receipt.read_bytes())["target_text_exact_for_two_probes"] is not True):
        raise ValueError("SFPI substitution evidence changed")
'''+seam)
    s2=z.read(pol).decode();assert h in s2
    # _load continues checking original regression receipts against their
    # ORIGINAL derivation hash. Explicitly bind them to this successor.
    seam2='def release_admitted(package=None):\n';assert s2.count(seam2)==1
    s2=s2.replace(seam2,seam2+f'''    root = _root(package)
    prior = root / "_resources/portable-elf-derivation-predecessor.json"
    successor = root / "_resources/portable-elf-derivation.json"
    if (hashlib.sha256(prior.read_bytes()).hexdigest() != DERIVATION_SHA
            or hashlib.sha256(successor.read_bytes()).hexdigest() != {nh!r}):
        raise ValueError("Bounded release SFPI successor identity changed")
''')
    compile(s1,py,'exec');compile(s2,pol,'exec')
    patch={dp:nr,pre:raw,rp:(out/'sfpi-replacement.json').read_bytes(),py:s1.encode(),pol:s2.encode()}
    for n in (pre,rp):assert n not in z.namelist()
for n,b in patch.items():p=out/'source-patch'/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
# Include the exact notices already downloaded in the distribution review;
# missing optional NOTICE is not invented. Not a legal clearance.
notices={}
for row in read(gate/'exact-upstream-notices.json'):
    if row['status']=='FETCHED':
        p=gate/'source-publication/upstream-notices'/row['repo']/row['file'];assert sha(p)==row['sha256']
        notices['third-party/'+row['repo']+'/'+row['file']]=p.read_bytes()
    else:assert row['status']=='HTTP_404' and row['repo']=='tt-mlir' and row['file']=='NOTICE',row
assert len(notices)==8
for p in (out/'extra-host-licenses').rglob('*'):
    if p.is_file():
        notices[
            'third-party/sfpi-host/'+
            p.relative_to(out/'extra-host-licenses').as_posix()
        ]=p.read_bytes()

wheels=out/'wheels';wheels.mkdir();results=[]
def repack(src,dst,edits,add_notices=False):
    edits=dict(edits)
    with zipfile.ZipFile(src) as zi,zipfile.ZipFile(dst,'w',allowZip64=True) as zo:
        record,=[n for n in zi.namelist() if n.endswith('.dist-info/RECORD')];di=record.rsplit('/',1)[0];meta=di+'/METADATA'
        prev={n:(h,s) for n,h,s in csv.reader(zi.read(record).decode().splitlines())};assert set(prev)==set(zi.namelist())
        if add_notices:
            header,sep,body=zi.read(meta).decode().partition('\n\n');assert sep
            for n,b in notices.items():
                path=di+'/licenses/'+n
                if path in prev:assert zi.read(path)==b
                else:edits[path]=b;header+='\nLicense-File: '+n
            edits[meta]=(header+'\n\n'+body).encode()
        rows=[]
        def put(info,value):
            h=hashlib.sha256();size=0
            with (value.open('rb') if isinstance(value,Path) else io.BytesIO(value) if value is not None else zi.open(info.filename)) as r,zo.open(copy.copy(info),'w',force_zip64=False) as w:
                while chunk:=r.read(1024*1024):w.write(chunk);h.update(chunk);size+=len(chunk)
            result=(rec(h),str(size))
            if value is None:assert prev[info.filename]==result,info.filename
            rows.append([info.filename,*result])
        for info in zi.infolist():
            if info.filename!=record:put(info,edits.get(info.filename))
        for n in sorted(set(edits)-set(prev)):
            info=zipfile.ZipInfo(n);info.create_system=3;info.external_attr=0o100644<<16;info.compress_type=zipfile.ZIP_DEFLATED;put(info,edits[n])
        b=io.StringIO();csv.writer(b,lineterminator='\n').writerows(rows+[[record,'','']]);zo.writestr(zi.getinfo(record),b.getvalue().encode())
    assert dst.stat().st_size<100_000_000
    with zipfile.ZipFile(dst) as z:
        rows=list(csv.reader(z.read(record).decode().splitlines()));assert len(rows)==len(z.namelist()) and {x[0] for x in rows}==set(z.namelist())
        for n,h,s in rows:
            if n==record:continue
            with z.open(n) as r:assert rec(hashlib.file_digest(r,'sha256'))==h and z.getinfo(n).file_size==int(s)
for p in sorted((f/'wheels').glob('*.whl')):
    dst=wheels/p.name;name=p.name.split('-0.2.2-',1)[0];edits={}
    if name=='tt_finetune_runtime':edits={'tt_finetune_runtime/_manifest.json':canonical(manifest)+b'\n','tt_finetune_runtime/_identity.json':canonical({'bundle_id':new_id})+b'\n'}
    elif name in partpaths:edits={name+'/payload.bin':partpaths[name]}
    elif p==engine:edits=patch
    if edits:repack(p,dst,edits,True)
    else:os.link(p,dst)
    results.append(dict(name=dst.name,sha256=sha(dst),bytes=dst.stat().st_size))
    print('SEALED',dst.name,dst.stat().st_size,flush=True)
assert len(results)==12
# Cold reconstruction from the actual new wheels with the original resolver.
class Member:
    def __init__(self,p,n):self.z=zipfile.ZipFile(p);self.f=self.z.open(n)
    def read(self,n):return self.f.read(n)
    def close(self):self.f.close();self.z.close()
def opener(part):
    p,=wheels.glob(part['package']+'-0.2.2-*.whl');return Member(p,part['package']+'/'+part['resource'])
newroot=ensure_bundle(manifest,new_id,cache_base=out/'runtime-cache',opener=opener);verify_tree(newroot,manifest)
(out/'release-manifest.json').write_bytes(enc(dict(status='SFPI_SUCCESSOR_PRIVATE_CANDIDATE',previous_bundle=old_id,new_bundle=new_id,previous_normal_mode_evidence_sha256=sha(f/'integrated-evidence.json'),wheels=results,manylinux_certified=False,redistribution_clearance=False)))
print('SDK RECONSTRUCTION EXACT; ALL OTHER SDK AND ENGINE ELF BYTES UNCHANGED',new_id,flush=True)
