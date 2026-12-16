"""Check actual installed x86-64 ELF dependency graph and policy symbols.
Not a replacement for PEP 600 maintainer compatibility judgment.
"""
import collections, json, os, re, subprocess
from pathlib import Path
import auditwheel
from elftools.elf.elffile import ELFFile
import argparse
parser = argparse.ArgumentParser(description=__doc__)
for item in ("site_packages", "bundles", "report"):
    parser.add_argument(item,type=Path)
args=parser.parse_args()
if not __debug__:
    raise ValueError("This audit requires enabled assertions")
sp=args.site_packages.resolve(strict=True)
identity=json.loads((sp/'native_engine/_deferred_identity.json').read_text())
sdk=(args.bundles/identity['primary']).resolve(strict=True)
deferred=(args.bundles/identity['deferred']).resolve(strict=True)
paths=[sdk,deferred,sp/'native_engine',sp/'tt_finetune']
policy_path=Path(auditwheel.__file__).parent/'policy/manylinux-policy.json'
policy=next(x for x in json.loads(policy_path.read_text()) if x['name']=='manylinux_2_39')
allowed=set(policy['lib_whitelist'])|{'ld-linux-x86-64.so.2'}
versions={k+'_'+v for k,vs in policy['symbol_versions']['x86_64'].items() for v in vs}
# Torch is an explicit installation prerequisite; never treat arbitrary host libs as allowed.
torch_lib=sp/'torch/lib'; torch_names={'libc10.so','libtorch.so','libtorch_cpu.so','libtorch_python.so'}
search=[sdk/'site-packages/pjrt_plugin_tt/lib64',sdk/'site-packages/pjrt_plugin_tt.libs',sdk/'compat',sdk/'compat/host',torch_lib]
absolute_paths=[]
rows=[]; errors=[]; external=set(); sonames=collections.defaultdict(set); isa=[]; seen=set()
for root in paths:
    family="deferred" if root==deferred else "base"
    resolved_search=([deferred/'lib64'] if family=="deferred" else [])+search
    env=dict(PATH='/usr/bin:/bin',LC_ALL='C',LD_LIBRARY_PATH=':'.join(map(str,resolved_search)))
    for f in sorted(root.rglob('*')):
        if not f.is_file():continue
        p=f.resolve()
        if p in seen:continue
        seen.add(p)
        with p.open('rb') as stream:
            if stream.read(4)!=b'\x7fELF':continue
            stream.seek(0); elf=ELFFile(stream)
            if elf['e_machine']!='EM_X86_64':continue
            dyn=next((s for s in elf.iter_segments() if s['p_type']=='PT_DYNAMIC'),None)
            if dyn is None:continue
            tags=list(dyn.iter_tags()); needed=[t.needed for t in tags if t.entry.d_tag=='DT_NEEDED']
            soname=next((t.soname for t in tags if t.entry.d_tag=='DT_SONAME'),None)
            if soname:sonames[family+':'+soname].add(str(p))
            for tag in tags:
                if tag.entry.d_tag in ('DT_RPATH','DT_RUNPATH'):
                    value=getattr(tag,'rpath',None) or getattr(tag,'runpath','')
                    if any(item.startswith('/') for item in value.split(':')):
                        absolute_paths.append(dict(path=str(p),search=value))
            ver=[]; sec=elf.get_section_by_name('.gnu.version_r')
            if sec:
                for obj,aux in sec.iter_versions():
                    for a in aux:ver.append((obj.name,a.name))
        try:
            proc=subprocess.run(['ldd',str(p)],env=env,capture_output=True,text=True,timeout=60)
            text=proc.stdout+proc.stderr
            assert proc.returncode==0 and 'not found' not in text.lower(),text
            resolved={}
            for line in text.splitlines():
                m=re.match(r'^\s*(\S+)\s*=>\s*(/\S+)',line)
                if m:resolved[m[1]]=Path(m[2]).resolve(strict=True);continue
                m=re.match(r'^\s*(/\S+)\s+\(',line)
                if m:resolved[Path(m[1]).name]=Path(m[1]).resolve(strict=True)
            for n in needed:
                assert n in resolved,('unresolved direct',n)
                target=resolved[n]
                if any(target.is_relative_to(r) for r in paths):continue
                if n in torch_names and target.is_relative_to(torch_lib):external.add('torch:'+n);continue
                assert n in allowed and not target.is_relative_to(sp),('unexpected external',n,str(target))
                external.add(n)
            for lib,v in ver:
                if lib in allowed:
                    assert v in versions,('symbol outside 2.39 policy',lib,v)
            # A declared non-baseline ISA is a real compatibility issue; absence
            # of such a note does not prove arbitrary machine code is baseline.
            notes=subprocess.check_output(['readelf','-W','-n',str(p)],text=True,stderr=subprocess.DEVNULL)
            for line in notes.splitlines():
                if 'x86 ISA needed:' in line and re.search(r'x86-64-v[234]',line):isa.append(dict(path=str(p),note=line.strip()))
            rows.append(dict(path=str(p),needed=needed,soname=soname,version_requirements=ver))
        except Exception as ex:errors.append(dict(path=str(p),error=str(ex)))
        if (len(rows)+len(errors))%30==0:print('ELF checked:',len(rows)+len(errors),flush=True)
# Identical copies of an ELF may share a SONAME; distinct content with the same
# name in the coordinated runtime is a conflict to review.
import hashlib
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
collisions={n:sorted(ps) for n,ps in sonames.items() if len(ps)>1 and len({sha(p) for p in ps})>1}
report=dict(scope='COLD_INSTALLED_HOST_ELF_AND_VERSION_POLICY',glibc_policy='manylinux_2_39_x86_64',count=len(rows)+len(errors),passed=len(rows),failures=errors,external=sorted(external),soname_conflicts=collisions,nonbaseline_ISA_notes=isa,absolute_paths=absolute_paths,rows=rows,full_manylinux_guarantee=False)
args.report.write_text(json.dumps(report,indent=2)+'\n')
print('ELF AUDIT:',report['passed'],'/',report['count'],'failures:',len(errors),flush=True)
print('EXTERNAL:',', '.join(sorted(external)),flush=True)
print('SONAME CONFLICTS:',len(collisions),'NONBASELINE ISA NOTES:',len(isa),flush=True)
if not all(any(Path(row['path']).is_relative_to(root) for row in rows+errors) for root in (sdk,deferred,sp/'tt_finetune')):
    raise ValueError("No runtime images in a mandatory installation root")
if errors or collisions or isa or absolute_paths:
    raise SystemExit("Open ELF findings in "+str(args.report))
