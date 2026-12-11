"""Only patch the new toolchain's x86 host ELF dependencies. Run in Ubuntu audit container."""
import hashlib,json,os,re,shutil,subprocess
from pathlib import Path
from elftools.elf.elffile import ELFFile
from auditwheel import __file__ as auditwheel_file
q=Path('/out');sdk=q/'sdk';sfpi=sdk/'toolchains/sfpi-7.71';old=Path('/old');tool=Path('/patch-tool');report=Path('/old-report.json')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run(argv,**kw):return subprocess.check_output([str(x) for x in argv],text=True,stderr=subprocess.STDOUT,timeout=90,**kw)
def info(p):
    with p.open('rb') as f:
        if f.read(4)!=b'\x7fELF':return
        f.seek(0);e=ELFFile(f)
        if e['e_machine']!='EM_X86_64':return
        dyn=next((s for s in e.iter_segments() if s['p_type']=='PT_DYNAMIC'),None)
        if dyn is None:return
        tags=list(dyn.iter_tags());rp=[];init={}
        for t in tags:
            k=t.entry.d_tag
            if k in ('DT_RPATH','DT_RUNPATH'):rp.extend((t.rpath if k=='DT_RPATH' else t.runpath).split(':'))
            sections={'DT_INIT':'.init','DT_FINI':'.fini','DT_INIT_ARRAY':'.init_array','DT_FINI_ARRAY':'.fini_array','DT_PREINIT_ARRAY':'.preinit_array'}
            if k in sections:
                sec=e.get_section_by_name(sections[k]);assert sec is not None,(p,k)
                offset=int(t.entry.d_ptr)-int(sec['sh_addr']);assert 0<=offset<int(sec['sh_size']),(p,k,offset)
                init[k]=offset
        return dict(needed=[t.needed for t in tags if t.entry.d_tag=='DT_NEEDED'],soname=next((t.soname for t in tags if t.entry.d_tag=='DT_SONAME'),None),rpaths=rp,init=init,
          text={s.name:hashlib.sha256(s.data()).hexdigest() for s in e.iter_sections() if int(s['sh_flags'])&4 and s['sh_type']!='SHT_NOBITS'})
assert run([tool,'--version']).strip()=='patchelf 0.19.3'
policy=next(x for x in json.loads((Path(auditwheel_file).parent/'policy/manylinux-policy.json').read_text()) if x['name']=='manylinux_2_39')
allowed=set(policy['lib_whitelist'])|{'ld-linux-x86-64.so.2'}
providers={}
for r in json.loads(report.read_text())['files']:
    if not r['path'].startswith('sdk/compat/host/'):continue
    p=q/r['path'];assert sha(p)==r['derived_sha256']
    n=r['derived_soname'];assert (p.parent/n).resolve()==p.resolve()
    providers[r['original_soname']]=(n,p.parent)
files={p:info(p) for p in sorted(sfpi.rglob('*')) if p.is_file() and not p.is_symlink()};files={p:v for p,v in files.items() if v is not None}
assert len(files)>=47,len(files)
known=allowed | set(providers) | {
    a['soname'] for a in files.values() if a['soname']
}
missing={n for a in files.values() for n in a['needed']}-known
extra={}

packages={
    'libzstd.so.1':'libzstd1',
    'libtinfo.so.6':'libtinfo6',
    'libncursesw.so.6':'libncursesw6',
    'libncurses.so.6':'libncurses6',
    'liblzma.so.5':'liblzma5',
    'libbz2.so.1.0':'libbz2-1.0',
    'libisl.so.23':'libisl23',
    'libreadline.so.8':'libreadline8t64',
    'libexpat.so.1':'libexpat1',
    'libxml2.so.2':'libxml2',
    'libffi.so.8':'libffi8',
    'libxxhash.so.0':'libxxhash0',
    'liblz4.so.1':'liblz4-1',
    'libedit.so.2':'libedit2'
}

updated=False

while missing:
    n=min(missing)
    missing.remove(n)
    if n in known:
        continue

    def locate():
        return [
            Path(line.split('=>',1)[1].strip())
            for line in run(['/sbin/ldconfig','-p']).splitlines()
            if line.strip().startswith(n+' ')
            and 'x86-64' in line and '=>' in line
        ]

    matches=locate()

    if not matches:
        assert n in packages,(
            'Unmapped dependency',n,sorted(missing)
        )
        if not updated:
            subprocess.run(['apt-get','update','-qq'],check=True)
            updated=True

        subprocess.run([
            'apt-get','install','-y','-qq',
            '--no-install-recommends',packages[n]
        ],check=True)

        matches=locate()

    assert len({p.resolve() for p in matches})==1,(n,matches)

    p=matches[0].resolve()
    a=info(p)
    assert a and a['soname']==n,(n,p)

    extra[n]=(matches[0],p)
    known.add(n)
    missing.update(set(a['needed'])-known)

print('ALL NEW SFPI HOST DEPENDENCIES:',sorted(extra),flush=True)

lic=q/'extra-host-licenses'
src=q/'extra-host-sources'
lic.mkdir()
src.mkdir()

added=[]
source_packages=set()

for n,(link,p) in sorted(extra.items()):
    owners=set()
    for path in {str(link),str(p),str(p).removeprefix('/usr')}:
        r=subprocess.run(
            ['dpkg-query','-S',path],
            text=True,capture_output=True
        )
        if r.returncode==0:
            owners.update(
                line.split(': ',1)[0]
                for line in r.stdout.splitlines()
            )

    assert len(owners)==1,(n,owners)
    pkg=owners.pop()

    binary,version,source,sv=run([
        'dpkg-query','-W',
        '-f=${binary:Package}\t${Version}\t${source:Package}\t${source:Version}',
        pkg
    ]).split('\t')

    assert source and sv

    target=sfpi/'host-libs'/n
    target.parent.mkdir(exist_ok=True)
    shutil.copy2(p,target)
    files[target]=info(target)

    name=binary.split(':')[0]
    copyright=Path('/usr/share/doc')/name/'copyright'
    assert copyright.is_file(),copyright

    dest=lic/name/'copyright'
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(copyright,dest)

    for common in Path('/usr/share/common-licenses').iterdir():
        if common.is_file() and (
            'common-licenses/'+common.name
        ) in copyright.read_text(errors='replace'):
            shutil.copy2(common,lic/name/common.name)

    source_packages.add((source,sv))
    added.append(dict(
        soname=n,package=binary,version=version,
        source=source,source_version=sv,
        original_sha256=sha(target),
        copyright_sha256=sha(dest)
    ))

if source_packages:
    for p in Path('/etc/apt/sources.list.d').glob('*.sources'):
        s=p.read_text()
        p.write_text(re.sub(
            r'^Types:[ \t]+deb[ \t]*$',
            'Types: deb deb-src',s,flags=re.M
        ))

    p=Path('/etc/apt/sources.list')
    if p.is_file():
        lines=[
            line.replace('deb ','deb-src ',1)
            for line in p.read_text().splitlines()
            if line.startswith('deb ')
        ]
        if lines:
            Path('/etc/apt/sources.list.d/ttf-source.list').write_text(
                '\n'.join(lines)+'\n'
            )

    subprocess.run(['apt-get','update','-qq'],check=True)

source_status=[]

for source,sv in sorted(source_packages):
    p=src/source
    p.mkdir()

    r=subprocess.run([
        'apt-get','source','--download-only',source+'='+sv
    ],cwd=p)

    source_status.append(dict(
        source=source,version=sv,
        downloaded=r.returncode==0 and bool(list(p.glob('*.dsc')))
    ))

(q/'extra-host-provenance.json').write_text(
    json.dumps(
        dict(libraries=added,sources=source_status),
        indent=2
    )+'\n'
)

print('NEW SOURCE STATUS:',source_status,flush=True)

# Namespaced plugin SONAMEs remain explicitly loadable by the original path.
local={}
for p,v in files.items():
    if not v['soname']:continue
    oldname=v['soname'];assert oldname not in local
    name=oldname.split('.so',1)[0]+'-ttf-sfpi-'+sha(p)[:20]+'.so'+oldname.split('.so',1)[1] if '.so' in oldname else oldname+'-ttf-sfpi-'+sha(p)[:20]
    local[oldname]=(name,p)
# Plan before modifying; a missing new dependency stops rather than guessing.
changes=[]
for p,a in files.items():
    replacements={};paths=[v for v in a['rpaths'] if v.startswith(('$ORIGIN','${ORIGIN}'))]
    for n in a['needed']:
        if n in providers:new,dir=providers[n]
        elif n in local:new,t=local[n];dir=t.parent
        elif n in allowed:continue
        else:raise RuntimeError(f'New upstream SFPI dependency not in the verified package: {p.relative_to(sfpi)} -> {n}')
        replacements[n]=new;paths.append('$ORIGIN/'+os.path.relpath(dir,p.parent))
    args=[]
    for n,new in replacements.items():args.extend(['--replace-needed',n,new])
    if a['soname']:args.extend(['--set-soname',local[a['soname']][0]])
    paths=list(dict.fromkeys(paths))
    if paths!=a['rpaths']:args.extend(['--set-rpath',':'.join(paths)] if paths else ['--remove-rpath'])
    before=sha(p)
    if args:
        # Break intra-toolchain hardlinks before patching. Preserve file mode.
        tmp=p.with_name(p.name+'.ttf-pending');assert not tmp.exists();shutil.copy2(p,tmp);os.replace(tmp,p)
        run([tool,*args,p]);b=info(p)
        assert b['text']==a['text'] and b['init']==a['init'],('Executable sections or init pointers changed',p)
        assert b['needed']==[replacements.get(n,n) for n in a['needed']]
        if a['soname']:assert b['soname']==local[a['soname']][0]
        changes.append(dict(path=str(p.relative_to(sdk)),upstream_sha256=before,sha256=sha(p),replacements=replacements,soname=b['soname'],executable_sections_exact=True,init_offsets_exact=True))
    notes=run(['readelf','-W','-n',p]);assert not any('x86 ISA needed:' in l and re.search(r'x86-64-v[234]',l) for l in notes.splitlines()),p
# Only if an actual consumer needs a renamed local plugin, add its filename alias.
for n,(name,p) in local.items():
    if any(n in a['needed'] for a in files.values()):
        alias=p.with_name(name);assert not alias.exists() and not alias.is_symlink();alias.symlink_to(p.name)
# Test the compiler and linker with no LD_LIBRARY_PATH, then compare target output
# against the prior Fedora toolchain, without modifying either SDK's machine code.
env=dict(os.environ,LC_ALL='C');env.pop('LD_LIBRARY_PATH',None);env.pop('LD_PRELOAD',None)
work=q/'compiler-check';work.mkdir()
src=work/'probe.cpp';src.write_text('extern "C" int ttf_probe(int x) { return x * 7 + 3; }\n')
results={}
for name,root in [('old',old/'toolchains/sfpi-7.71'),('debian',sfpi)]:
    bin=root/'compiler/bin';g=bin/'riscv-tt-elf-g++';ver=run([g,'--version'],env=env).splitlines()[0];assert '7.71.0' in ver and '15.1.0' in ver
    outputs=[]
    for lto in (False,True):
        dest=work/(name+('-lto' if lto else '')+'.elf');raw=dest.with_suffix('.bin')
        run([g,'-O2','-mcpu=tt-bh','-ffreestanding','-fno-exceptions','-fno-rtti','-nostdlib','-Wl,-e,ttf_probe','-Wl,--build-id=none',*(['-flto'] if lto else []),src,'-o',dest],env=env)
        with dest.open('rb') as f:assert ELFFile(f)['e_machine']=='EM_RISCV'
        run([bin/'riscv-tt-elf-objcopy','-O','binary','-j','.text',dest,raw],env=env);assert raw.stat().st_size>0;outputs.append(sha(raw))
    results[name]=dict(version=ver,compiler_sha256=sha(g),target_text_sha256=outputs)
assert results['old']['target_text_sha256']==results['debian']['target_text_sha256'],results
(q/'sfpi-replacement.json').write_text(json.dumps(dict(schema='TTF_SFPI_OFFICIAL_DEBIAN_SUBSTITUTION_V1',asset_sha256='550304c067b198abe20020810f0f39d330f74ab28c92a21441cc1aa71eef4b0b',same_four_source_revisions=True,host_elf_count=len(files),changes=changes,compiler_checks=results,target_text_exact_for_two_probes=True,full_numerical_qualification=False),indent=2,sort_keys=True)+'\n')
print('SFPI DEBIAN: HOST COMPILER + LINKER + LTO TARGET TEXT EXACT; PATCHED',len(changes),flush=True)
