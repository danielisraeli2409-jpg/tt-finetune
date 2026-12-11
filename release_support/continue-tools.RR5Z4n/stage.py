"""Substitute only SFPI using the exact upstream Debian release. Work on private files."""
import hashlib,json,os,re,shutil,subprocess,sys,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from build_local_wheels import sdk_inventory
from runtime_resolver import canonical,validate_manifest,verify_tree
f,cache,asset,out=map(Path,sys.argv[1:]); old_id='1e8fb878444f9853424d6cb5737e544956e93fe2bc7b51e328a07dd0fec4ae5f'; prefix='toolchains/sfpi-7.71'
def sha(p):
    with Path(p).open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2,sort_keys=True)+'\n')
m=json.loads((f/'release-manifest.json').read_text())
assert m['status']=='BOUNDED_NORMAL_MODE_SMOKE_PASS' and not m['normal_mode_smoke_pending']
assert sha(f/'integrated-evidence.json')==m['normal_mode_evidence_sha256']
assert len(m['wheels'])==12
for r in m['wheels']:assert sha(f/'wheels'/r['name'])==r['sha256']
with zipfile.ZipFile(next((f/'wheels').glob('tt_finetune_runtime-*.whl'))) as z:
    manifest=json.loads(z.read('tt_finetune_runtime/_manifest.json'));ident=json.loads(z.read('tt_finetune_runtime/_identity.json'))
assert ident['bundle_id']==old_id
validate_manifest(manifest,old_id)
old=cache/old_id;verify_tree(old,manifest)
assert sha(asset)=='550304c067b198abe20020810f0f39d330f74ab28c92a21441cc1aa71eef4b0b'
assert shutil.disk_usage(out).free>=5*1024**3,'Need 5 GiB free; no existing files deleted'
save(out/'predecessor-manifest.json',manifest)
# Reuse immutable existing SDK files using hardlinks. Never patch those files.
sdk=out/'sdk';sdk.mkdir()
for p in old.iterdir():
    if p.name in ('.tt-runtime-receipt.json','__pycache__','toolchains'):continue
    subprocess.run(['cp','-al','--',str(p),str(sdk/p.name)],check=True)
(sdk/'toolchains').mkdir();shutil.copystat(old/'toolchains',sdk/'toolchains')
for p in (old/'toolchains').iterdir():
    if p.name!='sfpi-7.71':subprocess.run(['cp','-al','--',str(p),str(sdk/'toolchains'/p.name)],check=True)
# Freshly unpack only the verified archive, not the already modified SDK.
extract=out/'upstream';extract.mkdir();subprocess.run(['tar','-xJf',str(asset),'-C',str(extract),'--no-same-owner','--no-same-permissions'],check=True)
compiler= [p for p in extract.rglob('riscv-tt-elf-g++') if p.parent.name=='bin' and p.parent.parent.name=='compiler']
assert len(compiler)==1,compiler
sfpi=compiler[0].parents[2]
readme=sfpi/'README.md'
assert readme.is_file(),list(sfpi.iterdir())
text=readme.read_text();assert 'Version: 7.71.0' in text
for c in ('09c17d1bd82f','9b9e5a1adafd','83d1476846b5','5e5e51f1dc56'):assert c in text,c
for c in ("09c17d1bd82f","9b9e5a1adafd","83d1476846b5","5e5e51f1dc56"):assert c in (old/prefix/"README.md").read_text(),c
# cp -a preserves symlinks; this tree is independent of the prior SDK.
subprocess.run(['cp','-a','--',str(sfpi),str(sdk/prefix)],check=True)
up=sdk_inventory(sdk)
# Hash and permissions of all files outside SFPI must match the sealed old SDK.
def comparable(rows):return {r['path']:{k:v for k,v in r.items() if k!='mtime_ns'} for r in rows if r['path']!=prefix and not r['path'].startswith(prefix+'/')}
assert comparable(up)==comparable(manifest['entries']),'Unexpected non-SFPI SDK change'
verify_tree(sdk,{'entries':up},receipt=False)
save(out/'sfpi-upstream-inventory.json',[x for x in up if x['path']==prefix or x['path'].startswith(prefix+'/')])
print('EXACT DEBIAN ASSET AND FOUR SOURCE REVISIONS; ALL NON-SFPI SDK CONTENT EXACT',flush=True)
