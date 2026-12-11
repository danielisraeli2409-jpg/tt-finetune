"""Verify a cold normal-mode installation from the sealed 12-wheel set."""
import json, os, sys, sysconfig
from pathlib import Path
from importlib.metadata import distributions, version
from tt_finetune_runtime import qualified_runtime
import tt_finetune, torch
from tt_finetune.runtime.native_portable_elf_derivation import identity
from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource
from tt_finetune.runtime.native_prebuilt import load_packaged_components
from tt_finetune.runtime.native_qualified_sdk_repairs import policy_identity
assert sys.version_info[:2]==(3,12)
assert not Path('/dev/tenstorrent').exists()
assert not os.environ.get('LD_LIBRARY_PATH') and not os.environ.get('LD_PRELOAD')
assert torch.__version__=='2.11.0+cpu'
assert tt_finetune.__version__=='0.2.2'
products={d.metadata['Name'].lower().replace('_','-'):d.version for d in distributions() if d.metadata['Name'].lower().replace('_','-').startswith('tt-finetune')}
assert len(products)==12 and set(products.values())=={'0.2.2'}
sdk=qualified_runtime(); d=identity(); policy=policy_identity()
assert sdk['bundle_id']==d['derived_bundle_id']==json.loads(Path('/out/SDK_IDENTITY.json').read_text())['bundle_id']
assert 'experimental_qualification_candidate' not in policy
assert len(policy['accepted_authorities'])==2
source=NativeRuntimeSource.packaged(); proof=source.verify()
assert proof['portable_derivation']==d
_,_,runtime,_=load_packaged_components(source,proof)
root=Path(sdk['bundle_root']).resolve(); sp=Path(sysconfig.get_path('purelib')).resolve()
assert root.is_relative_to(Path('/fresh/runtime')) and sp.is_relative_to(Path('/fresh/venv'))
Path('/out/installed-paths.json').write_text(json.dumps(dict(sdk=str(root),site_packages=str(sp),products=products,runtime=runtime,policy=policy),indent=2)+'\n')
print('CLEAN UNPINNED INSTALL / COLD SDK / NORMAL POLICY: PASS',flush=True)
