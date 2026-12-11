"""Seal and host-test only the proved generic reporting follow-up.

No new worktree/branch, model load, hardware job, math change or old overwrite.
The complete pre-change dirty tree is already preserved read-only. This seal
identifies CURRENT source; source178 silicon evidence is not relabeled179.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

BASE = Path('/home/danielisraeli/model_zoo')
SOURCE = BASE/'tt-finetune-release'
ROOT = BASE/'reference-system-20261011/reporting-source179-host-001'
PREVIOUS = BASE/'dense-input-owner-provenance-20261012.F18jLgSB/SOURCE_178.json'
CHANGES = {'tt_finetune/runtime/torch_xla_ops.py', 'tests/test_torch_xla_loss_reporting.py'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(4<<20), b''): h.update(part)
    return h.hexdigest()


def inventory(root):
    values = {}
    for folder in ('tt_finetune','blackhole_training','blacksmith','tests'):
        for directory, dirs, files in os.walk(root/folder):
            dirs[:] = [n for n in dirs if n not in {'_runtime','_resources','generated','__pycache__'}]
            for name in files:
                path = Path(directory)/name
                if path.suffix in {'.py','.cpp','.h','.hpp','.json','.yaml'}:
                    values[str(path.relative_to(root))] = sha(path)
    return values


def save(path, value):
    with path.open('x') as stream: json.dump(value,stream,indent=2,sort_keys=True);stream.write('\n')


def main():
    ROOT.mkdir(exist_ok=False)
    old = json.loads(PREVIOUS.read_text())
    current = inventory(SOURCE)
    assert {n for n in set(current)|set(old['inventory']) if current.get(n)!=old['inventory'].get(n)} == CHANGES
    baseline = BASE/'parallel-development-20261013/baseline/source'
    assert inventory(baseline)==old['inventory']
    proof = BASE/'reference-system-20261011/codegen-350m-mono-source178-compiler-first-original-003/LOSS_REPORTING_QUALIFICATION.json'
    evidence = json.loads(proof.read_text())
    assert evidence['unchanged'] and all(evidence['checks'].values()) and evidence['reference_workflow_ATen_gate_PASS']
    value = dict(source=str(SOURCE),inventory=current,
        sha256=hashlib.sha256(json.dumps(current,sort_keys=True).encode()).hexdigest(),
        previous_sha256=old['sha256'],changed_owned_files=sorted(CHANGES),
        reporting_only=True,numerical_kernels_and_native_training_unchanged=True,
        full_previous_dirty_source_preserved=str(baseline),source178_proof=str(proof),source178_proof_sha256=sha(proof),
        source179_silicon_NOT_claimed=True,new_model_accuracy_NOT_claimed=True)
    save(ROOT/'SOURCE_179.json',value)
    for name in CHANGES:
        target = ROOT/'executed_source'/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(SOURCE/name,target)
    shutil.copy2(Path(__file__),ROOT/'executed_controller.py')
    tests = ['tests/test_torch_xla_loss_reporting.py','tests/test_safe_native_evolving_comparison.py']
    command = [str(BASE/'qwen-continuation-20260927.EAkvlwzp/venv/bin/python'),'-B','-m','pytest',
        '-q','-p','no:cacheprovider','--basetemp',str(ROOT/'pytest-temp'),*tests]
    environment = dict(os.environ,PYTHONPATH=str(SOURCE),PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',
        PJRT_DEVICE='CPU',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',TMPDIR=str(ROOT))
    started = time.time()
    with (ROOT/'test.log').open('x') as log:
        result = subprocess.run(command,cwd=SOURCE,env=environment,stdout=log,stderr=subprocess.STDOUT)
    unchanged = inventory(SOURCE)==current
    save(ROOT/'RESULT.json',dict(command=command,exit_code=result.returncode,elapsed_seconds=time.time()-started,
        source_sha256=value['sha256'],source_unchanged_during_tests=unchanged,log_sha256=sha(ROOT/'test.log'),
        scope='host scalar reader/order/signed-zero/training-graph and unchanged strict evolving-evidence gates',
        no_hardware_or_model_training=True,numerical_acceptance_NOT_claimed=True))
    print('SOURCE179',value['sha256'],'HOST_EXIT',result.returncode,flush=True)
    assert unchanged and result.returncode==0


if __name__=='__main__':main()
