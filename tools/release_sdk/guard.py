#!/usr/bin/env python3
"""Run an owned SDK build phase with provenance and resource guards."""
import datetime
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path.cwd()
(ROOT / 'logs').mkdir(exist_ok=True)
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

def process_tree(root_pid):
    processes = {}
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            fields = (path / 'stat').read_text().rpartition(')')[2].split()
            processes[int(path.name)] = (int(fields[1]), int(fields[19]),
                                         int(fields[21]) * os.sysconf('SC_PAGE_SIZE'))
        except (OSError, ValueError, IndexError):
            continue
    ordered = [root_pid] if root_pid in processes else []
    known = set(ordered)
    while True:
        added = [pid for pid, info in processes.items() if info[0] in known and pid not in known]
        if not added:
            break
        ordered.extend(added)
        known.update(added)
    return [(pid, processes[pid][1]) for pid in ordered], sum(processes[pid][2] for pid in ordered)

def signal_processes(identities, value):
    for pid, started_at in identities:
        try:
            fields = Path(f'/proc/{pid}/stat').read_text().rpartition(')')[2].split()
            if int(fields[19]) == started_at:
                os.kill(pid, value)
        except (OSError, ValueError, IndexError):
            continue

phase, *argv = sys.argv[1:]
if argv and argv[0] == "--":
    argv.pop(0)
available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                     if line.startswith('MemAvailable:'))) * 1024
free_disk = shutil.disk_usage(ROOT).free
if available < 10 * 1024**3 or free_disk < 12 * 1024**3:
    raise SystemExit('HOST 10-GiB / disk 12-GiB reserve unavailable')
started = time.monotonic()
record = dict(phase=phase, argv=argv, cwd=os.getcwd(), pid=os.getpid(),
              environment={'PYTHONDONTWRITEBYTECODE': '1'},
              start_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
              available_host_bytes=available, free_disk_bytes=free_disk)
receipt = ROOT / 'logs' / (phase + '.json')
receipt.write_text(json.dumps(record, indent=2) + '\n')
with (ROOT / 'logs' / (phase + '.log')).open('w') as output:
    child = subprocess.Popen(argv, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
    record['child_pid'] = child.pid
    receipt.write_text(json.dumps(record, indent=2) + '\n')
    stopped = False
    paused_processes = []
    last_receipt = 0
    while child.poll() is None:
        available_now = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                                 if line.startswith('MemAvailable:'))) * 1024
        disk_now = shutil.disk_usage(ROOT).free
        descendants, tree_rss = process_tree(child.pid)
        record['peak_process_tree_rss_bytes'] = max(record.get('peak_process_tree_rss_bytes', 0), tree_rss)
        record['minimum_available_host_bytes'] = min(record.get('minimum_available_host_bytes', available_now), available_now)
        record['minimum_free_disk_bytes'] = min(record.get('minimum_free_disk_bytes', disk_now), disk_now)
        if not stopped and (available_now < 10 * 1024**3 or disk_now < 12 * 1024**3):
            # Ninja gives compiler children their own process groups. Stop the
            # actual descendant tree, not merely CMake's original process group.
            signal_processes(descendants, signal.SIGSTOP)
            paused_processes, _ = process_tree(child.pid)
            signal_processes(paused_processes, signal.SIGSTOP)
            stopped = True
            record['resource_hold'] = dict(available_host_bytes=available_now, free_disk_bytes=disk_now)
            receipt.write_text(json.dumps(record, indent=2) + '\n')
        elif stopped and available_now >= 12 * 1024**3 and disk_now >= 14 * 1024**3:
            signal_processes(list(reversed(paused_processes)), signal.SIGCONT)
            paused_processes = []
            stopped = False
            record.pop('resource_hold', None)
            receipt.write_text(json.dumps(record, indent=2) + '\n')
        if time.monotonic() - last_receipt >= 30:
            receipt.write_text(json.dumps(record, indent=2) + '\n')
            last_receipt = time.monotonic()
        time.sleep(2)
    if stopped:
        signal_processes(list(reversed(paused_processes)), signal.SIGCONT)
    result = child.returncode
record.update(returncode=result, elapsed_seconds=time.monotonic()-started,
              end_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
receipt.write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record))
raise SystemExit(result)
