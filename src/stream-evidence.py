"""Run the live batch benchmark with per-second Zero3W telemetry."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def snapshot(path, names):
    return {name: (path / name).read_text().strip() for name in names if (path / name).is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ('runner', 'model', 'fixtures', 'output'):
        parser.add_argument(path, type=Path)
    parser.add_argument('--frames', type=int, required=True)
    args = parser.parse_args()
    args.output.mkdir()
    detections = args.output / 'detections'
    detections.mkdir()
    lib = Path('/opt/yolov5/lib')
    npu = Path('/sys/class/devfreq/3600000.npu')
    cpu = Path('/sys/devices/system/cpu/cpufreq')
    thermal = Path('/sys/class/thermal')

    def read_telemetry():
        return {'time_unix': time.time(),
                'npu': snapshot(npu, ('cur_freq', 'target_freq', 'governor', 'min_freq', 'max_freq')),
                'cpu': {p.name: snapshot(p, ('scaling_cur_freq', 'scaling_governor'))
                        for p in sorted(cpu.glob('policy*'))},
                'thermal': {p.name: snapshot(p, ('type', 'temp')) for p in sorted(thermal.glob('thermal_zone*'))}}

    command = [str(args.runner.resolve()), '--batch', str(args.model.resolve()), str(args.fixtures.resolve()),
               str(detections.resolve()), '1', str(args.frames), 'stream']
    env = {'PATH': '/usr/bin:/bin', 'LD_LIBRARY_PATH': str(lib), 'LANG': 'C'}
    manifest = {'command': command, 'environment': env, 'start': read_telemetry(),
                'g++': subprocess.check_output(['g++', '--version'], text=True).splitlines()[0],
                'sha256': {str(p): sha(p) for p in (args.runner, args.model, lib/'libVIPhal.so', lib/'libNBGlinker.so')},
                'inputs': {p.name: sha(p) for p in sorted(args.fixtures.glob('*.bin'))}}
    with (args.output/'results.txt').open('w') as log, (args.output/'telemetry.jsonl').open('w') as telemetry:
        proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            while True:
                telemetry.write(json.dumps(read_telemetry()) + '\n')
                telemetry.flush()
                try:
                    proc.wait(timeout=1)
                    break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=10)
    manifest.update(returncode=proc.returncode, end=read_telemetry())
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print((args.output/'results.txt').read_text().splitlines()[-1])
    raise SystemExit(proc.returncode)


if __name__ == '__main__':
    main()
