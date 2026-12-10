"""Expand the validated holdout tensors into a rotating throughput workload."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np


source, destination = map(Path, sys.argv[1:])
destination.mkdir()
samples = []
hashes = set()
for path in sorted(source.glob('*.bin')):
    rgb = np.fromfile(path, np.uint8).reshape(640, 640, 3)
    for shift in (-16, -8, 0, 16):
        raster = np.full_like(rgb, 114)
        start = max(0, shift)
        first = max(0, -shift)
        width = 640 - abs(shift)
        raster[:, start:start+width] = rgb[:, first:first+width]
        data = raster.tobytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest in hashes:
            raise ValueError(f'duplicate throughput input from {path}')
        hashes.add(digest)
        name = f'{len(samples):03d}.bin'
        (destination/name).write_bytes(data)
        samples.append({'file': name, 'holdout': path.name, 'horizontal_shift_px': shift, 'sha256': digest})
(destination/'manifest.json').write_text(json.dumps(samples, indent=2) + '\n')
print(f'{len(samples)} unique throughput tensors')
