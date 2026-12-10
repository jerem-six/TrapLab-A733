"""Prepare a held-out fixture set from the local vendor model-zoo archive."""

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile

import numpy as np
from PIL import Image


def letterbox(data):
    with Image.open(io.BytesIO(data)) as original:
        image = original.convert('RGB')
    width, height = image.size
    scale = np.float32(min(640 / width, 640 / height))
    width, height = int(scale * np.float32(width)), int(scale * np.float32(height))
    resized = image.resize((width, height), Image.Resampling.BILINEAR)
    canvas = Image.new('RGB', (640, 640), (114, 114, 114))
    canvas.paste(resized, ((640 - width) // 2, (640 - height) // 2))
    return canvas.tobytes()


def scope(member):
    parts = member.parts[1:]
    if parts[:3] == ('examples', 'dataset', 'coco_12'):
        return 'calibration'
    if parts[:3] in (('examples', 'dataset', 'cityscapes_10'),
                     ('examples', 'dataset', 'imagenet_10')):
        return parts[2]
    if parts in (('examples', 'yolox', 'model', 'bus.jpg'),
                 ('examples', 'yolov3_darknet', 'model', 'horses_416x416.jpg')):
        return 'detection_examples'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()

    images = []
    calibration = set()
    with tarfile.open(args.archive, 'r|gz') as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            group = scope(path)
            if not group or not member.isfile() or path.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
                continue
            with archive.extractfile(member) as file:
                raw = file.read()
            source_hash = hashlib.sha256(raw).hexdigest()
            tensor = letterbox(raw)
            tensor_hash = hashlib.sha256(tensor).hexdigest()
            if group == 'calibration':
                calibration.add(tensor_hash)
            else:
                images.append((str(path), group, source_hash, tensor_hash, tensor))

    args.output.mkdir()
    used = set(calibration)
    manifest = []
    for path, group, source_hash, tensor_hash, tensor in sorted(images):
        if tensor_hash in used:
            continue
        used.add(tensor_hash)
        name = f'{len(manifest):03d}.bin'
        (args.output / name).write_bytes(tensor)
        manifest.append({'file': name, 'source': path, 'group': group,
                         'source_sha256': source_hash, 'tensor_sha256': tensor_hash})
    (args.output / 'manifest.json').write_text(json.dumps({
        'preprocess': 'RGB 640x640 letterbox, Pillow bilinear resize, pad RGB 114',
        'purpose': 'held-out detection agreement, without ground-truth labels',
        'inputs': manifest,
    }, indent=2) + '\n')
    print(f'{len(manifest)} unique held-out tensors')


if __name__ == '__main__':
    main()
