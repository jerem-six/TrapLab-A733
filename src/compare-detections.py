"""Compare per-image class IDs, confidence and boxes against the golden NPU model."""

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class Detection:
    category: int
    confidence: float
    box: tuple


def read(path):
    with path.open(newline='') as source:
        results = []
        for row in csv.DictReader(source, delimiter='\t'):
            box = tuple(float(row[key]) for key in ('x', 'y', 'w', 'h'))
            confidence = float(row['confidence'])
            category = int(row['class'])
            if not all(map(math.isfinite, (*box, confidence))) or not 0 <= category < 80:
                raise ValueError(f'invalid model detection in {path}')
            if box[2] <= 0 or box[3] <= 0 or not 0 <= confidence <= 1:
                raise ValueError(f'invalid model box or confidence in {path}')
            results.append(Detection(category, confidence, box))
    return results


def overlap(a, b):
    if a == b:
        return 1.0
    x, y, w, h = a
    bx, by, bw, bh = b
    area = max(0, min(x+w, bx+bw) - max(x, bx)) * max(0, min(y+h, by+bh) - max(y, by))
    return area / (w*h + bw*bh - area)


def compare(expected, actual, iou_limit, confidence_limit):
    edges = []
    for old in expected:
        matches = []
        for index, new in enumerate(actual):
            if old.category != new.category:
                continue
            iou, error = overlap(old.box, new.box), abs(old.confidence - new.confidence)
            if iou >= iou_limit and error <= confidence_limit:
                matches.append((index, iou, error))
        edges.append(sorted(matches, key=lambda match: (-match[1], match[2])))

    paired = {}

    def augment(index, seen):
        for target, iou, error in edges[index]:
            if target in seen:
                continue
            seen.add(target)
            previous = paired.get(target)
            if previous is None or augment(previous[0], seen):
                paired[target] = (index, iou, error)
                return True
        return False

    for index in range(len(expected)):
        augment(index, set())
    return {'reference': len(expected), 'candidate': len(actual), 'matched': len(paired),
            'minimum_iou': min((row[1] for row in paired.values()), default=None),
            'max_confidence_error': max((row[2] for row in paired.values()), default=None),
            'pass': len(paired) == len(expected) == len(actual)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--iou', type=float, default=0.99)
    parser.add_argument('--confidence-delta', type=float, default=0.005)
    args = parser.parse_args()
    reference = {item.name for item in args.reference.glob('*-detections.tsv')}
    candidate = {item.name for item in args.candidate.glob('*-detections.tsv')}
    if not reference or reference != candidate:
        raise SystemExit(f'fixture output mismatch: missing {sorted(reference-candidate)}, extra {sorted(candidate-reference)}')
    results = {name: compare(read(args.reference/name), read(args.candidate/name), args.iou, args.confidence_delta)
               for name in sorted(reference)}
    success = all(row['pass'] for row in results.values()) and any(row['reference'] for row in results.values())
    print(json.dumps({'pass': success, 'images': len(results), 'min_iou': args.iou,
                      'max_confidence_delta': args.confidence_delta, 'results': results}, indent=2))
    raise SystemExit(0 if success else 1)


if __name__ == '__main__':
    main()
