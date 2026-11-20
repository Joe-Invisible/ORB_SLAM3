#!/usr/bin/env python3
"""Generate lossless frame-bound exclusion masks; no SLAM or feature log required."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from filtering.semantic import exclusion_mask


def generate(source, output, predictor, dilation=2):
    import cv2
    source, output = Path(source).resolve(), Path(output).resolve()
    rows = []
    if (source/'camera.csv').is_file():
        with (source/'camera.csv').open() as f:
            rows = [(r['filename'], r['timestamp_ns']) for r in csv.DictReader(f)]
    else:
        rows = [(p.name, '') for p in sorted(source.glob('*.png'))]
    if not rows:
        raise ValueError('No camera.csv or input PNG images')
    for key, ts in rows:
        if not key or Path(key).is_absolute() or '..' in key or any(c in key for c in ',"\r\n'):
            raise ValueError('Require safe source-relative image filenames')
        if ts and int(ts) < 0:
            raise ValueError('Negative source timestamp')
    if len({key for key, _ in rows}) != len(rows):
        raise ValueError('Repeated image key')
    output.mkdir(parents=True, exist_ok=False)
    with (output/'index.csv').open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image_key', 'timestamp_ns', 'width', 'height', 'bgr_sha256'])
        for i, (key, ts) in enumerate(rows):
            image = cv2.imread(str(source/key), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError('Unreadable input: '+key)
            result = predictor(image)
            mask = exclusion_mask(result, image.shape, dilation)
            target = output/(key+'.mask.png')
            target.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(target), mask):
                raise IOError('Mask write failed: '+str(target))
            writer.writerow([key, ts, image.shape[1], image.shape[0], hashlib.sha256(image.tobytes()).hexdigest()])
            if i % 100 == 0:
                print(f'Masks: {i+1}/{len(rows)}', flush=True)
    return len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path, help='Converted dataset or TUM rgb directory')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model', type=Path, default=Path(__file__).resolve().parents[3]/'model_assets/person_features/yolo11n-seg.pt')
    p.add_argument('--classes', type=int, nargs='+', default=[0], help='Model class IDs; COCO 0=person')
    p.add_argument('--confidence', type=float, default=.20)
    p.add_argument('--dilate', type=int, default=2)
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    if not args.model.is_file():
        p.error('Model must be an existing local weights file; no implicit download')
    if not 0 < args.confidence <= 1 or args.dilate < 0:
        p.error('Invalid confidence/dilation')
    from ultralytics import YOLO
    model = YOLO(str(args.model))
    if model.task != 'segment':
        p.error('Require segmentation weights; a detection model cannot produce masks')
    if any(c not in model.names for c in args.classes):
        p.error('Class ID absent from model')
    def predict(image):
        return model.predict(source=image, classes=args.classes, conf=args.confidence,
                             retina_masks=True, device=args.device, verbose=False)[0]
    count = generate(args.source, args.output, predict, args.dilate)
    # Written last: incomplete generation must never be used as an experiment cache.
    (args.output/'filter.json').write_text(json.dumps(dict(schema=1, complete=True,
        source=str(args.source.resolve()), images=count, model=str(args.model.resolve()),
        model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        classes=args.classes, confidence=args.confidence, dilation_pixels=args.dilate,
        convention='0=eligible,255=excluded', coordinates='original distorted BGR image'), indent=2)+'\n')
    print(f'Generated {count} masks: {args.output}')


if __name__ == '__main__':
    main()
