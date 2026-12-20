#!/usr/bin/env python3
"""Save per-instance person masks for every frame of a converted dataset.

The native pipeline keeps instance labels only in memory, and the mask cache
stores only the union exclusion mask. This script reproduces the instance
labels offline so that analysis scripts can use them per frame.

Labelling follows project/filtering/InstanceSegmentation.h:
  - label 0 is background, labels 1..N index the instances of that frame;
  - where masks overlap, the pixel belongs to the higher-scoring instance;
  - labels are not dilated.

Inference uses the same ONNX model file and thresholds as the native
provider, run through Ultralytics' ONNX backend with retina masks. Its
pre- and post-processing are close to, but not bit-identical with, the
native C++ decoder.

Outputs (the output directory must not exist yet):
  labels/<frame>.png   uint16 label image in original image coordinates
  instances.csv        frame, label, class_id, score, box and pixel count
  config.json          model, thresholds and source dataset
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset', type=Path,
                        help='converted dataset directory containing camera.csv')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True,
                        help='YOLO segmentation model (.onnx or .pt)')
    parser.add_argument('--imgsz', type=int, default=320,
                        help='model input size; must match a static ONNX export')
    parser.add_argument('--classes', type=int, nargs='+', default=[0])
    parser.add_argument('--confidence', type=float, default=0.20)
    parser.add_argument('--iou', type=float, default=0.70)
    return parser.parse_args()


def read_camera_csv(dataset):
    with open(dataset / 'camera.csv', newline='') as handle:
        return list(csv.DictReader(handle))


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def label_image(result, image_shape):
    """Combine one frame's instance masks into a label image.

    Returns the label image and one row per kept instance. An instance whose
    mask lies entirely under higher-scoring instances gets no label.
    """
    height, width = image_shape[:2]
    labels = np.zeros((height, width), dtype=np.uint16)
    instances = []

    if result.masks is None or len(result.boxes) == 0:
        return labels, instances

    masks = result.masks.data.cpu().numpy() > 0.5
    scores = result.boxes.conf.cpu().numpy()
    class_ids = result.boxes.cls.cpu().numpy().astype(int)
    boxes = result.boxes.xyxy.cpu().numpy()

    if masks.shape[1:] != (height, width):
        raise ValueError(f'mask size {masks.shape[1:]} differs from image {(height, width)}')

    for index in np.argsort(-scores):
        owned = masks[index] & (labels == 0)
        pixel_count = int(owned.sum())
        if pixel_count == 0:
            continue

        label = len(instances) + 1
        labels[owned] = label

        x0, y0, x1, y1 = boxes[index]
        instances.append({
            'label': label,
            'class_id': int(class_ids[index]),
            'score': float(scores[index]),
            'box_x0': float(x0),
            'box_y0': float(y0),
            'box_x1': float(x1),
            'box_y1': float(y1),
            'pixels': pixel_count,
        })

    return labels, instances


def main():
    args = parse_args()
    frames = read_camera_csv(args.dataset)

    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'labels').mkdir()

    model = YOLO(str(args.model), task='segment')

    instance_rows = []
    for frame_index, frame in enumerate(frames):
        image = cv2.imread(str(args.dataset / frame['filename']), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(args.dataset / frame['filename'])

        result = model.predict(image, imgsz=args.imgsz, conf=args.confidence, iou=args.iou,
                               classes=args.classes, retina_masks=True, device='cpu',
                               verbose=False)[0]
        labels, instances = label_image(result, image.shape)

        cv2.imwrite(str(args.output / 'labels' / f'{frame_index:06d}.png'), labels)
        for instance in instances:
            instance_rows.append({'frame': frame_index,
                                  'timestamp_ns': frame['timestamp_ns'],
                                  **instance})

        if (frame_index + 1) % 100 == 0:
            print(f'{frame_index + 1}/{len(frames)} frames', flush=True)

    columns = ['frame', 'timestamp_ns', 'label', 'class_id', 'score',
               'box_x0', 'box_y0', 'box_x1', 'box_y1', 'pixels']
    with open(args.output / 'instances.csv', 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(instance_rows)

    config = {
        'dataset': str(args.dataset.resolve()),
        'frames': len(frames),
        'model': str(args.model.resolve()),
        'model_sha256': file_sha256(args.model),
        'imgsz': args.imgsz,
        'classes': args.classes,
        'confidence': args.confidence,
        'nms_iou': args.iou,
        'masks': 'ultralytics retina_masks, threshold 0.5, overlap to higher score, undilated',
    }
    (args.output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    print(f'Saved {len(instance_rows)} instances from {len(frames)} frames to {args.output}')


if __name__ == '__main__':
    main()
