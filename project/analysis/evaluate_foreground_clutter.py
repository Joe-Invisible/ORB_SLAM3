#!/usr/bin/env python3
"""Count final-map landmarks contradicted by manually checked clear depth views."""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image

from evaluate_rgbd_geometry import calibration, interpolate_pose, safe_depth
from visualize_rgbd_maps import read_ply


def depth_gaps(points, frame, values, region):
    """Positive gaps put landmarks in front of the measured surface."""
    rotation, translation = frame['pose']
    camera = (points - translation) @ rotation
    indices = np.flatnonzero((camera[:, 2] >= .3) & (camera[:, 2] <= 5))
    projected = camera[indices]
    u = np.rint(values['Camera1.fx'] * projected[:, 0] / projected[:, 2] + values['Camera1.cx']).astype(int)
    v = np.rint(values['Camera1.fy'] * projected[:, 1] / projected[:, 2] + values['Camera1.cy']).astype(int)
    left, top, right, bottom = region
    inside = (u >= left) & (u < right) & (v >= top) & (v < bottom)
    indices, u, v = indices[inside], u[inside], v[inside]
    valid = frame['valid'][v, u]
    indices, u, v = indices[valid], u[valid], v[valid]
    gaps = np.full(len(points), np.nan)
    gaps[indices] = frame['depth'][v, u] - camera[indices, 2]
    return gaps


def load_frames(args, evaluation, values):
    source = Path(evaluation['frames'])
    with (source / 'camera.csv').open() as stream:
        records = list(csv.DictReader(stream))
    truth = np.loadtxt(evaluation['groundtruth'])
    start = int(records[0]['timestamp_ns']) / 1e9
    frames = []
    for index in args.reference_indices:
        record = records[index]
        timestamp = int(record['depth_timestamp_ns']) / 1e9
        pose = interpolate_pose(truth, timestamp)
        if pose is None:
            raise ValueError('Reference frame has no bracketing ground-truth pose')
        depth = np.asarray(Image.open(source / record['depth_filename']), dtype=np.float32)
        depth /= values['RGBD.DepthMapFactor']
        # The selected RGB windows must be visually checked to contain no
        # foreground people. No semantic mask is applied in this diagnostic.
        valid = safe_depth(depth, np.zeros(depth.shape, dtype=bool),
                           SimpleNamespace(min_depth=.3, max_depth=5))
        left, top, right, bottom = args.image_region
        if not (0 <= left < right <= depth.shape[1] and 0 <= top < bottom <= depth.shape[0]):
            raise ValueError('Image region lies outside the registered depth image')
        frames.append({
            'pose': pose, 'depth': depth, 'valid': valid,
            'image': Image.open(source / record['filename']).convert('RGB'),
            'timestamp': timestamp, 'relative_time': timestamp - start,
            'filename': record['filename'], 'sampled_index': index,
        })
    return frames


def save_reference_views(frames, region, output):
    figure, axes = plt.subplots(1, len(frames), figsize=(5 * len(frames), 4), squeeze=False)
    left, top, right, bottom = region
    for axis, frame in zip(axes[0], frames):
        axis.imshow(frame['image'])
        axis.add_patch(Rectangle((left, top), right - left, bottom - top,
                                 fill=False, edgecolor='red', linewidth=1.5))
        axis.set_title(f"t = {frame['relative_time']:.2f} s")
        axis.axis('off')
    figure.suptitle('Clear reference windows used for the foreground-depth check')
    figure.tight_layout()
    figure.savefig(output / 'clear_reference_views.png', dpi=180)
    plt.close(figure)


def evaluate(args, evaluation, frames, values):
    results = []
    for index, (label, run) in enumerate(evaluation['alignment']['runs'].items(), start=1):
        raw = read_ply(Path(run['directory']) / 'ORB_SLAM3_PointCloud_map_0.ply')
        first = np.array(run['first_keyframe_Twc'])
        normalized = (raw - first[:3, 3]) @ first[:3, :3]
        world = normalized @ np.array(run['camera_world_rotation']).T
        world += np.array(run['camera_world_translation'])
        gaps = np.column_stack([depth_gaps(world, frame, values, args.image_region) for frame in frames])
        checked = np.isfinite(gaps).sum(axis=1)
        result = {
            'run': label, 'all_landmarks': len(raw),
            'checked_in_any_view': int((checked > 0).sum()),
            'checked_in_required_views': int((checked >= args.min_views).sum()),
        }
        data = pd.DataFrame({
            'point_index': np.arange(len(raw)), 'checked_views': checked,
            'world_x': world[:, 0], 'world_y': world[:, 1], 'world_z': world[:, 2],
        })
        for column, frame in enumerate(frames):
            data[f"depth_gap_m_view_{frame['sampled_index']}"] = gaps[:, column]
        for clearance in (.05, .10, .20):
            conflict_views = (gaps > clearance).sum(axis=1)
            repeated = conflict_views >= args.min_views
            suffix = f'{round(clearance * 100)}cm'
            data[f'conflict_views_{suffix}'] = conflict_views
            result[f'repeated_conflicts_{suffix}'] = int(repeated.sum())
            result[f'conflicts_of_all_landmarks_{suffix}_pct'] = float(100 * repeated.mean())
            denominator = (checked >= args.min_views).sum()
            result[f'conflicts_of_checked_{suffix}_pct'] = (
                float(100 * repeated.sum() / denominator) if denominator else None
            )
        data.to_csv(args.output / f'map_{index}_foreground.csv', index=False)
        results.append(result)
        print(json.dumps(result), flush=True)
    pd.DataFrame(results).to_csv(args.output / 'summary.csv', index=False)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation-json', type=Path, required=True)
    parser.add_argument('--reference-indices', nargs='+', type=int, required=True,
                        help='Indices in the sampled reference camera.csv; visually check selected windows')
    parser.add_argument('--image-region', nargs=4, type=int, required=True,
                        metavar=('LEFT', 'TOP', 'RIGHT', 'BOTTOM'))
    parser.add_argument('--min-views', type=int, default=3)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.reference_indices)) != len(args.reference_indices):
        raise ValueError('Reference indices must be unique')
    if not 1 <= args.min_views <= len(args.reference_indices):
        raise ValueError('Invalid minimum number of reference views')
    evaluation = json.loads(args.evaluation_json.read_text())
    values = calibration(Path(evaluation['settings']))
    frames = load_frames(args, evaluation, values)
    args.output.mkdir(parents=True, exist_ok=False)
    save_reference_views(frames, args.image_region, args.output)
    results = evaluate(args, evaluation, frames, values)
    metadata = {
        'source_evaluation': str(args.evaluation_json.resolve()),
        'image_region': args.image_region, 'min_views': args.min_views,
        'clearances_m': [.05, .10, .20], 'person_mask_applied': False,
        'alignment': 'Existing trajectory-based SE(3); unchanged from geometry evaluation',
        'reference_views': [{key: frame[key] for key in
                             ('filename', 'timestamp', 'relative_time', 'sampled_index')}
                            for frame in frames],
        'results': results,
    }
    (args.output / 'settings.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    main()
