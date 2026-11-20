#!/usr/bin/env python3
"""Compare sparse maps with a shared, temporally supported RGB-D reference."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import minimum_filter, maximum_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from visualize_rgbd_maps import read_ply, write_ply


def calibration(path):
    values = {}
    for line in path.read_text().splitlines():
        if ':' in line:
            name, value = line.split(':', 1)
            if name.startswith('Camera1.') or name == 'RGBD.DepthMapFactor':
                values[name] = float(value.strip())
    distortion = [values.get(f'Camera1.{name}', 0) for name in ('k1', 'k2', 'p1', 'p2', 'k3')]
    if np.any(distortion):
        raise ValueError('This evaluator requires registered, undistorted depth/RGB images')
    return values


def interpolate_pose(truth, timestamp):
    """Interpolate the optical camera pose at the depth source timestamp."""
    right = int(np.searchsorted(truth[:, 0], timestamp))
    if right == 0 or right == len(truth):
        return None
    pair = truth[right - 1:right + 1]
    interval = pair[1, 0] - pair[0, 0]
    if interval <= 0 or interval > .05:
        return None
    fraction = (timestamp - pair[0, 0]) / interval
    translation = pair[0, 1:4] * (1 - fraction) + pair[1, 1:4] * fraction
    rotation = Slerp([0, interval], Rotation.from_quat(pair[:, 4:8]))(
        [timestamp - pair[0, 0]]
    ).as_matrix()[0]
    return rotation, translation


def safe_depth(depth, exclusion, args):
    valid = (depth >= args.min_depth) & (depth <= args.max_depth) & ~exclusion
    # Remove depth discontinuities and invalid/masked boundaries before fusion.
    neighborhood_valid = minimum_filter(valid.astype(np.uint8), size=3, mode='constant') == 1
    spread = maximum_filter(depth, size=3) - minimum_filter(depth, size=3)
    return neighborhood_valid & (spread <= .05 + .01 * depth)


def backproject(depth, valid, values, pose, stride):
    y, x = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
    selected = valid[y, x]
    x, y = x[selected], y[selected]
    z = depth[y, x]
    points = np.column_stack((
        (x - values['Camera1.cx']) * z / values['Camera1.fx'],
        (y - values['Camera1.cy']) * z / values['Camera1.fy'], z,
    ))
    rotation, translation = pose
    return points @ rotation.T + translation


def voxel_centroids(points, size):
    keys = np.floor(points / size).astype(np.int32)
    unique, inverse, count = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    centroids = np.column_stack([
        np.bincount(inverse, weights=points[:, axis]) / count for axis in range(3)
    ])
    return unique, centroids


def build_reference(args, values, truth):
    with (args.frames / 'camera.csv').open() as stream:
        records = list(csv.DictReader(stream))
    with (args.masks / 'index.csv').open() as stream:
        mask_index = {row['image_key']: row for row in csv.DictReader(stream)}
    if not (args.masks / 'filter.json').is_file():
        raise ValueError('Require a completed mask cache')

    keys, positions, times, frames, audit = [], [], [], [], []
    for index, record in enumerate(records):
        timestamp = int(record['depth_timestamp_ns']) / 1e9
        pose = interpolate_pose(truth, timestamp)
        if pose is None:
            audit.append({'filename': record['filename'], 'used': False,
                          'reason': 'No bracketing ground-truth pose within 50 ms'})
            continue
        mask_record = mask_index[record['filename']]
        if mask_record['timestamp_ns'] != record['timestamp_ns']:
            raise ValueError('Mask source timestamp mismatch')
        rgb = np.asarray(Image.open(args.frames / record['filename']).convert('RGB'))
        digest = hashlib.sha256(np.ascontiguousarray(rgb[:, :, ::-1]).tobytes()).hexdigest()
        if digest != mask_record['bgr_sha256']:
            raise ValueError('Mask source-image digest mismatch')
        mask = np.asarray(Image.open(args.masks / (record['filename'] + '.mask.png')))
        depth = np.asarray(Image.open(args.frames / record['depth_filename']), dtype=np.float32)
        depth /= values['RGBD.DepthMapFactor']
        if mask.shape != depth.shape or rgb.shape[:2] != depth.shape:
            raise ValueError('Registered image dimensions disagree')
        valid = safe_depth(depth, mask != 0, args)
        points = backproject(depth, valid, values, pose, args.pixel_stride)
        frame_keys, frame_centroids = voxel_centroids(points, args.voxel_size)
        keys.append(frame_keys)
        positions.append(frame_centroids)
        times.append(np.full(len(frame_keys), timestamp))
        # Reference fusion always excludes people. The optional sensitivity
        # test changes only which depth pixels can establish assessability.
        assessability_valid = valid
        if args.assessability_person_mask == 'ignore':
            assessability_valid = safe_depth(depth, np.zeros(depth.shape, dtype=bool), args)
        frames.append({'pose': pose, 'depth': depth, 'valid': assessability_valid})
        audit.append({'filename': record['filename'], 'used': True,
                      'rgb_timestamp_ns': record['timestamp_ns'],
                      'depth_timestamp_ns': record['depth_timestamp_ns'],
                      'person_pixels': int(np.count_nonzero(mask)),
                      'safe_depth_pixels': int(valid.sum()), 'sampled_voxels': len(frame_keys)})
        if index % 30 == 0:
            print(f'Reference frames processed: {index + 1}/{len(records)}', flush=True)

    all_keys, all_positions, all_times = np.vstack(keys), np.vstack(positions), np.concatenate(times)
    _, inverse, support = np.unique(all_keys, axis=0, return_inverse=True, return_counts=True)
    first = np.full(len(support), np.inf)
    last = np.full(len(support), -np.inf)
    np.minimum.at(first, inverse, all_times)
    np.maximum.at(last, inverse, all_times)
    # Each source frame contributes at most one centroid per voxel.
    centroids = np.column_stack([
        np.bincount(inverse, weights=all_positions[:, axis]) / support for axis in range(3)
    ])
    keep = (support >= args.min_support) & (last - first >= args.min_span)
    reference = centroids[keep]
    if not len(reference):
        raise ValueError('No reference voxels satisfy temporal support requirements')
    pd.DataFrame(audit).to_csv(args.output / 'reference_frames.csv', index=False)
    pd.DataFrame({
        'world_x': reference[:, 0], 'world_y': reference[:, 1], 'world_z': reference[:, 2],
        'support_frames': support[keep], 'time_span_s': last[keep] - first[keep],
    }).to_csv(args.output / 'reference_voxels.csv', index=False)
    write_ply(args.output / 'reference_static.ply', reference)
    print(f'Reference: {len(reference):,} supported voxels from {len(frames)} frames', flush=True)
    return reference, frames


def observation_support(points, frames, values, args):
    """Count eligible depth views at or behind a projected point.

    A point behind the observed surface is occluded and cannot be judged in
    that view. A point in known free space remains assessable, including ghosts.
    """
    support = np.zeros(len(points), dtype=np.int32)
    for frame in frames:
        rotation, translation = frame['pose']
        camera = (points - translation) @ rotation
        z = camera[:, 2]
        possible = (z >= args.min_depth) & (z <= args.max_depth)
        indices = np.flatnonzero(possible)
        camera = camera[possible]
        u = np.rint(values['Camera1.fx'] * camera[:, 0] / camera[:, 2] + values['Camera1.cx']).astype(int)
        v = np.rint(values['Camera1.fy'] * camera[:, 1] / camera[:, 2] + values['Camera1.cy']).astype(int)
        height, width = frame['depth'].shape
        inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
        indices, u, v = indices[inside], u[inside], v[inside]
        observable = frame['valid'][v, u] & (z[indices] <= frame['depth'][v, u] + .05)
        support[indices[observable]] += 1
    return support


def distance_summary(distances, prefix):
    if not len(distances):
        raise ValueError('No assessable map points')
    result = {
        f'{prefix}_mean_m': float(np.mean(distances)),
        f'{prefix}_median_m': float(np.median(distances)),
        f'{prefix}_p90_m': float(np.quantile(distances, .9)),
        f'{prefix}_rmse_m': float(np.sqrt(np.mean(distances ** 2))),
    }
    for threshold in (.02, .05, .10, .20):
        result[f'{prefix}_within_{round(threshold * 100)}cm_pct'] = float(100 * np.mean(distances <= threshold))
    return result


def evaluate_maps(args, reference, frames, values):
    alignment = json.loads(args.alignment.read_text())
    tree = cKDTree(reference)
    results, curves = [], []
    for index, (label, run) in enumerate(alignment['runs'].items(), start=1):
        raw = read_ply(Path(run['directory']) / 'ORB_SLAM3_PointCloud_map_0.ply')
        first = np.array(run['first_keyframe_Twc'])
        points = (raw - first[:3, 3]) @ first[:3, :3]
        points = points @ np.array(run['camera_world_rotation']).T + np.array(run['camera_world_translation'])
        accuracy, _ = tree.query(points)
        coverage, _ = cKDTree(points).query(reference)
        support = observation_support(points, frames, values, args)
        assessable = support >= args.min_support
        result = {
            'run': label, 'map_points': len(points), 'assessable_points': int(assessable.sum()),
            'assessable_pct': float(100 * assessable.mean()), 'reference_voxels': len(reference),
            **distance_summary(accuracy[assessable], 'accuracy_assessable'),
            **distance_summary(accuracy, 'distance_all_map'),
            **distance_summary(coverage, 'coverage'),
        }
        pd.DataFrame({
            'point_index': np.arange(len(points)),
            'world_x': points[:, 0], 'world_y': points[:, 1], 'world_z': points[:, 2],
            'distance_to_reference_m': accuracy, 'unoccluded_reference_views': support,
            'assessable': assessable,
        }).to_csv(args.output / f'map_{index}_accuracy.csv', index=False)
        pd.DataFrame({'reference_voxel_index': np.arange(len(reference)), 'distance_to_map_m': coverage}).to_csv(
            args.output / f'map_{index}_coverage.csv', index=False
        )
        results.append(result)
        curves.append((label, accuracy[assessable], coverage))
        print(json.dumps(result), flush=True)
    pd.DataFrame(results).to_csv(args.output / 'summary.csv', index=False)
    return results, curves


def plot_curves(curves, output, assessability_person_mask='apply'):
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for label, accuracy, coverage in curves:
        for axis, values in zip(axes, (accuracy, coverage)):
            ordered = np.sort(values)
            axis.plot(ordered, 100 * np.arange(1, len(ordered) + 1) / len(ordered), label=label)
    for axis, title in zip(axes, ('Map → reference: assessable landmarks', 'Reference → map: sparse coverage')):
        axis.set(title=title, xlabel='Nearest-neighbor distance (m)', ylabel='Cumulative fraction (%)',
                 xlim=(0, .5), ylim=(0, 100))
        axis.grid(alpha=.2)
        axis.legend()
    policy = 'applied' if assessability_person_mask == 'apply' else 'ignored'
    figure.suptitle('Geometry relative to a shared, estimated static RGB-D reference\n'
                   f'Person masks {policy} for assessability; excluded from reference fusion')
    figure.tight_layout()
    figure.savefig(output / 'geometry_accuracy_coverage.png', dpi=200)
    figure.savefig(output / 'geometry_accuracy_coverage.pdf')
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=Path, required=True, help='Shared sampled RGB-D dataset view')
    parser.add_argument('--masks', type=Path, required=True, help='Completed masks for those RGB frames')
    parser.add_argument('--groundtruth', type=Path, required=True)
    parser.add_argument('--settings', type=Path, required=True)
    parser.add_argument('--alignment', type=Path, required=True, help='Alignment JSON from visualize_rgbd_maps.py')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--voxel-size', type=float, default=.02)
    parser.add_argument('--pixel-stride', type=int, default=4)
    parser.add_argument('--min-support', type=int, default=3)
    parser.add_argument('--min-span', type=float, default=.5)
    parser.add_argument('--min-depth', type=float, default=.3)
    parser.add_argument('--max-depth', type=float, default=5)
    parser.add_argument('--assessability-person-mask', choices=('apply', 'ignore'), default='apply',
                        help='Mask policy for assessability only; reference fusion always excludes people')
    args = parser.parse_args()
    if args.voxel_size <= 0 or args.pixel_stride < 1 or args.min_support < 1 or args.min_span < 0:
        raise ValueError('Invalid reference sampling/support parameters')
    if not 0 < args.min_depth < args.max_depth:
        raise ValueError('Invalid depth range')
    args.output.mkdir(parents=True, exist_ok=False)
    values = calibration(args.settings)
    truth = np.loadtxt(args.groundtruth)
    if not np.all(np.diff(truth[:, 0]) > 0):
        raise ValueError('Ground-truth timestamps must increase')
    reference, frames = build_reference(args, values, truth)
    results, curves = evaluate_maps(args, reference, frames, values)
    plot_curves(curves, args.output, args.assessability_person_mask)
    metadata = {name: str(value.resolve()) if isinstance(value, Path) else value
                for name, value in vars(args).items()}
    metadata['reference_mask_policy'] = json.loads((args.masks / 'filter.json').read_text())
    metadata['alignment'] = json.loads(args.alignment.read_text())
    metadata['results'] = results
    (args.output / 'evaluation.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    main()
