#!/usr/bin/env python3
"""Compare TUM RGB-D trajectories and optional tracking/final-map residual logs."""

import argparse
import copy
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from evo.core import metrics, sync
from evo.tools import file_interface


def statistics(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {'count': 0}
    return {
        'count': len(values),
        'rmse': float(np.sqrt(np.mean(values ** 2))),
        'mean': float(np.mean(values)),
        'median': float(np.median(values)),
        'p95': float(np.quantile(values, .95)),
        'max': float(np.max(values)),
    }


def microseconds(timestamps):
    # Exported TUM trajectories have six decimal places. Integer microseconds
    # identify the exact source frames across runs without pairing by index.
    return np.rint(np.asarray(timestamps) * 1_000_000).astype(np.int64)


def time_pairs(timestamps, delta=1.0, tolerance=.02):
    """One nearest endpoint per start, overlapping pairs, no interpolation."""
    timestamps = np.asarray(timestamps, dtype=float)
    pairs = []
    for first, time in enumerate(timestamps):
        target = time + delta
        right = np.searchsorted(timestamps, target)
        candidates = [index for index in (right - 1, right)
                      if first < index < len(timestamps)]
        if not candidates:
            continue
        second = min(candidates, key=lambda index: abs(timestamps[index] - target))
        if abs(timestamps[second] - target) <= tolerance:
            pairs.append((first, second))
    return pairs


def relative_errors(reference, estimate, pairs):
    translations, rotations = [], []
    for first, second in pairs:
        error = metrics.RPE.rpe_base(reference[first], reference[second],
                                     estimate[first], estimate[second])
        translations.append(np.linalg.norm(error[:3, 3]))
        rotations.append(np.degrees(Rotation.from_matrix(error[:3, :3]).magnitude()))
    return np.asarray(translations), np.asarray(rotations)


def load_run(label, directory, groundtruth, association_tolerance):
    directory = Path(directory).resolve()
    tracking = pd.read_csv(directory / 'tracking.csv')
    exported = file_interface.read_tum_trajectory_file(str(directory / 'CameraTrajectory.txt'))
    tracking_keys = tracking['source_timestamp_ns'].to_numpy(dtype=np.int64) // 1000
    state_by_key = dict(zip(tracking_keys, tracking['state']))
    valid_indices = [index for index, key in enumerate(microseconds(exported.timestamps))
                     if state_by_key.get(key) == 2]
    estimate = copy.deepcopy(exported)
    estimate.reduce_to_ids(valid_indices)
    reference, estimate = sync.associate_trajectories(
        groundtruth, estimate, max_diff=association_tolerance)
    maps = {}
    frame_path = directory / 'reprojection_frames.csv'
    if frame_path.is_file():
        frames = pd.read_csv(frame_path)
        maps = dict(zip(microseconds(frames['timestamp']), frames['map_id']))
    keys = microseconds(estimate.timestamps)
    return {
        'label': label, 'directory': directory, 'tracking': tracking,
        'reference': reference, 'estimate': estimate,
        'indices': {key: index for index, key in enumerate(keys)},
        'maps': maps, 'all_ok_coverage': len(valid_indices),
    }


def common_map_interval(runs, keys):
    """Never score a reset into an unrelated coordinate frame as one map."""
    groups, current, previous_signature = [], [], None
    for key in keys:
        signature = tuple(run['maps'].get(key, -1) for run in runs if run['maps'])
        if current and signature != previous_signature:
            groups.append(current)
            current = []
        current.append(key)
        previous_signature = signature
    if current:
        groups.append(current)
    return np.asarray(max(groups, key=len), dtype=np.int64), len(groups)


def evaluate_trajectories(runs, source_origin, delta, tolerance, output):
    common = set(runs[0]['indices'])
    for run in runs[1:]:
        common.intersection_update(run['indices'])
    all_common = np.asarray(sorted(common), dtype=np.int64)
    if len(all_common) < 3:
        raise ValueError('Fewer than three common, tracking-OK, GT-associated poses')
    common, segments = common_map_interval(runs, all_common)
    if len(common) < 3:
        raise ValueError('No sufficiently long common map interval')
    times = common.astype(float) / 1_000_000
    pairs = time_pairs(times, delta, tolerance)
    if not pairs:
        raise ValueError('No valid fixed-time RPE pairs')
    adjacent = [(index, index + 1) for index in range(len(times) - 1)
                if 0 < times[index + 1] - times[index] <= .1]
    summaries, series = [], []
    curves = []
    for run in runs:
        indices = [run['indices'][key] for key in common]
        reference = copy.deepcopy(run['reference'])
        estimate = copy.deepcopy(run['estimate'])
        reference.reduce_to_ids(indices)
        estimate.reduce_to_ids(indices)
        # RGB-D metric scale is retained. No time offset fitting or scale fitting.
        estimate.align(reference, correct_scale=False)
        ape = metrics.APE(metrics.PoseRelation.translation_part)
        ape.process_data((reference, estimate))
        translation, rotation = relative_errors(reference.poses_se3, estimate.poses_se3, pairs)
        step_translation, step_rotation = relative_errors(reference.poses_se3, estimate.poses_se3, adjacent)
        row = {
            'run': run['label'], 'input_frames': len(run['tracking']),
            'tracking_ok_frames': int((run['tracking']['state'] == 2).sum()),
            'tracking_ok_percent': float(100 * (run['tracking']['state'] == 2).mean()),
            'gt_associated_ok_poses': run['estimate'].num_poses,
            'common_poses': len(common), 'common_map_segments': segments,
            'rpe_delta_s': delta,
            'evaluation_start_s': float(times[0] - source_origin),
            'evaluation_end_s': float(times[-1] - source_origin),
            'frame_processing_mean_ms': float(run['tracking']['track_ms'].mean()),
            'gt_association_max_ms': float(1000 * np.max(np.abs(reference.timestamps - estimate.timestamps))),
        }
        for prefix, values in [('ate_m', ape.error), ('rpe_time_m', translation),
                               ('rpe_time_deg', rotation), ('rpe_step_m', step_translation),
                               ('rpe_step_deg', step_rotation)]:
            row.update({f'{prefix}_{key}': value for key, value in statistics(values).items()})
        summaries.append(row)
        for index, error in enumerate(ape.error):
            series.append({'run': run['label'], 'metric': 'ATE', 'timestamp': times[index],
                           'time_s': times[index] - source_origin, 'translation_m': error})
        for (first, second), position_error, rotation_error in zip(pairs, translation, rotation):
            series.append({'run': run['label'], 'metric': 'RPE_time', 'timestamp': times[second],
                           'time_s': times[second] - source_origin,
                           'start_timestamp': times[first], 'actual_delta_s': times[second] - times[first],
                           'translation_m': position_error, 'rotation_deg': rotation_error})
        curves.append((run['label'], reference, estimate, ape.error, translation, rotation))
    pd.DataFrame(summaries).to_csv(output / 'trajectory_metrics.csv', index=False)
    pd.DataFrame(series).to_csv(output / 'trajectory_errors.csv', index=False)

    figure = plt.figure(figsize=(13, 9))
    axis3d = figure.add_subplot(221, projection='3d')
    ate_axis = figure.add_subplot(222)
    translation_axis = figure.add_subplot(223)
    rotation_axis = figure.add_subplot(224)
    groundtruth = curves[0][1].positions_xyz
    axis3d.plot(*groundtruth.T, color='black', linewidth=2, label='Ground truth')
    elapsed = times - source_origin
    rpe_elapsed = np.array([elapsed[second] for _, second in pairs])
    for label, reference, estimate, ate, translation, rotation in curves:
        axis3d.plot(*estimate.positions_xyz.T, label=label, alpha=.85)
        ate_axis.plot(elapsed, ate, label=label)
        translation_axis.plot(rpe_elapsed, translation, label=label)
        rotation_axis.plot(rpe_elapsed, rotation, label=label)
    axis3d.set(xlabel='x (m)', ylabel='y (m)', zlabel='z (m)', title='Rigid alignment; metric scale retained')
    positions = np.concatenate([groundtruth] + [curve[2].positions_xyz for curve in curves])
    axis3d.set_box_aspect(np.maximum(np.ptp(positions, axis=0), .001))
    axis3d.legend(fontsize=8)
    ate_axis.set(ylabel='ATE (m)', title='Common tracking-OK timestamps')
    translation_axis.set(ylabel='Translation RPE (m)', title=f'RPE: {delta:g} s, tolerance {tolerance:g} s')
    rotation_axis.set(ylabel='Rotation RPE (degrees)', title='Same overlapping time pairs for all runs')
    for axis in (ate_axis, translation_axis, rotation_axis):
        axis.set_xlabel('Source time (s)')
        axis.grid(alpha=.25)
        axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output / 'trajectory_comparison.png', dpi=180)
    figure.savefig(output / 'trajectory_comparison.pdf')
    plt.close(figure)
    return summaries, len(all_common), len(common), len(pairs)


def residual_row(label, stage, group, observations):
    row = {'run': label, 'stage': stage, 'group': group,
           'observations': len(observations),
           'depth_edge_percent': float(100 * observations['uses_depth_edge'].mean()),
           'map_points': observations[['map_id', 'map_point_id']].drop_duplicates().shape[0]}
    row.update({f'pixel_{key}': value for key, value in statistics(observations['error_norm_px']).items()})
    row.update({f'chi2_full_{key}': value for key, value in statistics(observations['chi2_full']).items()})
    return row


def ecdf(axis, values, label):
    values = np.sort(np.asarray(values, dtype=float))
    if len(values):
        axis.plot(values, np.arange(1, len(values) + 1) / len(values), label=f'{label} (n={len(values):,})')


def evaluate_reprojection(runs, source_origin, output):
    summaries, frame_rows, point_rows, point_summaries, coverage = [], [], [], [], []
    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    for run in runs:
        path = run['directory'] / 'reprojection_tracking.csv'
        if not path.is_file():
            continue
        tracking = pd.read_csv(path)
        coverage.append({'run': run['label'], 'stage': 'tracking_snapshot',
                         'records': len(tracking), 'invalid_projection': int((tracking['valid'] == 0).sum()),
                         'bad_points': int((tracking['is_bad'] == 1).sum()),
                         'non_ok_state': int((tracking['tracking_state'] != 2).sum())})
        valid = tracking[(tracking['valid'] == 1) & (tracking['is_bad'] == 0) &
                         (tracking['tracking_state'] == 2)].copy()
        groups = {
            'map_inlier': valid[(valid['is_outlier'] == 0) & (valid['observations'] > 0)],
            'outlier': valid[valid['is_outlier'] == 1],
            'vo_inlier': valid[(valid['is_outlier'] == 0) & (valid['observations'] == 0)],
        }
        for name, group in groups.items():
            if len(group):
                summaries.append(residual_row(run['label'], 'tracking_snapshot', name, group))
        inliers = groups['map_inlier']
        per_frame = inliers.groupby('timestamp')['error_norm_px'].agg(
            count='count', median='median', mean='mean',
            rmse=lambda values: np.sqrt(np.mean(values ** 2)),
            p95=lambda values: np.quantile(values, .95)).reset_index()
        per_frame['run'] = run['label']
        per_frame['time_s'] = per_frame['timestamp'] - source_origin
        frame_rows.append(per_frame)
        axes[0, 0].plot(per_frame['time_s'], per_frame['median'], label=run['label'])
        ecdf(axes[0, 1], inliers['error_norm_px'], run['label'])

        final = pd.read_csv(run['directory'] / 'reprojection_keyframes.csv')
        coverage.append({'run': run['label'], 'stage': 'final_keyframe_map',
                         'records': len(final), 'invalid_projection': int((final['valid'] == 0).sum()),
                         'bad_points': 0, 'non_ok_state': 0})
        final = final[final['valid'] == 1].copy()
        summaries.append(residual_row(run['label'], 'final_keyframe_map', 'surviving_observation', final))
        ecdf(axes[1, 0], final['error_norm_px'], run['label'])
        per_point = final.groupby(['map_id', 'map_point_id'])['error_norm_px'].agg(
            observations='count', rmse=lambda values: np.sqrt(np.mean(values ** 2)),
            mean='mean', maximum='max').reset_index()
        per_point['run'] = run['label']
        point_rows.append(per_point)
        for minimum_views in (1, 2, 3):
            population = per_point[per_point['observations'] >= minimum_views]
            point_summary = {'run': run['label'], 'minimum_keyframe_observations': minimum_views,
                             'points': len(population),
                             'keyframe_observations': int(population['observations'].sum())}
            point_summary.update({f'point_rmse_px_{key}': value
                                  for key, value in statistics(population['rmse']).items()})
            point_summaries.append(point_summary)
        # Single-view depth-created points can have trivially zero residual.
        multiple_views = per_point[per_point['observations'] >= 2]
        ecdf(axes[1, 1], multiple_views['rmse'], run['label'])
    pd.DataFrame(summaries).to_csv(output / 'reprojection_metrics.csv', index=False)
    pd.DataFrame(coverage).to_csv(output / 'reprojection_coverage.csv', index=False)
    pd.DataFrame(point_summaries).to_csv(output / 'reprojection_point_metrics.csv', index=False)
    if frame_rows:
        pd.concat(frame_rows).to_csv(output / 'reprojection_per_frame.csv', index=False)
    if point_rows:
        points = pd.concat(point_rows).sort_values(['run', 'rmse'], ascending=[True, False])
        points.to_csv(output / 'reprojection_per_point.csv', index=False)
    axes[0, 0].set(xlabel='Source time (s)', ylabel='Median pixel error', title='Online established-map inliers')
    titles = ['Online established-map inliers', 'Final surviving keyframe observations',
              'Final per-MapPoint RMSE (at least two keyframes)']
    for axis, title in zip((axes[0, 1], axes[1, 0], axes[1, 1]), titles):
        axis.set(xlabel='Pixel error (px)', ylabel='Cumulative fraction', title=title)
        axis.set_xscale('symlog', linthresh=.1)
    for axis in axes.flat:
        axis.grid(alpha=.25)
        axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output / 'reprojection_comparison.png', dpi=180)
    figure.savefig(output / 'reprojection_comparison.pdf')
    plt.close(figure)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groundtruth', type=Path, required=True)
    parser.add_argument('--run', action='append', nargs=2, metavar=('LABEL', 'DIRECTORY'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--association-tolerance', type=float, default=.01)
    parser.add_argument('--rpe-seconds', type=float, default=1.0)
    parser.add_argument('--rpe-tolerance', type=float, default=.02)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    groundtruth = file_interface.read_tum_trajectory_file(str(args.groundtruth))
    runs = [load_run(label, directory, groundtruth, args.association_tolerance)
            for label, directory in args.run]
    source_origin = min(int(run['tracking']['source_timestamp_ns'].iloc[0]) for run in runs) / 1e9
    trajectory, total_common, evaluated, pairs = evaluate_trajectories(
        runs, source_origin, args.rpe_seconds, args.rpe_tolerance, args.output)
    residuals = evaluate_reprojection(runs, source_origin, args.output)
    methods = {
        'alignment': 'independent SE(3) rigid alignment on common timestamps; no scale correction',
        'groundtruth_association_max_seconds': args.association_tolerance,
        'trajectory_population': 'tracking state OK only, common timestamps, longest stable map interval',
        'total_common_gt_associated_ok_frames': total_common,
        'evaluated_frames': evaluated,
        'rpe_seconds': args.rpe_seconds,
        'rpe_tolerance_seconds': args.rpe_tolerance,
        'rpe_pairs': pairs,
        'rpe_pairing': 'overlapping, one nearest endpoint per start; same pairs for every run',
        'tracking_reprojection': 'snapshot after tracking pose optimization, before late pointer cleanup; not every original solver proposal',
        'final_reprojection': 'surviving MapPoint/keyframe observations after all mapping/loop threads stop',
        'pixel_residual': 'Euclidean 2D observed-minus-projected undistorted pinhole pixel error',
        'chi2_full': 'octave inverse variance times (du^2+dv^2+virtual-right-du^2 where used)',
        'limitations': [
            'Residuals describe internal map consistency, not ground-truth accuracy.',
            'Accepted-only populations differ between conditions; report sample counts and outliers.',
            'One unfiltered comparison run, not a repeatability/significance study.',
            'Online CPU segmentation slows input delivery versus the unfiltered replay; background mapping scheduling is not controlled.',
        ],
    }
    (args.output / 'evaluation_settings.json').write_text(json.dumps(methods, indent=2) + '\n')
    print(pd.DataFrame(trajectory).to_string(index=False))
    print(pd.DataFrame(residuals).to_string(index=False))
    print('Evaluation artifacts:', args.output.resolve())


if __name__ == '__main__':
    main()
