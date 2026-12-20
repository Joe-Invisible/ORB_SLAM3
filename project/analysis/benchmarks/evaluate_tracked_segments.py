#!/usr/bin/env python3
"""ATE per continuously tracked segment of one benchmark run.

Why: when ORB-SLAM3 loses tracking and starts a new map, the RGB-D exporter
(SaveTrajectoryTUM) still writes every frame, but expresses all of them
relative to the final map's origin. Poses from the earlier map are then in
a different coordinate frame, and a single ATE over the whole file mixes
frames. Monocular exports keep only the largest map's frames.

What: a run that created a single map (one "Creation of new map with id"
line in console.log) is evaluated as one segment of all exported poses,
which gives the same ATE as evo over the whole file. A run with more than
one map is split into segments of consecutive frames whose tracking state
is OK (2) in tracking.csv; any other state (not initialised, recently lost,
lost) ends a segment. tracking.csv does not record the map, so a gap that
ended in relocalisation into the same map is also split; that only makes
the per-segment alignment slightly more favourable. Each segment is aligned
to ground truth on its own (SE(3) or Sim(3), Umeyama).

Reported (also written to RUN_DIR/segments.json):
  maps                  maps created during the run
  segments              number of segments with at least --min-poses poses
  longest_fraction      frames in the longest segment / replayed frames
  longest_ate_m         ATE RMSE of the longest segment
  longest_scale         Sim(3) scale of the longest segment (1 for SE(3))
  tracked_fraction      frames in all evaluated segments / replayed frames

Usage:
  evaluate_tracked_segments.py RUN_DIR GROUNDTRUTH {se3,sim3} T_MAX_DIFF
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

STATE_OK = 2


def read_tum(path):
    rows = [line.split() for line in Path(path).read_text().splitlines()
            if line.strip() and not line.startswith('#')]
    data = np.array(rows, dtype=float)
    return data[:, 0], data[:, 1:4]


def read_tracking_states(run_dir):
    with (run_dir / 'tracking.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    times = np.array([float(row['slam_timestamp_s']) for row in rows])
    states = np.array([int(row['state']) for row in rows])
    return times, states


def trajectory_path(run_dir):
    seconds = run_dir / 'CameraTrajectory_seconds.txt'
    return seconds if seconds.is_file() else run_dir / 'CameraTrajectory.txt'


def count_maps(run_dir):
    console = (run_dir / 'console.log').read_text(errors='replace')
    return sum(1 for line in console.splitlines()
               if line.startswith('Creation of new map with id'))


def segments_of(states):
    """(start, end) frame-index ranges, end exclusive, of consecutive OK states."""
    segments = []
    start = None
    for index, state in enumerate(states):
        if state == STATE_OK and start is None:
            start = index
        elif state != STATE_OK and start is not None:
            segments.append((start, index))
            start = None
    if start is not None:
        segments.append((start, len(states)))
    return segments


def nearest(sorted_times, query, tolerance):
    """Index of the nearest time within tolerance, or None."""
    index = np.searchsorted(sorted_times, query)
    best = None
    for candidate in (index - 1, index):
        if 0 <= candidate < len(sorted_times):
            if abs(sorted_times[candidate] - query) <= tolerance:
                if best is None or abs(sorted_times[candidate] - query) < abs(sorted_times[best] - query):
                    best = candidate
    return best


def umeyama(source, target, with_scale):
    """Similarity (s, R, t) minimising |target - (s R source + t)|."""
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    source_centred, target_centred = source - source_mean, target - target_mean
    covariance = target_centred.T @ source_centred / len(source)
    u, singular, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    correction[2, 2] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ correction @ vt
    scale = 1.0
    if with_scale:
        source_variance = np.mean(np.sum(source_centred ** 2, axis=1))
        scale = np.trace(np.diag(singular) @ correction) / source_variance
    translation = target_mean - scale * rotation @ source_mean
    return scale, rotation, translation


def evaluate(run_dir, groundtruth, alignment, t_max_diff, min_poses):
    frame_times, states = read_tracking_states(run_dir)
    estimate_times, estimate_positions = read_tum(trajectory_path(run_dir))
    gt_times, gt_positions = read_tum(groundtruth)
    order = np.argsort(estimate_times)
    estimate_times, estimate_positions = estimate_times[order], estimate_positions[order]

    maps = count_maps(run_dir)
    if maps <= 1:
        segments = [(0, len(states))]
    else:
        segments = segments_of(states)

    results = []
    for start, end in segments:
        source, target = [], []
        for frame_time in frame_times[start:end]:
            estimate_index = nearest(estimate_times, frame_time, 1e-4)
            if estimate_index is None:
                continue        # frame not exported (e.g. not in the largest map)
            gt_index = nearest(gt_times, frame_time, t_max_diff)
            if gt_index is None:
                continue
            source.append(estimate_positions[estimate_index])
            target.append(gt_positions[gt_index])
        if len(source) < min_poses:
            continue
        source, target = np.array(source), np.array(target)
        scale, rotation, translation = umeyama(source, target, alignment == 'sim3')
        aligned = (scale * (rotation @ source.T)).T + translation
        ate = float(np.sqrt(np.mean(np.sum((target - aligned) ** 2, axis=1))))
        results.append({'first_frame': start, 'frames': end - start,
                        'poses': len(source), 'ate_m': ate, 'scale': float(scale)})

    total = len(states)
    summary = {'frames': total, 'maps': maps, 'segments': len(results)}
    if results:
        longest = max(results, key=lambda segment: segment['poses'])
        summary.update({
            'longest_fraction': longest['frames'] / total,
            'longest_ate_m': longest['ate_m'],
            'longest_scale': longest['scale'],
            'tracked_fraction': sum(segment['frames'] for segment in results) / total,
        })
    summary['segment_list'] = results
    (run_dir / 'segments.json').write_text(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('groundtruth', type=Path)
    parser.add_argument('alignment', choices=['se3', 'sim3'])
    parser.add_argument('t_max_diff', type=float)
    parser.add_argument('--min-poses', type=int, default=30)
    args = parser.parse_args()

    summary = evaluate(args.run_dir, args.groundtruth, args.alignment,
                       args.t_max_diff, args.min_poses)
    printable = {key: value for key, value in summary.items() if key != 'segment_list'}
    print(json.dumps(printable))


if __name__ == '__main__':
    main()
