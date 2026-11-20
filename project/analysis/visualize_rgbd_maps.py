#!/usr/bin/env python3
"""Render sparse RGB-D maps in a common ground-truth frame without ICP or scaling."""

import argparse
import copy
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree
from evo.tools import file_interface

from compare_rgbd_runs import common_map_interval, load_run


POINT_SIZE = 2.5
POINT_COLOR = '#315d83'
ERROR_CMAP = 'RdYlBu_r'
ERROR_NORM = Normalize(0, 10, clip=True)


def read_ply(path):
    with path.open() as stream:
        if stream.readline().strip() != 'ply' or stream.readline().strip() != 'format ascii 1.0':
            raise ValueError('Require an ASCII PLY')
        count = None
        for line in stream:
            if line.startswith('element vertex '):
                count = int(line.split()[-1])
            if line.strip() == 'end_header':
                break
        points = np.loadtxt(stream, usecols=(0, 1, 2), ndmin=2)
    if len(points) != count or not np.isfinite(points).all():
        raise ValueError('PLY count/nonfinite-coordinate failure')
    return points


def write_ply(path, points):
    with path.open('x') as stream:
        stream.write('ply\nformat ascii 1.0\ncomment ground-truth-aligned; no scaling or point removal\n')
        stream.write(f'element vertex {len(points)}\n')
        stream.write('property double x\nproperty double y\nproperty double z\nend_header\n')
        np.savetxt(stream, points, fmt='%.10f')


def prepare_maps(runs, output):
    keys = sorted(set.intersection(*(set(run['indices']) for run in runs)))
    keys, segments = common_map_interval(runs, keys)
    if segments != 1:
        raise ValueError('This visual comparison requires one common map interval')
    for index, run in enumerate(runs):
        if run['maps'] and set(run['maps'].values()) != {0}:
            raise ValueError('Only single-map runs with map ID 0 are supported')
        reference = copy.deepcopy(run['reference'])
        estimate = copy.deepcopy(run['estimate'])
        indices = [run['indices'][key] for key in keys]
        reference.reduce_to_ids(indices)
        estimate.reduce_to_ids(indices)
        rotation, translation, scale = estimate.align(reference, correct_scale=False)
        assert scale == 1
        # CameraTrajectory is normalized to the first keyframe; the PLY is in
        # the raw map frame. Apply that normalization before its ATE transform.
        keyframes = file_interface.read_tum_trajectory_file(str(run['directory'] / 'KeyFrameTrajectory.txt'))
        first_camera = keyframes.poses_se3[0]

        def transform(points):
            normalized = (points - first_camera[:3, 3]) @ first_camera[:3, :3]
            return normalized @ rotation.T + translation

        raw = read_ply(run['directory'] / 'ORB_SLAM3_PointCloud_map_0.ply')
        run['points'] = transform(raw)
        run['trajectory'] = estimate.positions_xyz
        run['groundtruth'] = reference.positions_xyz
        run['transform'] = {
            'camera_world_rotation': rotation.tolist(), 'camera_world_translation': translation.tolist(),
            'first_keyframe_Twc': first_camera.tolist(), 'scale': 1,
            'common_trajectory_poses': len(keys),
        }
        observations = pd.read_csv(run['directory'] / 'reprojection_keyframes.csv',
                                   usecols=['map_id', 'map_point_id', 'world_x', 'world_y', 'world_z',
                                            'error_norm_px', 'valid'])
        observations = observations[observations['valid'] == 1]
        landmarks = observations.groupby(['map_id', 'map_point_id']).agg(
            world_x=('world_x', 'first'), world_y=('world_y', 'first'), world_z=('world_z', 'first'),
            rmse=('error_norm_px', lambda values: np.sqrt(np.mean(values ** 2))))
        known_raw = landmarks[['world_x', 'world_y', 'world_z']].to_numpy()
        distance, _ = cKDTree(raw).query(known_raw)
        if np.max(distance) > 1e-6:
            raise ValueError('Final observation points do not match the saved PLY')
        run['known_points'] = transform(known_raw)
        run['errors'] = landmarks['rmse'].to_numpy()
        run['landmarks'] = landmarks
        write_ply(output / f'map_{index + 1}_aligned.ply', run['points'])
    return runs


def select_observed_landmarks(run, reference):
    """Follow accepted image associations to surviving final-map landmark IDs."""
    columns = [
        'timestamp', 'map_id', 'map_point_id', 'feature_id', 'tracking_state',
        'is_bad', 'is_outlier', 'valid', 'u_observed', 'v_observed',
    ]
    matches = []
    # Read in chunks because online observation logs can be hundreds of MB.
    for chunk in pd.read_csv(run['directory'] / 'reprojection_tracking.csv',
                             usecols=columns, chunksize=100000):
        same_frame = np.abs(chunk['timestamp'] - reference['timestamp']) < 1e-6
        matches.append(chunk[same_frame])
    observations = pd.concat(matches, ignore_index=True)
    if observations.empty or observations['timestamp'].nunique() != 1:
        raise ValueError(f"{run['label']}: require exactly one matching source frame")

    left, top, right, bottom = reference['pixels']
    accepted = (
        (observations['tracking_state'] == 2)
        & (observations['is_bad'] == 0)
        & (observations['is_outlier'] == 0)
        & (observations['valid'] == 1)
        & observations['u_observed'].between(left, right, inclusive='left')
        & observations['v_observed'].between(top, bottom, inclusive='left')
    )
    selected = observations[accepted].copy()
    identities = pd.MultiIndex.from_frame(selected[['map_id', 'map_point_id']])
    selected['in_final_observation_log'] = identities.isin(run['landmarks'].index)
    surviving = selected[selected['in_final_observation_log']].copy()
    if surviving.empty:
        raise ValueError(f"{run['label']}: no selected landmark survives in the final map")
    if surviving.duplicated(['map_id', 'map_point_id']).any():
        raise ValueError('Multiple selected features reference the same landmark')

    surviving_ids = pd.MultiIndex.from_frame(surviving[['map_id', 'map_point_id']])
    landmark_indices = run['landmarks'].index.get_indexer(surviving_ids)
    surviving['final_reprojection_rmse_px'] = run['errors'][landmark_indices]
    points = run['known_points'][landmark_indices]
    surviving[['aligned_x', 'aligned_y', 'aligned_z']] = points
    return {'accepted': selected, 'surviving': surviving, 'points': points}


def reference_scene(dataset, reference_index, truth, settings, static_pixels):
    with (dataset / 'camera.csv').open() as stream:
        record = list(csv.DictReader(stream))[reference_index]
    values = {}
    for line in settings.read_text().splitlines():
        if ':' in line:
            name, value = line.split(':', 1)
            if name in ('Camera1.fx', 'Camera1.fy', 'Camera1.cx', 'Camera1.cy', 'RGBD.DepthMapFactor'):
                values[name] = float(value.strip())
    timestamp = int(record['timestamp_ns']) / 1e9
    nearest = int(np.argmin(np.abs(truth.timestamps - timestamp)))
    if abs(truth.timestamps[nearest] - timestamp) > .01:
        raise ValueError('Reference image has no ground-truth pose within 10 ms')
    pose = truth.poses_se3[nearest]
    image = Image.open(dataset / record['filename']).convert('RGB')
    depth = np.asarray(Image.open(dataset / record['depth_filename']), dtype=float) / values['RGBD.DepthMapFactor']

    def backproject(bounds):
        left, top, right, bottom = bounds
        y, x = np.mgrid[top:bottom:2, left:right:2]
        z = depth[y, x]
        valid = z > 0
        points = np.column_stack(((x[valid] - values['Camera1.cx']) * z[valid] / values['Camera1.fx'],
                                  (y[valid] - values['Camera1.cy']) * z[valid] / values['Camera1.fy'], z[valid]))
        return points @ pose[:3, :3].T + pose[:3, 3]

    scene = backproject((0, 0, image.width, image.height))
    region = backproject(static_pixels)
    return {'image': image, 'pixels': static_pixels, 'scene': scene, 'region': region,
            'timestamp': timestamp, 'filename': record['filename'],
            'gt_difference_ms': float(1000 * abs(truth.timestamps[nearest] - timestamp))}


def limits(points, margin):
    return np.vstack((points.min(axis=0) - margin, points.max(axis=0) + margin))


def inside(points, bounds):
    return np.all((points >= bounds[0]) & (points <= bounds[1]), axis=1)


def decorate(axis, bounds, dimensions):
    first, second = dimensions
    names = ('X', 'Y', 'Z')
    axis.set_xlim(bounds[:, first])
    axis.set_ylim(bounds[:, second])
    axis.set_xlabel(f'World {names[first]} (m)')
    axis.set_ylabel(f'World {names[second]} (m)')
    axis.set_aspect('equal', adjustable='box')
    axis.grid(alpha=.18)
    axis.set_axisbelow(True)


def save_figure(figure, output, name):
    figure.savefig(output / f'{name}.png', dpi=200)
    figure.savefig(output / f'{name}.pdf')
    plt.close(figure)


def scene_figure(runs, scene_bounds, output):
    ranges = scene_bounds[1] - scene_bounds[0]
    figure, axes = plt.subplots(2, len(runs), figsize=(16, 9),
                                gridspec_kw={'height_ratios': [ranges[1], ranges[2]]}, squeeze=False)
    for column, run in enumerate(runs):
        selected = inside(run['points'], scene_bounds)
        points = run['points'][selected]
        for row, dimensions in enumerate(((0, 1), (0, 2))):
            axis = axes[row, column]
            axis.scatter(points[:, dimensions[0]], points[:, dimensions[1]], s=POINT_SIZE,
                         color=POINT_COLOR, linewidths=0, rasterized=True)
            truth = run['groundtruth']
            axis.plot(truth[:, dimensions[0]], truth[:, dimensions[1]], '--',
                      color='black', linewidth=.8, label='GT camera path')
            decorate(axis, scene_bounds, dimensions)
            if row == 0:
                axis.set_title(f"{run['label']}\n{selected.sum():,} / {len(run['points']):,} points inside shared box")
            if column == 0:
                axis.legend(loc='lower right', fontsize=8)
    figure.suptitle('Same scene bounds, metric scale and point size', fontsize=16)
    figure.text(.5, .015, 'Scene box comes from one RGB-D reference frame plus the GT camera path. '
                'No ICP, scale fitting or outlier removal. See full-extent figure for every point.',
                ha='center', fontsize=9)
    figure.tight_layout(rect=(0, .04, 1, .94))
    save_figure(figure, output, 'maps_scene')


def full_extent_figure(runs, bounds, output):
    figure, axes = plt.subplots(2, len(runs), figsize=(15, 13),
                                gridspec_kw={'height_ratios': [3.2, 1]}, squeeze=False)
    for column, run in enumerate(runs):
        points = run['points']
        for row, dimensions in enumerate(((0, 1), (1, 2))):
            axis = axes[row, column]
            axis.scatter(points[:, dimensions[0]], points[:, dimensions[1]], s=POINT_SIZE,
                         color=POINT_COLOR, linewidths=0, rasterized=True)
            decorate(axis, bounds, dimensions)
            if row == 0:
                axis.set_title(f"{run['label']}\nAll {len(points):,} points")
    figure.suptitle('Uncropped maps: full extents on identical axes', fontsize=16)
    figure.text(.5, .015, 'Every saved PLY vertex is shown in each projection. '
                'Distant landmarks are not automatically classified as errors.', ha='center', fontsize=10)
    figure.tight_layout(rect=(0, .04, 1, .95))
    save_figure(figure, output, 'maps_full_extent')


def detail_figure(runs, reference, bounds, output):
    figure, axes = plt.subplots(2, len(runs) + 1, figsize=(18, 9), squeeze=False)
    image = reference['image']
    left, top, right, bottom = reference['pixels']
    axes[0, 0].imshow(image)
    axes[0, 0].add_patch(Rectangle((left, top), right - left, bottom - top,
                                  fill=False, edgecolor='#d62728', linewidth=2))
    axes[0, 0].set_title('Reference RGB frame\nRed box defines the shared static region')
    axes[1, 0].imshow(image.crop(reference['pixels']))
    axes[1, 0].set_title('Same static image region\nGray geometry: its RGB-D sample with GT pose')
    for axis in axes[:, 0]:
        axis.axis('off')
    for column, run in enumerate(runs, start=1):
        selected = inside(run['points'], bounds)
        known = inside(run['known_points'], bounds)
        points = run['points'][selected]
        landmarks = run['known_points'][known]
        for row, dimensions in enumerate(((0, 1), (0, 2))):
            axis = axes[row, column]
            surface = reference['region']
            axis.scatter(surface[:, dimensions[0]], surface[:, dimensions[1]],
                         s=1, color='#d7d7d7', linewidths=0, rasterized=True)
            # Show all PLY points first. Points without a surviving-observation
            # residual remain gray; no unsupported residual values are invented.
            axis.scatter(points[:, dimensions[0]], points[:, dimensions[1]], s=8,
                         color='#777777', linewidths=0, rasterized=True)
            colored = axis.scatter(landmarks[:, dimensions[0]], landmarks[:, dimensions[1]],
                                    s=8, c=run['errors'][known], cmap=ERROR_CMAP, norm=ERROR_NORM,
                                    linewidths=0, rasterized=True)
            decorate(axis, bounds, dimensions)
            if row == 0:
                axis.set_title(f"{run['label']}\n{selected.sum():,} points inside shared 3D box")
    figure.suptitle('Shared desk-and-monitor region in the ground-truth frame', fontsize=16)
    figure.subplots_adjust(left=.045, right=.89, bottom=.12, top=.87, wspace=.32, hspace=.4)
    color_axis = figure.add_axes([.92, .25, .012, .5])
    figure.colorbar(colored, cax=color_axis, extend='max', label='Final per-MapPoint 2D reprojection RMSE (px)')
    figure.text(.5, .025, 'Same crop and views for every map. Reference depths are a noisy single-frame sample, '
                'not a complete ground-truth surface. Gray map points lack residual data.',
                ha='center', fontsize=9)
    save_figure(figure, output, 'maps_static_detail')


def observed_detail_figure(runs, reference, bounds, output):
    """Show image-selected landmarks without restricting their 3D positions."""
    figure, axes = plt.subplots(3, len(runs) + 1, figsize=(18, 13), squeeze=False)
    left, top, right, bottom = reference['pixels']
    image = reference['image']
    axes[0, 0].imshow(image)
    axes[0, 0].add_patch(Rectangle(
        (left, top), right - left, bottom - top,
        fill=False, edgecolor='#d62728', linewidth=2,
    ))
    axes[0, 0].set_title('Same source frame for every run\nRed box defines image selection')
    axes[0, 0].axis('off')

    for row, dimensions in enumerate(((0, 1), (0, 2)), start=1):
        surface = reference['region']
        axes[row, 0].scatter(surface[:, dimensions[0]], surface[:, dimensions[1]],
                             s=1, color='#bdbdbd', linewidths=0, rasterized=True)
        decorate(axes[row, 0], bounds, dimensions)
        axes[row, 0].set_title('Reference depth geometry')

    for column, run in enumerate(runs, start=1):
        selection = run['image_selection']
        accepted = selection['accepted']
        surviving = selection['surviving']
        points = selection['points']
        errors = surviving['final_reprojection_rmse_px'].to_numpy()
        image_axis = axes[0, column]
        image_axis.imshow(image)
        image_axis.scatter(accepted['u_observed'], accepted['v_observed'], s=22,
                           facecolors='none', edgecolors='#aaaaaa', linewidths=.8)
        image_axis.scatter(surviving['u_observed'], surviving['v_observed'], s=24,
                           c=errors, cmap=ERROR_CMAP, norm=ERROR_NORM,
                           edgecolors='white', linewidths=.4)
        image_axis.set_xlim(left, right)
        image_axis.set_ylim(bottom, top)
        image_axis.set_title(
            f"{run['label']}\n{len(surviving)} / {len(accepted)} selected IDs in final log"
        )
        image_axis.axis('off')

        for row, dimensions in enumerate(((0, 1), (0, 2)), start=1):
            axis = axes[row, column]
            surface = reference['region']
            axis.scatter(surface[:, dimensions[0]], surface[:, dimensions[1]],
                         s=1, color='#bdbdbd', linewidths=0, rasterized=True)
            colored = axis.scatter(
                points[:, dimensions[0]], points[:, dimensions[1]], s=28,
                c=errors, cmap=ERROR_CMAP, norm=ERROR_NORM,
                edgecolors='#333333', linewidths=.3, rasterized=True,
            )
            decorate(axis, bounds, dimensions)

    figure.suptitle('Landmarks selected by image observations: final reconstructed positions', fontsize=16)
    figure.subplots_adjust(left=.045, right=.89, bottom=.11, top=.90, wspace=.32, hspace=.32)
    color_axis = figure.add_axes([.92, .28, .012, .43])
    figure.colorbar(colored, cax=color_axis, extend='max',
                   label='Final per-MapPoint 2D reprojection RMSE (px)')
    figure.text(
        .5, .035,
        'Image row: accepted tracking associations inside the same rectangle; hollow gray = ID absent from final observation log.\n'
        '3D rows: every retained selected landmark, with shared bounds covering all runs and the reference patch.\n'
        'Trajectory-based rigid alignment; reference depth uses the GT camera pose. Color measures reprojection error.',
        ha='center', fontsize=10,
    )
    save_figure(figure, output, 'maps_static_detail')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--run', action='append', nargs=2, metavar=('LABEL', 'DIRECTORY'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference-frame', type=int, default=1)
    parser.add_argument('--static-region', type=int, nargs=4, required=True, metavar=('LEFT', 'TOP', 'RIGHT', 'BOTTOM'))
    parser.add_argument('--detail-selection', choices=('image-observations', 'spatial'),
                        default='image-observations',
                        help='Select detail landmarks through image associations or a 3D box')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    truth = file_interface.read_tum_trajectory_file(str(args.dataset / 'groundtruth.txt'))
    runs = [load_run(label, directory, truth, .01) for label, directory in args.run]
    runs = prepare_maps(runs, args.output)
    reference = reference_scene(args.dataset, args.reference_frame, truth,
                                 runs[0]['directory'] / 'settings.yaml', tuple(args.static_region))
    scene_bounds = limits(np.vstack((reference['scene'], truth.positions_xyz)), .25)
    region_bounds = limits(reference['region'], .15)
    if args.detail_selection == 'image-observations':
        for index, run in enumerate(runs):
            selection = select_observed_landmarks(run, reference)
            run['image_selection'] = selection
            selection['accepted'].to_csv(args.output / f'map_{index + 1}_selected_observations.csv', index=False)
            selection['surviving'].to_csv(args.output / f'map_{index + 1}_selected_landmarks.csv', index=False)
        detail_points = [reference['region']] + [run['image_selection']['points'] for run in runs]
        region_bounds = limits(np.vstack(detail_points), .15)
    full_bounds = limits(np.vstack([run['points'] for run in runs]), .3)
    scene_figure(runs, scene_bounds, args.output)
    full_extent_figure(runs, full_bounds, args.output)
    if args.detail_selection == 'image-observations':
        observed_detail_figure(runs, reference, region_bounds, args.output)
    else:
        detail_figure(runs, reference, region_bounds, args.output)
    metadata = {
        'alignment': 'Same SE(3) ATE alignment on common GT-associated tracking-OK frames; no scaling or ICP',
        'scene_bounds_world_m': scene_bounds.tolist(),
        'detail_bounds_world_m': region_bounds.tolist(),
        'reference_image': reference['filename'],
        'reference_timestamp': reference['timestamp'],
        'reference_gt_difference_ms': reference['gt_difference_ms'],
        'static_region_pixels': args.static_region,
        'detail_selection': args.detail_selection,
        'runs': {},
    }
    for index, run in enumerate(runs):
        scene_count = int(inside(run['points'], scene_bounds).sum())
        region_count = int(inside(run['points'], region_bounds).sum())
        metadata['runs'][run['label']] = {
            'directory': str(run['directory']), 'points': len(run['points']),
            'scene_points': scene_count, 'points_inside_detail_bounds': region_count,
            'aligned_ply': f'map_{index + 1}_aligned.ply', **run['transform'],
        }
        if args.detail_selection == 'image-observations':
            selection = run['image_selection']
            metadata['runs'][run['label']]['selected_image_associations'] = len(selection['accepted'])
            metadata['runs'][run['label']]['selected_final_landmarks'] = len(selection['surviving'])
            print(run['label'], 'image-selected:', len(selection['accepted']),
                  'retained in final observation log:', len(selection['surviving']))
        print(run['label'], 'total:', len(run['points']), 'scene:', scene_count,
              'inside detail bounds:', region_count)
    (args.output / 'alignment_and_crops.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print('Visual comparison:', args.output.resolve())


if __name__ == '__main__':
    main()
