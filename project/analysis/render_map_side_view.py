#!/usr/bin/env python3
"""Render sparse maps side-on in their initial camera coordinate frames."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from evo.tools import file_interface

from visualize_rgbd_maps import read_ply


def load_cloud(label, directory):
    directory = Path(directory)
    points = read_ply(directory / 'ORB_SLAM3_PointCloud_map_0.ply')
    keyframes = file_interface.read_tum_trajectory_file(
        str(directory / 'KeyFrameTrajectory.txt')
    )
    first_pose = keyframes.poses_se3[0]
    # The exported PLY uses the raw map frame. Normalize it to the first
    # surviving keyframe's camera frame using its camera-to-world pose.
    camera_points = (points - first_pose[:3, 3]) @ first_pose[:3, :3]
    horizontal = camera_points[:, 2]
    vertical = -camera_points[:, 1]
    return {'label': label, 'horizontal': horizontal, 'vertical': vertical,
            'count': len(points), 'initial_timestamp': keyframes.timestamps[0]}


def draw_cloud(axis, cloud, args):
    horizontal = cloud['horizontal']
    vertical = cloud['vertical']
    visible = (
        (horizontal >= args.horizontal_limits[0])
        & (horizontal <= args.horizontal_limits[1])
        & (vertical >= args.vertical_limits[0])
        & (vertical <= args.vertical_limits[1])
    )
    # Every saved point is projected; only the explicitly labeled image
    # viewport clips the display. There is no cut along the viewing direction.
    axis.scatter(horizontal, vertical, s=args.point_size, color='#315d83',
                 linewidths=0, alpha=1, rasterized=True)
    axis.set_xlim(args.horizontal_limits)
    axis.set_ylim(args.vertical_limits)
    axis.set_aspect('equal', adjustable='box')
    axis.set_xlabel('Initial-camera forward distance (m)')
    axis.set_ylabel('Initial-camera up (m)')
    axis.grid(alpha=.17)
    axis.set_axisbelow(True)
    axis.set_title(
        f"{cloud['label']}\n{visible.sum():,} / {cloud['count']:,} landmarks in viewport",
        fontsize=12,
    )
    return int(visible.sum())


def save_figure(figure, output, name):
    figure.savefig(output / f'{name}.png', dpi=240)
    figure.savefig(output / f'{name}.pdf')
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', nargs=2, action='append', required=True,
                        metavar=('LABEL', 'DIRECTORY'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--horizontal-limits', nargs=2, type=float, default=(.5, 4.5))
    parser.add_argument('--vertical-limits', nargs=2, type=float, default=(-1.5, 1.75))
    parser.add_argument('--point-size', type=float, default=1.5,
                        help='Matplotlib marker area in square typographic points')
    args = parser.parse_args()
    if args.point_size <= 0:
        raise ValueError('Point size must be positive')
    for bounds in (args.horizontal_limits, args.vertical_limits):
        if not np.isfinite(bounds).all() or bounds[1] <= bounds[0]:
            raise ValueError('Viewport limits must be finite and increasing')

    clouds = [load_cloud(label, directory) for label, directory in args.run]
    if np.ptp([cloud['initial_timestamp'] for cloud in clouds]) > 1e-6:
        raise ValueError('Runs must share the same initial camera timestamp')
    args.output.mkdir(parents=True, exist_ok=False)

    figure, axes = plt.subplots(1, len(clouds), figsize=(5.4 * len(clouds), 5.6), squeeze=False)
    for axis, cloud in zip(axes[0], clouds):
        count = draw_cloud(axis, cloud, args)
        print(f"{cloud['label']}: {count:,}/{cloud['count']:,} points in the side-view viewport")
    figure.suptitle('Desk side view: unfiltered and person-filtered maps', fontsize=16)
    figure.text(
        .5, .035,
        'Same initial-camera side view, metric viewport and point size. '
        'All saved landmarks projected; viewport crop only.\n'
        'View along camera X; horizontal = camera Z, vertical = −camera Y. '
        'Coordinates use the common first keyframe; no geometry fitting.',
        ha='center', fontsize=9,
    )
    figure.tight_layout(rect=(0, .11, 1, .92))
    save_figure(figure, args.output, 'desk_side_comparison')

    for index, cloud in enumerate(clouds, start=1):
        figure, axis = plt.subplots(figsize=(5.4, 5.2))
        draw_cloud(axis, cloud, args)
        figure.tight_layout()
        save_figure(figure, args.output, f'desk_side_{index}')
    print('Snapshots:', args.output.resolve())


if __name__ == '__main__':
    main()
