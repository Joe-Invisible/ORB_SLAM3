#!/usr/bin/env python3
"""Create a zero-copy RGB-D view of one OpenLORIS-Scene package sequence.

The output has the layout orbslam_dataset_player and the project analysis
scripts read:

  camera.csv        timestamp_ns, filename, depth_filename, depth_timestamp_ns
  color/            symlink to the sequence's colour images
  aligned_depth/    symlink to the depth images registered to colour
  groundtruth.txt   Twc of the colour camera (TUM format)
  groundtruth_base.txt  symlink to the original ground truth

Ground truth
  OpenLORIS ground truth is the planar pose of base_link (z = 0, yaw only)
  from offline LiDAR SLAM for every scene except office. It is converted to
  the colour optical frame with the static extrinsics in trans_matrix.yaml:

      Twc = Tw_base * T_base_laser * T_laser_color   (market, ...)
      Twc = Tw_base * T_base_color                   (cafe: no laser frame)

  The camera attitude in the result is therefore the mounting attitude
  turned by the robot's yaw. Pitch and roll of the robot while driving, and
  any floor slope, are not in the ground truth.

Colour and depth are paired with the TUM one-to-one closest-first rule
(prepare_tum_rgbd.associate).
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from prepare_tum_rgbd import associate, read_images, timestamp_ns


def read_opencv_yaml(path):
    """Parse a yaml file in OpenCV's dialect (%YAML:1.0 and !!opencv-matrix)."""
    import cv2

    storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not storage.isOpened():
        raise FileNotFoundError(path)
    return storage


def read_extrinsics(path):
    """Map (parent, child) to the 4x4 transform T_parent_child."""
    storage = read_opencv_yaml(path)
    entries = storage.getNode('trans_matrix')
    transforms = {}
    for index in range(entries.size()):
        entry = entries.at(index)
        parent = entry.getNode('parent_frame').string()
        child = entry.getNode('child_frame').string()
        transforms[(parent, child)] = entry.getNode('matrix').mat()
    storage.release()
    return transforms


def base_to_color_transform(transforms):
    """T_base_color from trans_matrix.yaml.

    Some scenes (market) chain the colour camera through the laser frame;
    others (cafe) give base_link -> d400_color_optical_frame directly.
    """
    color = 'd400_color_optical_frame'
    if ('base_link', color) in transforms:
        return transforms[('base_link', color)]
    if ('base_link', 'laser') in transforms and ('laser', color) in transforms:
        return transforms[('base_link', 'laser')] @ transforms[('laser', color)]
    raise ValueError('trans_matrix.yaml has no base_link -> colour camera chain')


def quaternion_to_matrix(x, y, z, w):
    norm = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def matrix_to_quaternion(rotation):
    """(x, y, z, w) of a rotation matrix, with w >= 0."""
    trace = np.trace(rotation)
    if trace > 0:
        s = 2.0 * np.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (rotation[2, 1] - rotation[1, 2]) / s
        y = (rotation[0, 2] - rotation[2, 0]) / s
        z = (rotation[1, 0] - rotation[0, 1]) / s
    else:
        axis = int(np.argmax(np.diag(rotation)))
        i, j, k = axis, (axis + 1) % 3, (axis + 2) % 3
        s = 2.0 * np.sqrt(1.0 + rotation[i, i] - rotation[j, j] - rotation[k, k])
        q = np.zeros(4)
        q[i] = 0.25 * s
        q[j] = (rotation[j, i] + rotation[i, j]) / s
        q[k] = (rotation[k, i] + rotation[i, k]) / s
        q[3] = (rotation[k, j] - rotation[j, k]) / s
        x, y, z, w = q
    quaternion = np.array([x, y, z, w])
    return quaternion if quaternion[3] >= 0 else -quaternion


def write_camera_ground_truth(source, output, base_to_color):
    rows = np.loadtxt(source / 'groundtruth.txt')
    with open(output / 'groundtruth.txt', 'x') as stream:
        stream.write('# Twc of d400_color_optical_frame, from base_link ground truth\n')
        stream.write('# and trans_matrix.yaml (prepare_openloris.py)\n')
        stream.write('# timestamp tx ty tz qx qy qz qw\n')
        for row in rows:
            world_to_base = np.eye(4)
            world_to_base[:3, :3] = quaternion_to_matrix(*row[4:8])
            world_to_base[:3, 3] = row[1:4]

            world_to_color = world_to_base @ base_to_color
            x, y, z, w = matrix_to_quaternion(world_to_color[:3, :3])
            tx, ty, tz = world_to_color[:3, 3]
            # Keep the source's timestamp text precision (8 decimals).
            stream.write(f'{row[0]:.8f} {tx:.9f} {ty:.9f} {tz:.9f} '
                         f'{x:.9f} {y:.9f} {z:.9f} {w:.9f}\n')
    return len(rows)


def prepare(source, output, max_difference_ns):
    source, output = Path(source).resolve(), Path(output).resolve()

    color = read_images(source, 'color.txt')
    depth = read_images(source, 'aligned_depth.txt')
    if any(not key.startswith('color/') for _, key in color):
        raise ValueError('Expected colour images beneath color/')
    if any(not key.startswith('aligned_depth/') for _, key in depth):
        raise ValueError('Expected aligned depth images beneath aligned_depth/')

    pairs = associate(color, depth, max_difference_ns)
    if len(pairs) < 2:
        raise ValueError('Fewer than two matched colour/depth frames')

    transforms = read_extrinsics(source / 'trans_matrix.yaml')
    base_to_color = base_to_color_transform(transforms)

    output.mkdir(parents=True, exist_ok=False)
    (output / 'color').symlink_to(source / 'color', target_is_directory=True)
    (output / 'aligned_depth').symlink_to(source / 'aligned_depth', target_is_directory=True)
    (output / 'groundtruth_base.txt').symlink_to(source / 'groundtruth.txt')

    with (output / 'camera.csv').open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['timestamp_ns', 'filename', 'depth_filename', 'depth_timestamp_ns'])
        for color_index, depth_index in pairs:
            color_time, color_path = color[color_index]
            depth_time, depth_path = depth[depth_index]
            writer.writerow([color_time, color_path, depth_path, depth_time])

    poses = write_camera_ground_truth(source, output, base_to_color)

    maximum_ms = max(abs(color[c][0] - depth[d][0]) for c, d in pairs) / 1_000_000
    print(f'Matched {len(pairs)}/{len(color)} colour frames to {len(depth)} depth frames; '
          f'maximum separation {maximum_ms:.3f} ms')
    print(f'Converted {poses} ground-truth poses to the colour camera; '
          f'camera height above base_link {base_to_color[2, 3]:.3f} m')
    print(f'Zero-copy dataset: {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('source', type=Path, help='extracted package sequence, e.g. market1-1/')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--max-difference', default='0.02',
                        help='colour/depth pairing tolerance in seconds')
    args = parser.parse_args()
    prepare(args.source, args.output, timestamp_ns(args.max_difference))


if __name__ == '__main__':
    main()
