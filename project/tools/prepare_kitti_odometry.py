#!/usr/bin/env python3
"""Create a zero-copy monocular view of one KITTI odometry sequence.

Uses the left colour camera (image_2) by default: segmentation needs colour,
and the greyscale image_0 is a different physical camera, so its pixels would
not line up with masks computed on image_2. --camera image_0 selects the left
grey camera, for which a published recalibration exists (see
project/config/kitti_mono_imu_gray/settings.yaml).

Output layout, read by orbslam_dataset_player:

  camera.csv        timestamp_ns, filename
  image_2/          symlink to the sequence's images (or image_0/)
  groundtruth.txt   Twc of the chosen camera, TUM format
  settings.yaml     ORB-SLAM3 monocular settings for this sequence

Timestamps
  times.txt gives seconds from the start of the sequence (first frame 0).
  They are written unchanged, in nanoseconds; KITTI records at about 10 Hz.

Ground truth
  poses/NN.txt gives, per frame, the 3x4 pose of the image_0 (left greyscale)
  camera in the first image_0 frame. Rectified KITTI cameras share one
  orientation, and P2 = K2 [I | t2] places image_2 at camera-centre
  -t2 in image_0 coordinates (about 6 cm to the left). So

      T_w_cam2 = T_w_cam0 * T_cam0_cam2,   T_cam0_cam2 = [I | -t2],
      t2 = K2^-1 * P2[:, 3].

  For image_0 the poses are used unchanged (P0 has no offset).

Settings
  Intrinsics come from P2 (P0 for image_0) in the sequence's calib.txt; image
  size from the first image. The images are rectified, so distortion is zero.
  ORB and viewer settings are those of Examples/Monocular/KITTI04-12.yaml.

Usage: prepare_kitti_odometry.py KITTI_ROOT SEQUENCE --output DIR
       [--camera image_0]
  KITTI_ROOT contains sequences/NN/{image_2,times.txt,calib.txt} and
  poses/NN.txt.
"""

import argparse
import csv
from decimal import Decimal
from pathlib import Path

import cv2
import numpy as np


SETTINGS_TEMPLATE = """%YAML:1.0

# KITTI odometry sequence {sequence}, {camera_name}, monocular.
# Written by project/tools/prepare_kitti_odometry.py from the sequence's
# calib.txt ({projection_name}) and image size. Rectified images: zero distortion.
# ORB and viewer settings follow Examples/Monocular/KITTI04-12.yaml.

File.version: "1.0"

Camera.type: "PinHole"

Camera1.fx: {fx:.6f}
Camera1.fy: {fy:.6f}
Camera1.cx: {cx:.6f}
Camera1.cy: {cy:.6f}

Camera1.k1: 0.0
Camera1.k2: 0.0
Camera1.p1: 0.0
Camera1.p2: 0.0

Camera.width: {width}
Camera.height: {height}

Camera.fps: 10

# The player reads PNGs with OpenCV, which returns BGR.
Camera.RGB: 0

ORBextractor.nFeatures: 2000
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: 20
ORBextractor.minThFAST: 7

Viewer.KeyFrameSize: 0.1
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 1.0
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.15
Viewer.CameraLineWidth: 2.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -10.0
Viewer.ViewpointZ: -0.1
Viewer.ViewpointF: 2000.0
"""


# Image folder -> projection matrix in calib.txt and description.
CAMERAS = {
    'image_0': ('P0', 'left grey camera (image_0)'),
    'image_2': ('P2', 'left colour camera (image_2)'),
}


def read_projection(calib_path, name):
    for line in calib_path.read_text().splitlines():
        if line.startswith(name + ':'):
            values = [float(value) for value in line.split()[1:]]
            return np.array(values).reshape(3, 4)
    raise ValueError(f'{name} not found in {calib_path}')


def camera_offset(projection):
    """Translation t with P = K [I | t], for a rectified projection matrix."""
    intrinsics = projection[:, :3]
    return np.linalg.solve(intrinsics, projection[:, 3])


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
    quaternion /= np.linalg.norm(quaternion)
    return quaternion if quaternion[3] >= 0 else -quaternion


def prepare(kitti_root, sequence, output, camera='image_2'):
    projection_name, camera_name = CAMERAS[camera]
    kitti_root, output = Path(kitti_root).resolve(), Path(output).resolve()
    sequence_dir = kitti_root / 'sequences' / sequence
    images = sorted((sequence_dir / camera).glob('*.png'))
    times = [line.strip() for line in (sequence_dir / 'times.txt').read_text().splitlines()
             if line.strip()]
    poses = np.loadtxt(kitti_root / 'poses' / f'{sequence}.txt').reshape(-1, 3, 4)

    if not (len(images) == len(times) == len(poses)):
        raise ValueError(f'Counts differ: {len(images)} images, {len(times)} times, '
                         f'{len(poses)} poses')
    for index, image in enumerate(images):
        if image.stem != f'{index:06d}':
            raise ValueError(f'Unexpected image name {image.name} at index {index}')

    projection = read_projection(sequence_dir / 'calib.txt', projection_name)
    offset = camera_offset(projection)
    cam0_to_camera = np.eye(4)
    cam0_to_camera[:3, 3] = -offset

    first = cv2.imread(str(images[0]), cv2.IMREAD_UNCHANGED)
    height, width = first.shape[:2]

    output.mkdir(parents=True, exist_ok=False)
    (output / camera).symlink_to(sequence_dir / camera, target_is_directory=True)

    timestamps_ns = [int(Decimal(value) * 1_000_000_000) for value in times]
    if any(b <= a for a, b in zip(timestamps_ns, timestamps_ns[1:])):
        raise ValueError('times.txt is not strictly increasing')

    with (output / 'camera.csv').open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['timestamp_ns', 'filename'])
        for timestamp, image in zip(timestamps_ns, images):
            writer.writerow([timestamp, f'{camera}/{image.name}'])

    with (output / 'groundtruth.txt').open('x') as stream:
        stream.write(f'# Twc of the {camera} camera, KITTI odometry sequence {sequence}\n')
        stream.write('# from poses/NN.txt (image_0) and ' + projection_name +
                     ' (prepare_kitti_odometry.py)\n')
        stream.write('# timestamp tx ty tz qx qy qz qw\n')
        for timestamp, pose in zip(timestamps_ns, poses):
            world_to_cam0 = np.eye(4)
            world_to_cam0[:3, :] = pose
            world_to_camera = world_to_cam0 @ cam0_to_camera
            x, y, z, w = matrix_to_quaternion(world_to_camera[:3, :3])
            tx, ty, tz = world_to_camera[:3, 3]
            stream.write(f'{timestamp / 1e9:.9f} {tx:.9f} {ty:.9f} {tz:.9f} '
                         f'{x:.9f} {y:.9f} {z:.9f} {w:.9f}\n')

    (output / 'settings.yaml').write_text(SETTINGS_TEMPLATE.format(
        sequence=sequence,
        camera_name=camera_name, projection_name=projection_name,
        fx=projection[0, 0], fy=projection[1, 1],
        cx=projection[0, 2], cy=projection[1, 2],
        width=width, height=height))

    print(f'Sequence {sequence}: {len(images)} frames, {width}x{height}, '
          f'{camera} centre offset from image_0 {np.round(-offset, 4)} m')
    print(f'Zero-copy dataset: {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('kitti_root', type=Path)
    parser.add_argument('sequence', help='two-digit sequence number, e.g. 04')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--camera', choices=sorted(CAMERAS), default='image_2')
    args = parser.parse_args()
    prepare(args.kitti_root, args.sequence, args.output, args.camera)


if __name__ == '__main__':
    main()
