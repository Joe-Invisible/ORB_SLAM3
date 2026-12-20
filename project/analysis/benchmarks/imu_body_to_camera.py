#!/usr/bin/env python3
"""Convert an inertial ORB-SLAM3 trajectory from IMU-body to camera poses.

For IMU sensors, System::SaveTrajectoryEuRoC writes T_w_b, the IMU body
pose, with timestamps in nanoseconds. Ground truth of camera datasets is a
camera pose, and the body-camera lever arm (1.4 m on KITTI) would add
position error at every turn. This script writes

  T_w_c = T_w_b * T_b_c

with T_b_c read from the settings file's IMU.T_b_c1, and timestamps in
seconds, in TUM format (timestamp tx ty tz qx qy qz qw).

Usage: imu_body_to_camera.py TRAJECTORY SETTINGS_YAML OUTPUT
"""

import argparse
import re
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def read_body_to_camera(settings_path):
    """IMU.T_b_c1 from an OpenCV YAML settings file."""
    text = Path(settings_path).read_text()
    match = re.search(r'IMU\.T_b_c1:.*?data:\s*\[(.*?)\]', text, re.S)
    if not match:
        raise ValueError(f'{settings_path}: no IMU.T_b_c1')
    values = [float(v) for v in match.group(1).replace('\n', ' ').split(',')]
    return np.array(values).reshape(4, 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('trajectory', type=Path)
    parser.add_argument('settings', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()

    T_b_c = read_body_to_camera(args.settings)
    rows = np.loadtxt(args.trajectory, ndmin=2)

    with open(args.output, 'w') as stream:
        for row in rows:
            T_w_b = np.eye(4)
            T_w_b[:3, :3] = Rotation.from_quat(row[4:8]).as_matrix()
            T_w_b[:3, 3] = row[1:4]

            T_w_c = T_w_b @ T_b_c
            position = T_w_c[:3, 3]
            quaternion = Rotation.from_matrix(T_w_c[:3, :3]).as_quat()   # x y z w

            values = [row[0] / 1e9, *position, *quaternion]
            stream.write(' '.join(f'{v:.9f}' for v in values) + '\n')


if __name__ == '__main__':
    main()
