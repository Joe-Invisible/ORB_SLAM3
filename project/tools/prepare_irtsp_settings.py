#!/usr/bin/env python3
"""Convert the explicit Kalibr candidate to ORB-SLAM3/iRTSP replay settings."""
import argparse
from pathlib import Path

import numpy as np
import yaml


def convert(candidate, output):
    candidate, output = Path(candidate), Path(output)
    cam = yaml.safe_load((candidate / 'camchain-imucam.yaml').read_text())['cam0']
    noise = yaml.safe_load((candidate / 'imu-noise-input.yaml').read_text())
    if (cam['camera_model'], cam['distortion_model']) != ('pinhole', 'radtan'):
        raise ValueError('Only calibrated pinhole/radtan input is supported')
    tci = np.asarray(cam['T_cam_imu'], dtype=float)
    if tci.shape != (4, 4) or not np.all(np.isfinite(tci)):
        raise ValueError('Invalid extrinsic matrix')
    if not np.allclose(tci[3], [0, 0, 0, 1]) or not np.allclose(tci[:3, :3].T @ tci[:3, :3], np.eye(3), atol=1e-8):
        raise ValueError('Extrinsics are not a rigid transform')
    tbc = np.linalg.inv(tci)
    lines = ['%YAML:1.0', '', '# Experimental iRTSP calibration candidate; not independent validation.',
             '# Source: ' + str(candidate.resolve()),
             '# Fixed landscape orientation, lens/capture configuration and resolution.',
             '# cv::imread returns BGR. No image/K rotation or image resizing.',
             'File.version: "1.0"', 'Camera.type: "PinHole"']
    for key, v in zip(('fx', 'fy', 'cx', 'cy'), cam['intrinsics']):
        lines.append(f'Camera1.{key}: {v:.17g}')
    for key, v in zip(('k1', 'k2', 'p1', 'p2'), cam['distortion_coeffs']):
        lines.append(f'Camera1.{key}: {v:.17g}')
    lines += [f'Camera.width: {cam["resolution"][0]}', f'Camera.height: {cam["resolution"][1]}',
              'Camera.fps: 30', 'Camera.RGB: 0', '',
              '# Camera -> IMU/body = inverse(Kalibr T_cam_imu).',
              'IMU.T_b_c1: !!opencv-matrix', '   rows: 4', '   cols: 4', '   dt: f',
              '   data: [' + ', '.join(f'{v:.17g}' for v in tbc.ravel()) + ']']
    for key, source in [('NoiseGyro', 'gyroscope_noise_density'), ('NoiseAcc', 'accelerometer_noise_density'),
                        ('GyroWalk', 'gyroscope_random_walk'), ('AccWalk', 'accelerometer_random_walk'),
                        ('Frequency', 'update_rate')]:
        lines.append(f'IMU.{key}: {float(noise[source])!r}')
    lines += ['', '# GyroWalk=1e-5 is an engineering assumption; Allan K was unresolved.',
              '# The player applies these adapter-only settings, exactly once.',
              '# Kalibr convention: t_imu = t_camera + timeshift_cam_imu.',
              f'Irtsp.CameraToImuShiftSeconds: {float(cam["timeshift_cam_imu"]):.17g}',
              'Irtsp.AppleRawAcceleration: 1', 'Irtsp.MaxImuGapSeconds: 0.015', '',
              'ORBextractor.nFeatures: 1000', 'ORBextractor.scaleFactor: 1.2',
              'ORBextractor.nLevels: 8', 'ORBextractor.iniThFAST: 20', 'ORBextractor.minThFAST: 7', '',
              'Viewer.KeyFrameSize: 0.05', 'Viewer.KeyFrameLineWidth: 1.0',
              'Viewer.GraphLineWidth: 0.9', 'Viewer.PointSize: 2.0',
              'Viewer.CameraSize: 0.08', 'Viewer.CameraLineWidth: 3.0',
              'Viewer.ViewpointX: 0.0', 'Viewer.ViewpointY: -0.7',
              'Viewer.ViewpointZ: -1.8', 'Viewer.ViewpointF: 500.0']
    with output.open('x') as f:
        f.write('\n'.join(lines) + '\n')
    print(output.resolve())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('candidate', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    convert(args.candidate, args.output)
