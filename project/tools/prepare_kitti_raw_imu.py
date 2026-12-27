#!/usr/bin/env python3
"""Add the KITTI raw IMU stream to a prepared KITTI odometry sequence.

Input:
  MONO_DIR   a sequence prepared by prepare_kitti_odometry.py (camera.csv,
             image_2 or image_0, groundtruth.txt, settings.yaml)
  RAW_DIR    the drive fetched by fetch_kitti_raw_imu.py (extract/, sync/)
  CALIB_DIR  the date's calibration (calib_imu_to_velo.txt,
             calib_velo_to_cam.txt, calib_cam_to_cam.txt)

Output (OUTPUT): camera.csv, imu.csv, the image folder (symlink), groundtruth.txt
(symlink) and settings.yaml with an IMU block, for
orbslam_dataset_player --sensor mono-imu.

Frames and clocks
-----------------
Odometry frame k is raw sync frame k (checked pixel for pixel on sequence
06). Sequence 08 is the exception: it starts at raw frame 1100, which is
passed as --first-raw-frame. camera.csv keeps the odometry times (times.txt),
which equal the raw sync image timestamps minus that of the sequence's first
frame to within 3 ms. The tool stops if a neighbouring raw frame matches these
times better.

The images lag their timestamps relative to the OXTS clock. On drive
2011_09_30_drive_0020 (sequence 06) the camera rotation rate from monocular
SLAM matches the gyro best when each image is placed 73-76 ms after its
timestamp, and ground-truth speed matches OXTS speed at ~75 ms. The delay
is a command-line argument (--image-delay, seconds) and is written into
settings.yaml. IMU sample times become

  imu_time = oxts_time - first_sync_image_time - image_delay

on the camera.csv clock.

The OXTS IMU stream (extract/oxts) is ~100 Hz with two kinds of fault:
  - a stray first sample about 1.7 s before the rest;
  - short blocks written early: exact duplicates (data and timestamp) of
    samples ~60 ms later, which stand in for the real samples in between.
A sample is kept only if its timestamp is earlier than every later
sample's, which removes both and leaves the duplicates' originals. The
removed early blocks leave gaps of 20-40 ms.

Frames before the first IMU sample (plus one sample period) are dropped,
since inertial tracking needs IMU data before each frame.

IMU frame and extrinsics
------------------------
The OXTS axes are x forward, y left, z up; imu.csv uses wx, wy, wz (rad/s)
and ax, ay, az (m/s^2, including gravity) in that frame. For the rectified
left colour camera (image_2):

  T_c2_imu = [I | t2] * [R_rect_00 | 0] * T_cam0_velo * T_velo_imu

with t2 = K2^-1 P_rect_02[:, 3], and the same with P_rect_00 for the left grey
camera (image_0). settings.yaml gets T_b_c1 = T_c2_imu^-1.

Noise densities are estimated from the stream itself: the standard
deviation of first differences / sqrt(2), times sqrt(sample period). Vehicle
vibration counts as noise. Random-walk values are fixed defaults (see
--gyro-walk, --acc-walk).

Usage: prepare_kitti_raw_imu.py MONO_DIR RAW_DIR CALIB_DIR OUTPUT --image-delay 0.075
"""

import argparse
import os
from datetime import datetime
from pathlib import Path

import numpy as np

# Columns of an OXTS data line (see extract/oxts/dataformat.txt).
OXTS_AX, OXTS_AY, OXTS_AZ = 11, 12, 13
OXTS_WX, OXTS_WY, OXTS_WZ = 17, 18, 19


# ------------------------------------------------------------------
# Reading
# ------------------------------------------------------------------

def read_kitti_timestamps(path):
    """KITTI raw timestamps ('YYYY-MM-DD HH:MM:SS.nnnnnnnnn') as float seconds."""
    times = []
    for line in Path(path).read_text().split('\n'):
        if not line.strip():
            continue
        date, clock = line.split()
        whole = datetime.strptime(f'{date} {clock[:8]}', '%Y-%m-%d %H:%M:%S').timestamp()
        fraction = float('0.' + clock.split('.')[1])
        times.append(whole + fraction)
    return np.array(times)


def read_calib(path):
    """Key: values lines of a KITTI calibration file, as float arrays."""
    values = {}
    for line in Path(path).read_text().split('\n'):
        if ':' not in line:
            continue
        key, text = line.split(':', 1)
        try:
            values[key] = np.array([float(x) for x in text.split()])
        except ValueError:
            pass   # calib_time
    return values


def rigid(rotation, translation):
    transform = np.eye(4)
    transform[:3, :3] = np.asarray(rotation).reshape(3, 3)
    transform[:3, 3] = np.asarray(translation).reshape(3)
    return transform


def read_camera_csv(path):
    rows = Path(path).read_text().strip().split('\n')[1:]
    return [(int(row.split(',')[0]), row.split(',', 1)[1]) for row in rows]


# ------------------------------------------------------------------
# IMU stream
# ------------------------------------------------------------------

def clean_imu(times, samples):
    """Keep samples whose timestamp is earlier than every later sample's."""
    later_minimum = np.minimum.accumulate(times[::-1])[::-1]
    keep = np.ones(len(times), bool)
    keep[:-1] = times[:-1] < later_minimum[1:]

    # The stray first sample: a gap far beyond the sample period.
    steps = np.diff(times[keep])
    if len(steps) > 1 and steps[0] > 20 * np.median(steps):
        keep[np.flatnonzero(keep)[0]] = False
    return times[keep], samples[keep], len(times) - keep.sum()


def noise_density(signal, period):
    """White-noise density from first differences, per axis, then the mean."""
    discrete_std = np.std(np.diff(signal, axis=0), axis=0) / np.sqrt(2)
    return float(np.mean(discrete_std) * np.sqrt(period))


def frame_time_spread(odometry_times, raw_times, first_raw_frame):
    """Standard deviation (s) of raw minus odometry time, or infinity if raw frames run out."""
    raw = raw_times[first_raw_frame:first_raw_frame + len(odometry_times)]
    if first_raw_frame < 0 or len(raw) < len(odometry_times):
        return np.inf
    return float(np.std(raw - odometry_times))


def check_first_raw_frame(camera_rows, raw_times, first_raw_frame):
    """Stop if another raw frame nearby fits the odometry times better.

    Both clocks tick at about 10 Hz, so a wrong start frame shifts the times by
    a constant; only the jitter of the frame period gives it away.
    """
    odometry_times = np.array([t for t, _ in camera_rows]) * 1e-9
    candidates = range(first_raw_frame - 5, first_raw_frame + 6)
    spreads = {k: frame_time_spread(odometry_times, raw_times, k) for k in candidates}
    best = min(spreads, key=spreads.get)
    if best != first_raw_frame:
        raise SystemExit(f'Raw frame {best} fits the odometry times better than {first_raw_frame} '
                         f'({spreads[best] * 1e3:.3f} against {spreads[first_raw_frame] * 1e3:.3f} ms); '
                         'check --first-raw-frame')
    return spreads[first_raw_frame]


# ------------------------------------------------------------------
# Extrinsics
# ------------------------------------------------------------------

def camera_from_imu(calib_dir, camera='image_2'):
    imu_to_velo = read_calib(calib_dir / 'calib_imu_to_velo.txt')
    velo_to_cam = read_calib(calib_dir / 'calib_velo_to_cam.txt')
    cam_to_cam = read_calib(calib_dir / 'calib_cam_to_cam.txt')

    T_velo_imu = rigid(imu_to_velo['R'], imu_to_velo['T'])
    T_cam0_velo = rigid(velo_to_cam['R'], velo_to_cam['T'])
    T_rect0_cam0 = rigid(cam_to_cam['R_rect_00'], np.zeros(3))

    # image_2 -> P_rect_02
    projection = cam_to_cam['P_rect_0' + camera[-1]].reshape(3, 4)
    offset = np.linalg.solve(projection[:, :3], projection[:, 3])
    T_camera_rect0 = rigid(np.eye(3), offset)

    return T_camera_rect0 @ T_rect0_cam0 @ T_cam0_velo @ T_velo_imu


# ------------------------------------------------------------------
# Writing
# ------------------------------------------------------------------

def format_matrix(matrix):
    rows = [', '.join(f'{value: .9f}' for value in row) for row in matrix]
    return ',\n          '.join(rows)


def imu_settings_block(T_b_c, camera, densities, args):
    gyro_noise, acc_noise = densities
    return f"""
#--------------------------------------------------------------------------------------------
# IMU (OXTS RT3003, KITTI raw extract stream), added by prepare_kitti_raw_imu.py
#--------------------------------------------------------------------------------------------
# Images placed {args.image_delay * 1000:.1f} ms after their timestamps on the IMU clock
# (applied to imu.csv; see the tool's docstring).
# T_b_c1: camera (rectified {camera}) -> body (OXTS: x forward, y left, z up).
IMU.T_b_c1: !!opencv-matrix
   rows: 4
   cols: 4
   dt: f
   data: [{format_matrix(T_b_c)}]

# White noise estimated from the stream (includes vehicle vibration);
# random walks are fixed defaults.
IMU.NoiseGyro: {gyro_noise:.6e}
IMU.NoiseAcc: {acc_noise:.6e}
IMU.GyroWalk: {args.gyro_walk:.6e}
IMU.AccWalk: {args.acc_walk:.6e}
IMU.Frequency: 100.0
"""


def link(target, link_path):
    if link_path.is_symlink() or link_path.exists():
        link_path.unlink()
    os.symlink(target, link_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mono_dir', type=Path)
    parser.add_argument('raw_dir', type=Path)
    parser.add_argument('calib_dir', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--image-delay', type=float, required=True,
                        help='seconds each image lags its timestamp on the IMU clock')
    parser.add_argument('--first-raw-frame', type=int, default=0,
                        help='raw sync frame of odometry frame 0 (1100 for sequence 08)')
    parser.add_argument('--gyro-walk', type=float, default=1.9e-5)
    parser.add_argument('--acc-walk', type=float, default=3.0e-3)
    args = parser.parse_args()

    camera = read_camera_csv(args.mono_dir / 'camera.csv')
    camera_folder = Path(camera[0][1]).parent.name

    # IMU samples.
    oxts_times = read_kitti_timestamps(args.raw_dir / 'extract/oxts/timestamps.txt')
    data_dir = args.raw_dir / 'extract/oxts/data'
    oxts = np.array([np.loadtxt(data_dir / f'{k:010d}.txt') for k in range(len(oxts_times))])
    gyro = oxts[:, [OXTS_WX, OXTS_WY, OXTS_WZ]]
    accel = oxts[:, [OXTS_AX, OXTS_AY, OXTS_AZ]]
    times, samples, removed = clean_imu(oxts_times, np.hstack([gyro, accel]))

    sync_image_times = read_kitti_timestamps(args.raw_dir / 'sync/image_02/timestamps.txt')
    time_spread = check_first_raw_frame(camera, sync_image_times, args.first_raw_frame)
    sync_image_times = sync_image_times[args.first_raw_frame:]
    imu_ns = np.round((times - sync_image_times[0] - args.image_delay) * 1e9).astype(np.int64)

    period = float(np.median(np.diff(times)))
    densities = (noise_density(samples[:, :3], period), noise_density(samples[:, 3:], period))

    # Frames covered by IMU data.
    first_usable_ns = imu_ns[0] + int(period * 1e9)
    kept_frames = [(t, name) for t, name in camera if imu_ns[0] < t and first_usable_ns <= t <= imu_ns[-1]]

    args.output.mkdir(parents=True, exist_ok=True)
    with open(args.output / 'camera.csv', 'w') as stream:
        stream.write('timestamp_ns,filename\n')
        for t, name in kept_frames:
            stream.write(f'{t},{name}\n')
    with open(args.output / 'imu.csv', 'w') as stream:
        stream.write('timestamp_ns,gyro_x,gyro_y,gyro_z,accel_x,accel_y,accel_z\n')
        for t, row in zip(imu_ns, samples):
            stream.write(f'{t},' + ','.join(f'{v:.9g}' for v in row) + '\n')

    link((args.mono_dir / camera_folder).resolve(), args.output / camera_folder)
    link((args.mono_dir / 'groundtruth.txt').resolve(), args.output / 'groundtruth.txt')

    T_b_c = np.linalg.inv(camera_from_imu(args.calib_dir, camera_folder))
    settings = (args.mono_dir / 'settings.yaml').read_text()
    imu_block = imu_settings_block(T_b_c, camera_folder, densities, args)
    (args.output / 'settings.yaml').write_text(settings.rstrip('\n') + '\n' + imu_block)

    steps_ms = np.diff(imu_ns) / 1e6
    print(f'IMU: {len(imu_ns)} samples kept, {removed} removed; period {period * 1e3:.2f} ms, '
          f'largest gap {steps_ms.max():.1f} ms')
    print(f'Frames: {len(kept_frames)} of {len(camera)} kept, from {kept_frames[0][1]}; '
          f'odometry and raw times agree to {time_spread * 1e3:.2f} ms (std)')
    print(f'Noise densities: gyro {densities[0]:.3e} rad/s/sqrt(Hz), accel {densities[1]:.3e} m/s^2/sqrt(Hz)')
    print('T_b_c1 (camera -> body):')
    print(np.array2string(T_b_c, precision=4, suppress_small=True))


if __name__ == '__main__':
    main()
