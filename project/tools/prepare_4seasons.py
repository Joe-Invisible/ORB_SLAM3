#!/usr/bin/env python3
"""Create a monocular-inertial dataset for orbslam_dataset_player from 4Seasons.

The source is one recording of the 4Seasons dataset (Wenzel et al., GCPR
2020). Three of its archives are read directly, without unpacking them:

  NAME_stereo_images_undistorted.zip   only the left camera (cam0) is used
  NAME_imu_gnss.zip                    IMU at 2000 Hz
  NAME_reference_poses.zip             keyframe poses fused with RTK-GNSS

Output:
  cam0/*.png           grey images without the lowest rows (the car's bonnet)
  camera.csv, imu.csv  input of the player
  groundtruth.txt      metric poses of the left camera at the keyframes:
                       "seconds x y z qx qy qz qw"

All times count from the first image, on the common clock of the sensors.

IMU: every ten samples are averaged, which gives 200 Hz. The noise densities
are estimated from the averaged stream, as in prepare_kitti_raw_imu.py, and
printed for the settings file.

Reference poses: the positions of GNSSPoses.txt are in the units of the
dataset's own stereo-inertial odometry. Multiplying them by the "GNSS scale"
of Transformations.txt gives metres. Comparing with the raw GNSS positions
(septentrio.nmea) confirms this.

Usage: prepare_4seasons.py SOURCE_DIR recording_2020-03-24_17-36-22 OUTPUT
"""

import argparse
import csv
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

from prepare_kitti_raw_imu import noise_density

# DM-VIO (von Stumberg and Cremers, RA-L 2022) removes the same rows.
BONNET_ROWS = 96

IMU_SAMPLES_PER_MEAN = 10

# Images read ahead of the writers, which bounds the memory use.
IMAGES_PER_BATCH = 256


# ------------------------------------------------------------------
# Reading
# ------------------------------------------------------------------

def read_text(archive_path, name):
    """The text file called name, wherever it is inside the archive."""
    with zipfile.ZipFile(archive_path) as archive:
        members = [m for m in archive.namelist() if PurePosixPath(m).name == name]
        if len(members) != 1:
            raise ValueError(f'{archive_path}: expected one {name}, found {len(members)}')
        return archive.read(members[0]).decode()


def read_table(text, separator):
    """Timestamps in ns (as integers) and the remaining columns."""
    rows = [line.split(separator) for line in text.splitlines()
            if line.strip() and not line.startswith('#')]
    times = np.array([int(row[0]) for row in rows])
    values = np.array([[float(value) for value in row[1:]] for row in rows])
    return times, values


def read_gnss_scale(transformations):
    lines = transformations.splitlines()
    return float(lines[lines.index('# GNSS scale') + 1])


def left_images(archive):
    """Names of the left images, in the order of their timestamps."""
    names = [name for name in archive.namelist()
             if name.endswith('.png') and PurePosixPath(name).parent.name == 'cam0']
    return sorted(names, key=image_time)


def image_time(name):
    return int(PurePosixPath(name).stem)


# ------------------------------------------------------------------
# Conversion
# ------------------------------------------------------------------

def average_groups(times, samples, size):
    """Means of consecutive groups of samples, and of their timestamps."""
    count = len(times) // size
    offsets = times[:count * size].reshape(count, size) - times[0]
    mean_times = times[0] + np.rint(offsets.mean(axis=1)).astype(np.int64)
    mean_samples = samples[:count * size].reshape(count, size, -1).mean(axis=1)
    return mean_times, mean_samples


def write_cropped(png, path):
    image = Image.open(io.BytesIO(png)).convert('L')
    image.crop((0, 0, image.width, image.height - BONNET_ROWS)).save(path, compress_level=1)


def write_images(archive_path, output, jobs):
    """Write the cropped left images; return their timestamps."""
    (output / 'cam0').mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive, ThreadPoolExecutor(jobs) as pool:
        names = left_images(archive)
        for first in range(0, len(names), IMAGES_PER_BATCH):
            batch = names[first:first + IMAGES_PER_BATCH]
            pngs = [archive.read(name) for name in batch]
            paths = [output / 'cam0' / f'{image_time(name)}.png' for name in batch]
            list(pool.map(write_cropped, pngs, paths))
    return [image_time(name) for name in names]


def write_csv(path, header, rows):
    with open(path, 'w', newline='') as file:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(header)
        writer.writerows(rows)


def prepare(source, recording, output, jobs):
    imu_archive = source / f'{recording}_imu_gnss.zip'
    pose_archive = source / f'{recording}_reference_poses.zip'
    image_archive = source / f'{recording}_stereo_images_undistorted.zip'

    image_times = write_images(image_archive, output, jobs)
    start = image_times[0]
    write_csv(output / 'camera.csv', ['timestamp_ns', 'filename'],
              [[time - start, f'cam0/{time}.png'] for time in image_times])

    imu_times, imu_samples = read_table(read_text(imu_archive, 'imu.txt'), ' ')
    imu_times, imu_samples = average_groups(imu_times, imu_samples, IMU_SAMPLES_PER_MEAN)
    write_csv(output / 'imu.csv',
              ['timestamp_ns', 'gyro_x', 'gyro_y', 'gyro_z', 'accel_x', 'accel_y', 'accel_z'],
              [[time - start, *(f'{value:.9g}' for value in sample)]
               for time, sample in zip(imu_times, imu_samples)])

    pose_times, poses = read_table(read_text(pose_archive, 'GNSSPoses.txt'), ',')
    # Transformations.txt is stored next to the poses or next to the IMU data.
    try:
        transformations = read_text(pose_archive, 'Transformations.txt')
    except ValueError:
        transformations = read_text(imu_archive, 'Transformations.txt')
    scale = read_gnss_scale(transformations)
    with open(output / 'groundtruth.txt', 'w') as file:
        file.write(f'# Left camera of {recording}, GNSSPoses.txt in metres (GNSS scale {scale})\n')
        file.write('# timestamp tx ty tz qx qy qz qw\n')
        for time, pose in zip(pose_times, poses):
            values = [*(pose[:3] * scale), *pose[3:7]]
            file.write(f'{(time - start) * 1e-9:.9f} ' + ' '.join(f'{v:.9f}' for v in values) + '\n')

    period = np.median(np.diff(imu_times)) * 1e-9
    print(f'{output}: {len(image_times)} images, {len(imu_times)} IMU samples at {1 / period:.0f} Hz, '
          f'{len(pose_times)} reference poses')
    print(f'Noise densities: gyro {noise_density(imu_samples[:, :3], period):.3e} rad/s/sqrt(Hz), '
          f'accel {noise_density(imu_samples[:, 3:6], period):.3e} m/s^2/sqrt(Hz)')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('source', type=Path, help='folder with the archives')
    parser.add_argument('recording', help='for example recording_2020-03-24_17-36-22')
    parser.add_argument('output', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    options = parser.parse_args()
    prepare(options.source, options.recording, options.output, options.jobs)


if __name__ == '__main__':
    main()
