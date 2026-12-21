#!/usr/bin/env python3
"""Create a monocular-inertial dataset for orbslam_dataset_player from TUM-VI.

The source is an extracted sequence in EuRoC format, such as
dataset-room1_512_16. Only the left camera (cam0) is used.

The images are written as 8-bit files with the CLAHE contrast enhancement of
the upstream example (Examples/Monocular-Inertial/mono_inertial_tum_vi.cc).
IMU samples and ground truth are copied without changes. The ground truth is
the motion-capture pose of the IMU: "seconds x y z qx qy qz qw".
"""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

CLAHE_CLIP_LIMIT = 3.0
CLAHE_TILES = (8, 8)


def read_rows(path, columns):
    """Rows of a EuRoC csv file, with strictly increasing timestamps."""
    rows = []
    with path.open(newline='') as stream:
        for row in csv.reader(stream):
            if not row or row[0].startswith('#'):
                continue
            row = [field.strip() for field in row]
            if len(row) < columns:
                raise ValueError(f'Malformed row in {path}: {row}')
            if rows and int(row[0]) <= int(rows[-1][0]):
                raise ValueError(f'Timestamps must increase in {path}: {row[0]}')
            rows.append(row[:columns])
    if not rows:
        raise ValueError(f'No data in {path}')
    return rows


def seconds(timestamp_ns):
    """Exact decimal seconds of an integer nanosecond timestamp."""
    whole, fraction = divmod(int(timestamp_ns), 1_000_000_000)
    return f'{whole}.{fraction:09d}'


def enhance_image(source, target):
    image = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f'Cannot read {source}')
    clahe = cv2.createCLAHE(CLAHE_CLIP_LIMIT, CLAHE_TILES)
    if not cv2.imwrite(str(target), clahe.apply(image)):
        raise ValueError(f'Cannot write {target}')


def prepare(source, output, jobs=4):
    mav = Path(source).resolve() / 'mav0'
    output = Path(output).resolve()
    images = read_rows(mav / 'cam0' / 'data.csv', 2)
    imu = read_rows(mav / 'imu0' / 'data.csv', 7)
    poses = read_rows(mav / 'mocap0' / 'data.csv', 8)
    if any(Path(name).name != name for _, name in images):
        raise ValueError('Expected plain image file names')

    output.mkdir(parents=True, exist_ok=False)
    (output / 'cam0').mkdir()
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(
            lambda row: enhance_image(mav / 'cam0' / 'data' / row[1], output / 'cam0' / row[1]),
            images))

    with (output / 'camera.csv').open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['timestamp_ns', 'filename'])
        writer.writerows([time, f'cam0/{name}'] for time, name in images)
    with (output / 'imu.csv').open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['timestamp_ns', 'gyro_x', 'gyro_y', 'gyro_z',
                         'accel_x', 'accel_y', 'accel_z'])
        writer.writerows(imu)
    with (output / 'groundtruth.txt').open('x') as stream:
        for time, x, y, z, qw, qx, qy, qz in poses:
            stream.write(' '.join([seconds(time), x, y, z, qx, qy, qz, qw]) + '\n')

    print(f'{output}: {len(images)} images, {len(imu)} IMU samples, {len(poses)} poses')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('source', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    prepare(args.source, args.output, args.jobs)


if __name__ == '__main__':
    main()
