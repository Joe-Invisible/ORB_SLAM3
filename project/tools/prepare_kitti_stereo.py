#!/usr/bin/env python3
"""Add the right colour camera (raw image_03) to a prepared KITTI sequence.

Input:
  SOURCE_DIR  a sequence prepared by prepare_kitti_odometry.py or
              prepare_kitti_raw_imu.py (camera.csv, image_2, groundtruth.txt,
              optionally imu.csv)
  RIGHT_DIR   the raw drive's sync/image_03 folder (data/*.png,
              timestamps.txt)

Output (OUTPUT): camera.csv with a right_filename column, image_2 and
image_3 (symlinks), groundtruth.txt and, if present, imu.csv (symlinks), for
orbslam_dataset_player --sensor stereo or --sensor stereo-imu.

Frames and clocks
-----------------
Odometry frame k is raw sync frame k (see prepare_kitti_raw_imu.py), so the
left image image_2/NNNNNN.png is paired with image_03/data/00000NNNNN.png.

camera.csv keeps the source's rows unchanged: the same frames, in the same
order, with the same timestamps. A stereo-inertial run therefore uses
exactly the frames and the IMU clock of the mono-inertial run it is
compared with. The source drops frames before the IMU stream starts; a
stereo-only run from a mono-inertial source inherits that.

The right image is given the left image's timestamp. On drive
2011_09_30_drive_0020 the raw image_03 timestamps lead image_02 by
0.44-0.65 ms; this is ignored.

Calibration is not written here: the stereo settings are in
project/config/kitti_stereo_06/.

Usage: prepare_kitti_stereo.py SOURCE_DIR RIGHT_DIR OUTPUT
"""

import argparse
import os
import struct
from pathlib import Path


def read_camera_csv(path):
    """Rows of a native camera.csv as (timestamp_ns, filename) pairs."""
    lines = Path(path).read_text().strip().split('\n')
    header = lines[0].split(',')
    if header[:2] != ['timestamp_ns', 'filename'] or len(header) != 2:
        raise SystemExit(f'{path}: expected only timestamp_ns,filename columns, found {header}')

    rows = []
    for line in lines[1:]:
        timestamp, filename = line.split(',')
        rows.append((int(timestamp), filename))
    return rows


def png_size(path):
    """(width, height) from a PNG header, without decoding the image."""
    with open(path, 'rb') as stream:
        header = stream.read(24)
    if header[:8] != b'\x89PNG\r\n\x1a\n':
        raise SystemExit(f'{path}: not a PNG file')
    return struct.unpack('>II', header[16:24])


def right_image_name(left_filename):
    """image_2/000123.png -> image_3/0000000123.png (raw sync numbering)."""
    frame = int(Path(left_filename).stem)
    return f'image_3/{frame:010d}.png'


def link(target, link_path):
    if link_path.is_symlink() or link_path.exists():
        link_path.unlink()
    os.symlink(target, link_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('source_dir', type=Path)
    parser.add_argument('right_dir', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()

    source = args.source_dir.resolve()
    right_data = (args.right_dir / 'data').resolve()
    if not right_data.is_dir():
        raise SystemExit(f'{right_data}: no such folder')

    camera = read_camera_csv(source / 'camera.csv')

    # Every left frame needs a right image of the same size.
    pairs = []
    for timestamp, left_name in camera:
        right_name = right_image_name(left_name)
        right_path = right_data / Path(right_name).name
        if not right_path.exists():
            raise SystemExit(f'Missing right image for {left_name}: {right_path}')

        left_size = png_size(source / left_name)
        right_size = png_size(right_path)
        if left_size != right_size:
            raise SystemExit(f'{left_name} is {left_size}, {right_path.name} is {right_size}')

        pairs.append((timestamp, left_name, right_name))

    args.output.mkdir(parents=True, exist_ok=True)
    with open(args.output / 'camera.csv', 'w') as stream:
        stream.write('timestamp_ns,filename,right_filename\n')
        for timestamp, left_name, right_name in pairs:
            stream.write(f'{timestamp},{left_name},{right_name}\n')

    link((source / 'image_2').resolve(), args.output / 'image_2')
    link(right_data, args.output / 'image_3')
    link((source / 'groundtruth.txt').resolve(), args.output / 'groundtruth.txt')
    if (source / 'imu.csv').exists():
        link((source / 'imu.csv').resolve(), args.output / 'imu.csv')

    print(f'Frames: {len(pairs)}, {pairs[0][1]} to {pairs[-1][1]}')
    print(f'Right images: {right_data}')
    print(f'IMU stream: {"linked" if (source / "imu.csv").exists() else "none in source"}')


if __name__ == '__main__':
    main()
