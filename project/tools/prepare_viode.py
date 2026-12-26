#!/usr/bin/env python3
"""Create a monocular-inertial dataset for orbslam_dataset_player from VIODE.

The source is one ROS 1 bag of the VIODE dataset (Minoda et al., RA-L 2021),
for example parking_lot/3_high.bag. Only the left camera (cam0) is used.

VIODE renders the same simulated flight four times, with no, few, some and
many moving vehicles. The images differ between the four bags; the flight and
the IMU data are the same.

Output:
  cam0/*.png           images as 8-bit grey, without contrast enhancement
  segmentation/*.png   ground-truth instance colours, for analysis only
  camera.csv, imu.csv  input of the player
  groundtruth.txt      simulated pose of the IMU: "seconds x y z qx qy qz qw"

Timestamps are the message header stamps. Needs the packages rosbags, numpy
and Pillow.
"""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore

IMAGE_TOPIC = '/cam0/image_raw'
SEGMENTATION_TOPIC = '/cam0/segmentation'
IMU_TOPIC = '/imu0'
POSE_TOPIC = '/odometry'

# Images waiting to be written, which bounds the memory use.
MAX_PENDING_IMAGES = 64


def stamp_ns(message):
    stamp = message.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def seconds(timestamp_ns):
    """Exact decimal seconds of an integer nanosecond timestamp."""
    whole, fraction = divmod(timestamp_ns, 1_000_000_000)
    return f'{whole}.{fraction:09d}'


def rgb_image(message):
    """The image as a height x width x 3 array in RGB order."""
    if message.encoding not in ('rgb8', 'bgr8'):
        raise ValueError(f'Unexpected image encoding {message.encoding}')
    rows = np.asarray(message.data, dtype=np.uint8).reshape(message.height, message.step)
    image = rows[:, :3 * message.width].reshape(message.height, message.width, 3)
    return image if message.encoding == 'rgb8' else image[:, :, ::-1]


def write_image(image, path, grey):
    picture = Image.fromarray(np.ascontiguousarray(image))
    if grey:
        picture = picture.convert('L')
    picture.save(path, compress_level=1)


def check_increasing(name, times):
    if not times:
        raise ValueError(f'No messages on {name}')
    if any(later <= earlier for earlier, later in zip(times, times[1:])):
        raise ValueError(f'Timestamps must increase on {name}')


def write_csv(path, header, rows):
    with path.open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def prepare(bag, output, jobs=4):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    folders = {IMAGE_TOPIC: output / 'cam0', SEGMENTATION_TOPIC: output / 'segmentation'}
    for folder in folders.values():
        folder.mkdir()

    image_times = {IMAGE_TOPIC: [], SEGMENTATION_TOPIC: []}
    imu = []
    poses = []
    pending = []
    typestore = get_typestore(Stores.ROS1_NOETIC)

    with Reader(bag) as reader, ThreadPoolExecutor(jobs) as pool:
        wanted = [IMAGE_TOPIC, SEGMENTATION_TOPIC, IMU_TOPIC, POSE_TOPIC]
        connections = [c for c in reader.connections if c.topic in wanted]
        for connection, _, raw in reader.messages(connections=connections):
            message = typestore.deserialize_ros1(raw, connection.msgtype)
            time = stamp_ns(message)

            if connection.topic == IMU_TOPIC:
                gyro = message.angular_velocity
                accel = message.linear_acceleration
                imu.append([time, gyro.x, gyro.y, gyro.z, accel.x, accel.y, accel.z])
            elif connection.topic == POSE_TOPIC:
                p = message.pose.pose.position
                q = message.pose.pose.orientation
                poses.append([time, p.x, p.y, p.z, q.x, q.y, q.z, q.w])
            else:
                image_times[connection.topic].append(time)
                path = folders[connection.topic] / f'{time}.png'
                grey = connection.topic == IMAGE_TOPIC
                pending.append(pool.submit(write_image, rgb_image(message), path, grey))
                if len(pending) >= MAX_PENDING_IMAGES:
                    pending.pop(0).result()
        for job in pending:
            job.result()

    check_increasing(IMAGE_TOPIC, image_times[IMAGE_TOPIC])
    check_increasing(IMU_TOPIC, [row[0] for row in imu])
    check_increasing(POSE_TOPIC, [row[0] for row in poses])

    write_csv(output / 'camera.csv', ['timestamp_ns', 'filename'],
              [[time, f'cam0/{time}.png'] for time in image_times[IMAGE_TOPIC]])
    write_csv(output / 'imu.csv',
              ['timestamp_ns', 'gyro_x', 'gyro_y', 'gyro_z', 'accel_x', 'accel_y', 'accel_z'],
              imu)
    with (output / 'groundtruth.txt').open('x') as stream:
        for time, *pose in poses:
            stream.write(' '.join([seconds(time)] + [repr(float(value)) for value in pose]) + '\n')

    print(f'{output}: {len(image_times[IMAGE_TOPIC])} images, '
          f'{len(image_times[SEGMENTATION_TOPIC])} segmentations, '
          f'{len(imu)} IMU samples, {len(poses)} poses')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('bag', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    prepare(args.bag, args.output, args.jobs)


if __name__ == '__main__':
    main()
