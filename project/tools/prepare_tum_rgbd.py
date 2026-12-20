#!/usr/bin/env python3
"""Create a zero-copy RGB-D view for orbslam_dataset_player from TUM lists."""

import argparse
from bisect import bisect_left, bisect_right
import csv
from decimal import Decimal
from pathlib import Path


def timestamp_ns(value):
    nanoseconds = Decimal(value) * 1_000_000_000
    if not nanoseconds.is_finite() or nanoseconds < 0:
        raise ValueError('Require a finite nonnegative source timestamp')
    if nanoseconds != nanoseconds.to_integral_value():
        raise ValueError('Source timestamp exceeds nanosecond precision')
    return int(nanoseconds)


def read_images(source, name, skip_missing=False):
    """Read a TUM image list as (timestamp_ns, relative path) records.

    With skip_missing, listed images absent from disk are left out and
    reported instead of failing. Some Bonn RGB-D Dynamic sequences list depth
    images that their archives do not contain.
    """
    records = []
    missing = []
    for line in (source / name).read_text().splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        fields = line.split()
        if len(fields) != 2:
            raise ValueError(f'Malformed {name} row: {line}')
        time, key = timestamp_ns(fields[0]), fields[1]
        relative = Path(key)
        if relative.is_absolute() or '..' in relative.parts or any(c in key for c in ',"\r\n'):
            raise ValueError('Require a safe source-relative image filename')
        if not (source / relative).is_file():
            if not skip_missing:
                raise ValueError(f'Missing source image: {key}')
            missing.append(key)
            continue
        if records and time <= records[-1][0]:
            raise ValueError(f'{name} timestamps must be strictly increasing')
        records.append((time, key))
    if not records:
        raise ValueError(f'No images in {name}')
    if missing:
        print(f'Skipped {len(missing)} images listed in {name} but missing on disk:')
        for key in missing:
            print(f'  {key}')
    return records


def associate(rgb, depth, max_difference_ns):
    """TUM's closest-first, one-to-one greedy association, in integer ns.

    Sensor timestamps are preserved independently. Association only selects
    existing depth images; it does not resample, interpolate or shift them.
    """
    if max_difference_ns <= 0:
        raise ValueError('Association tolerance must be positive')
    depth_times = [record[0] for record in depth]
    candidates = []
    for rgb_index, (time, _) in enumerate(rgb):
        begin = bisect_right(depth_times, time - max_difference_ns)
        end = bisect_left(depth_times, time + max_difference_ns)
        for depth_index in range(begin, end):
            candidates.append((abs(time - depth_times[depth_index]), rgb_index, depth_index))
    used_rgb, used_depth, pairs = set(), set(), []
    for _, rgb_index, depth_index in sorted(candidates):
        if rgb_index not in used_rgb and depth_index not in used_depth:
            pairs.append((rgb_index, depth_index))
            used_rgb.add(rgb_index)
            used_depth.add(depth_index)
    return sorted(pairs)


def prepare(source, output, max_difference_ns=20_000_000, skip_missing=False):
    source, output = Path(source).resolve(), Path(output).resolve()
    rgb = read_images(source, 'rgb.txt', skip_missing)
    depth = read_images(source, 'depth.txt', skip_missing)
    pairs = associate(rgb, depth, max_difference_ns)
    if len(pairs) < 2:
        raise ValueError('Fewer than two matched RGB-D frames')
    # Standard TUM directory layout; reject unexpected paths before writing.
    if any(not key.startswith('rgb/') for _, key in rgb):
        raise ValueError('Expected color images beneath rgb/')
    if any(not key.startswith('depth/') for _, key in depth):
        raise ValueError('Expected depth images beneath depth/')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'rgb').symlink_to(source / 'rgb', target_is_directory=True)
    (output / 'depth').symlink_to(source / 'depth', target_is_directory=True)
    if (source / 'groundtruth.txt').is_file():
        (output / 'groundtruth.txt').symlink_to(source / 'groundtruth.txt')
    with (output / 'camera.csv').open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['timestamp_ns', 'filename', 'depth_filename', 'depth_timestamp_ns'])
        for rgb_index, depth_index in pairs:
            color_time, color_path = rgb[rgb_index]
            depth_time, depth_path = depth[depth_index]
            writer.writerow([color_time, color_path, depth_path, depth_time])
    maximum_ms = max(abs(rgb[r][0] - depth[d][0]) for r, d in pairs) / 1_000_000
    print(f'Matched {len(pairs)}/{len(rgb)} RGB frames to {len(depth)} depth frames; '
          f'maximum separation {maximum_ms:.3f} ms')
    print(f'Zero-copy dataset: {output}')
    return len(pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--max-difference', default='0.02', help='Strict pairing tolerance in seconds')
    parser.add_argument('--skip-missing-images', action='store_true',
                        help='Leave out listed images that are missing on disk, and report them')
    args = parser.parse_args()
    prepare(args.source, args.output, timestamp_ns(args.max_difference),
            args.skip_missing_images)


if __name__ == '__main__':
    main()
