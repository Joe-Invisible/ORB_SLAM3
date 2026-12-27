#!/usr/bin/env python3
"""Fetch selected KITTI odometry sequences from the official image zips.

data_odometry_color.zip is 69 GB and holds both colour cameras of all 22
sequences. Monocular experiments need only the left colour camera
(image_2) of a few sequences. This tool reads the zip's central directory
with HTTP range requests, then downloads only the wanted members:

  sequences/NN/image_2/*.png, sequences/NN/times.txt, sequences/NN/calib.txt

The archive stores its members uncompressed, and each sequence's image_2
files are contiguous. Each sequence's image_2 block is therefore downloaded
as one byte span, in parallel chunks (one S3 connection is slow), written to
a temporary file, and split into its member files. Every file's CRC-32 is
checked against the central directory.

Output layout (as in the official zip, without its leading dataset/):

  OUTPUT/sequences/NN/image_2/000000.png ...
  OUTPUT/sequences/NN/times.txt
  OUTPUT/sequences/NN/calib.txt

Ground-truth poses are a separate small download (data_odometry_poses.zip).

With --camera image_0 the left grey camera is taken from
data_odometry_gray.zip (22 GB) in the same way.

Usage: fetch_kitti_odometry.py OUTPUT 04 05 ... [--camera image_0] [--connections 12]
"""

import argparse
import concurrent.futures
import os
import struct
import sys
import time
import urllib.request
import zlib
from pathlib import Path

BASE_URL = 'https://s3.eu-central-1.amazonaws.com/avg-kitti'

# Image folder -> archive that holds it.
ARCHIVES = {
    'image_0': f'{BASE_URL}/data_odometry_gray.zip',
    'image_2': f'{BASE_URL}/data_odometry_color.zip',
}

LOCAL_HEADER_SIZE = 30
CHUNK_BYTES = 32 * 1024 * 1024


# ------------------------------------------------------------------
# HTTP range requests
# ------------------------------------------------------------------

def fetch_range(url, start, end, attempts=5):
    """Return bytes [start, end] inclusive, retrying on network errors."""
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={'Range': f'bytes={start}-{end}'})
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
            if len(data) != end - start + 1:
                raise IOError(f'short read: {len(data)} of {end - start + 1} bytes')
            return data
        except (OSError, IOError) as error:
            if attempt + 1 == attempts:
                raise
            print(f'  retry {start}-{end} after: {error}', file=sys.stderr)
            time.sleep(2 * (attempt + 1))


def archive_size(url):
    request = urllib.request.Request(url, method='HEAD')
    with urllib.request.urlopen(request, timeout=60) as response:
        return int(response.headers['Content-Length'])


# ------------------------------------------------------------------
# Zip central directory (with zip64 extensions)
# ------------------------------------------------------------------

class Member:
    def __init__(self, name, header_offset, size, crc):
        self.name = name
        self.header_offset = header_offset
        self.size = size
        self.crc = crc


def read_central_directory(url):
    total = archive_size(url)
    tail = fetch_range(url, total - 65536 - 22, total - 1)

    locator = tail.rfind(b'PK\x06\x07')
    if locator < 0:
        raise ValueError('Expected a zip64 archive')
    zip64_end_offset = struct.unpack('<Q', tail[locator + 8:locator + 16])[0]
    zip64_end = fetch_range(url, zip64_end_offset, zip64_end_offset + 55)
    directory_size, directory_offset = struct.unpack('<QQ', zip64_end[40:56])

    directory = fetch_range(url, directory_offset, directory_offset + directory_size - 1)
    members = []
    position = 0
    while directory[position:position + 4] == b'PK\x01\x02':
        method = struct.unpack('<H', directory[position + 10:position + 12])[0]
        crc, compressed, uncompressed = struct.unpack('<III', directory[position + 16:position + 28])
        name_length, extra_length, comment_length = struct.unpack(
            '<HHH', directory[position + 28:position + 34])
        header_offset = struct.unpack('<I', directory[position + 42:position + 46])[0]

        name_start = position + 46
        name = directory[name_start:name_start + name_length].decode()
        extra = directory[name_start + name_length:name_start + name_length + extra_length]

        # Zip64 extra field: replaces any 32-bit field that is 0xFFFFFFFF.
        cursor = 0
        while cursor + 4 <= len(extra):
            field_id, field_length = struct.unpack('<HH', extra[cursor:cursor + 4])
            if field_id == 1:
                values = extra[cursor + 4:cursor + 4 + field_length]
                index = 0
                if uncompressed == 0xFFFFFFFF:
                    uncompressed = struct.unpack('<Q', values[index:index + 8])[0]
                    index += 8
                if compressed == 0xFFFFFFFF:
                    compressed = struct.unpack('<Q', values[index:index + 8])[0]
                    index += 8
                if header_offset == 0xFFFFFFFF:
                    header_offset = struct.unpack('<Q', values[index:index + 8])[0]
            cursor += 4 + field_length

        if not name.endswith('/'):
            if method != 0 or compressed != uncompressed:
                raise ValueError(f'{name}: expected a stored (uncompressed) member')
            members.append(Member(name, header_offset, compressed, crc))
        position = name_start + name_length + extra_length + comment_length
    return members


# ------------------------------------------------------------------
# Download and split one sequence
# ------------------------------------------------------------------

def download_span(url, start, end, target, connections):
    """Download bytes [start, end] into target using parallel range requests."""
    length = end - start + 1
    with open(target, 'wb') as stream:
        stream.truncate(length)

    chunks = [(offset, min(offset + CHUNK_BYTES, end + 1) - 1)
              for offset in range(start, end + 1, CHUNK_BYTES)]

    def fetch_chunk(chunk):
        chunk_start, chunk_end = chunk
        data = fetch_range(url, chunk_start, chunk_end)
        with open(target, 'r+b') as stream:
            stream.seek(chunk_start - start)
            stream.write(data)
        return len(data)

    done = 0
    began = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=connections) as pool:
        for size in pool.map(fetch_chunk, chunks):
            done += size
            rate = done / max(time.time() - began, 1e-3) / 1e6
            print(f'\r  {done / 1e9:6.2f} / {length / 1e9:.2f} GB  {rate:5.1f} MB/s',
                  end='', flush=True)
    print()


def extract_member(block, block_start, member, output_root):
    """Copy one stored member out of the downloaded block and check its CRC."""
    header_position = member.header_offset - block_start
    block.seek(header_position)
    header = block.read(LOCAL_HEADER_SIZE)
    if header[:4] != b'PK\x03\x04':
        raise ValueError(f'{member.name}: no local header at {member.header_offset}')
    name_length, extra_length = struct.unpack('<HH', header[26:30])
    name = block.read(name_length).decode()
    if name != member.name:
        raise ValueError(f'local header names {name}, expected {member.name}')
    block.seek(extra_length, os.SEEK_CUR)
    data = block.read(member.size)
    if zlib.crc32(data) != member.crc:
        raise ValueError(f'{member.name}: CRC mismatch')

    target = output_root / member.name.removeprefix('dataset/')
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def fetch_sequence(sequence, camera, members, output_root, connections):
    url = ARCHIVES[camera]
    prefix = f'dataset/sequences/{sequence}/'
    images = sorted((m for m in members if m.name.startswith(f'{prefix}{camera}/')),
                    key=lambda m: m.header_offset)
    small_files = [m for m in members
                   if m.name in (prefix + 'times.txt', prefix + 'calib.txt')]
    if not images or len(small_files) != 2:
        raise ValueError(f'Sequence {sequence} not found in the archive')

    image_directory = output_root / 'sequences' / sequence / camera
    if image_directory.is_dir() and len(list(image_directory.glob('*.png'))) == len(images):
        print(f'sequence {sequence}: already complete ({len(images)} images)')
        return

    # The block runs from the first image's local header to the end of the
    # last image's data. A local header's extra field is at most 64 KiB.
    last = images[-1]
    block_start = images[0].header_offset
    block_end = last.header_offset + LOCAL_HEADER_SIZE + len(last.name) + 65535 + last.size
    print(f'sequence {sequence}: {len(images)} images, {(block_end - block_start) / 1e9:.2f} GB')

    block_path = output_root / f'.block_{sequence}.tmp'
    download_span(url, block_start, block_end, block_path, connections)
    with open(block_path, 'rb') as block:
        for member in images:
            extract_member(block, block_start, member, output_root)
    block_path.unlink()

    for member in small_files:
        data = fetch_range(url, member.header_offset,
                           member.header_offset + LOCAL_HEADER_SIZE + len(member.name)
                           + 65535 + member.size)
        name_length, extra_length = struct.unpack('<HH', data[26:30])
        body_start = LOCAL_HEADER_SIZE + name_length + extra_length
        body = data[body_start:body_start + member.size]
        if zlib.crc32(body) != member.crc:
            raise ValueError(f'{member.name}: CRC mismatch')
        target = output_root / member.name.removeprefix('dataset/')
        target.write_bytes(body)

    print(f'sequence {sequence}: done, CRC-checked')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output', type=Path)
    parser.add_argument('sequences', nargs='+', help='two-digit sequence numbers, e.g. 04')
    parser.add_argument('--camera', choices=sorted(ARCHIVES), default='image_2')
    parser.add_argument('--connections', type=int, default=12,
                        help='parallel range requests (default 12)')
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    print('reading the archive directory ...')
    members = read_central_directory(ARCHIVES[args.camera])
    for sequence in args.sequences:
        fetch_sequence(sequence, args.camera, members, args.output, args.connections)


if __name__ == '__main__':
    main()
