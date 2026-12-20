#!/usr/bin/env python3
"""Fetch the IMU stream and timestamps of one KITTI raw drive.

KITTI odometry sequences are cut from KITTI raw drives, which also carry an
OXTS RT3003 GPS/IMU. Each raw drive comes as two archives:

  DRIVE_sync.zip     rectified images, resampled to the camera frames (10 Hz)
  DRIVE_extract.zip  unrectified data, with the IMU at its native ~100 Hz

Both are several GB, almost all images and LiDAR scans. This tool reads
each archive's central directory with HTTP range requests and downloads
only these members:

  extract: oxts/** and image_02/timestamps.txt
  sync:    oxts/timestamps.txt and image_02/timestamps.txt
  DATE_calib.zip: the whole archive (a few KB)

Wanted members that are close together in an archive are downloaded as one
byte span and then split, since thousands of small range requests to S3
are slow. Stored and deflated members are supported, and every file's
CRC-32 is checked against the central directory.

Output layout:

  OUTPUT/DRIVE/extract/oxts/...         OUTPUT/DRIVE/sync/oxts/timestamps.txt
  OUTPUT/DRIVE/extract/image_02/...     OUTPUT/DRIVE/sync/image_02/timestamps.txt
  OUTPUT/DATE/calib_*.txt

Usage: fetch_kitti_raw_imu.py OUTPUT 2011_09_30_drive_0020
"""

import argparse
import struct
import sys
import time
import urllib.request
import zlib
from pathlib import Path

BASE_URL = 'https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data'

LOCAL_HEADER_SIZE = 30

# Wanted members closer than this are fetched in the same request.
MERGE_GAP_BYTES = 1024 * 1024


# ------------------------------------------------------------------
# HTTP range requests
# ------------------------------------------------------------------

def fetch_range(url, start, end, attempts=5):
    """Return bytes [start, end] inclusive, retrying on network errors."""
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={'Range': f'bytes={start}-{end}'})
            with urllib.request.urlopen(request, timeout=120) as response:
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
# Zip central directory (plain or zip64)
# ------------------------------------------------------------------

class Member:
    def __init__(self, name, method, header_offset, compressed_size, size, crc):
        self.name = name
        self.method = method
        self.header_offset = header_offset
        self.compressed_size = compressed_size
        self.size = size
        self.crc = crc


def locate_central_directory(url):
    """Return (offset, size) of the central directory."""
    total = archive_size(url)
    tail_start = max(0, total - 65536 - 22)
    tail = fetch_range(url, tail_start, total - 1)

    locator = tail.rfind(b'PK\x06\x07')
    if locator >= 0:
        zip64_end_offset = struct.unpack('<Q', tail[locator + 8:locator + 16])[0]
        zip64_end = fetch_range(url, zip64_end_offset, zip64_end_offset + 55)
        size, offset = struct.unpack('<QQ', zip64_end[40:56])
        return offset, size

    end = tail.rfind(b'PK\x05\x06')
    if end < 0:
        raise ValueError(f'{url}: no end of central directory record')
    size, offset = struct.unpack('<II', tail[end + 12:end + 20])
    return offset, size


def apply_zip64_extra(extra, size, compressed_size, header_offset):
    """Replace 32-bit fields that are 0xFFFFFFFF with their zip64 values."""
    cursor = 0
    while cursor + 4 <= len(extra):
        field_id, field_length = struct.unpack('<HH', extra[cursor:cursor + 4])
        if field_id == 1:
            values = extra[cursor + 4:cursor + 4 + field_length]
            index = 0
            if size == 0xFFFFFFFF:
                size = struct.unpack('<Q', values[index:index + 8])[0]
                index += 8
            if compressed_size == 0xFFFFFFFF:
                compressed_size = struct.unpack('<Q', values[index:index + 8])[0]
                index += 8
            if header_offset == 0xFFFFFFFF:
                header_offset = struct.unpack('<Q', values[index:index + 8])[0]
        cursor += 4 + field_length
    return size, compressed_size, header_offset


def read_central_directory(url):
    offset, size = locate_central_directory(url)
    directory = fetch_range(url, offset, offset + size - 1)

    members = []
    position = 0
    while directory[position:position + 4] == b'PK\x01\x02':
        method = struct.unpack('<H', directory[position + 10:position + 12])[0]
        crc, compressed_size, size = struct.unpack('<III', directory[position + 16:position + 28])
        name_length, extra_length, comment_length = struct.unpack(
            '<HHH', directory[position + 28:position + 34])
        header_offset = struct.unpack('<I', directory[position + 42:position + 46])[0]

        name_start = position + 46
        name = directory[name_start:name_start + name_length].decode()
        extra = directory[name_start + name_length:name_start + name_length + extra_length]
        size, compressed_size, header_offset = apply_zip64_extra(
            extra, size, compressed_size, header_offset)

        if not name.endswith('/'):
            members.append(Member(name, method, header_offset, compressed_size, size, crc))
        position = name_start + name_length + extra_length + comment_length
    return members


# ------------------------------------------------------------------
# Downloading members
# ------------------------------------------------------------------

def group_into_spans(members):
    """Group members (sorted by offset) whose data lie close together."""
    spans = []
    for member in sorted(members, key=lambda m: m.header_offset):
        # Generous allowance for the local header's name and extra field.
        end = member.header_offset + LOCAL_HEADER_SIZE + 1024 + member.compressed_size
        if spans and member.header_offset - spans[-1]['end'] <= MERGE_GAP_BYTES:
            spans[-1]['members'].append(member)
            spans[-1]['end'] = max(spans[-1]['end'], end)
        else:
            spans.append({'start': member.header_offset, 'end': end, 'members': [member]})
    return spans


def extract_member(span_bytes, span_start, member):
    """Return the member's uncompressed bytes from a downloaded span."""
    local = member.header_offset - span_start
    if span_bytes[local:local + 4] != b'PK\x03\x04':
        raise ValueError(f'{member.name}: local header not found')
    name_length, extra_length = struct.unpack('<HH', span_bytes[local + 26:local + 30])
    data_start = local + LOCAL_HEADER_SIZE + name_length + extra_length
    raw = span_bytes[data_start:data_start + member.compressed_size]

    if member.method == 0:
        data = raw
    elif member.method == 8:
        data = zlib.decompressobj(-15).decompress(raw)
    else:
        raise ValueError(f'{member.name}: unsupported compression method {member.method}')

    if len(data) != member.size or zlib.crc32(data) != member.crc:
        raise ValueError(f'{member.name}: size or CRC-32 mismatch')
    return data


def download_members(url, members, output, strip_prefix):
    spans = group_into_spans(members)
    total_bytes = sum(span['end'] - span['start'] for span in spans)
    print(f'  {len(members)} files in {len(spans)} request(s), {total_bytes / 1e6:.1f} MB')

    archive_end = archive_size(url) - 1
    for span in spans:
        end = min(span['end'], archive_end)
        span_bytes = fetch_range(url, span['start'], end)
        for member in span['members']:
            data = extract_member(span_bytes, span['start'], member)
            relative = member.name[len(strip_prefix):] if member.name.startswith(strip_prefix) else member.name
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def fetch_drive_archive(output, drive, kind, wanted):
    date = drive[:10]
    url = f'{BASE_URL}/{drive}/{drive}_{kind}.zip'
    print(f'{drive}_{kind}.zip: reading the archive directory ...')
    members = read_central_directory(url)

    prefix = f'{date}/{drive}_{kind}/'
    selected = [m for m in members if wanted(m.name[len(prefix):])]
    if not selected:
        raise ValueError(f'{url}: no wanted members under {prefix}')
    download_members(url, selected, output / drive / kind, prefix)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output', type=Path)
    parser.add_argument('drive', help='for example 2011_09_30_drive_0020')
    args = parser.parse_args()

    date = args.drive[:10]

    fetch_drive_archive(
        args.output, args.drive, 'extract',
        lambda name: name.startswith('oxts/') or name == 'image_02/timestamps.txt')
    fetch_drive_archive(
        args.output, args.drive, 'sync',
        lambda name: name in ('oxts/timestamps.txt', 'image_02/timestamps.txt'))

    calib_url = f'{BASE_URL}/{date}_calib.zip'
    print(f'{date}_calib.zip: reading the archive directory ...')
    download_members(calib_url, read_central_directory(calib_url), args.output, '')
    print('done, CRC-checked')


if __name__ == '__main__':
    main()
