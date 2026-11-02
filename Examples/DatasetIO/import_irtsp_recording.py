#!/usr/bin/env python3
"""Import an untrimmed iRTSP on-device take into the existing DatasetIO player.

Format/timestamp reference: iRTSP INTEGRATION.md sections 5 and 9:
https://github.com/ryanrudes/irtsp-support/blob/main/INTEGRATION.md
Use the project .venv-irtsp: requires irtsp, av, numpy and pyliblzfse.
"""
import argparse
import bisect
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import shutil
import struct
import time

from irtsp_io.gst_video import rgb_png
from irtsp_io.provenance import OFFLINE_CLOCK


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_times(records, kind):
    times = [r.host_ts for r in records]
    require(len(times) >= 2 and all(math.isfinite(t) for t in times), f'Invalid {kind} timestamps/count')
    require(all(b > a for a, b in zip(times, times[1:])), f'Non-monotonic {kind} timestamps')


def match_intrinsics(times, movie_host, tolerance):
    """Require a unique match; never pair by index or hold the last matrix."""
    first = bisect.bisect_left(times, movie_host - tolerance)
    last = bisect.bisect_right(times, movie_host + tolerance)
    require(last - first == 1, f'Movie timestamp {movie_host:.9f}: expected one intrinsic record, got {last-first}')
    return first


def read_sidecar(source, manifest):
    import irtsp
    from irtsp.wire import RECORD_SIZE, decode_record
    import liblzfse

    require(manifest.get('schemaVersion') == 1, 'Unsupported manifest schema')
    require(manifest['config']['imuMode'] == 'raw', 'Recording must contain RAW accelerometer and gyro')
    raw = liblzfse.decompress((source/'imu.bin.lzfse').read_bytes())
    require(len(raw) % RECORD_SIZE == 0, 'Truncated IMU sidecar')
    buffers = [raw[i:i+RECORD_SIZE] for i in range(0, len(raw), RECORD_SIZE)]
    records = [decode_record(b) for b in buffers]
    require(len(records) == manifest['imu']['recordCount'], 'Manifest/sidecar record count mismatch')
    grouped = {name: [r for r in records if isinstance(r, cls)] for name, cls in
               [('gyro', irtsp.RawGyro), ('accel', irtsp.RawAccel), ('intrinsics', irtsp.Intrinsics)]}
    require(not any(isinstance(r, irtsp.IMU) for r in records), 'Fused IMU records are not raw input')
    for kind, rr in grouped.items():
        check_times(rr, kind)
        require(len(rr) == manifest['imu']['channels'][kind], f'Manifest/{kind} count mismatch')
        if kind in ('gyro', 'accel'):
            require(all(math.isfinite(v) for r in rr for v in getattr(r, kind)), f'Invalid {kind} measurement')
            require(all(b.host_ts-a.host_ts <= .015 for a, b in zip(rr, rr[1:])), f'{kind} gap exceeds 15 ms')
    anchor, wall = manifest['clockHostAnchor'], manifest['clockWallAnchor']
    require(all(math.isfinite(v) for v in (anchor, wall, manifest['videoStartHost'])), 'Invalid clock anchors')
    require(all(abs(r.unix_ts - (wall + (r.host_ts-anchor))) <= 2e-6 for r in records),
            'Sidecar timestamps disagree with manifest clock anchors')
    issues, previous = [], None
    for r, buf in zip(records, buffers):
        if previous is not None:
            delta = (r.seq-previous.seq) % 65536
            # Connect snapshots can reuse the current counter; periodic state
            # keyframes also have this flag but DO advance the wire sequence.
            if delta == 0 and buf[0] in (8, 11) and buf[1] & 1:
                continue
            require(0 < delta < 32768, 'Unexpected sidecar sequence duplication/regression')
            if delta != 1:
                issues.append(dict(previous_seq=previous.seq, next_seq=r.seq, missing=delta-1,
                                   previous_host_ts=previous.host_ts, next_host_ts=r.host_ts))
        previous = r
    return grouped, records, buffers, issues


def write_csv(path, columns, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def save_png(path, width, height, pixels):
    path.write_bytes(rgb_png(width, height, width*3, pixels))


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda: f.read(1024*1024), b''):
            h.update(data)
    return h.hexdigest()


def convert(source, output):
    import av
    source, output = Path(source).resolve(), Path(output).resolve()
    manifest = json.loads((source/'manifest.json').read_text())
    sensors, records, buffers, sequence_issues = read_sidecar(source, manifest)
    intrinsics = sensors['intrinsics']
    times = [r.host_ts for r in intrinsics]
    config = manifest['captureSettings']
    require(not config.get('multiCam'), 'Composite multi-camera footage is unsupported')
    require(not config.get('geometricDistortionCorrection') and config.get('stabilization') == 'off',
            'Capture geometry differs from our uncorrected/unstabilized calibration')
    output.mkdir(parents=True, exist_ok=False)
    (output/'camera').mkdir()
    shutil.copyfile(source/'manifest.json', output/'source_manifest.json')
    info = dict(format='DatasetIO-raw-v1', session_name=manifest['id'], complete=False,
                timestamp_clock='iPhone monotonic host_ts; unre-based', irtsp_mode='raw',
                gyro_units='rad/s', accel_units='m/s^2', source_type='irtsp-on-device-recording',
                source_directory=str(source), source_configuration=config,
                clock_anchor=dict(host_anchor=manifest['clockHostAnchor'], wall_anchor=manifest['clockWallAnchor']),
                video_backend=dict(mapping=OFFLINE_CLOCK), errors=[])
    metadata_path = output/'session_info.json'
    metadata_path.write_text(json.dumps(info, indent=2)+'\n')
    for kind in ('gyro', 'accel'):
        write_csv(output/(kind+'.csv'), ['timestamp_ns', 'host_ts', 'x', 'y', 'z', 'seq', 'gap', 'pc_arrival_ts'],
                  [dict(timestamp_ns=round(r.host_ts*1e9), host_ts=r.host_ts,
                        **dict(zip(('x', 'y', 'z'), getattr(r, kind))), seq=r.seq, gap='', pc_arrival_ts='')
                   for r in sensors[kind]])
    kr = []
    for r, buf in zip(records, buffers):
        if buf[0] == 5:
            row = {k: getattr(r, k) for k in ('host_ts', 'fx', 'fy', 'cx', 'cy', 'width', 'height', 'seq')}
            # irtsp 0.8 decodes K but omits the documented focus fields at 48/52/53.
            lens = struct.unpack_from('<f', buf, 48)[0]
            row.update(timestamp_ns=round(r.host_ts*1e9), lens_position=lens if math.isfinite(lens) else None,
                       focus_mode=buf[52] if buf[52] != 255 else None,
                       adjusting_focus=bool(buf[53]) if buf[53] != 255 else None, pc_arrival_ts='')
            kr.append(row)
    write_csv(output/'intrinsics.csv', list(kr[0]), kr)
    # Retain every original record, including format telemetry and fields not yet decoded.
    write_csv(output/'sidecar_records.csv', ['type', 'flags', 'seq', 'host_ts', 'unix_ts', 'wire_hex'],
              [dict(type=b[0], flags=b[1], seq=r.seq, host_ts=r.host_ts, unix_ts=r.unix_ts, wire_hex=b.hex())
               for r, b in zip(records, buffers)])
    columns = ['timestamp_ns', 'filename', 'host_ts', 'frame_index', 'width', 'height',
               'pc_decode_ts', 'intrinsics_host_ts', 'intrinsics_delta_s', 'rtp_timestamp', 'ssrc',
               'movie_pts', 'movie_time_base_num', 'movie_time_base_den', 'movie_relative_s',
               'movie_host_ts', 'movie_minus_intrinsics_s', 'import_decode_pc_mono_s']
    matched, residuals, camera_times = set(), [], []
    packets, discarded = 0, []
    last_movie = last_index = None
    pending = deque()
    started = time.monotonic()
    try:
        with (output/'camera.csv').open('x', newline='') as f, av.open(str(source/'video.mov')) as video, ThreadPoolExecutor(max_workers=2) as pool:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            require(len(video.streams.video) == 1, 'Expected one video track')
            stream = video.streams.video[0]
            stream.codec_context.thread_count = 2
            time_base = stream.time_base
            require(time_base is not None and float(time_base) > 0, 'Missing movie timescale')
            tolerance = min(float(time_base)/2 + 2e-9, min(b-a for a, b in zip(times, times[1:]))/4)
            require(int(stream.metadata.get('rotate', '0')) % 360 == 0, 'Rotated movie track requires separate calibration review')
            for packet in video.demux(stream):
                if packet.size:
                    packets += 1
                    require(not packet.is_corrupt, 'Corrupt movie packet')
                    if packet.is_discard:
                        discarded.append(dict(pts=packet.pts, time_base=str(time_base)))
                for frame in packet.decode():
                    decode_pc = time.monotonic()
                    require(frame.pts is not None, 'Decoded frame lacks PTS')
                    require(not frame.is_corrupt, 'Corrupt decoded frame')
                    require(getattr(frame, 'rotation', 0) % 360 == 0, 'Display-matrix rotation requires calibration review')
                    relative = float(frame.pts*frame.time_base)
                    require(last_movie is None or relative > last_movie, 'Non-monotonic movie PTS')
                    last_movie = relative
                    movie_host = manifest['videoStartHost'] + relative
                    index = match_intrinsics(times, movie_host, tolerance)
                    require(index not in matched and (last_index is None or index > last_index), 'Reused/out-of-order intrinsic record')
                    last_index = index
                    k = intrinsics[index]
                    require((frame.width, frame.height) == (k.width, k.height) ==
                            (config['deliveredWidth'], config['deliveredHeight']), 'Frame/intrinsics/capture geometry mismatch')
                    require(all(math.isfinite(getattr(k, key)) for key in ('fx', 'fy', 'cx', 'cy')) and k.fx > 0 and k.fy > 0,
                            'Invalid per-frame intrinsics')
                    number = len(camera_times)
                    filename = f'camera/{number:06d}.png'
                    pixels = frame.to_ndarray(format='rgb24').tobytes()
                    pending.append(pool.submit(save_png, output/filename, frame.width, frame.height, pixels))
                    if len(pending) >= 8:
                        pending.popleft().result()
                    # The movie clock is quantized. Use the uniquely joined sensor timestamp.
                    writer.writerow(dict(timestamp_ns=round(k.host_ts*1e9), filename=filename, host_ts=k.host_ts,
                        frame_index=number, width=frame.width, height=frame.height, pc_decode_ts='',
                        intrinsics_host_ts=k.host_ts, intrinsics_delta_s=0, rtp_timestamp='', ssrc='',
                        movie_pts=frame.pts, movie_time_base_num=frame.time_base.numerator,
                        movie_time_base_den=frame.time_base.denominator, movie_relative_s=relative,
                        movie_host_ts=movie_host, movie_minus_intrinsics_s=movie_host-k.host_ts,
                        import_decode_pc_mono_s=decode_pc))
                    matched.add(index)
                    residuals.append(movie_host-k.host_ts)
                    camera_times.append(k.host_ts)
                    if number % 300 == 0:
                        print(f'Imported {number+1} frames ({relative:.1f}s source); {time.monotonic()-started:.1f}s elapsed', flush=True)
            for task in pending:
                task.result()
        require(len(camera_times) >= 2, 'Fewer than two decoded frames')
        require(packets == manifest['video']['frameCount'], 'Movie packet/manifest frame count mismatch')
        active_issues = [v for v in sequence_issues if v['next_host_ts'] >= camera_times[0]
                         and v['previous_host_ts'] <= camera_times[-1]]
        require(not active_issues, 'Sidecar sequence gaps overlap the replay interval')
        # A missing last movie sample is observable evidence, never silently padded.
        unused = sorted(set(range(len(intrinsics))) - matched)
        report = dict(method=OFFLINE_CLOCK, match_tolerance_s=tolerance,
            movie_time_base=str(time_base), timestamp_origin='intrinsics.host_ts after unique MOV PTS association',
            source_sha256={name: sha256(source/name) for name in ('manifest.json', 'imu.bin.lzfse', 'video.mov')},
            software={p: importlib.metadata.version(p) for p in ('irtsp', 'av', 'pyliblzfse')},
            movie_packets=packets, decoded_frames=len(camera_times), discarded_packets=discarded,
            unmatched_intrinsics_indices=unused, sidecar_sequence_issues=sequence_issues,
            sequence_gaps_in_replay_interval=sum(v['missing'] for v in active_issues),
            max_abs_movie_intrinsics_delta_s=max(map(abs, residuals)),
            movie_intrinsics_delta_s_min=min(residuals), movie_intrinsics_delta_s_max=max(residuals),
            pc_arrival_timestamps_available=False, transport_latency_measurable=False,
            notes=['MOV PTS quantization is verified; raw intrinsics timestamps are retained, not movie-rounded timestamps.',
                   'PC import/decode times describe this offline conversion, not capture/network arrival.',
                   'All raw sensor rows are preserved with independent timestamps; the existing replay adapter alone changes signs/time offset.',
                   'Source sequence gaps outside the replay interval are retained here; none are allowed inside it.'])
        (output/'import_report.json').write_text(json.dumps(report, indent=2)+'\n')
        for kind, rr in sensors.items():
            info[kind+'_count'] = len(rr)
            info['observed_'+kind+'_rate_hz'] = (len(rr)-1)/(rr[-1].host_ts-rr[0].host_ts)
        info.update(camera_count=len(camera_times), observed_camera_rate_hz=(len(camera_times)-1)/(camera_times[-1]-camera_times[0]),
                    nominal_video_fps=manifest['video']['fps'], nominal_imu_rate_hz=manifest['config']['imuRateHz'],
                    stream_width=intrinsics[0].width, stream_height=intrinsics[0].height,
                    source_sequence_gaps=report['sequence_gaps_in_replay_interval'], dropped_writer_frames=0,
                    dropped_acquisition_events={}, missing_intrinsics_frame_associations=0,
                    offline_import=report, complete=True, end_utc=datetime.now(timezone.utc).isoformat())
        metadata_path.write_text(json.dumps(info, indent=2)+'\n')
    except BaseException as exc:
        info['errors'].append(str(exc) or type(exc).__name__)
        metadata_path.write_text(json.dumps(info, indent=2)+'\n')
        raise
    print(f'Converted {len(camera_times)} frames to {output}', flush=True)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--output', type=Path, required=True, help='New dataset directory; originals remain unchanged')
    args = parser.parse_args()
    convert(args.recording, args.output)


if __name__ == '__main__':
    main()
