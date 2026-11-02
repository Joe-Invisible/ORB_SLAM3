"""Distinguish live RTCP clock evidence from an audited on-device movie import."""

OFFLINE_CLOCK = 'MOV PTS + videoStartHost -> unique per-frame intrinsics.host_ts'


def require_source_clock(info):
    mapping = info.get('video_backend', {}).get('mapping', '')
    if info.get('source_type') != 'irtsp-on-device-recording':
        if 'RTCP SR NTP' not in mapping:
            raise ValueError('Recording lacks the validated RTCP source-clock mapping')
        return
    report = info.get('offline_import', {})
    tolerance = report.get('match_tolerance_s', 0)
    residual = report.get('max_abs_movie_intrinsics_delta_s', float('inf'))
    if (mapping != OFFLINE_CLOCK or report.get('method') != OFFLINE_CLOCK
            or not 0 < tolerance < .01 or not 0 <= residual <= tolerance
            or report.get('decoded_frames') != info.get('camera_count')
            or report.get('sequence_gaps_in_replay_interval') != 0
            or report.get('timestamp_origin') != 'intrinsics.host_ts after unique MOV PTS association'):
        raise ValueError('Offline recording lacks a validated MOV/intrinsics source-clock association')
