"""Checks that offline association cannot invent timestamps or shift frame indices."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import struct
import tempfile
import unittest

from import_irtsp_recording import match_intrinsics, read_sidecar
from irtsp_io.provenance import OFFLINE_CLOCK, require_source_clock


class AssociationTests(unittest.TestCase):
    def test_movie_quantization_preserves_source_and_skips_missing_frame(self):
        source = [100., 100.033334, 100.066668, 100.100002]
        self.assertEqual(match_intrinsics(source, 100.+20/600, 1/1200+2e-9), 1)
        self.assertEqual(match_intrinsics(source, 100.+60/600, 1/1200+2e-9), 3)
        self.assertEqual(source[1], 100.033334)

    def test_missing_and_ambiguous_intrinsics_refused(self):
        for times, query in [([100., 101.], 100.5), ([100., 100.0001], 100.)]:
            with self.assertRaisesRegex(ValueError, 'expected one intrinsic'):
                match_intrinsics(times, query, .001)

    def test_unknown_clock_cannot_pass_live_gate(self):
        with self.assertRaisesRegex(ValueError, 'RTCP'):
            require_source_clock({'video_backend': {'mapping': 'approx_clock'}})
        require_source_clock({'video_backend': {'mapping': 'RTP -> RTCP SR NTP -> host'}})

    def test_offline_gate_requires_verified_residuals(self):
        info = dict(source_type='irtsp-on-device-recording', camera_count=2,
                    video_backend={'mapping': OFFLINE_CLOCK}, offline_import=dict(
                        method=OFFLINE_CLOCK, match_tolerance_s=.001,
                        max_abs_movie_intrinsics_delta_s=.0008, decoded_frames=2,
                        sequence_gaps_in_replay_interval=0,
                        timestamp_origin='intrinsics.host_ts after unique MOV PTS association'))
        require_source_clock(info)
        info['offline_import']['max_abs_movie_intrinsics_delta_s'] = .02
        with self.assertRaisesRegex(ValueError, 'MOV/intrinsics'):
            require_source_clock(info)

    def test_official_decoder_units_independent_times_and_snapshot_sequence(self):
        import liblzfse
        def record(kind, seq, t, flags=0):
            b = bytearray(64)
            struct.pack_into('<BBHI', b, 0, kind, flags, seq, 0)
            struct.pack_into('<dd', b, 8, t, 1000.+t)
            if kind in (2, 3):
                struct.pack_into('<3f', b, 24 if kind == 2 else 36, 1., 2., 3.)
            else:
                struct.pack_into('<6f', b, 24, 800., 800., 640., 360., 1280., 720.)
            return bytes(b)
        raw = b''.join([record(2, 1, 100.), record(3, 2, 100.004), record(5, 3, 100.005),
                        record(8, 3, 100.006, flags=1),
                        record(8, 4, 100.007, flags=1),
                        record(2, 5, 100.01), record(3, 6, 100.014), record(5, 7, 100.038334)])
        manifest = dict(schemaVersion=1, config={'imuMode': 'raw'}, clockHostAnchor=100.,
                        clockWallAnchor=1100., videoStartHost=100.005,
                        imu=dict(recordCount=8, channels=dict(gyro=2, accel=2, intrinsics=2)))
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            (source/'imu.bin.lzfse').write_bytes(liblzfse.compress(raw))
            sensors, _, _, issues = read_sidecar(source, manifest)
            self.assertEqual(issues, [])
            self.assertEqual(tuple(sensors['gyro'][0].gyro), (1., 2., 3.))
            self.assertAlmostEqual(sensors['accel'][0].accel.x, 9.80665)
            self.assertNotEqual(sensors['gyro'][0].host_ts, sensors['accel'][0].host_ts)
            (source/'imu.bin.lzfse').write_bytes(liblzfse.compress(raw[:-1]))
            with self.assertRaisesRegex(ValueError, 'Truncated'):
                read_sidecar(source, manifest)


if __name__ == '__main__':
    unittest.main()
