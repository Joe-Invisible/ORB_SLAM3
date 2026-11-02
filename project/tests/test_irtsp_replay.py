"""Startup validation scope, live tee delivery and graceful Ctrl+C checks."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import contextlib
import csv
import io
import json
import os
import signal
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from irtsp_io.gst_video import rgb_png
from run_irtsp_replay import atlas_settings, relay_output
from validate_irtsp_dataset import validate


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        counts = {}
        for kind in ('camera', 'intrinsics', 'gyro', 'accel'):
            period = 1/30 if kind in ('camera', 'intrinsics') else .01
            times = [10., 10.+period]
            columns = ['host_ts']
            if kind == 'camera':
                columns += ['filename', 'width', 'height', 'intrinsics_host_ts', 'intrinsics_delta_s']
            with (self.path/(kind+'.csv')).open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=columns)
                writer.writeheader()
                for i, t in enumerate(times):
                    row = {'host_ts': t}
                    if kind == 'camera':
                        filename = f'{i}.png'
                        (self.path/filename).write_bytes(rgb_png(2, 2, 6, bytes(12)))
                        row.update(filename=filename, width=2, height=2, intrinsics_host_ts=t, intrinsics_delta_s=0)
                    writer.writerow(row)
            counts[kind+'_count'] = 2
        (self.path/'session_info.json').write_text(json.dumps(dict(
            complete=True, source_sequence_gaps=0, dropped_writer_frames=0,
            dropped_acquisition_events={}, **counts)))

    def check(self, mode):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            passed = validate(self.path, image_validation=mode)
        return passed, json.loads(buffer.getvalue())

    def test_quick_reads_headers_without_full_payload_audit(self):
        with patch.object(Path, 'read_bytes', side_effect=AssertionError('whole-file image read')):
            passed, result = self.check('quick')
        self.assertTrue(passed)
        self.assertEqual(result['checked_png_header_count'], 2)
        self.assertEqual(result['decoded_png_count'], 0)
        self.assertEqual(result['image_validation'], 'quick')
        passed, result = self.check('full')
        self.assertTrue(passed)
        self.assertEqual(result['decoded_png_count'], 2)

    def test_full_still_detects_corruption_beyond_header(self):
        image = self.path/'0.png'
        data = image.read_bytes()
        image.write_bytes(data[:-1]+bytes([data[-1]^1]))
        self.assertTrue(self.check('quick')[0])
        with self.assertRaises(AssertionError):
            self.check('full')

    def test_quick_refuses_wrong_dimensions_and_missing_images(self):
        (self.path/'0.png').write_bytes(rgb_png(3, 2, 9, bytes(18)))
        with self.assertRaises(AssertionError):
            self.check('quick')
        (self.path/'0.png').unlink()
        with self.assertRaises(FileNotFoundError):
            self.check('quick')

    def test_quick_keeps_sensor_timestamp_checks(self):
        (self.path/'gyro.csv').write_text('host_ts\n10\n9.99\n')
        passed, result = self.check('quick')
        self.assertFalse(passed)
        self.assertIn('gyro timestamp/count/gap check', result['failures'])


class AtlasSettingsTests(unittest.TestCase):
    def test_persistence_paths_replace_existing_keys_and_round_trip_to_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root/'second run'
            output.mkdir()
            atlas = root/'first run'/'atlas.osa'
            atlas.parent.mkdir()
            atlas.write_bytes(b'placeholder')
            original = '%YAML:1.0\nCamera.fx: 861.1\nSystem.LoadAtlasFromFile: "old"\nSystem.SaveAtlasToFile: "old"\n'
            text, load, save = atlas_settings(original, output, atlas)
            self.assertEqual(text.count('System.LoadAtlasFromFile:'), 1)
            self.assertEqual(text.count('System.SaveAtlasToFile:'), 1)
            self.assertIn('Camera.fx: 861.1', text)
            for key, expected in [('LoadAtlasFromFile', atlas), ('SaveAtlasToFile', output/'atlas.osa')]:
                value = next(line.split(':', 1)[1].strip() for line in text.splitlines() if line.startswith('System.'+key+':'))
                self.assertEqual((output/(json.loads(value)+'.osa')).resolve(), expected)
            self.assertEqual(load, atlas)
            self.assertEqual(save, output/'atlas.osa')
            disabled, _, save = atlas_settings(original, output, save_name=None)
            self.assertNotIn('Atlas', disabled)
            self.assertIsNone(save)

    def test_rejects_missing_atlas_and_save_path_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            for name in ('../atlas.osa', '/tmp/atlas.osa', 'atlas', ''):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    atlas_settings('', output, save_name=name)
            with self.assertRaises(ValueError):
                atlas_settings('', output, load_atlas=output/'missing.osa')
            (output/'atlas.osa').write_bytes(b'existing')
            with self.assertRaises(ValueError):
                atlas_settings('', output)


class RelayTests(unittest.TestCase):
    def child(self, code, *args):
        process = subprocess.Popen([sys.executable, '-u', '-c', code, *args],
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   bufsize=0, start_new_session=True)
        def cleanup():
            if process.poll() is None:
                process.kill()
            process.wait()
            process.stdout.close()
        self.addCleanup(cleanup)
        return process

    def test_live_carriage_return_without_newline_and_exit_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp)/'seen'
            class Console(io.BytesIO):
                def write(self, data):
                    result = super().write(data)
                    if b'Frame 1\r' in self.getvalue():
                        marker.touch()
                    return result
            console, log = Console(), io.BytesIO()
            child = self.child('''
import pathlib, sys, time
marker = pathlib.Path(sys.argv[1])
sys.stdout.write('Frame 1\\r'); sys.stdout.flush()
deadline = time.monotonic()+3
while not marker.exists():
    if time.monotonic() > deadline: sys.exit(9)
    time.sleep(.01)
sys.stderr.write('diagnostic\\n'); sys.stderr.flush()
sys.exit(7)
''', str(marker))
            self.assertEqual(relay_output(child, log, console), 7)
            self.assertEqual(console.getvalue(), b'Frame 1\rdiagnostic\n')
            self.assertEqual(console.getvalue(), log.getvalue())

    def test_quiet_still_saves_merged_output(self):
        child = self.child("import sys; print('stdout',flush=True); print('stderr',file=sys.stderr,flush=True)")
        log = io.BytesIO()
        self.assertEqual(relay_output(child, log, None), 0)
        self.assertEqual(log.getvalue(), b'stdout\nstderr\n')

    def test_ctrl_c_forwarded_and_final_output_drained(self):
        previous = signal.getsignal(signal.SIGINT)
        class Console(io.BytesIO):
            sent = False
            def write(self, data):
                result = super().write(data)
                if b'ready\r' in self.getvalue() and not self.sent:
                    self.sent = True
                    os.kill(os.getpid(), signal.SIGINT)
                return result
        child = self.child('''
import signal, sys, time
def stop(signum, frame):
    print('exported trajectories',flush=True)
    sys.exit(0)
signal.signal(signal.SIGINT,stop)
sys.stdout.write('ready\\r'); sys.stdout.flush()
time.sleep(3)
sys.exit(9)
''')
        console, log = Console(), io.BytesIO()
        self.assertEqual(relay_output(child, log, console), 0)
        self.assertEqual(log.getvalue(), b'ready\rexported trajectories\n')
        self.assertEqual(console.getvalue(), log.getvalue())
        self.assertEqual(signal.getsignal(signal.SIGINT), previous)


if __name__ == '__main__':
    unittest.main()
