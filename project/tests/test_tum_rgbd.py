import csv
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from prepare_tum_rgbd import associate, prepare, timestamp_ns


class TumRgbdTests(unittest.TestCase):
    def test_source_timestamp_precision(self):
        self.assertEqual(timestamp_ns('1341846313.553992'), 1341846313553992000)
        for value in ('nan', '-1', '0.0000000001'):
            with self.assertRaises(ValueError):
                timestamp_ns(value)

    def test_unique_closest_pairing_and_strict_tolerance(self):
        rgb = [(100, 'r0'), (110, 'r1'), (140, 'r2')]
        depth = [(109, 'd0'), (150, 'd1')]
        self.assertEqual(associate(rgb, depth, 10), [(1, 0)])
        self.assertEqual(associate(rgb, depth, 11), [(1, 0), (2, 1)])
        with self.assertRaises(ValueError):
            associate(rgb, depth, 0)

    def test_view_preserves_source_times_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'source'
            source.mkdir()
            for directory in ('rgb', 'depth'):
                (source / directory).mkdir()
                for index in range(2):
                    (source / directory / f'{index}.png').write_bytes(b'fixture')
            (source / 'rgb.txt').write_text('# colors\n1.001 rgb/0.png\n1.04 rgb/1.png\n')
            (source / 'depth.txt').write_text('1.002 depth/0.png\n1.041 depth/1.png\n')
            output = root / 'view'
            self.assertEqual(prepare(source, output), 2)
            self.assertTrue((output / 'rgb').is_symlink())
            with (output / 'camera.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[0]['timestamp_ns'], '1001000000')
            self.assertEqual(rows[0]['depth_timestamp_ns'], '1002000000')
            with self.assertRaises(FileExistsError):
                prepare(source, output)


if __name__ == '__main__':
    unittest.main()
