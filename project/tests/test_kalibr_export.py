"""Hardware-independent numerical and export/readback tests."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import csv
import json
import tempfile
import unittest
from PIL import Image
from kalibr_export import check_times, export, ns, resample, validate


class InterpolationTests(unittest.TestCase):
    def test_equal_and_midpoint(self):
        out,info=resample([(1.,(1,2,3)),(1.5,(4,5,6)),(2.,(7,8,9))],
                          [(1.,(0,2,4)),(2.,(2,4,6))],max_span_s=2)
        self.assertEqual(out,[(1.,(1,2,3),(0,2,4)),(1.5,(4,5,6),(1,3,5)),(2.,(7,8,9),(2,4,6))])
        self.assertEqual(info['dropped_unbracketed_gyro_count'],0)

    def test_nonuniform_intervals(self):
        out,_=resample([(1.25,(7,8,9)),(2.,(1,2,3))],
                       [(1.,(2,4,6)),(1.5,(3,6,9)),(3.,(6,12,18))],max_span_s=2)
        self.assertEqual(out[0][2],(2.5,5,7.5))
        self.assertEqual(out[1][2],(4,8,12))

    def test_boundaries_are_omitted(self):
        out,info=resample([(0.,(1,1,1)),(1.,(2,2,2)),(2.,(3,3,3))],[(.5,(0,0,0)),(1.5,(2,2,2))],max_span_s=2)
        self.assertEqual(out,[(1.,(2,2,2),(1,1,1))])
        self.assertEqual(info['dropped_unbracketed_gyro_count'],2)

    def test_nonmonotonic_and_nan(self):
        for times in ([1.,1.],[2.,1.],[float('nan')]):
            with self.assertRaises(ValueError): check_times(times,'test')
        with self.assertRaises(ValueError):
            resample([(1.,(0,0,0))],[(2.,(0,0,0)),(1.,(0,0,0))])

    def test_rounding_collision(self):
        with self.assertRaisesRegex(ValueError,'collision'):
            check_times([1.,1.+1e-10],'test')

    def test_gap_reported(self):
        out,info=resample([(.02,(0,0,0))],[(0.,(0,0,0)),(.01,(1,1,1)),(.03,(3,3,3)),(.04,(4,4,4))])
        self.assertEqual(out,[])
        self.assertEqual(info['interpolation_gap_violations'],1)


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.source=self.root/'source'
        self.source.mkdir()
        self.output=self.root/'export'
        (self.source/'session_info.json').write_text(json.dumps(dict(gyro_units='rad/s',accel_units='m/s^2',session_name='synthetic')))
        with (self.source/'camera.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['timestamp_ns','filename','host_ts','width','height'])
            for i in range(3):
                t=10+i/30
                Image.new('RGB',(4,3),(i,2,3)).save(self.source/f'{i}.png')
                w.writerow([ns(t),f'{i}.png',t,4,3])

    def tearDown(self): self.tmp.cleanup()

    def add_imu(self):
        for kind,offset in [('gyro',0),('accel',.00125)]:
            with (self.source/(kind+'.csv')).open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['host_ts','x','y','z'])
                for i in range(13):
                    t=9.99+i*.01+offset
                    w.writerow([t,t,2*t,3*t])

    def test_camera_only_and_overwrite(self):
        info=export(self.source,self.output)
        self.assertEqual(info['camera_frame_count'],3)
        self.assertFalse((self.output/'raw/imu0.csv').exists())
        self.assertTrue(validate(self.output)['passed'])
        with self.assertRaises(FileExistsError): export(self.source,self.output)

    def test_interpolation_readback_and_tampering(self):
        self.add_imu()
        info=export(self.source,self.output)
        self.assertEqual(info['exported_imu_count'],12)
        self.assertEqual(info['dropped_unbracketed_gyro_count'],1)
        self.assertTrue(validate(self.output)['passed'])
        p=self.output/'raw/imu0.csv'
        with p.open() as f:
            rows=list(csv.reader(f))
        rows[1][4]=str(float(rows[1][4])+.1)
        with p.open('w',newline='') as f: csv.writer(f).writerows(rows)
        with self.assertRaisesRegex(ValueError,'differs'): validate(self.output)

    def test_explicit_camera_only(self):
        self.add_imu()
        info=export(self.source,self.output,imu_mode='omit',image_mode='symlink')
        self.assertEqual(info['exported_imu_count'],0)
        self.assertEqual(info['image_storage'],dict(symlink=3))

    def test_missing_image(self):
        (self.source/'0.png').unlink()
        with self.assertRaises(FileNotFoundError): export(self.source,self.output)
        self.assertFalse(self.output.exists())

    def test_geometry_mismatch(self):
        Image.new('RGB',(5,3)).save(self.source/'0.png')
        with self.assertRaisesRegex(ValueError,'geometry'): export(self.source,self.output)


if __name__=='__main__': unittest.main()
