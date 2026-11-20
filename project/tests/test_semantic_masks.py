import csv
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
if cv2 is not None:
    from filtering.semantic import exclusion_mask
    from generate_semantic_masks import generate

class Tensor:
    def __init__(self,array): self.array=array
    def detach(self): return self
    def cpu(self): return self
    def numpy(self): return self.array
    def __len__(self): return len(self.array)

@unittest.skipUnless(cv2 is not None, "Requires the existing person-seg-env OpenCV/NumPy")
class MaskTests(unittest.TestCase):
    def test_no_detection_is_explicit_zero(self):
        m=exclusion_mask(SimpleNamespace(masks=None),(9,11,3),2)
        self.assertEqual(m.shape,(9,11));self.assertEqual(m.dtype,np.uint8)
        self.assertEqual(int(m.sum()),0)
    def test_union_threshold_and_dilation(self):
        values=np.zeros((2,9,11));values[0,4,5]=.9;values[1,0,0]=.4
        result=SimpleNamespace(masks=SimpleNamespace(data=Tensor(values)))
        m=exclusion_mask(result,(9,11,3),2)
        self.assertEqual(int(np.count_nonzero(m)),25)
        self.assertEqual(set(np.unique(m)),{0,255})
    def test_wrong_coordinate_grid_and_negative_dilation_rejected(self):
        result=SimpleNamespace(masks=SimpleNamespace(data=Tensor(np.ones((1,3,3)))))
        with self.assertRaises(ValueError):exclusion_mask(result,(9,11,3))
        with self.assertRaises(ValueError):exclusion_mask(result,(3,3,3),-1)
    def test_full_dataset_coverage_keys_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source';source.mkdir();(source/'camera').mkdir()
            for i in range(2):cv2.imwrite(str(source/f'camera/{i}.png'),np.full((9,11,3),i,np.uint8))
            (source/'camera.csv').write_text('timestamp_ns,filename\n123,camera/0.png\n124,camera/1.png\n')
            output=root/'masks'
            count=generate(source,output,lambda im:SimpleNamespace(masks=None))
            self.assertEqual(count,2)
            with (output/'index.csv').open() as f:rows=list(csv.DictReader(f))
            self.assertEqual([r['timestamp_ns'] for r in rows],['123','124'])
            for r in rows:
                m=cv2.imread(str(output/(r['image_key']+'.mask.png')),cv2.IMREAD_UNCHANGED)
                self.assertEqual(m.shape,(9,11));self.assertEqual(int(m.sum()),0)
            with self.assertRaises(FileExistsError):generate(source,output,lambda im:None)
    def test_unsafe_keys_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp);(source/'camera.csv').write_text('timestamp_ns,filename\n123,../secret.png\n')
            with self.assertRaises(ValueError):generate(source,source/'out',lambda im:None)
            self.assertFalse((source/'out').exists())

if __name__=='__main__': unittest.main()
