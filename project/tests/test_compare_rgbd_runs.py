import importlib.util
from pathlib import Path
import sys
import unittest

DEPENDENCIES = ('numpy', 'pandas', 'matplotlib', 'scipy', 'evo')
AVAILABLE = all(importlib.util.find_spec(name) is not None for name in DEPENDENCIES)
if AVAILABLE:
    import numpy as np
    from scipy.spatial.transform import Rotation
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'analysis'))
    from compare_rgbd_runs import relative_errors, statistics, time_pairs


@unittest.skipUnless(AVAILABLE, 'Requires the existing evo-env analysis packages')
class ComparisonTests(unittest.TestCase):
    def test_time_pairs_use_source_time_not_frame_number(self):
        stamps = np.array([0, .1, .4, 1.0, 1.12, 1.4])
        self.assertEqual(time_pairs(stamps, 1, .025), [(0, 3), (1, 4), (2, 5)])
        self.assertEqual(time_pairs(stamps, 1, .005), [(0, 3), (2, 5)])

    def test_rpe_invariant_to_world_rigid_transform(self):
        poses = []
        world = np.eye(4)
        world[:3, :3] = Rotation.from_euler('xyz', [20, 30, 40], degrees=True).as_matrix()
        world[:3, 3] = [1, 2, 3]
        for index in range(4):
            pose = np.eye(4)
            pose[:3, 3] = [index, index ** 2, index ** 3]
            poses.append(pose)
        transformed = [world @ pose for pose in poses]
        translation, rotation = relative_errors(poses, transformed, [(0, 1), (1, 3)])
        np.testing.assert_allclose(translation, 0, atol=1e-12)
        np.testing.assert_allclose(rotation, 0, atol=1e-12)

    def test_known_rotational_drift(self):
        reference = [np.eye(4), np.eye(4)]
        estimate = [np.eye(4), np.eye(4)]
        estimate[1][:3, :3] = Rotation.from_euler('z', 3, degrees=True).as_matrix()
        translation, rotation = relative_errors(reference, estimate, [(0, 1)])
        self.assertAlmostEqual(translation[0], 0)
        self.assertAlmostEqual(rotation[0], 3)
        result = statistics([3, 4, np.nan])
        self.assertAlmostEqual(result['rmse'], np.sqrt(12.5))
        self.assertEqual(result['count'], 2)


if __name__ == '__main__':
    unittest.main()
