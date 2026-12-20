#!/usr/bin/env python3
"""Evaluate monocular range estimates of segmented people.

Two cues are evaluated for every person instance in every frame. Their
estimates are compared with the registered depth image, which neither
estimate uses.

Ground contact
  The lowest row of the mask is taken as the foot-floor contact. The ray
  through that pixel is intersected with a floor plane. Four conditions
  separate the error sources:

  A       ground-truth camera pose + oracle floor
            Only the mask (contact pixel) contributes error.
  B       SLAM camera attitude + true camera height above the oracle floor
            Adds the SLAM orientation error relative to the floor, which is
            what gravity from visual-inertial SLAM would provide. The camera
            height is still exact.
  B_full  aligned SLAM pose + oracle floor
            Reference only: the SLAM camera centre after Sim(3) alignment
            carries the trajectory error (ATE), which changes the camera
            height above a floor taken from another frame. A floor estimated
            in the SLAM map itself would not see that offset.
  C       SLAM pose + floor fitted to the monocular map
            The fully monocular estimate. Scale still comes from the Sim(3)
            alignment, standing in for the metric scale that visual-inertial
            initialisation would provide.

Floor sources (--floor-source)
  global     One oracle plane, fitted to depth back-projected with ground-truth
             poses, in the z-up ground-truth frame. Needs 6-DoF ground truth
             (TUM).
  mounting   One floor plane in camera coordinates for the whole sequence, for
             a ground robot whose camera is rigidly mounted above a flat floor
             (OpenLORIS, whose ground truth is planar and lacks the camera's
             pitch and roll). It is the robust consensus of floor planes fitted
             to the depth of many frames (person pixels excluded); the spread
             of the agreeing fits is reported as the attitude dynamics the
             constant plane ignores. A real robot would know this plane from
             calibration. In this mode:
               A    uses the mounting floor (known camera height and attitude);
               B    uses the raw SLAM rotation with "SLAM up", the mounting
                    floor normal averaged in the SLAM frame over the sequence,
                    and the mounting camera height. Deviations of the SLAM
                    attitude from SLAM up are reported;
               B_full is not available;
               S_A  uses the mounting floor normal as up;
               S_B  uses the raw SLAM rotation with SLAM up.

Frames and conventions
  - Ground truth is Twc of the colour camera. With the global floor source it
    must be z-up with the floor near --floor-seed-height (TUM: z = 0).
  - The SLAM trajectory (CameraTrajectory.txt, EuRoC exporter) is Twc in the
    map frame, at SLAM time * 1e9 from the first camera frame. These are final
    poses after bundle adjustment, not the poses available during tracking.
  - Range is the camera-frame depth Z of the contact point, the same quantity
    the depth image measures.
  - The oracle floor (either source) comes from depth. It is used for
    conditions A, B and B_full and to label each detection, never for
    condition C.

Detection categories (for analysis only; they use depth)
  truncated      the mask touches the bottom image border, so the contact is
                 not visible. A monocular system can detect this itself.
  on_floor       the depth at the contact pixel back-projects to within
                 --on-floor-height + Z tan(--on-floor-angle) of the oracle
                 floor. The angle term allows for attitude dynamics that a
                 constant floor plane does not follow (0 for TUM).
  elevated       the lowest visible mask row is above the floor, e.g. legs
                 hidden behind the desk or a seated person's feet hidden.
  no_depth       no valid depth near the contact pixel.

Circularity: on_floor and elevated are labelled with depth and the oracle
floor, which condition A also uses. A detection labelled on_floor has its
contact within the on-floor tolerance of that plane, so A's error on it is
bounded by the tolerance divided by the camera height. Groups marked
"(monocular)" are selected only by checks a monocular system can make, and
are the fair measure of each cue.

Summaries use detections with score >= --min-score; detections.csv keeps
all of them. summary_by_range.csv breaks the main groups down by true range,
because stereo depth error grows with the square of the range.

A monocular plausibility gate is also reported: the person height implied
by the contact range must lie in [--min-height, --max-height]. Its
thresholds are fixed by the command line, not fitted to the results.

Size prior
  The person is modelled as a vertical segment of height --person-height
  standing at one camera depth Z, spanning the top and bottom rows of the
  mask. With rays r_top and r_bottom (camera z component 1) and camera
  rotation R:

      Z = H / (up . R (r_top - r_bottom))

  This needs gravity (up) and the camera attitude, but no floor plane, no
  camera height and no SLAM scale. Conditions:

  S_pinhole  Z = fy H / (pixel height of the mask); assumes a level camera
  S_A        ground-truth attitude
  S_B        SLAM attitude after alignment (gravity as visual-inertial
             SLAM would provide it)

  The estimate is only made when the mask touches neither the top nor the
  bottom border (monocular check). It is compared with the median depth of
  the whole mask (z_body_gt). The visible height of each person,
  height_gt_m, is measured with depth and the ground-truth attitude, for
  analysis only.
"""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CONDITIONS = ('A', 'B', 'B_full', 'C')
SIZE_CONDITIONS = ('S_pinhole', 'S_A', 'S_B')


# ---------------------------------------------------------------------------
# Input


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset', type=Path,
                        help='converted TUM dataset with camera.csv, depth/ and groundtruth.txt')
    parser.add_argument('--slam', type=Path, required=True,
                        help='monocular player output with CameraTrajectory.txt, tracking.csv and map PLY')
    parser.add_argument('--masks', type=Path, required=True,
                        help='output of segment_instances.py')
    parser.add_argument('--settings', type=Path, required=True,
                        help='ORB-SLAM3 settings with the pinhole intrinsics')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--depth-factor', type=float, default=5000.0)
    parser.add_argument('--contact-rows', type=int, default=3,
                        help='mask rows above the lowest row used to place the contact column')
    parser.add_argument('--depth-rows', type=int, default=6,
                        help='mask rows above the lowest row whose depth gives the contact truth')
    # Masks of legs that leave the image end a few pixels above the border:
    # on TUM walking_xyz with the 320 model, the lowest rows of such masks
    # fall in 465-479, with a gap below. TUM depth is also invalid below
    # about row 467, so a contact there could not be checked anyway.
    parser.add_argument('--border-margin', type=int, default=14,
                        help='a mask whose lowest row is this close to the bottom border '
                             'counts as truncated (pixels)')
    parser.add_argument('--on-floor-height', type=float, default=0.10,
                        help='contact height above the oracle floor that still counts as on the floor (m)')
    parser.add_argument('--min-height', type=float, default=1.0,
                        help='plausibility gate: smallest implied person height (m)')
    parser.add_argument('--max-height', type=float, default=2.2,
                        help='plausibility gate: largest implied person height (m)')
    parser.add_argument('--person-height', type=float, default=1.70,
                        help='size prior: assumed standing height of a person (m)')
    parser.add_argument('--top-margin', type=int, default=2,
                        help='a mask whose top row is this close to the top border '
                             'is truncated for the size prior (pixels)')
    parser.add_argument('--floor-source', choices=('global', 'mounting'), default='global',
                        help='global: one plane in the z-up ground-truth frame (needs full 6-DoF '
                             'ground truth, e.g. TUM); mounting: one plane in camera '
                             'coordinates for a rigidly mounted robot camera (e.g. OpenLORIS)')
    parser.add_argument('--mounting-frame-step', type=int, default=10,
                        help='mounting floor: fit every N-th frame of the sequence')
    parser.add_argument('--on-floor-angle', type=float, default=0.0,
                        help='extra on-floor tolerance, as an attitude error in degrees '
                             'applied at the contact range')
    parser.add_argument('--min-score', type=float, default=0.0,
                        help='summaries use detections with at least this score')
    parser.add_argument('--floor-seed-height', type=float, default=0.0,
                        help='approximate floor height in the ground-truth frame, '
                             'which must be z-up (m)')
    parser.add_argument('--seed', type=int, default=0)
    return parser.parse_args()


def read_intrinsics(settings_path):
    values = {}
    for line in settings_path.read_text().splitlines():
        if ':' not in line:
            continue
        name, value = line.split(':', 1)
        if name.strip() in ('Camera1.fx', 'Camera1.fy', 'Camera1.cx', 'Camera1.cy',
                            'Camera1.k1', 'Camera1.k2', 'Camera1.p1', 'Camera1.p2'):
            values[name.strip()] = float(value.strip())

    distortion = [values.get(f'Camera1.{name}', 0.0) for name in ('k1', 'k2', 'p1', 'p2')]
    if any(distortion):
        raise ValueError('this evaluation assumes undistorted, registered TUM images')

    return np.array([[values['Camera1.fx'], 0.0, values['Camera1.cx']],
                     [0.0, values['Camera1.fy'], values['Camera1.cy']],
                     [0.0, 0.0, 1.0]])


def quaternion_to_matrix(q):
    """Rotation matrix of a unit quaternion given as (x, y, z, w)."""
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def interpolate_ground_truth(truth, timestamp, max_gap=0.05):
    """Twc at timestamp by linear interpolation and normalised quaternion lerp.

    truth rows are (time, tx, ty, tz, qx, qy, qz, qw). Returns (R, C) or None
    when the timestamp is outside the data or between distant samples.
    """
    right = int(np.searchsorted(truth[:, 0], timestamp))
    if right == 0 or right == len(truth):
        return None

    before, after = truth[right - 1], truth[right]
    interval = after[0] - before[0]
    if interval <= 0 or interval > max_gap:
        return None

    fraction = (timestamp - before[0]) / interval
    centre = (1 - fraction) * before[1:4] + fraction * after[1:4]

    q0, q1 = before[4:8], after[4:8]
    if np.dot(q0, q1) < 0:
        q1 = -q1
    rotation = quaternion_to_matrix((1 - fraction) * q0 + fraction * q1)
    return rotation, centre


def load_frames(dataset, slam_dir):
    """One row per camera frame, with ground-truth and SLAM poses where available."""
    camera = pd.read_csv(dataset / 'camera.csv')
    truth = np.loadtxt(dataset / 'groundtruth.txt')
    tracking = pd.read_csv(slam_dir / 'tracking.csv')

    # CameraTrajectory.txt timestamps are SLAM seconds * 1e9 with six decimals.
    # Match them to frames through tracking.csv at microsecond resolution.
    trajectory = np.loadtxt(slam_dir / 'CameraTrajectory.txt')
    slam_by_time = {int(round(row[0] * 1e-3)): row for row in trajectory}

    frames = []
    for index, row in camera.iterrows():
        frame = {'frame': index,
                 'timestamp_ns': int(row['timestamp_ns']),
                 'depth_file': row['depth_filename'],
                 'gt': None,
                 'slam': None}

        frame['gt'] = interpolate_ground_truth(truth, row['timestamp_ns'] * 1e-9)

        slam_time_us = int(round(tracking.loc[index, 'slam_timestamp_s'] * 1e6))
        slam_row = slam_by_time.get(slam_time_us)
        if slam_row is not None:
            frame['slam'] = (quaternion_to_matrix(slam_row[4:8]), slam_row[1:4].copy())

        frames.append(frame)

    return frames


def read_ply_points(path):
    lines = path.read_text().splitlines()
    header_end = lines.index('end_header')
    return np.array([[float(value) for value in line.split()[:3]]
                     for line in lines[header_end + 1:] if line.strip()])


# ---------------------------------------------------------------------------
# Geometry


def umeyama_sim3(source, target):
    """Similarity (s, R, t) minimising |target - (s R source + t)|^2."""
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centred = source - source_mean
    target_centred = target - target_mean

    covariance = target_centred.T @ source_centred / len(source)
    u, singular_values, vt = np.linalg.svd(covariance)

    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1

    rotation = u @ sign @ vt
    source_variance = (source_centred ** 2).sum() / len(source)
    scale = np.trace(np.diag(singular_values) @ sign) / source_variance
    translation = target_mean - scale * rotation @ source_mean
    return scale, rotation, translation


def project_to_rotation(matrix):
    u, _, vt = np.linalg.svd(matrix)
    sign = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        sign[2, 2] = -1
    return u @ sign @ vt


def orientation_sim3(source_rotations, target_rotations, source, target):
    """Similarity whose rotation is the chordal mean of target_i * source_i^T.

    Scale and translation then minimise the position error for that rotation.
    Used when the camera orientation relative to the world matters more than
    the trajectory shape, as it does for a ray-floor intersection.
    """
    rotation = project_to_rotation(sum(target_r @ source_r.T for source_r, target_r
                                       in zip(source_rotations, target_rotations)))

    source_centred = source - source.mean(axis=0)
    target_centred = target - target.mean(axis=0)
    rotated = source_centred @ rotation.T
    scale = (target_centred * rotated).sum() / (source_centred ** 2).sum()
    translation = target.mean(axis=0) - scale * rotation @ source.mean(axis=0)
    return scale, rotation, translation


def apply_sim3(alignment, rotation, centre):
    """Twc (rotation, centre) mapped by the similarity (s, R, t)."""
    scale, align_rotation, align_translation = alignment
    return align_rotation @ rotation, scale * align_rotation @ centre + align_translation


def alignment_statistics(alignment, paired_frames):
    position_errors = []
    rotation_errors = []
    down_axis_errors = []
    for frame in paired_frames:
        rotation, centre = apply_sim3(alignment, *frame['slam'])
        gt_rotation, gt_centre = frame['gt']

        position_errors.append(np.linalg.norm(centre - gt_centre))
        rotation_errors.append(rotation_angle_deg(gt_rotation.T @ rotation))

        # Angle between the aligned and true image-down axes: the part of
        # the rotation error that moves a ray-floor intersection most.
        cosine = np.clip(rotation[:, 1] @ gt_rotation[:, 1], -1.0, 1.0)
        down_axis_errors.append(np.degrees(np.arccos(cosine)))

    position_errors = np.array(position_errors)
    return {
        'scale': float(alignment[0]),
        'ate_rmse_m': float(np.sqrt(np.mean(position_errors ** 2))),
        'rotation_error_deg_median': float(np.median(rotation_errors)),
        'rotation_error_deg_p90': float(np.percentile(rotation_errors, 90)),
        'down_axis_error_deg_median': float(np.median(down_axis_errors)),
        'down_axis_error_deg_p90': float(np.percentile(down_axis_errors, 90)),
    }


def rotation_angle_deg(rotation):
    cosine = np.clip((np.trace(rotation) - 1) / 2, -1.0, 1.0)
    return np.degrees(np.arccos(cosine))


def fit_plane(points):
    """Least-squares plane through points: unit normal n and offset d, n.x + d = 0."""
    centre = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centre, full_matrices=False)
    normal = vt[2]
    return normal, -normal @ centre


def orient_plane_up(normal, offset, up):
    if normal @ up < 0:
        return -normal, -offset
    return normal, offset


def backproject(K, u, v, depth):
    x = (u - K[0, 2]) / K[0, 0] * depth
    y = (v - K[1, 2]) / K[1, 1] * depth
    return np.stack([x, y, depth], axis=-1)


def intersect_floor(K, pixel, rotation, centre, plane):
    """Camera depth Z where the ray through pixel meets the plane, or NaN.

    rotation and centre are Twc. The ray direction is scaled so that its
    camera z component is 1, so the ray parameter equals the depth Z.
    """
    normal, offset = plane
    ray_camera = np.linalg.solve(K, np.array([pixel[0], pixel[1], 1.0]))
    ray_world = rotation @ ray_camera

    denominator = normal @ ray_world
    if abs(denominator) < 1e-9:
        return np.nan

    depth = -(normal @ centre + offset) / denominator
    return depth if depth > 0 else np.nan


def vertical_extent_per_metre(K, top_pixel, bottom_pixel, rotation, up):
    """Height difference of the top and bottom pixels placed at depth Z = 1.

    Multiplying by a depth Z gives the vertical extent at that depth, so a
    person of height H stands at Z = H / (this value).
    """
    top_ray = np.linalg.solve(K, np.array([top_pixel[0], top_pixel[1], 1.0]))
    bottom_ray = np.linalg.solve(K, np.array([bottom_pixel[0], bottom_pixel[1], 1.0]))
    return up @ rotation @ (top_ray - bottom_ray)


def size_prior_depth(K, top_pixel, bottom_pixel, rotation, up, person_height):
    extent = vertical_extent_per_metre(K, top_pixel, bottom_pixel, rotation, up)
    return person_height / extent if extent > 1e-6 else np.nan


def height_above(plane, point):
    normal, offset = plane
    return normal @ point + offset


# ---------------------------------------------------------------------------
# Floor planes


def fit_oracle_floor(dataset, frames, K, depth_factor, seed_height,
                     frame_step=10, pixel_step=4):
    """Plane fitted to depth points near seed_height in the z-up ground-truth frame."""
    near_floor = []
    for frame in frames[::frame_step]:
        if frame['gt'] is None:
            continue
        depth = cv2.imread(str(dataset / frame['depth_file']), cv2.IMREAD_UNCHANGED)
        depth = depth[::pixel_step, ::pixel_step].astype(float) / depth_factor
        rows, columns = np.mgrid[0:depth.shape[0], 0:depth.shape[1]] * pixel_step
        valid = depth > 0

        camera_points = backproject(K, columns[valid], rows[valid], depth[valid])
        rotation, centre = frame['gt']
        world_points = camera_points @ rotation.T + centre
        near_floor.append(world_points[np.abs(world_points[:, 2] - seed_height) < 0.10])

    points = np.concatenate(near_floor)
    up = np.array([0.0, 0.0, 1.0])

    # Two trimmed refits remove desk legs, feet and depth noise near the floor.
    plane = (up, -seed_height)
    for threshold in (0.05, 0.02):
        inliers = points[np.abs(height_above(plane, points.T)) < threshold]
        plane = orient_plane_up(*fit_plane(inliers), up)

    residuals = height_above(plane, inliers.T)
    return plane, {
        'points': int(len(inliers)),
        'residual_std_m': float(residuals.std()),
        'tilt_deg': float(np.degrees(np.arccos(np.clip(plane[0] @ up, -1, 1)))),
        'height_at_origin_m': float(-plane[1]),
    }


def fit_frame_floor(K, depth, labels, prior_up, rng, pixel_step=4, max_tilt_deg=10.0,
                    inlier_distance=0.03, min_inliers=400, iterations=150,
                    min_camera_height=0.5):
    """Floor plane of one frame from its depth image, in camera coordinates.

    prior_up is the expected up direction in the camera frame (from the
    ground-truth attitude). Person pixels are excluded. Candidate points
    lie at least min_camera_height below the camera; RANSAC planes must be
    within max_tilt_deg of prior_up. Returns (normal, offset) with the
    normal pointing up, so offset is the camera height above the floor, or
    None when no plane is supported.
    """
    depth = depth[::pixel_step, ::pixel_step]
    labels = labels[::pixel_step, ::pixel_step]
    rows, columns = np.mgrid[0:depth.shape[0], 0:depth.shape[1]] * pixel_step

    valid = (depth > 0.3) & (depth < 8.0) & (labels == 0)
    points = backproject(K, columns[valid], rows[valid], depth[valid])
    points = points[points @ prior_up < -min_camera_height]
    if len(points) < min_inliers:
        return None

    def tilt_deg(normal):
        return np.degrees(np.arccos(np.clip(normal @ prior_up, -1.0, 1.0)))

    best_inliers = None
    for _ in range(iterations):
        sample = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        if np.linalg.norm(normal) < 1e-9:
            continue
        normal /= np.linalg.norm(normal)
        if normal @ prior_up < 0:
            normal = -normal
        if tilt_deg(normal) > max_tilt_deg:
            continue

        inliers = np.abs(points @ normal - normal @ sample[0]) < inlier_distance
        if best_inliers is None or inliers.sum() > best_inliers.sum():
            best_inliers = inliers

    if best_inliers is None or best_inliers.sum() < min_inliers:
        return None

    plane = orient_plane_up(*fit_plane(points[best_inliers]), prior_up)
    if tilt_deg(plane[0]) > max_tilt_deg or plane[1] < min_camera_height:
        return None
    return plane


def fit_mounting_floor(args, frames, K, rng, max_tilt_deg=15.0,
                       agree_angle_deg=3.0, agree_height=0.10):
    """Constant floor plane in camera coordinates, from many per-frame fits.

    Each sampled frame's floor is fitted within max_tilt_deg of the up
    direction given by its ground-truth attitude. The consensus starts at
    the median of the fits; fits within agree_angle_deg and agree_height of
    it are averaged, three times over. Wrong planes (shelves, boxes) and
    frames without visible floor drop out.
    """
    normals, heights = [], []
    attempted = 0
    for frame in frames[::args.mounting_frame_step]:
        if frame['gt'] is None:
            continue
        attempted += 1

        depth = cv2.imread(str(args.dataset / frame['depth_file']),
                           cv2.IMREAD_UNCHANGED).astype(float) / args.depth_factor
        labels = cv2.imread(str(args.masks / 'labels' / f"{frame['frame']:06d}.png"),
                            cv2.IMREAD_UNCHANGED)
        # Expected up in the camera frame: the world z axis seen by the camera.
        prior_up = frame['gt'][0].T @ np.array([0.0, 0.0, 1.0])

        plane = fit_frame_floor(K, depth, labels, prior_up, rng, max_tilt_deg=max_tilt_deg)
        if plane is not None:
            normals.append(plane[0])
            heights.append(plane[1])

    normals = np.array(normals)
    heights = np.array(heights)

    normal = np.median(normals, axis=0)
    normal /= np.linalg.norm(normal)
    height = np.median(heights)
    for _ in range(3):
        angles = np.degrees(np.arccos(np.clip(normals @ normal, -1.0, 1.0)))
        agree = (angles < agree_angle_deg) & (np.abs(heights - height) < agree_height)
        normal = normals[agree].mean(axis=0)
        normal /= np.linalg.norm(normal)
        height = heights[agree].mean()

    angles = np.degrees(np.arccos(np.clip(normals[agree] @ normal, -1.0, 1.0)))
    camera_up = np.array([0.0, -1.0, 0.0])
    prior_up = np.mean([f['gt'][0].T @ np.array([0.0, 0.0, 1.0])
                        for f in frames if f['gt'] is not None], axis=0)
    prior_up /= np.linalg.norm(prior_up)

    info = {
        'source': 'mounting (consensus of per-frame depth fits)',
        'frames_attempted': attempted,
        'frames_fitted': int(len(normals)),
        'frames_agreeing': int(agree.sum()),
        'camera_height_m': float(height),
        'agreeing_height_std_m': float(heights[agree].std()),
        'agreeing_angle_deg_median': float(np.median(angles)),
        'agreeing_angle_deg_p90': float(np.percentile(angles, 90)),
        'normal_vs_camera_up_deg': float(np.degrees(np.arccos(normal @ camera_up))),
        'normal_vs_ground_truth_extrinsic_up_deg': float(np.degrees(np.arccos(normal @ prior_up))),
    }
    return (normal, height), info


def slam_up_from_floors(frames, floors):
    """Mean floor normal in the SLAM frame, and each frame's deviation from it.

    This is the gravity direction a visual-inertial system would hold in
    its map frame. The deviations combine SLAM attitude error with any
    slope of the floor.
    """
    normals = [frames[index]['slam'][0] @ floor[0]
               for index, floor in floors.items() if frames[index]['slam'] is not None]
    if not normals:
        return None, {}

    up = np.mean(normals, axis=0)
    up /= np.linalg.norm(up)
    deviations = [np.degrees(np.arccos(np.clip(normal @ up, -1.0, 1.0))) for normal in normals]
    return up, {
        'frames': len(normals),
        'deviation_deg_median': float(np.median(deviations)),
        'deviation_deg_p90': float(np.percentile(deviations, 90)),
    }


def fit_map_floor(map_points, camera_rotations, camera_centres, rng,
                  max_tilt_deg=15.0, inlier_distance=0.03, min_inliers=25, iterations=5000,
                  min_depth_below_camera=0.5):
    """Floor plane from monocular map points, using no ground-truth geometry.

    Up is taken as the mean image-up direction of the SLAM cameras, which
    assumes a roughly upright hand-held camera. Candidate planes are RANSAC
    planes within max_tilt_deg of up that lie at least min_depth_below_camera
    below the mean camera centre. The lowest candidate with enough inliers
    is refitted and checked against the same conditions.

    Without the height condition, distant points near eye level form a
    level "plane" through the cameras. The height is measured under the
    cameras, because a tilted plane through distant points can pass far
    below the world origin.

    Points and poses must already be in one metric frame. Here that is the
    Sim(3)-aligned frame, whose only ground-truth input is the alignment;
    the result does not depend on the alignment rotation.
    """
    up = -np.mean([rotation[:, 1] for rotation in camera_rotations], axis=0)
    up /= np.linalg.norm(up)
    camera_centre = np.mean(camera_centres, axis=0)

    def tilt_deg(normal):
        return np.degrees(np.arccos(np.clip(normal @ up, -1.0, 1.0)))

    candidates = []
    for _ in range(iterations):
        sample = map_points[rng.choice(len(map_points), 3, replace=False)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        if np.linalg.norm(normal) < 1e-9:
            continue
        normal /= np.linalg.norm(normal)
        if normal @ up < 0:
            normal = -normal
        if tilt_deg(normal) > max_tilt_deg:
            continue

        offset = -normal @ sample[0]
        camera_height = normal @ camera_centre + offset
        if camera_height < min_depth_below_camera:
            continue

        inliers = np.abs(map_points @ normal + offset) < inlier_distance
        if inliers.sum() >= min_inliers:
            candidates.append((camera_height, inliers))

    failure = {
        'found': False,
        'map_points': int(len(map_points)),
        'map_points_below_threshold': int(np.sum(
            (map_points - camera_centre) @ up < -min_depth_below_camera)),
    }
    if not candidates:
        failure['reason'] = (f'no plane within {max_tilt_deg} deg of level, '
                             f'{min_depth_below_camera} m or more below the cameras, '
                             f'with {min_inliers} map points within {inlier_distance} m')
        return None, failure

    # Several RANSAC samples land on the same physical plane; take the best
    # supported candidate within 5 cm of the lowest one.
    lowest = max(height for height, _ in candidates)
    near_lowest = [c for c in candidates if c[0] > lowest - 0.05]
    _, inliers = max(near_lowest, key=lambda candidate: candidate[1].sum())

    plane = orient_plane_up(*fit_plane(map_points[inliers]), up)
    camera_height = height_above(plane, camera_centre)
    if tilt_deg(plane[0]) > max_tilt_deg or camera_height < min_depth_below_camera:
        failure['reason'] = ('the refitted plane of the best candidate is no longer level '
                             'and below the cameras')
        failure['candidate_inliers'] = int(inliers.sum())
        return None, failure

    residuals = height_above(plane, map_points[inliers].T)
    return plane, {
        'found': True,
        'points': int(inliers.sum()),
        'map_points': int(len(map_points)),
        'residual_std_m': float(residuals.std()),
        'tilt_from_slam_up_deg': float(tilt_deg(plane[0])),
        'camera_height_above_plane_m': float(camera_height),
    }


# ---------------------------------------------------------------------------
# Per-detection measurement


def contact_pixel(mask, contact_rows):
    """Lowest mask row and the median column of the mask in the rows just above it."""
    rows, columns = np.nonzero(mask)
    bottom = rows.max()
    near_bottom = rows >= bottom - contact_rows + 1
    return float(np.median(columns[near_bottom])), float(bottom), int(rows.min())


def depth_truth(mask, depth, bottom_row, depth_rows):
    """Median depth of the mask near its bottom row, and of the whole mask."""
    band = mask.copy()
    band[:max(0, int(bottom_row) - depth_rows + 1)] = False

    band_depths = depth[band & (depth > 0)]
    mask_depths = depth[mask & (depth > 0)]

    contact = float(np.median(band_depths)) if len(band_depths) >= 5 else np.nan
    body = float(np.median(mask_depths)) if len(mask_depths) >= 20 else np.nan
    return contact, body


def implied_height(K, top_pixel, rotation, centre, plane, depth):
    """Height above the floor of the mask top, placed at the contact depth."""
    if not np.isfinite(depth):
        return np.nan
    top_camera = backproject(K, top_pixel[0], top_pixel[1], depth)
    return height_above(plane, rotation @ top_camera + centre)


class FrameGeometry:
    """Everything the estimators and the truth labels need for one frame.

    truth:   (rotation, centre, plane) of the oracle, used to label each
             detection and to measure its visible height.
    contact: condition -> (rotation, centre, plane) for the ground-contact
             estimate, or None when the condition is unavailable.
    size:    condition -> (rotation, up) for the size prior, or None.

    rotation and centre are Twc in whatever frame the plane and up vector
    are expressed in; conditions need not share a frame.
    """

    def __init__(self, truth, contact, size):
        self.truth = truth
        self.contact = contact
        self.size = size


def global_floor_geometry(frame, aligned_pose, planes):
    """Geometry when one floor plane in the z-up ground-truth frame serves every frame (TUM)."""
    gt_rotation, gt_centre = frame['gt']
    oracle = planes['oracle']
    up = oracle[0]

    contact = {'A': (gt_rotation, gt_centre, oracle), 'B': None, 'B_full': None, 'C': None}
    size = {'S_A': (gt_rotation, up), 'S_B': None}

    if aligned_pose is not None:
        slam_rotation, slam_centre = aligned_pose
        contact['B'] = (slam_rotation, gt_centre, oracle)
        contact['B_full'] = (slam_rotation, slam_centre, oracle)
        if 'map' in planes:
            contact['C'] = (slam_rotation, slam_centre, planes['map'])
        size['S_B'] = (slam_rotation, up)

    return FrameGeometry((gt_rotation, gt_centre, oracle), contact, size)


def camera_floor_geometry(floor, slam_rotation, slam_up, aligned_pose, planes):
    """Geometry when the floor plane is known in camera coordinates.

    floor is that plane (normal up, offset = camera height). The SLAM
    conditions use the raw SLAM rotation with slam_up, the floor normal
    averaged over the sequence in the SLAM frame. B_full needs a floor in
    the ground-truth frame and is not available here.
    """
    identity = (np.eye(3), np.zeros(3))
    contact = {'A': (*identity, floor), 'B': None, 'B_full': None, 'C': None}
    size = {'S_A': (np.eye(3), floor[0]), 'S_B': None}

    if slam_rotation is not None and slam_up is not None:
        # The camera height is the oracle's; only the attitude is SLAM's.
        contact['B'] = (slam_rotation, np.zeros(3), (slam_up, floor[1]))
        size['S_B'] = (slam_rotation, slam_up)

    if aligned_pose is not None and 'map' in planes:
        contact['C'] = (aligned_pose[0], aligned_pose[1], planes['map'])

    return FrameGeometry((*identity, floor), contact, size)


def measure_detections(args, frames, K, geometries, aligned_slam):
    instances = pd.read_csv(args.masks / 'instances.csv')
    rows = []

    for frame_index, frame_instances in instances.groupby('frame'):
        geometry = geometries.get(frame_index)
        if geometry is None:
            continue
        frame = frames[frame_index]

        labels = cv2.imread(str(args.masks / 'labels' / f'{frame_index:06d}.png'),
                            cv2.IMREAD_UNCHANGED)
        depth = cv2.imread(str(args.dataset / frame['depth_file']),
                           cv2.IMREAD_UNCHANGED).astype(float) / args.depth_factor
        image_height = labels.shape[0]
        truth_rotation, truth_centre, truth_plane = geometry.truth

        for _, instance in frame_instances.iterrows():
            mask = labels == instance['label']
            u, v, top_row = contact_pixel(mask, args.contact_rows)
            top_columns = np.nonzero(mask[top_row])[0]
            top_pixel = (float(np.median(top_columns)), float(top_row))

            contact_depth, body_depth = depth_truth(mask, depth, v, args.depth_rows)

            truncated = v >= image_height - 1 - args.border_margin
            if truncated:
                category = 'truncated'
                contact_height = np.nan
            elif not np.isfinite(contact_depth):
                category = 'no_depth'
                contact_height = np.nan
            else:
                contact_point = truth_rotation @ backproject(K, u, v, contact_depth) + truth_centre
                contact_height = height_above(truth_plane, contact_point)
                tolerance = (args.on_floor_height +
                             contact_depth * np.tan(np.radians(args.on_floor_angle)))
                category = 'on_floor' if contact_height < tolerance else 'elevated'

            # Pixel edges rather than centres, so the extent covers whole rows.
            top_edge = (top_pixel[0], top_pixel[1] - 0.5)
            bottom_edge = (u, v + 0.5)
            top_truncated = top_row <= args.top_margin
            size_valid = not truncated and not top_truncated

            height_gt = np.nan
            if np.isfinite(body_depth):
                height_gt = body_depth * vertical_extent_per_metre(
                    K, top_edge, bottom_edge, truth_rotation, truth_plane[0])

            row = {
                'frame': frame_index,
                'label': int(instance['label']),
                'score': float(instance['score']),
                'pixels': int(instance['pixels']),
                'contact_u': u,
                'contact_v': v,
                'top_v': top_row,
                'category': category,
                'contact_height_gt_m': contact_height,
                'z_contact_gt': contact_depth,
                'z_body_gt': body_depth,
                'top_truncated': top_truncated,
                'size_valid': size_valid,
                'height_gt_m': height_gt,
                'slam_tracked': aligned_slam[frame_index] is not None,
            }

            for condition in CONDITIONS:
                model = geometry.contact[condition]
                estimate, person_height = np.nan, np.nan
                if model is not None and not truncated:
                    rotation, centre, plane = model
                    estimate = intersect_floor(K, (u, v), rotation, centre, plane)
                    person_height = implied_height(K, top_pixel, rotation, centre, plane, estimate)
                row[f'z_est_{condition}'] = estimate
                row[f'height_est_{condition}'] = person_height

            row['z_est_S_pinhole'] = np.nan
            if size_valid:
                pixel_height = bottom_edge[1] - top_edge[1]
                row['z_est_S_pinhole'] = K[1, 1] * args.person_height / pixel_height

            for condition in ('S_A', 'S_B'):
                model = geometry.size[condition]
                estimate = np.nan
                if size_valid and model is not None:
                    rotation, up = model
                    estimate = size_prior_depth(K, top_edge, bottom_edge, rotation, up,
                                                args.person_height)
                row[f'z_est_{condition}'] = estimate

            rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Summary


def error_summary(estimate, truth):
    valid = np.isfinite(estimate) & np.isfinite(truth)
    if valid.sum() == 0:
        return {'n': 0}
    relative = (estimate[valid] - truth[valid]) / truth[valid]
    absolute = np.abs(estimate[valid] - truth[valid])
    return {
        'n': int(valid.sum()),
        'median_rel_error': float(np.median(relative)),
        'median_abs_rel_error': float(np.median(np.abs(relative))),
        'p90_abs_rel_error': float(np.percentile(np.abs(relative), 90)),
        'within_10pct': float(np.mean(np.abs(relative) <= 0.10)),
        'median_abs_error_m': float(np.median(absolute)),
    }


def summarise(detections, args):
    rows = []
    tracked = detections[detections['slam_tracked']]

    for condition in CONDITIONS:
        estimate = f'z_est_{condition}'
        implied = f'height_est_{condition}'
        # A is also reported on the SLAM-tracked subset so A, B and C compare
        # on the same detections.
        subsets = {'all': detections, 'slam_tracked': tracked}
        if condition != 'A':
            subsets = {'slam_tracked': tracked}

        for subset_name, subset in subsets.items():
            gated = subset[(subset[implied] >= args.min_height) & (subset[implied] <= args.max_height)]
            groups = {
                'every detection with an estimate': subset,
                'size-valid (monocular)': subset[subset['size_valid']],
                'on_floor': subset[subset['category'] == 'on_floor'],
                'elevated': subset[subset['category'] == 'elevated'],
                'height-gated (monocular)': gated,
                'height-gated, on_floor': gated[gated['category'] == 'on_floor'],
                'height-gated, elevated': gated[gated['category'] == 'elevated'],
            }
            for group_name, group in groups.items():
                for truth_name in ('z_contact_gt', 'z_body_gt'):
                    rows.append({
                        'condition': condition,
                        'subset': subset_name,
                        'group': group_name,
                        'truth': truth_name,
                        **error_summary(group[estimate].to_numpy(), group[truth_name].to_numpy()),
                    })

    # Size prior, against the range of the whole person.
    for condition in SIZE_CONDITIONS:
        estimate = f'z_est_{condition}'
        valid = tracked[tracked['size_valid']]
        groups = {
            'size-valid (monocular)': valid,
            'size-valid, on_floor': valid[valid['category'] == 'on_floor'],
            'size-valid, elevated': valid[valid['category'] == 'elevated'],
            'size-valid, visible height 1.5-1.9 m': valid[valid['height_gt_m'].between(1.5, 1.9)],
            'size-valid, visible height < 1.5 m': valid[valid['height_gt_m'] < 1.5],
        }
        for group_name, group in groups.items():
            rows.append({
                'condition': condition,
                'subset': 'slam_tracked',
                'group': group_name,
                'truth': 'z_body_gt',
                **error_summary(group[estimate].to_numpy(), group['z_body_gt'].to_numpy()),
            })

    return pd.DataFrame(rows)


RANGE_BINS = [(0.0, 3.0), (3.0, 6.0), (6.0, 10.0)]


def summarise_by_range(detections, args):
    """Main groups per true-range bin; ground contact against the contact
    depth, the size prior against the depth of the whole person.

    The "(monocular)" groups are selected by checks a monocular system can
    make itself. on_floor and elevated are selected with depth and the
    oracle floor, which condition A also uses, so A's error on on_floor is
    bounded by the on-floor tolerance; they are descriptive only.
    """
    rows = []
    tracked = detections[detections['slam_tracked']]
    for low, high in RANGE_BINS:
        for condition in ('A', 'B'):
            truth = 'z_contact_gt'
            in_bin = tracked[tracked[truth].between(low, high, inclusive='left')]
            implied = in_bin[f'height_est_{condition}']
            groups = {
                'non-truncated (monocular)': in_bin,
                'height-gated (monocular)': in_bin[implied.between(args.min_height, args.max_height)],
                'on_floor': in_bin[in_bin['category'] == 'on_floor'],
                'elevated': in_bin[in_bin['category'] == 'elevated'],
            }
            for group_name, group in groups.items():
                rows.append({'range_m': f'{low:g}-{high:g}', 'condition': condition,
                             'group': group_name, 'truth': truth,
                             **error_summary(group[f'z_est_{condition}'].to_numpy(),
                                             group[truth].to_numpy())})

        for condition in SIZE_CONDITIONS:
            truth = 'z_body_gt'
            in_bin = tracked[tracked['size_valid'] & tracked[truth].between(low, high, inclusive='left')]
            groups = {'size-valid (monocular)': in_bin,
                      'size-valid, on_floor': in_bin[in_bin['category'] == 'on_floor']}
            for group_name, group in groups.items():
                rows.append({'range_m': f'{low:g}-{high:g}', 'condition': condition,
                             'group': group_name, 'truth': truth,
                             **error_summary(group[f'z_est_{condition}'].to_numpy(),
                                             group[truth].to_numpy())})
    return pd.DataFrame(rows)


def plot_results(detections, output):
    colours = {'on_floor': 'tab:green', 'elevated': 'tab:red', 'no_depth': 'tab:grey'}
    figure, axes = plt.subplots(1, len(CONDITIONS), figsize=(5 * len(CONDITIONS), 5),
                                sharex=True, sharey=True)

    for axis, condition in zip(axes, CONDITIONS):
        for category, colour in colours.items():
            subset = detections[detections['category'] == category]
            axis.scatter(subset['z_contact_gt'], subset[f'z_est_{condition}'],
                         s=6, alpha=0.6, color=colour, label=category)
        axis.plot([0, 6], [0, 6], 'k--', linewidth=0.8)
        axis.set_xlim(0, 6)
        axis.set_ylim(0, 6)
        axis.set_title(f'Condition {condition}')
        axis.set_xlabel('depth at contact, from depth image (m)')
        axis.grid(alpha=0.3)

    axes[0].set_ylabel('ground-contact estimate (m)')
    axes[0].legend(loc='upper left')
    figure.tight_layout()
    figure.savefig(output / 'contact_range_scatter.png', dpi=130)
    plt.close(figure)

    valid = detections[detections['size_valid']]
    figure, axes = plt.subplots(1, len(SIZE_CONDITIONS), figsize=(5 * len(SIZE_CONDITIONS), 5),
                                sharex=True, sharey=True)
    for axis, condition in zip(axes, SIZE_CONDITIONS):
        for category, colour in colours.items():
            subset = valid[valid['category'] == category]
            axis.scatter(subset['z_body_gt'], subset[f'z_est_{condition}'],
                         s=6, alpha=0.6, color=colour, label=category)
        axis.plot([0, 10], [0, 10], 'k--', linewidth=0.8)
        axis.set_xlim(0, 10)
        axis.set_ylim(0, 10)
        axis.set_title(f'Size prior, {condition}')
        axis.set_xlabel('median depth of the mask, from depth image (m)')
        axis.grid(alpha=0.3)

    axes[0].set_ylabel('size-prior estimate (m)')
    axes[0].legend(loc='upper left')
    figure.tight_layout()
    figure.savefig(output / 'size_range_scatter.png', dpi=130)
    plt.close(figure)


# ---------------------------------------------------------------------------


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    K = read_intrinsics(args.settings)
    frames = load_frames(args.dataset, args.slam)

    # Sim(3) alignment of SLAM to ground truth. The position-only Umeyama
    # alignment is reported for reference; poses are aligned with the
    # orientation-based one, because the ray-floor intersection depends
    # on camera pitch and roll, which a position-only fit leaves poorly
    # constrained on a short, noisy trajectory.
    paired = [f for f in frames if f['gt'] is not None and f['slam'] is not None]
    slam_centres = np.array([f['slam'][1] for f in paired])
    gt_centres = np.array([f['gt'][1] for f in paired])
    slam_rotations = [f['slam'][0] for f in paired]
    gt_rotations = [f['gt'][0] for f in paired]

    alignments = {
        'umeyama_positions': umeyama_sim3(slam_centres, gt_centres),
        'orientation_based': orientation_sim3(slam_rotations, gt_rotations,
                                              slam_centres, gt_centres),
    }
    alignment_report = {
        name: alignment_statistics(alignment, paired)
        for name, alignment in alignments.items()
    }
    scale, align_rotation, align_translation = alignments['orientation_based']

    aligned_slam = [None] * len(frames)
    for frame in frames:
        if frame['slam'] is not None:
            aligned_slam[frame['frame']] = apply_sim3(alignments['orientation_based'],
                                                      *frame['slam'])

    planes = {}
    map_points = read_ply_points(args.slam / 'ORB_SLAM3_PointCloud_map_0.ply')
    map_points = scale * map_points @ align_rotation.T + align_translation
    tracked_poses = [pose for pose in aligned_slam if pose is not None]
    map_plane, map_info = fit_map_floor(map_points,
                                        [pose[0] for pose in tracked_poses],
                                        [pose[1] for pose in tracked_poses], rng)
    if map_plane is not None:
        planes['map'] = map_plane

    instances = pd.read_csv(args.masks / 'instances.csv')
    frames_with_people = sorted(instances['frame'].unique())
    geometries = {}

    if args.floor_source == 'global':
        planes['oracle'], floor_info = fit_oracle_floor(args.dataset, frames, K, args.depth_factor,
                                                       args.floor_seed_height)
        if map_plane is not None:
            map_info['tilt_from_oracle_deg'] = float(np.degrees(np.arccos(
                np.clip(map_plane[0] @ planes['oracle'][0], -1, 1))))

        for frame_index in frames_with_people:
            if frames[frame_index]['gt'] is not None:
                geometries[frame_index] = global_floor_geometry(
                    frames[frame_index], aligned_slam[frame_index], planes)
    else:
        mounting, floor_info = fit_mounting_floor(args, frames, K, rng)
        tracked_frames = {f['frame']: mounting for f in frames if f['slam'] is not None}
        slam_up, floor_info['slam_up'] = slam_up_from_floors(frames, tracked_frames)

        for frame_index in frames_with_people:
            slam_pose = frames[frame_index]['slam']
            slam_rotation = slam_pose[0] if slam_pose is not None else None
            geometries[frame_index] = camera_floor_geometry(
                mounting, slam_rotation, slam_up, aligned_slam[frame_index], planes)

    detections = measure_detections(args, frames, K, geometries, aligned_slam)
    scored = detections[detections['score'] >= args.min_score]
    summary = summarise(scored, args)
    summary_by_range = summarise_by_range(scored, args)

    detections.to_csv(args.output / 'detections.csv', index=False)
    summary.to_csv(args.output / 'summary.csv', index=False)
    summary_by_range.to_csv(args.output / 'summary_by_range.csv', index=False)
    plot_results(detections, args.output)

    report = {
        'frames': len(frames),
        'frames_with_ground_truth': int(sum(f['gt'] is not None for f in frames)),
        'frames_tracked_by_slam': int(sum(pose is not None for pose in aligned_slam)),
        'alignment_pairs': len(paired),
        'alignment_used': 'orientation_based',
        'alignment': alignment_report,
        'oracle_floor': floor_info,
        'map_floor': map_info,
        'detections': detections['category'].value_counts().to_dict(),
        'size_valid_detections': int(detections['size_valid'].sum()),
        'detections_in_summaries': {
            'min_score': args.min_score,
            'count': int(len(scored)),
            'categories': scored['category'].value_counts().to_dict(),
            'size_valid': int(scored['size_valid'].sum()),
        },
        'parameters': {key: str(value) if isinstance(value, Path) else value
                       for key, value in vars(args).items()},
    }
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
