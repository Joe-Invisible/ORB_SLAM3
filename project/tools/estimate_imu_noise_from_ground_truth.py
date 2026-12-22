#!/usr/bin/env python3
"""Estimate IMU white-noise densities against ground-truth poses.

prepare_kitti_raw_imu.py estimates the densities from first differences of
the 100 Hz stream. That measures the noise near the Nyquist frequency. The
noise that matters for preintegration is at 0.1-2 s, and on KITTI's filtered
OXTS stream it is several times larger there (KITTI 06: accelerometer 3.9x,
gyroscope 1.8x). This tool measures it at those time scales.

Gyroscope
    Over intervals of 1, 2, 5, 10 and 20 ground-truth poses, the rotation
    integrated from the gyroscope is compared with the ground-truth relative
    rotation, after removing the mean bias. The variance per axis is
    2 * s_gt^2 + N_g^2 * T: a constant ground-truth rotation error per pose
    plus gyroscope white noise. Both are fitted by least squares.

Accelerometer
    Around each ground-truth time a quadratic is fitted to positions over
    windows of +-3, 5, 8 and 12 poses; its second-order term is a smoothed
    acceleration. The same fit is applied to positions integrated from the
    accelerometer (rotated by ground-truth orientation, gravity added), so the
    initial position and velocity drop out. The residual variance is
    N_a^2 * k_imu + s_p^2 * k_gt, where k_imu is computed by pushing unit
    white noise through the same operator and k_gt from the fit weights.

Assumptions
    - groundtruth.txt holds camera poses (timestamp tx ty tz qx qy qz qw) on
      the IMU clock, give or take --offset; T_b_c1 in the settings file maps
      them to the IMU body.
    - imu.csv: timestamp_ns, gyro xyz (rad/s), accel xyz (m/s^2, with gravity).
    - When the ground truth is fused from the same IMU (KITTI's OXTS), the two
      are not independent, and the result is a lower bound.

Usage: estimate_imu_noise_from_ground_truth.py DATASET_DIR SETTINGS [--offset S]
"""

import argparse
import re

import numpy as np

GRAVITY = 9.81


# ---------------------------------------------------------------- rotations

def quaternions_to_matrices(q):
    x, y, z, w = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]).transpose(2, 0, 1)


def exp_so3(v):
    angle = np.linalg.norm(v)
    if angle < 1e-12:
        return np.eye(3)
    k = v / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def log_so3(R):
    angle = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if angle < 1e-9:
        return w / 2
    return w * angle / (2 * np.sin(angle))


def interpolate_rotations(times, rotations, query):
    index = np.clip(np.searchsorted(times, query) - 1, 0, len(times) - 2)
    result = np.empty((len(query), 3, 3))
    for n, (i, t) in enumerate(zip(index, query)):
        fraction = (t - times[i]) / (times[i + 1] - times[i])
        step = log_so3(rotations[i].T @ rotations[i + 1])
        result[n] = rotations[i] @ exp_so3(fraction * step)
    return result


def robust_std(x):
    """Standard deviation per column from the median absolute deviation."""
    return 1.4826 * np.median(np.abs(x - np.median(x, axis=0)), axis=0)


# ---------------------------------------------------------------- input

def read_body_from_camera(settings_path):
    text = open(settings_path).read()
    values = re.search(r'IMU\.T_b_c1:.*?data:\s*\[(.*?)\]', text, re.S).group(1)
    return np.array([float(v) for v in values.split(',')]).reshape(4, 4)


def load(dataset_dir, settings_path, offset):
    camera_from_body = np.linalg.inv(read_body_from_camera(settings_path))
    rows = np.loadtxt(f'{dataset_dir}/groundtruth.txt')
    gt_time = rows[:, 0] + offset
    R_wc = quaternions_to_matrices(rows[:, 4:8])
    R_wb = R_wc @ camera_from_body[:3, :3]
    p_wb = rows[:, 1:4] + R_wc @ camera_from_body[:3, 3]

    imu = np.loadtxt(f'{dataset_dir}/imu.csv', delimiter=',', skiprows=1)
    return gt_time, R_wb, p_wb, imu[:, 0] * 1e-9, imu[:, 1:4], imu[:, 4:7]


def has_gap(imu_time, start, end, max_step=0.015):
    inside = imu_time[(imu_time >= start) & (imu_time <= end)]
    return len(inside) < 2 or np.diff(inside).max() > max_step


# ---------------------------------------------------------------- gyroscope

def integrate_gyro(imu_time, gyro, start, end):
    R = np.eye(3)
    for k in np.flatnonzero((imu_time < end) & (np.append(imu_time[1:], np.inf) > start)):
        t0 = max(imu_time[k], start)
        t1 = min(imu_time[k + 1] if k + 1 < len(imu_time) else end, end)
        if t1 > t0:
            R = R @ exp_so3(gyro[k] * (t1 - t0))
    return R


def gyro_spread(gt_time, R_wb, imu_time, gyro, step):
    """Mean interval length and robust per-axis variance after the mean bias."""
    residuals, durations = [], []
    for i in range(len(gt_time) - step):
        start, end = gt_time[i], gt_time[i + step]
        if start < imu_time[0] + 0.1 or end > imu_time[-1] or has_gap(imu_time, start, end):
            continue
        measured = integrate_gyro(imu_time, gyro, start, end)
        truth = R_wb[i].T @ R_wb[i + step]
        residuals.append(log_so3(truth.T @ measured))
        durations.append(end - start)
    residuals, durations = np.array(residuals), np.array(durations)
    bias = (residuals / durations[:, None]).mean(0)
    centred = residuals - bias * durations[:, None]
    return durations.mean(), (robust_std(centred) ** 2).mean()


def estimate_gyro_noise(gt_time, R_wb, imu_time, gyro):
    rows = [gyro_spread(gt_time, R_wb, imu_time, gyro, step) for step in (1, 2, 5, 10, 20)]
    T, variance = np.array(rows).T
    design = np.stack([np.full_like(T, 2.0), T], 1)
    (gt_variance, noise_variance), *_ = np.linalg.lstsq(design, variance, rcond=None)
    return np.sqrt(max(noise_variance, 0)), np.sqrt(max(gt_variance, 0))


# ---------------------------------------------------------------- accelerometer

def gravity_direction(gt_time, R_wb, p_wb, imu_time, acc):
    """Unit gravity in the ground-truth frame: a_world - R_wb * f_body, median."""
    samples = []
    for i in range(5, len(gt_time) - 5, 2):
        t = gt_time[i - 5:i + 6] - gt_time[i]
        accel = np.polyfit(t, p_wb[i - 5:i + 6], 2)[0] * 2
        near = np.abs(imu_time - gt_time[i]) < 0.5
        if near.sum() >= 50:
            samples.append(accel - R_wb[i] @ acc[near].mean(0))
    g = np.median(samples, axis=0)
    return g / np.linalg.norm(g)


def integrate_positions(times, accelerations, query):
    """Positions at the query times from piecewise-constant accelerations, from rest."""
    p, v = np.zeros(3), np.zeros(3)
    out, k, current = [], 0, times[0]
    for target in query:
        while current < target:
            next_time = times[k + 1] if k + 1 < len(times) else np.inf
            dt = min(next_time, target) - current
            p = p + v * dt + 0.5 * accelerations[k] * dt * dt
            v = v + accelerations[k] * dt
            current += dt
            if current >= next_time:
                k += 1
        out.append(p.copy())
    return np.array(out)


def quadratic_weights(sample_times, centre):
    t = sample_times - centre
    design = np.stack([np.ones_like(t), t, t * t], 1)
    return 2 * np.linalg.pinv(design)[2]


def acc_spread(gt_time, R_wb, p_wb, imu_time, acc, g_world, half, rng):
    """Robust residual variance, and its sensitivity to IMU noise and to ground-truth noise."""
    residuals, example = [], None
    for i in range(half, len(gt_time) - half):
        window = slice(i - half, i + half + 1)
        start, end = gt_time[i - half], gt_time[i + half]
        if start < imu_time[0] + 0.05 or end > imu_time[-1] or has_gap(imu_time, start - 0.02, end):
            continue
        inside = (imu_time >= start - 0.02) & (imu_time <= end)
        t_imu = imu_time[inside]
        R_imu = interpolate_rotations(gt_time, R_wb, t_imu)
        a_world = np.einsum('nij,nj->ni', R_imu, acc[inside]) + GRAVITY * g_world
        weights = quadratic_weights(gt_time[window], gt_time[i])
        measured = weights @ integrate_positions(t_imu, a_world, gt_time[window])
        residuals.append(R_wb[i].T @ (measured - weights @ p_wb[window]))
        example = (t_imu, gt_time[window], weights)

    residuals = np.array(residuals)
    variance = (robust_std(residuals - residuals.mean(0)) ** 2).mean()

    # Unit-density white noise through the same operator.
    t_imu, sample_times, weights = example
    period = np.median(np.diff(t_imu))
    simulated = [weights @ integrate_positions(t_imu, rng.normal(0, 1 / np.sqrt(period), (len(t_imu), 3)),
                                               sample_times) for _ in range(200)]
    k_imu = np.var(simulated)
    k_gt = (weights ** 2).sum()
    return variance, k_imu, k_gt


def estimate_acc_noise(gt_time, R_wb, p_wb, imu_time, acc):
    g_world = gravity_direction(gt_time, R_wb, p_wb, imu_time, acc)
    rng = np.random.default_rng(0)
    rows = [acc_spread(gt_time, R_wb, p_wb, imu_time, acc, g_world, half, rng) for half in (3, 5, 8, 12)]
    variance, k_imu, k_gt = np.array(rows).T
    (noise_variance, gt_variance), *_ = np.linalg.lstsq(np.stack([k_imu, k_gt], 1), variance, rcond=None)
    return np.sqrt(max(noise_variance, 0)), np.sqrt(max(gt_variance, 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset_dir')
    parser.add_argument('settings')
    parser.add_argument('--offset', type=float, default=0.0,
                        help='seconds added to ground-truth times to put them on the IMU clock')
    args = parser.parse_args()

    gt_time, R_wb, p_wb, imu_time, gyro, acc = load(args.dataset_dir, args.settings, args.offset)
    gyro_noise, gt_rotation_error = estimate_gyro_noise(gt_time, R_wb, imu_time, gyro)
    acc_noise, gt_position_error = estimate_acc_noise(gt_time, R_wb, p_wb, imu_time, acc)

    print(f'ground-truth error: {gt_rotation_error:.2e} rad, {gt_position_error * 1000:.2f} mm per pose')
    print(f'IMU.NoiseGyro: {gyro_noise:.6e}')
    print(f'IMU.NoiseAcc: {acc_noise:.6e}')


if __name__ == '__main__':
    main()
