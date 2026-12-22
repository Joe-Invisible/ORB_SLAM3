#pragma once

#include <vector>

#include <Eigen/Core>

#include "WindowedInertialBA.h"

namespace ORB_SLAM3
{

class KeyFrame;
class MapPoint;

// Copies of a run of consecutive keyframes and their points, in the form
// SolveWindowedInertialBA takes. The solver works on the copies; the map is
// changed only by whoever applies the result.
struct WindowedBAWindow
{
    std::vector<KeyFrame*> vpKFs; // temporally ordered, each the mPrevKF of the next
    std::vector<MapPoint*> vpMPs;

    std::vector<WindowedBAKeyFrame> keyFrames;
    std::vector<Eigen::Vector3d> points;
    std::vector<WindowedBAObservation> observations;
};

// Fills window.keyFrames from window.vpKFs: poses, velocities and biases as
// stored in the keyframes, and the IMU measurements between consecutive ones.
//
// The map frame is first mapped to a new frame by
//     x_new = scale * R_new_map * x_map
// (identity by default). Before the first IMU initialization the map is in
// the arbitrary visual frame; a scale and rotation close to the metric,
// gravity-aligned frame put the camera-IMU lever arm, which is metric, in
// consistent units. Velocities are transformed in the same way.
void AddWindowKeyFrames(WindowedBAWindow& window,
                        double scale = 1.0,
                        const Eigen::Matrix3d& R_new_map = Eigen::Matrix3d::Identity());

// Adds the points seen by at least two keyframes of the window, transformed
// as in AddWindowKeyFrames. Observations from older keyframes are left out:
// their poses are not part of the window, and holding them fixed would tie
// the window to the shape of the old map.
void AddWindowPoints(WindowedBAWindow& window,
                     double scale = 1.0,
                     const Eigen::Matrix3d& R_new_map = Eigen::Matrix3d::Identity());

} // namespace ORB_SLAM3
