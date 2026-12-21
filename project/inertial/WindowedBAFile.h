#pragma once

#include <memory>
#include <string>
#include <vector>

#include "CameraModels/GeometricCamera.h"
#include "WindowedInertialBA.h"

namespace ORB_SLAM3
{

// A window of the windowed visual-inertial BA stored on disk, as it was before
// the optimization. It includes the raw IMU samples, so that a window can be
// solved again with other IMU noise values.
struct WindowedBAFile
{
    std::vector<double> timestamps; // of the keyframes, in seconds
    std::vector<WindowedBAKeyFrame> keyFrames;
    std::vector<Eigen::Vector3d> points;
    std::vector<WindowedBAObservation> observations;

    // Set when a file is loaded; the keyframes point into them.
    std::unique_ptr<GeometricCamera> camera;
    std::vector<std::unique_ptr<IMU::Preintegrated>> preintegrations;
};

// Both throw std::runtime_error on failure.
void SaveWindowedBAFile(const std::string& path, const WindowedBAFile& window);
WindowedBAFile LoadWindowedBAFile(const std::string& path);

} // namespace ORB_SLAM3
