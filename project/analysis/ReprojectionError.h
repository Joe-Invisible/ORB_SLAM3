#pragma once

#include <Eigen/Core>

#include <cmath>
#include <limits>

namespace project_analysis {

struct PinholeCalibration {
    double fx, fy, cx, cy, bf;
};

struct ReprojectionError {
    bool valid = false;
    bool usesDepth = false;
    double u = std::numeric_limits<double>::quiet_NaN();
    double v = std::numeric_limits<double>::quiet_NaN();
    double du = std::numeric_limits<double>::quiet_NaN();
    double dv = std::numeric_limits<double>::quiet_NaN();
    double norm = std::numeric_limits<double>::quiet_NaN();
    double chi2Mono = std::numeric_limits<double>::quiet_NaN();
    double rightU = std::numeric_limits<double>::quiet_NaN();
    double rightError = std::numeric_limits<double>::quiet_NaN();
    double chi2Full = std::numeric_limits<double>::quiet_NaN();
};

// Observations and projections are both undistorted pinhole pixels. The right
// coordinate is ORB-SLAM3's virtual stereo observation for registered RGB-D.
inline ReprojectionError ComputeReprojectionError(
    const PinholeCalibration& camera, const Eigen::Vector3d& cameraPoint,
    double observedU, double observedV, double observedRightU, double inverseVariance) {
    ReprojectionError error;
    error.usesDepth = observedRightU >= 0;
    if (!cameraPoint.allFinite() || cameraPoint.z() <= 0 ||
        !std::isfinite(observedU) || !std::isfinite(observedV) ||
        !std::isfinite(inverseVariance) || inverseVariance <= 0) {
        return error;
    }
    error.u = camera.fx * cameraPoint.x() / cameraPoint.z() + camera.cx;
    error.v = camera.fy * cameraPoint.y() / cameraPoint.z() + camera.cy;
    error.du = observedU - error.u;
    error.dv = observedV - error.v;
    error.norm = std::hypot(error.du, error.dv);
    error.chi2Mono = inverseVariance * error.norm * error.norm;
    error.chi2Full = error.chi2Mono;
    if (error.usesDepth) {
        error.rightU = error.u - camera.bf / cameraPoint.z();
        error.rightError = observedRightU - error.rightU;
        error.chi2Full += inverseVariance * error.rightError * error.rightError;
    }
    error.valid = std::isfinite(error.norm) && std::isfinite(error.chi2Full);
    return error;
}

}  // namespace project_analysis
