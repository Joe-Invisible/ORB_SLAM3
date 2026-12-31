#pragma once

#include <vector>

#include <Eigen/Core>

#include "G2oTypes.h"
#include "ImuTypes.h"

namespace ORB_SLAM3
{

// Windowed visual-inertial bundle adjustment with free poses and an explicit
// scale, after the pose graph BA of DM-VIO (von Stumberg and Cremers, 2022).
//
// Coordinate frames:
//   - Poses, points and velocities stay in the visual frame of the map.
//   - `scale` and `Rwg` connect it to the metric, gravity-aligned frame:
//       metric length = scale * visual length
//       gravity in the visual frame = Rwg * (0, 0, -g)
//
// The visual terms cannot observe the visual frame's position, orientation
// and scale. These seven degrees of freedom are removed by fixing the first
// pose, and the distance from it to the farthest keyframe. That distance is
// only a choice of units: the metric scale is free and comes from the IMU.
//
// Difference from DM-VIO: points are optimized along with the poses and
// nothing is marginalized beforehand, so all terms are relinearized.

// Inertial edge with gravity direction and scale whose Jacobians are valid at
// any scale. VertexScale is updated as scale * exp(delta), but upstream's
// Jacobian is the derivative with respect to the scale itself, so it is only
// right at scale 1. Upstream EdgeInertialGS is left as it is.
class EdgeInertialWindow : public EdgeInertialGS
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    explicit EdgeInertialWindow(IMU::Preintegrated* preintegrated) : EdgeInertialGS(preintegrated) {}

    using g2o::BaseMultiEdge<9, Vector9d>::linearizeOplus;
    void linearizeOplus() override;

    Eigen::MatrixXd Jacobian(int vertex) const { return _jacobianOplus[vertex]; }
};

struct WindowedBAKeyFrame
{
    ImuCamPose pose;
    Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
    Eigen::Vector3d gyroBias = Eigen::Vector3d::Zero();
    Eigen::Vector3d accBias = Eigen::Vector3d::Zero();

    // IMU measurements since the previous keyframe of the window.
    // Not used for the first keyframe.
    IMU::Preintegrated* fromPrevious = nullptr;
};

// One monocular observation. keyFrame and point are indices into the window.
struct WindowedBAObservation
{
    int keyFrame = 0;
    int point = 0;
    Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
    double inverseSigma2 = 1.0;
};

struct WindowedBAOptions
{
    int iterations = 10;

    // Huber threshold of the inertial terms, on the square root of their
    // chi-square (9 degrees of freedom). 0 turns the robust kernel off. The
    // default is that of Optimizer::FullInertialBA.
    double inertialHuber = 4.1134;

    // Optimize, drop the observations beyond the 95 % chi-square threshold,
    // and optimize again without a robust kernel on the visual terms.
    bool rejectVisualOutliers = false;

    // Standard deviation (m/s^2) of a zero-mean prior on the accelerometer
    // bias of the first keyframe; the random walk carries it to the others.
    // Without excitation, the bias is hard to tell from gravity and scale.
    // 0 = no prior.
    double accBiasSigma = 0.0;

    // Relative standard deviation of the size the map already has: a prior on
    // the logarithm of `scale`, centred on scale 1. At steady speed the window
    // says little about the scale, and what earlier windows found should then
    // stand. 0 = no prior.
    double scaleSigma = 0.0;

    // Hold gravity at the map's direction, (0, 0, -g) in the visual frame,
    // instead of estimating it. Rwg is then the identity.
    bool fixGravity = false;
};

struct WindowedBAResult
{
    // False if the window is unusable or the optimization failed. The
    // window is left unchanged in that case.
    bool valid = false;

    double scale = 1.0;
    Eigen::Matrix3d Rwg = Eigen::Matrix3d::Identity();

    // Marginal standard deviation of the scale divided by the scale, with
    // every other variable marginalized. Infinite if it is not observable.
    double relativeScaleSigma = 0.0;

    // Mean squared normalized IMU error per component. Well above 1, the IMU
    // noise model is too optimistic, and so is relativeScaleSigma.
    double imuChi2PerComponent = 0.0;

    // The same for the median keyframe interval, and separately for the
    // rotation, velocity and position errors (means).
    double imuChi2Median = 0.0;
    Eigen::Vector3d imuChi2Parts = Eigen::Vector3d::Zero();

    // Mean squared normalized reprojection error per component, over the
    // observations within the 95 % threshold, and the share beyond it.
    double visualChi2PerComponent = 0.0;
    double visualOutlierShare = 0.0;

    // Robust cost before and after the optimization.
    double initialCost = 0.0;
    double finalCost = 0.0;
};

// Optimizes the keyframes (temporally ordered) and points in place.
WindowedBAResult SolveWindowedInertialBA(std::vector<WindowedBAKeyFrame>& keyFrames,
                                         std::vector<Eigen::Vector3d>& points,
                                         const std::vector<WindowedBAObservation>& observations,
                                         const WindowedBAOptions& options);

// Whether the window measured the scale well enough to be applied.
// maxRelativeSigma: limit for relativeScaleSigma, 0 = no limit.
bool ScaleIsCertain(const WindowedBAResult& result, double maxRelativeSigma);

} // namespace ORB_SLAM3
