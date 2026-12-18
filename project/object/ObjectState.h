#ifndef OBJECT_STATE_H_
#define OBJECT_STATE_H_

#include "project/object/ObjectFrameObservation.h"
#include "project/object/ObjectMeasurement.h"

#include <opencv2/core.hpp>
#include <Eigen/Core>

/*
 * Gaussian geometric state of an object, model (G) of
 * docs/OBJECT_REPRESENTATION.md, section 3.1.
 *
 * State
 *   mean = [mu; mu_dot]: centre (m) and velocity (m/s) in the world frame W
 *   of one SLAM map, with a 6x6 covariance. extent is the object's spread
 *   Sigma in W, a smoothed covariance of its points; it is not part of the
 *   filter state.
 *
 * Frames
 *   States are kept in W of the map active when they were initialised,
 *   using the frame poses copied at tracking time. A state from another map
 *   cannot be compared with the current frame; the track manager then
 *   re-initialises it. Later bundle adjustment or loop closure does not move
 *   stored states (open decision 1 of the design document).
 *
 * Process model
 *   Constant velocity with white-noise acceleration of spectral density
 *   accelerationNoise (m^2/s^3), integrated over the time between frames, so
 *   frames dropped by segmentation only widen the prediction.
 *
 * Measurement model
 *   An ObjectMeasurement's centre in C_k against T_CW mu. The camera pose is
 *   treated as exact.
 *
 * Visibility
 *   predict() projects the predicted object into the frame (pinhole,
 *   distortion ignored) to get the fraction of its box inside the image,
 *   and, with RGB-D depth, the fraction of that box covered by something
 *   clearly in front of it. The detection probability is
 *       P_D = detectionProbability * (1 - occluded) * inView.
 */

namespace project_object {

enum class ObjectVisibility {
    Unknown,     // no usable prediction for this frame
    Visible,
    Partial,     // partly outside the image or partly occluded
    Occluded,    // mostly hidden behind something nearer
    OutOfView,   // outside the image or behind the camera
};

// Name used in logs.
const char* ObjectVisibilityName(ObjectVisibility visibility);

using Vector6d = Eigen::Matrix<double, 6, 1>;
using Matrix6d = Eigen::Matrix<double, 6, 6>;

struct ObjectState {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    bool initialised = false;

    // SLAM map whose world frame holds the state.
    unsigned long map = 0;

    // Time the mean and covariance refer to, in SLAM seconds.
    double timestamp = 0.0;

    Vector6d mean = Vector6d::Zero();
    Matrix6d covariance = Matrix6d::Identity();
    Eigen::Matrix3d extent = Eigen::Matrix3d::Identity();

    Eigen::Vector3d position() const { return mean.head<3>(); }
    Eigen::Vector3d velocity() const { return mean.tail<3>(); }
};

// The state predicted into one frame, expressed in that frame's camera.
struct ObjectPrediction {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    // False when the state is not initialised, belongs to another map, or
    // the frame has no pose. The other fields are then meaningless, except
    // that visibility is Unknown and detectionProbability is 0.
    bool available = false;

    // Predicted centre in C_k and its covariance (without measurement noise).
    Eigen::Vector3d centre = Eigen::Vector3d::Zero();
    Eigen::Matrix3d covariance = Eigen::Matrix3d::Identity();

    // Predicted box of the object, in input-image pixels like instance
    // boxes; empty when the object is behind the camera.
    cv::Rect2f box;

    float inView = 0.0f;     // fraction of box inside the image
    float occluded = 0.0f;   // fraction of the visible box hidden by nearer depth
    float detectionProbability = 0.0f;
    ObjectVisibility visibility = ObjectVisibility::Unknown;
};

// Difference between a measurement and a prediction of the same frame.
struct ObjectInnovation {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    Eigen::Vector3d residual = Eigen::Vector3d::Zero();
    Eigen::Matrix3d covariance = Eigen::Matrix3d::Identity();

    // Normalised innovation squared, residual^T covariance^-1 residual:
    // chi-square with 3 degrees of freedom when the models are right.
    double nis = 0.0;
};

// Requires prediction.available and measurement.valid.
ObjectInnovation ComputeInnovation(const ObjectPrediction& prediction,
                                   const ObjectMeasurement& measurement);

struct GaussianStateOptions {
    // Spectral density of the white acceleration noise, m^2/s^3.
    double accelerationNoise = 1.0;

    // Standard deviation of each velocity component of a new state, m/s.
    double initialVelocitySigma = 1.0;

    // Weight of a new untruncated measurement in the smoothed extent.
    double extentSmoothing = 0.2;

    // Probability of detecting a fully visible object in view.
    double detectionProbability = 0.9;

    // Half-size of the predicted box, in standard deviations of the extent.
    double boxSigmas = 2.0;

    // Depth nearer than the predicted front of the object by more than this
    // counts as an occluder, in metres.
    double occlusionMargin = 0.3;

    // Depth samples per side of the grid used to estimate occlusion.
    int occlusionGrid = 8;
};

class GaussianStateModel {
public:
    explicit GaussianStateModel(const GaussianStateOptions& options = GaussianStateOptions());

    // Starts state at frame from a measurement. Requires frame.hasPose and
    // measurement.valid.
    void initialise(ObjectState& state, const ObjectFrameObservation& frame,
                    const ObjectMeasurement& measurement) const;

    // Moves an initialised state forward to frame.timestamp, then predicts
    // where the object appears in frame. A state of another map is left
    // unchanged and gives an unavailable prediction.
    ObjectPrediction predict(ObjectState& state, const ObjectFrameObservation& frame) const;

    // Kalman update of a state already predicted to frame, whose prediction
    // is available. Returns the innovation that was applied.
    ObjectInnovation update(ObjectState& state, const ObjectPrediction& prediction,
                            const ObjectFrameObservation& frame,
                            const ObjectMeasurement& measurement) const;

    const GaussianStateOptions& options() const { return options_; }

private:
    void estimateVisibility(ObjectPrediction& prediction, const ObjectState& state,
                            const ObjectFrameObservation& frame) const;
    float occludedFraction(const cv::Rect2f& trackedBox, double frontDepth,
                           const ObjectFrameObservation& frame) const;

    GaussianStateOptions options_;
};

// Largest standard deviation of the position, in metres.
double PositionSigma(const ObjectState& state);

// Test statistic of "the object is static": mu_dot^T P_vel^-1 mu_dot, which
// is chi-square with 3 degrees of freedom when the velocity is zero.
double VelocityChiSquare(const ObjectState& state);

// Standard deviations along the principal axes of the extent, largest
// first, in metres.
Eigen::Vector3d ExtentAxes(const ObjectState& state);

}  // namespace project_object

#endif  /* OBJECT_STATE_H_ */
