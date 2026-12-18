#include "project/object/ObjectState.h"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace project_object {

namespace {

// Predictions nearer than this to the camera plane are treated as behind it.
constexpr double MinimumDepth = 0.1;

// Visibility labels; they only name the prediction in logs, while the
// filter uses the continuous fractions.
constexpr float OutOfViewBelow = 0.05f;   // inView below this
constexpr float OccludedAbove = 0.5f;     // occluded above this
constexpr float PartialOccluded = 0.1f;   // occluded above this
constexpr float PartialInView = 0.95f;    // inView below this

Eigen::Matrix3d Rotation(const Sophus::SE3f& T) {
    return T.rotationMatrix().cast<double>();
}

Eigen::Vector3d Translation(const Sophus::SE3f& T) {
    return T.translation().cast<double>();
}

// Ratio of input-image size to tracked-image size, per axis.
cv::Point2f InputScale(const ObjectFrameObservation& frame) {
    const cv::Size input = frame.segmentation.labels.size();
    const cv::Size tracked = frame.camera.imageSize;
    if (input.area() == 0 || tracked.area() == 0) {
        return cv::Point2f(1.0f, 1.0f);
    }
    return cv::Point2f(static_cast<float>(input.width) / tracked.width,
                       static_cast<float>(input.height) / tracked.height);
}

float Area(const cv::Rect2f& box) {
    return std::max(0.0f, box.width) * std::max(0.0f, box.height);
}

}  // namespace

const char* ObjectVisibilityName(ObjectVisibility visibility) {
    switch (visibility) {
        case ObjectVisibility::Unknown:
            return "unknown";
        case ObjectVisibility::Visible:
            return "visible";
        case ObjectVisibility::Partial:
            return "partial";
        case ObjectVisibility::Occluded:
            return "occluded";
        case ObjectVisibility::OutOfView:
            return "out_of_view";
    }
    return "unknown";
}

ObjectInnovation ComputeInnovation(const ObjectPrediction& prediction,
                                   const ObjectMeasurement& measurement) {
    if (!prediction.available || !measurement.valid) {
        throw std::invalid_argument("ComputeInnovation needs an available prediction "
                                    "and a valid measurement");
    }

    ObjectInnovation innovation;
    innovation.residual = measurement.centre - prediction.centre;
    innovation.covariance = prediction.covariance + measurement.noise;

    const Eigen::LDLT<Eigen::Matrix3d> solver(innovation.covariance);
    innovation.nis = innovation.residual.dot(solver.solve(innovation.residual));
    return innovation;
}

GaussianStateModel::GaussianStateModel(const GaussianStateOptions& options) :
    options_(options) {}

void GaussianStateModel::initialise(ObjectState& state, const ObjectFrameObservation& frame,
                                    const ObjectMeasurement& measurement) const {
    if (!frame.hasPose || !measurement.valid) {
        throw std::invalid_argument("GaussianStateModel::initialise needs a frame pose "
                                    "and a valid measurement");
    }

    const Sophus::SE3f Twc = frame.Tcw.inverse();
    const Eigen::Matrix3d Rwc = Rotation(Twc);
    const double velocityVariance = options_.initialVelocitySigma * options_.initialVelocitySigma;

    state.initialised = true;
    state.map = frame.map;
    state.timestamp = frame.timestamp;

    state.mean.head<3>() = Rwc * measurement.centre + Translation(Twc);
    state.mean.tail<3>().setZero();

    state.covariance.setZero();
    state.covariance.topLeftCorner<3, 3>() = Rwc * measurement.noise * Rwc.transpose();
    state.covariance.bottomRightCorner<3, 3>() =
        velocityVariance * Eigen::Matrix3d::Identity();

    state.extent = Rwc * measurement.extent * Rwc.transpose();
}

ObjectPrediction GaussianStateModel::predict(ObjectState& state,
                                             const ObjectFrameObservation& frame) const {
    ObjectPrediction prediction;
    if (!state.initialised || state.map != frame.map) {
        return prediction;
    }

    // Time update. A frame older than the state (not expected) is treated
    // as simultaneous.
    const double dt = std::max(0.0, frame.timestamp - state.timestamp);
    const Eigen::Matrix3d I = Eigen::Matrix3d::Identity();

    Matrix6d F = Matrix6d::Identity();
    F.topRightCorner<3, 3>() = dt * I;

    // White-noise acceleration integrated over dt.
    const double q = options_.accelerationNoise;
    Matrix6d Q;
    Q.topLeftCorner<3, 3>() = q * dt * dt * dt / 3.0 * I;
    Q.topRightCorner<3, 3>() = q * dt * dt / 2.0 * I;
    Q.bottomLeftCorner<3, 3>() = q * dt * dt / 2.0 * I;
    Q.bottomRightCorner<3, 3>() = q * dt * I;

    state.mean = F * state.mean;
    state.covariance = F * state.covariance * F.transpose() + Q;
    state.timestamp = std::max(state.timestamp, frame.timestamp);

    if (!frame.hasPose) {
        return prediction;
    }

    // Into the camera frame.
    const Eigen::Matrix3d Rcw = Rotation(frame.Tcw);
    const Eigen::Matrix3d positionCovariance = state.covariance.topLeftCorner<3, 3>();

    prediction.available = true;
    prediction.centre = Rcw * state.position() + Translation(frame.Tcw);
    prediction.covariance = Rcw * positionCovariance * Rcw.transpose();

    estimateVisibility(prediction, state, frame);
    return prediction;
}

void GaussianStateModel::estimateVisibility(ObjectPrediction& prediction,
                                            const ObjectState& state,
                                            const ObjectFrameObservation& frame) const {
    const ObjectCamera& camera = frame.camera;
    const double z = prediction.centre.z();

    if (!camera.isValid() || z < MinimumDepth) {
        prediction.visibility = camera.isValid() ? ObjectVisibility::OutOfView
                                                 : ObjectVisibility::Unknown;
        return;
    }

    // Projected box in tracked-image pixels: the centre's projection plus
    // boxSigmas standard deviations of the extent along x and y.
    const Eigen::Matrix3d Rcw = Rotation(frame.Tcw);
    const Eigen::Matrix3d extent = Rcw * state.extent * Rcw.transpose();

    const double u = camera.fx * prediction.centre.x() / z + camera.cx;
    const double v = camera.fy * prediction.centre.y() / z + camera.cy;
    const double halfWidth = options_.boxSigmas * camera.fx * std::sqrt(extent(0, 0)) / z;
    const double halfHeight = options_.boxSigmas * camera.fy * std::sqrt(extent(1, 1)) / z;

    const cv::Rect2f trackedBox(static_cast<float>(u - halfWidth),
                                static_cast<float>(v - halfHeight),
                                static_cast<float>(2.0 * halfWidth),
                                static_cast<float>(2.0 * halfHeight));
    const cv::Rect2f image(0.0f, 0.0f, static_cast<float>(camera.imageSize.width),
                           static_cast<float>(camera.imageSize.height));

    const float boxArea = Area(trackedBox);
    prediction.inView = boxArea > 0.0f ? Area(trackedBox & image) / boxArea : 0.0f;

    const cv::Point2f scale = InputScale(frame);
    prediction.box = cv::Rect2f(trackedBox.x * scale.x, trackedBox.y * scale.y,
                                trackedBox.width * scale.x, trackedBox.height * scale.y);

    // Something is in front of the object when its depth is clearly nearer
    // than the object's front, allowing for the object's thickness and the
    // uncertainty of its position.
    const double depthSpread = std::sqrt(extent(2, 2) + prediction.covariance(2, 2));
    const double frontDepth = z - options_.boxSigmas * depthSpread - options_.occlusionMargin;
    prediction.occluded = occludedFraction(trackedBox & image, frontDepth, frame);

    prediction.detectionProbability = static_cast<float>(
        options_.detectionProbability * (1.0 - prediction.occluded) * prediction.inView);

    if (prediction.inView < OutOfViewBelow) {
        prediction.visibility = ObjectVisibility::OutOfView;
    } else if (prediction.occluded > OccludedAbove) {
        prediction.visibility = ObjectVisibility::Occluded;
    } else if (prediction.occluded > PartialOccluded || prediction.inView < PartialInView) {
        prediction.visibility = ObjectVisibility::Partial;
    } else {
        prediction.visibility = ObjectVisibility::Visible;
    }
}

// Fraction of valid depth samples nearer than frontDepth, on a grid over the
// central half of the visible box. 0 without a depth image or without any
// valid sample.
float GaussianStateModel::occludedFraction(const cv::Rect2f& trackedBox, double frontDepth,
                                           const ObjectFrameObservation& frame) const {
    const cv::Mat& depth = frame.depth;
    const bool haveDepth = !depth.empty() && depth.type() == CV_32FC1 &&
                           depth.size() == frame.camera.imageSize;
    if (!haveDepth || Area(trackedBox) <= 0.0f || options_.occlusionGrid < 1) {
        return 0.0f;
    }

    // Central half of the box, where the object should cover the pixels.
    const float left = trackedBox.x + 0.25f * trackedBox.width;
    const float top = trackedBox.y + 0.25f * trackedBox.height;
    const float stepX = 0.5f * trackedBox.width / options_.occlusionGrid;
    const float stepY = 0.5f * trackedBox.height / options_.occlusionGrid;

    int valid = 0;
    int nearer = 0;
    for (int row = 0; row < options_.occlusionGrid; ++row) {
        for (int column = 0; column < options_.occlusionGrid; ++column) {
            const int x = static_cast<int>(left + (column + 0.5f) * stepX);
            const int y = static_cast<int>(top + (row + 0.5f) * stepY);
            if (x < 0 || y < 0 || x >= depth.cols || y >= depth.rows) {
                continue;
            }

            const float d = depth.at<float>(y, x);
            if (!std::isfinite(d) || d <= 0.0f) {
                continue;
            }

            valid += 1;
            if (d < frontDepth) {
                nearer += 1;
            }
        }
    }

    return valid > 0 ? static_cast<float>(nearer) / valid : 0.0f;
}

ObjectInnovation GaussianStateModel::update(ObjectState& state,
                                            const ObjectPrediction& prediction,
                                            const ObjectFrameObservation& frame,
                                            const ObjectMeasurement& measurement) const {
    const ObjectInnovation innovation = ComputeInnovation(prediction, measurement);

    // H = [Rcw 0]: the measurement sees the position only.
    const Eigen::Matrix3d Rcw = Rotation(frame.Tcw);
    Eigen::Matrix<double, 3, 6> H = Eigen::Matrix<double, 3, 6>::Zero();
    H.leftCols<3>() = Rcw;

    const Eigen::Matrix<double, 6, 3> PHt = state.covariance * H.transpose();
    const Eigen::Matrix<double, 6, 3> K =
        innovation.covariance.ldlt().solve(PHt.transpose()).transpose();

    state.mean += K * innovation.residual;

    // Joseph form keeps the covariance symmetric and positive definite.
    const Matrix6d A = Matrix6d::Identity() - K * H;
    state.covariance = A * state.covariance * A.transpose() +
                       K * measurement.noise * K.transpose();

    // A truncated view sees only part of the object, so its spread is not
    // used for the extent.
    if (!measurement.truncated()) {
        const Eigen::Matrix3d Rwc = Rcw.transpose();
        const Eigen::Matrix3d observed = Rwc * measurement.extent * Rwc.transpose();
        const double alpha = options_.extentSmoothing;
        state.extent = (1.0 - alpha) * state.extent + alpha * observed;
    }

    return innovation;
}

double PositionSigma(const ObjectState& state) {
    const Eigen::Matrix3d position = state.covariance.topLeftCorner<3, 3>();
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(position,
                                                                Eigen::EigenvaluesOnly);
    return std::sqrt(std::max(0.0, solver.eigenvalues().maxCoeff()));
}

double VelocityChiSquare(const ObjectState& state) {
    const Eigen::Matrix3d velocity = state.covariance.bottomRightCorner<3, 3>();
    const Eigen::Vector3d mean = state.velocity();
    return mean.dot(velocity.ldlt().solve(mean));
}

Eigen::Vector3d ExtentAxes(const ObjectState& state) {
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(state.extent,
                                                                Eigen::EigenvaluesOnly);
    // Eigenvalues come in increasing order.
    const Eigen::Vector3d values = solver.eigenvalues().cwiseMax(0.0);
    return Eigen::Vector3d(std::sqrt(values(2)), std::sqrt(values(1)), std::sqrt(values(0)));
}

}  // namespace project_object
