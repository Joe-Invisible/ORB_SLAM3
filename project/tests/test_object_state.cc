#include "project/object/GaussianMatcher.h"
#include "project/object/ObjectState.h"

#include <Eigen/Geometry>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using project_object::ChiSquare3Survival;
using project_object::ForbiddenCost;
using project_object::GaussianStateModel;
using project_object::GaussianStateOptions;
using project_object::ObjectFrameObservation;
using project_object::ObjectInnovation;
using project_object::ObjectMeasurement;
using project_object::ObjectPrediction;
using project_object::ObjectState;
using project_object::ObjectVisibility;
using project_object::SolveAssignment;

namespace {

void Require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void RequireNear(double actual, double expected, double tolerance, const std::string& message) {
    if (std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(message + ": expected " + std::to_string(expected) +
                                 " +- " + std::to_string(tolerance) + ", got " +
                                 std::to_string(actual));
    }
}

// A frame at time t with pose Tcw, a 160x120 pinhole camera (f = 100) and,
// when depthValue > 0, a constant depth image.
ObjectFrameObservation MakeFrame(unsigned long id, double t, const Sophus::SE3f& Tcw,
                                 float depthValue = 0.0f) {
    ObjectFrameObservation frame;
    frame.frame = id;
    frame.timestamp = t;
    frame.hasPose = true;
    frame.Tcw = Tcw;
    frame.camera.fx = 100.0f;
    frame.camera.fy = 100.0f;
    frame.camera.cx = 80.0f;
    frame.camera.cy = 60.0f;
    frame.camera.imageSize = cv::Size(160, 120);
    frame.segmentation = project_filtering::InstanceSegmentation(cv::Size(160, 120));
    if (depthValue > 0.0f) {
        frame.depth = cv::Mat(frame.camera.imageSize, CV_32FC1, cv::Scalar(depthValue));
    }
    return frame;
}

// A measurement at centre with isotropic noise sigma and a person-like
// extent (0.5 m wide, 1.7 m tall, 0.3 m thick).
ObjectMeasurement Measure(const Eigen::Vector3d& centre, double sigma) {
    ObjectMeasurement measurement;
    measurement.valid = true;
    measurement.centre = centre;
    measurement.noise = sigma * sigma * Eigen::Matrix3d::Identity();
    measurement.extent = Eigen::Vector3d(0.5 * 0.5 / 12.0, 1.7 * 1.7 / 12.0,
                                         0.3 * 0.3 / 12.0).asDiagonal();
    return measurement;
}

Sophus::SE3f MovingCamera(int k) {
    const Eigen::Matrix3f rotation =
        (Eigen::AngleAxisf(0.5f, Eigen::Vector3f::UnitY()) *
         Eigen::AngleAxisf(0.1f, Eigen::Vector3f::UnitX())).toRotationMatrix();
    const Eigen::Vector3f translation(0.3f + 0.01f * k, -0.2f, 0.5f - 0.005f * k);
    return Sophus::SE3f(rotation, translation);
}

void TestPredictionGrowsWithTime() {
    GaussianStateOptions options;
    options.accelerationNoise = 1.0;
    options.initialVelocitySigma = 1.0;
    const GaussianStateModel model(options);

    ObjectState state;
    model.initialise(state, MakeFrame(1, 0.0, Sophus::SE3f()),
                     Measure(Eigen::Vector3d(0.0, 0.0, 2.0), 0.1));

    const ObjectPrediction prediction = model.predict(state, MakeFrame(2, 0.5, Sophus::SE3f()));
    Require(prediction.available, "Prediction is available");

    // 0.1^2 + (1.0 * 0.5)^2 + 1.0 * 0.5^3 / 3
    RequireNear(prediction.covariance(0, 0), 0.01 + 0.25 + 0.125 / 3.0, 1e-9,
                "Position variance after 0.5 s");
    RequireNear(state.timestamp, 0.5, 1e-12, "State moved to the frame time");
}

struct TrajectoryResult {
    ObjectState state;
    double meanNis = 0.0;
};

// Follows an object moving at constant velocity, seen from a moving camera
// at irregular frame intervals. errorAmplitude scales a deterministic
// measurement error of a few centimetres; the measurement noise given to the
// filter stays 0.03 m.
TrajectoryResult FollowTrajectory(const Eigen::Vector3d& start, const Eigen::Vector3d& velocity,
                                  double errorAmplitude) {
    const GaussianStateModel model;
    const double steps[] = {0.033, 0.066, 0.033, 0.1};

    TrajectoryResult result;
    ObjectState& state = result.state;
    double t = 0.0;
    double nisSum = 0.0;
    int updates = 0;

    for (int k = 0; k < 60; ++k) {
        const ObjectFrameObservation frame = MakeFrame(k + 1, t, MovingCamera(k));
        const Eigen::Vector3d world = start + velocity * t;
        const Eigen::Vector3d camera = frame.Tcw.cast<double>() * world;

        const Eigen::Vector3d error = errorAmplitude * Eigen::Vector3d(std::sin(1.3 * k),
                                                                       std::cos(0.7 * k),
                                                                       std::sin(0.9 * k + 1.0));
        const ObjectMeasurement measurement = Measure(camera + error, 0.03);

        if (k == 0) {
            model.initialise(state, frame, measurement);
        } else {
            const ObjectPrediction prediction = model.predict(state, frame);
            Require(prediction.available, "Prediction available at frame " + std::to_string(k));
            const ObjectInnovation innovation = model.update(state, prediction, frame, measurement);
            if (k >= 10) {
                nisSum += innovation.nis;
                updates += 1;
            }
        }
        t += steps[k % 4];
    }

    result.meanNis = nisSum / updates;
    return result;
}

void TestTracksConstantVelocityWithIrregularFrames() {
    const Eigen::Vector3d start(0.5, 0.2, 3.0);
    const Eigen::Vector3d velocity(1.0, 0.0, -0.2);

    // Exact measurements: the moving camera and the irregular intervals
    // must not bias the world-frame estimate.
    const TrajectoryResult exact = FollowTrajectory(start, velocity, 0.0);
    const Eigen::Vector3d finalPosition = start + velocity * exact.state.timestamp;
    Require((exact.state.velocity() - velocity).norm() < 1e-3, "Exact velocity");
    Require((exact.state.position() - finalPosition).norm() < 1e-3, "Exact position");

    // Measurement errors of 2 cm: the estimate stays within two standard
    // deviations, and the NIS stays near its expected value of 3.
    const TrajectoryResult noisy = FollowTrajectory(start, velocity, 0.02);
    const Eigen::Matrix3d velocityCovariance = noisy.state.covariance.bottomRightCorner<3, 3>();
    for (int i = 0; i < 3; ++i) {
        const double sigma = std::sqrt(velocityCovariance(i, i));
        RequireNear(noisy.state.velocity()(i), velocity(i), 2.0 * sigma,
                    "Velocity " + std::to_string(i) + " within two sigma");
    }
    Require(noisy.meanNis < 9.0, "Mean NIS stays moderate");
}

void TestOtherMapIsNotPredicted() {
    const GaussianStateModel model;
    ObjectState state;
    model.initialise(state, MakeFrame(1, 0.0, Sophus::SE3f()),
                     Measure(Eigen::Vector3d(0.0, 0.0, 2.0), 0.1));

    ObjectFrameObservation otherMap = MakeFrame(2, 1.0, Sophus::SE3f());
    otherMap.map = 7;
    const ObjectPrediction prediction = model.predict(state, otherMap);

    Require(!prediction.available, "A state of another map cannot be predicted");
    Require(prediction.detectionProbability == 0.0f, "No detection expected");
    RequireNear(state.timestamp, 0.0, 1e-12, "State is left unchanged");
}

void TestFrameWithoutPoseOnlyMovesTime() {
    const GaussianStateModel model;
    ObjectState state;
    model.initialise(state, MakeFrame(1, 0.0, Sophus::SE3f()),
                     Measure(Eigen::Vector3d(0.0, 0.0, 2.0), 0.1));

    ObjectFrameObservation lost = MakeFrame(2, 0.2, Sophus::SE3f());
    lost.hasPose = false;
    const ObjectPrediction prediction = model.predict(state, lost);

    Require(!prediction.available, "No prediction without a pose");
    RequireNear(state.timestamp, 0.2, 1e-12, "State still moves to the frame time");
}

ObjectPrediction PredictAt(const Eigen::Vector3d& centre, float depthValue) {
    const GaussianStateModel model;
    ObjectState state;
    model.initialise(state, MakeFrame(1, 0.0, Sophus::SE3f()), Measure(centre, 0.05));
    return model.predict(state, MakeFrame(2, 0.0, Sophus::SE3f(), depthValue));
}

void TestVisibility() {
    const GaussianStateOptions defaults;

    const ObjectPrediction visible = PredictAt(Eigen::Vector3d(0.0, 0.0, 2.0), 5.0f);
    Require(visible.visibility == ObjectVisibility::Visible, "Object in front of a far wall");
    RequireNear(visible.detectionProbability, defaults.detectionProbability, 1e-6,
                "Full detection probability");

    // A person-sized box at 2 m is about 29 x 98 px (2 sigma each side),
    // inside the 160 x 120 image.
    RequireNear(visible.inView, 1.0, 1e-6, "Box is inside the image");

    const ObjectPrediction occluded = PredictAt(Eigen::Vector3d(0.0, 0.0, 3.0), 1.0f);
    Require(occluded.visibility == ObjectVisibility::Occluded, "Wall in front of the object");
    RequireNear(occluded.detectionProbability, 0.0, 1e-6, "No detection while occluded");

    const ObjectPrediction behind = PredictAt(Eigen::Vector3d(0.0, 0.0, -2.0), 5.0f);
    Require(behind.visibility == ObjectVisibility::OutOfView, "Object behind the camera");
    Require(behind.detectionProbability == 0.0f, "No detection behind the camera");

    const ObjectPrediction aside = PredictAt(Eigen::Vector3d(10.0, 0.0, 2.0), 5.0f);
    Require(aside.visibility == ObjectVisibility::OutOfView, "Object beside the image");

    const ObjectPrediction noDepth = PredictAt(Eigen::Vector3d(0.0, 0.0, 2.0), 0.0f);
    RequireNear(noDepth.occluded, 0.0, 1e-6, "No occlusion estimate without depth");
}

void TestAssignment() {
    // Greedy would take (0,0) and then (1,1), total 11; the optimum is 3.
    std::vector<int> result = SolveAssignment({{1.0, 2.0}, {1.0, 10.0}});
    Require(result == std::vector<int>({1, 0}), "Minimum total cost");

    // Forbidden pairs are never assigned.
    result = SolveAssignment({{ForbiddenCost, 1.0}, {ForbiddenCost, 2.0}});
    Require(result == std::vector<int>({1, -1}), "Only the allowed column, cheapest row");

    // More allowed pairs win over a smaller total: two pairs costing 101
    // rather than the single pair (1, 0) costing 0.1.
    result = SolveAssignment({{1.0, ForbiddenCost}, {0.1, 100.0}});
    Require(result == std::vector<int>({0, 1}), "Most allowed pairs first");

    // More rows than columns.
    result = SolveAssignment({{0.1, 5.0}, {ForbiddenCost, 0.1}, {0.2, ForbiddenCost}});
    Require(result == std::vector<int>({0, 1, -1}), "Cheapest of the two-pair options");

    // Rectangular, more columns than rows.
    result = SolveAssignment({{3.0, 1.0, 2.0}});
    Require(result == std::vector<int>({1}), "Single row takes its cheapest column");

    Require(SolveAssignment({}).empty(), "No rows");
    Require(SolveAssignment({{}, {}}) == std::vector<int>({-1, -1}), "No columns");
}

void TestChiSquareSurvival() {
    RequireNear(ChiSquare3Survival(0.0), 1.0, 1e-12, "P(chi2 >= 0)");
    RequireNear(ChiSquare3Survival(7.815), 0.05, 1e-3, "95% quantile");
    RequireNear(ChiSquare3Survival(11.34), 0.01, 1e-3, "99% quantile");
}

}  // namespace

int main() {
    try {
        TestPredictionGrowsWithTime();
        TestTracksConstantVelocityWithIrregularFrames();
        TestOtherMapIsNotPredicted();
        TestFrameWithoutPoseOnlyMovesTime();
        TestVisibility();
        TestAssignment();
        TestChiSquareSurvival();
    } catch (const std::exception& error) {
        std::cerr << "test_object_state failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "test_object_state passed\n";
    return 0;
}
