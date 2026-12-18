#include "project/object/DepthMeasurement.h"

#include <Eigen/Eigenvalues>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

using project_filtering::InstanceSegmentation;
using project_object::DepthMeasurementOptions;
using project_object::DepthMeasurementSource;
using project_object::MeasureInstanceDepth;
using project_object::ObjectFrameObservation;
using project_object::ObjectMeasurement;
using project_object::ObjectMeasurementList;

namespace {

constexpr int Person = 0;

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

// Scene in tracked-image pixels: 160x120, f = 100, principal point at the
// centre. Background at 5 m; a person at 2 m covering columns 60-89 and
// rows 20-99. The person's mask (input-image pixels, scaled by inputScale)
// is wider than the person by 10 tracked pixels on the right, as a mask
// bleeding into the background would be.
struct Scene {
    int inputScale = 1;
    float personDepth = 2.0f;
    float backgroundDepth = 5.0f;
    cv::Rect person = cv::Rect(60, 20, 30, 80);
    int bleed = 10;
    float score = 0.9f;
};

ObjectFrameObservation MakeFrame(const Scene& scene) {
    const cv::Size tracked(160, 120);
    const cv::Size input(tracked.width * scene.inputScale, tracked.height * scene.inputScale);

    ObjectFrameObservation frame;
    frame.frame = 1;
    frame.hasPose = true;
    frame.camera.fx = 100.0f;
    frame.camera.fy = 100.0f;
    frame.camera.cx = 80.0f;
    frame.camera.cy = 60.0f;
    frame.camera.distortion = cv::Mat::zeros(4, 1, CV_32F);
    frame.camera.imageSize = tracked;

    frame.depth = cv::Mat(tracked, CV_32FC1, cv::Scalar(scene.backgroundDepth));
    frame.depth(scene.person).setTo(scene.personDepth);

    const int s = scene.inputScale;
    const cv::Rect maskBox(scene.person.x * s, scene.person.y * s,
                           (scene.person.width + scene.bleed) * s, scene.person.height * s);
    frame.segmentation = InstanceSegmentation(input);
    const cv::Mat full(maskBox.size(), CV_8UC1, cv::Scalar(255));
    frame.segmentation.setNextInstanceLabel(maskBox, full, Person, scene.score);
    return frame;
}

// Expected centre of the person: the back-projected centre of its pixel
// block at its depth, shifted by halfThickness along the viewing ray.
Eigen::Vector3d ExpectedCentre(const Scene& scene, double halfThickness) {
    const double u = scene.person.x + (scene.person.width - 1) / 2.0;
    const double v = scene.person.y + (scene.person.height - 1) / 2.0;
    const double z = scene.personDepth;
    const Eigen::Vector3d surface((u - 80.0) / 100.0 * z, (v - 60.0) / 100.0 * z, z);
    return surface + halfThickness * surface.normalized();
}

void TestRejectsBleedIntoBackground() {
    const Scene scene;
    const DepthMeasurementOptions options;
    const ObjectMeasurement measurement = MeasureInstanceDepth(MakeFrame(scene), 1, options);

    Require(measurement.valid, "Person is measured");
    Require(!measurement.truncated(), "Person away from the border is not truncated");
    Require(measurement.inliers < measurement.validDepth, "Background depths are rejected");

    const Eigen::Vector3d expected = ExpectedCentre(scene, options.halfThickness);
    for (int i = 0; i < 3; ++i) {
        // Erosion and grid sampling can shift the centre by about a pixel.
        RequireNear(measurement.centre(i), expected(i), 0.04, "Centre coordinate " +
                    std::to_string(i));
    }

    // The spread across the person (30 px at 2 m = 0.6 m wide) and the
    // thickness prior along the ray.
    RequireNear(std::sqrt(measurement.extent(0, 0)), 0.6 / std::sqrt(12.0), 0.03,
                "Horizontal extent");
    Require(measurement.extent(2, 2) > 0.0, "Extent along the ray includes the thickness prior");

    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> noise(measurement.noise);
    Require(noise.eigenvalues().minCoeff() > 0.0, "Noise is positive definite");
}

void TestNoOffsetWithoutThickness() {
    const Scene scene;
    DepthMeasurementOptions options;
    options.halfThickness = 0.0f;

    const ObjectMeasurement measurement = MeasureInstanceDepth(MakeFrame(scene), 1, options);
    RequireNear(measurement.centre.z(), scene.personDepth, 0.01,
                "Without thickness the centre is on the surface");
}

void TestInputLargerThanTrackedImage() {
    Scene scene;
    scene.inputScale = 2;
    const DepthMeasurementOptions options;

    const ObjectMeasurement measurement = MeasureInstanceDepth(MakeFrame(scene), 1, options);
    Require(measurement.valid, "Measured through the input-to-tracked scale");

    const Eigen::Vector3d expected = ExpectedCentre(scene, options.halfThickness);
    RequireNear(measurement.centre.x(), expected.x(), 0.04, "Scaled centre x");
    RequireNear(measurement.centre.z(), expected.z(), 0.03, "Scaled centre z");
}

void TestDistortionIsApplied() {
    const Scene scene;
    const DepthMeasurementOptions options;

    ObjectFrameObservation frame = MakeFrame(scene);
    const ObjectMeasurement plain = MeasureInstanceDepth(frame, 1, options);

    frame.camera.distortion = (cv::Mat_<float>(4, 1) << -0.3f, 0.1f, 0.0f, 0.0f);
    const ObjectMeasurement distorted = MeasureInstanceDepth(frame, 1, options);

    Require(distorted.valid, "Measured with distortion");
    Require(std::abs(distorted.centre.x() - plain.centre.x()) > 1e-3,
            "Undistortion moves an off-centre object");
    RequireNear(distorted.centre.z(), plain.centre.z(), 1e-3, "Depth is unchanged");
}

void TestTruncatedAtBorder() {
    Scene scene;
    scene.person = cv::Rect(0, 20, 30, 80);
    const ObjectMeasurement measurement =
        MeasureInstanceDepth(MakeFrame(scene), 1, DepthMeasurementOptions());

    Require(measurement.valid, "Truncated person is still measured");
    Require(measurement.truncatedHorizontally, "Box at the left border is cut off");
    Require(!measurement.truncatedVertically, "Top and bottom are not cut off");
}

// A nearer object right of the person hides its right side: the person is
// cut off horizontally, and its centre is less certain along x.
void TestCutOffByNearerObject() {
    const Scene scene;
    DepthMeasurementOptions options;
    const ObjectMeasurement clear = MeasureInstanceDepth(MakeFrame(scene), 1, options);

    Scene occludedScene;
    occludedScene.bleed = 0;
    ObjectFrameObservation frame = MakeFrame(occludedScene);
    frame.depth(cv::Rect(90, 0, 40, 120)).setTo(1.0f);
    const ObjectMeasurement occluded = MeasureInstanceDepth(frame, 1, options);

    Require(!clear.truncated(), "The free-standing person is not cut off");
    Require(occluded.truncatedHorizontally, "Nearer depth beside the mask cuts it off");
    Require(!occluded.truncatedVertically, "Only horizontally");
    RequireNear(occluded.noise(0, 0) - clear.noise(0, 0),
                options.truncationNoise * options.truncationNoise, 0.01,
                "Noise along x grows by the truncation term");
}

void TestInvalidWithoutUsableDepth() {
    const Scene scene;
    const DepthMeasurementOptions options;

    ObjectFrameObservation noDepth = MakeFrame(scene);
    noDepth.depth = cv::Mat();
    Require(!MeasureInstanceDepth(noDepth, 1, options).valid, "No depth image");

    ObjectFrameObservation holes = MakeFrame(scene);
    holes.depth.setTo(0.0f);
    const ObjectMeasurement missing = MeasureInstanceDepth(holes, 1, options);
    Require(!missing.valid && missing.validDepth == 0, "Depth missing everywhere");

    ObjectFrameObservation noCamera = MakeFrame(scene);
    noCamera.camera.fx = 0.0f;
    Require(!MeasureInstanceDepth(noCamera, 1, options).valid, "No calibration");
}

void TestSourceMeasuresEveryInstance() {
    const Scene scene;
    const DepthMeasurementSource source;
    const ObjectMeasurementList measurements = source.measure(MakeFrame(scene));

    Require(measurements.size() == 2, "One entry per instance label");
    Require(!measurements[0].valid, "Background has no measurement");
    Require(measurements[1].valid, "Person is measured");
}

}  // namespace

int main() {
    try {
        TestRejectsBleedIntoBackground();
        TestNoOffsetWithoutThickness();
        TestInputLargerThanTrackedImage();
        TestDistortionIsApplied();
        TestTruncatedAtBorder();
        TestCutOffByNearerObject();
        TestInvalidWithoutUsableDepth();
        TestSourceMeasuresEveryInstance();
    } catch (const std::exception& error) {
        std::cerr << "test_depth_measurement failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "test_depth_measurement passed\n";
    return 0;
}
