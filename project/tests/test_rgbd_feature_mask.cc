#include "Frame.h"
#include "ORBextractor.h"
#include "CameraModels/Pinhole.h"

#include <iostream>
#include <stdexcept>

namespace {

void Require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

}  // namespace

int main() {
    using namespace ORB_SLAM3;
    cv::Mat image(240, 320, CV_8UC1);
    cv::RNG random(42);
    random.fill(image, cv::RNG::UNIFORM, 0, 256);
    cv::Mat depth(image.size(), CV_32F);
    for (int y = 0; y < depth.rows; ++y) {
        for (int x = 0; x < depth.cols; ++x) {
            depth.at<float>(y, x) = 1.0f + 0.01f * x + 0.001f * y;
        }
    }
    Pinhole camera(std::vector<float>{200, 210, 160, 120});
    cv::Mat calibration = camera.toK();
    cv::Mat distortion = cv::Mat::zeros(4, 1, CV_32F);
    ORBextractor extractor(200, 1.2, 4, 20, 7);
    Frame baseline(image, depth, 1.0, &extractor, nullptr, calibration, distortion, 10, 40, &camera);
    Require(baseline.N > 20, "Fixture did not extract features");
    cv::Mat mask(image.size(), CV_8UC1, cv::Scalar(0));
    mask.colRange(0, 160).setTo(255);
    project_filtering::FeatureFilterStats stats;
    Frame filtered(image, depth, 2.0, &extractor, nullptr, calibration, distortion,
                   10, 40, &camera, nullptr, IMU::Calib(), mask, true, &stats);
    Require(stats.excluded > 0 && stats.retained > 0, "Fixture needs retained and excluded keys");
    Require(filtered.N == stats.retained, "Filtered RGB-D feature count mismatch");
    int row = 0;
    for (const auto& decision : stats.decisions) {
        if (!decision.eligible) {
            continue;
        }
        Require(filtered.mvKeys[row].pt == baseline.mvKeys[decision.candidate].pt, "Keypoint correspondence changed");
        Require(filtered.mvDepth[row] == baseline.mvDepth[decision.candidate], "Wrong depth assigned after filtering");
        Require(filtered.mvuRight[row] == baseline.mvuRight[decision.candidate], "Wrong virtual stereo coordinate");
        Require(cv::norm(filtered.mDescriptors.row(row), baseline.mDescriptors.row(decision.candidate),
                         cv::NORM_INF) == 0, "Descriptor correspondence changed");
        ++row;
    }
    mask.setTo(255);
    Frame::mbInitialComputations = true;
    Frame empty(image, depth, 3.0, &extractor, nullptr, calibration, distortion,
                10, 40, &camera, nullptr, IMU::Calib(), mask, true, &stats);
    Require(empty.N == 0 && empty.mvDepth.empty() && empty.mvpMapPoints.empty(), "Fully excluded frame is inconsistent");
    Require(!Frame::mbInitialComputations, "Fully excluded first frame skipped calibration bookkeeping");
    Require(!empty.imuIsPreintegrated() && empty.Nleft == -1, "Empty RGB-D bookkeeping is incomplete");
    empty.setIntegrated();
    Require(empty.imuIsPreintegrated(), "Empty RGB-D frame cannot update IMU bookkeeping");
    std::cout << "RGB-D mask, descriptor, depth and empty-frame regressions passed\n";
}
