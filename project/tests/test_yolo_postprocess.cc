#include "project/filtering/YoloPostprocess.h"
#include "project/filtering/FilterConfig.h"

#include <opencv2/imgproc.hpp>

#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

void Require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void Rejects(const std::function<void()>& operation) {
    bool rejected = false;
    try {
        operation();
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    Require(rejected, "Invalid tensor/options were accepted");
}

}  // namespace

int main() {
    using namespace project_filtering;
    YoloFilterOptions options;
    options.dilationPixels = 0;
    cv::Mat image(4, 8, CV_8UC3, cv::Scalar(10, 20, 30));
    cv::Mat padded = detail::LetterboxBgr(image, cv::Size(8, 8));
    Require(padded.at<cv::Vec3b>(0, 0) == cv::Vec3b(114, 114, 114), "Incorrect letterbox padding");
    Require(padded.at<cv::Vec3b>(2, 0) == cv::Vec3b(10, 20, 30), "Letterbox changed source colors");

    // Two classes and one mask coefficient: [cx,cy,w,h,c0,c1,coefficient].
    cv::Mat predictions = cv::Mat::zeros(7, 2, CV_32F);
    for (int anchor = 0; anchor < 2; ++anchor) {
        predictions.at<float>(0, anchor) = 4;
        predictions.at<float>(1, anchor) = 4;
        predictions.at<float>(2, anchor) = 8;
        predictions.at<float>(3, anchor) = 4;
        predictions.at<float>(6, anchor) = 1;
    }
    cv::Mat prototypes(1, 16, CV_32F, cv::Scalar(1));
    // Negative padding must disappear before interpolation/thresholding.
    prototypes.colRange(0, 4).setTo(-10);
    prototypes.colRange(12, 16).setTo(-10);
    auto decode = [&]() {
        return detail::DecodeYoloMask(predictions, prototypes, cv::Size(4, 4),
                                       cv::Size(8, 8), image.size(), options);
    };
    Require(cv::countNonZero(decode()) == 0, "No detections must produce an explicit zero mask");
    predictions.at<float>(4, 0) = 0.9;
    Require(cv::countNonZero(decode()) == 32, "Padding removal or box scaling failed");

    // Same-class NMS must suppress the lower-score positive mask.
    predictions.at<float>(6, 0) = -1;
    predictions.at<float>(4, 1) = 0.8;
    Require(cv::countNonZero(decode()) == 0, "NMS failed to suppress overlapping same-class detection");
    predictions.at<float>(4, 1) = 0;
    predictions.at<float>(5, 1) = 0.8;
    Require(cv::countNonZero(decode()) == 0, "Unrequested class was included");
    options.classes = {0, 1};
    Require(cv::countNonZero(decode()) == 32, "NMS incorrectly suppressed a different class");
    options.maxDetections = 1;
    Require(cv::countNonZero(decode()) == 0, "Detection limit was ignored");

    options.maxDetections = 300;
    options.classes = {0};
    predictions.at<float>(6, 0) = 1;
    predictions.at<float>(2, 0) = 4;
    predictions.at<float>(3, 0) = 2;
    Require(cv::countNonZero(decode()) == 8, "Original-image box cropping failed");
    options.dilationPixels = 1;
    Require(cv::countNonZero(decode()) == 24, "Dilation must use original-image pixels");

    options.classes = {2};
    Rejects(decode);
    options.classes = {0};
    options.confidence = std::numeric_limits<float>::quiet_NaN();
    Rejects(decode);
    options.confidence = 0.2;
    prototypes.at<float>(0, 5) = std::numeric_limits<float>::quiet_NaN();
    Rejects(decode);
    Rejects([&]() { detail::LetterboxBgr(cv::Mat::zeros(4, 8, CV_8UC1), cv::Size(8, 8)); });

    FilterConfig config;
    Require(!config.enabled() && !config.create(), "Baseline must not initialize inference");
    config.maskCache = "cache";
    config.model = "model.onnx";
    Rejects([&]() { config.validate(); });
    config.model.clear();
    config.hasInferenceOptions = true;
    Rejects([&]() { config.validate(); });
    config.hasInferenceOptions = false;
    config.maskCache.clear();
    config.observeOnly = true;
    Rejects([&]() { config.validate(); });
    std::cout << "YOLO geometry, class filtering, NMS, empty masks and validation tests passed\n";
}
