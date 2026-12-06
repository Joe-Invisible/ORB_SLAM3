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

int CountLabel(const project_filtering::InstanceSegmentation& segmentation, int label) {
    return cv::countNonZero(segmentation.labels == label);
}

// Instance labels share the decode path with the exclusion mask.
//
// Geometry: a 4x8 original image letterboxed into 8x8 (gain 1, 2 rows of
// padding above and below). The single prototype is positive everywhere in
// the content region, so each mask is exactly its detection box, and box x
// coordinates map 1:1 to original-image columns. Every box spans the full
// image height (cy=4, h=4 in input pixels -> original rows 0..3).
void TestInstanceLabels() {
    using namespace project_filtering;

    const cv::Size imageSize(8, 4);
    YoloFilterOptions options;
    options.dilationPixels = 0;
    options.classes = {0, 1};

    // Rows: [cx, cy, w, h, score class 0, score class 1, mask coefficient].
    cv::Mat predictions = cv::Mat::zeros(7, 2, CV_32F);
    cv::Mat prototypes(1, 16, CV_32F, cv::Scalar(1));
    prototypes.colRange(0, 4).setTo(-10);
    prototypes.colRange(12, 16).setTo(-10);

    // Columns [left, right) of a full-height box.
    auto setAnchor = [&](int anchor, int left, int right, int classId, float score) {
        predictions.col(anchor).setTo(0);
        predictions.at<float>(0, anchor) = (left + right) / 2.0f;
        predictions.at<float>(1, anchor) = 4;
        predictions.at<float>(2, anchor) = static_cast<float>(right - left);
        predictions.at<float>(3, anchor) = 4;
        predictions.at<float>(4 + classId, anchor) = score;
        predictions.at<float>(6, anchor) = 1;
    };
    auto decode = [&]() {
        return detail::DecodeYoloMask(predictions, prototypes, cv::Size(4, 4),
                                      cv::Size(8, 8), imageSize, options);
    };

    // No detections: segmentation ran, so labels exist but hold only background.
    {
        const FilterResult result = decode();
        const InstanceSegmentation& segmentation = result.instances;
        Require(segmentation.available(), "Segmentation without detections must still provide labels");
        Require(segmentation.labels.size() == imageSize, "Labels must use original-image size");
        Require(segmentation.labels.type() == CV_32SC1, "Labels must be CV_32SC1");
        Require(cv::countNonZero(segmentation.labels) == 0, "Empty segmentation must be all background");
        Require(segmentation.count() == 0, "Empty segmentation must have no instances");
        Require(segmentation.instances.size() == 1 && !segmentation.instances[0].isValid(),
                "instances[0] must be the background placeholder");
    }

    // One detection: its mask pixels carry label 1, which indexes instances[1].
    setAnchor(0, 0, 8, 0, 0.9f);
    {
        const FilterResult result = decode();
        const InstanceSegmentation& segmentation = result.instances;
        Require(segmentation.count() == 1, "One detection must give one instance");
        Require(CountLabel(segmentation, 1) == 32, "Instance label must cover its mask");
        const Instance& instance = segmentation.instances[1];
        Require(instance.isValid() && instance.classId == 0, "Instance class was not recorded");
        Require(instance.score == 0.9f, "Instance score was not recorded");
        Require(instance.box == cv::Rect(0, 0, 8, 4), "Instance box must be in original-image pixels");
    }

    // Dilation widens the exclusion mask only.
    setAnchor(0, 2, 6, 0, 0.9f);
    options.dilationPixels = 1;
    {
        const FilterResult result = decode();
        Require(cv::countNonZero(result.exclusionMask) == 24, "Exclusion mask must be dilated");
        Require(CountLabel(result.instances, 1) == 16, "Instance labels must not be dilated");
        Require(cv::countNonZero(result.instances.labels) == 16, "Dilation leaked into the labels");
    }
    options.dilationPixels = 0;

    // Partial overlap: the higher score owns shared pixels regardless of
    // anchor order. Different classes, so NMS keeps both.
    // Anchor 0: class 0, score 0.7, columns 0..5.
    // Anchor 1: class 1, score 0.9, columns 4..7.
    setAnchor(0, 0, 6, 0, 0.7f);
    setAnchor(1, 4, 8, 1, 0.9f);
    {
        const FilterResult result = decode();
        const InstanceSegmentation& segmentation = result.instances;
        Require(segmentation.count() == 2, "Partially overlapping instances must both be kept");

        const Instance& first = segmentation.instances[1];
        const Instance& second = segmentation.instances[2];
        Require(first.classId == 1 && first.score == 0.9f, "Label 1 must be the highest score");
        Require(second.classId == 0 && second.score == 0.7f, "Label 2 must be the lower score");
        Require(second.box == cv::Rect(0, 0, 6, 4), "Box must be the full detection box, not the owned area");

        Require(CountLabel(segmentation, 1) == 16, "Higher score must own all of its mask");
        Require(CountLabel(segmentation, 2) == 16, "Lower score must own only unclaimed pixels");
        Require(segmentation.labels.at<int>(0, 4) == 1 && segmentation.labels.at<int>(3, 5) == 1,
                "Overlap must belong to the higher score");
        Require(segmentation.labels.at<int>(0, 3) == 2, "Lower score lost its unshared pixels");
        Require(cv::countNonZero(result.exclusionMask) == 32, "Exclusion mask must stay the union");
    }

    // Full containment: a lower-score mask entirely inside a higher-score one
    // owns no pixels and gets no instance entry.
    setAnchor(0, 0, 8, 0, 0.9f);
    setAnchor(1, 4, 8, 1, 0.8f);
    {
        const FilterResult result = decode();
        const InstanceSegmentation& segmentation = result.instances;
        Require(segmentation.count() == 1, "Fully covered instance must be dropped");
        Require(segmentation.instances[1].classId == 0, "The covering instance must be kept");
        Require(CountLabel(segmentation, 1) == 32, "Covering instance must own every masked pixel");
    }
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
                                       cv::Size(8, 8), image.size(), options).exclusionMask;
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

    TestInstanceLabels();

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
    std::cout << "YOLO geometry, class filtering, NMS, empty masks, instance labels "
                 "and validation tests passed\n";
}
