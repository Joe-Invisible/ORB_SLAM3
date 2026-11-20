#include "project/filtering/FrameFilter.h"
#include "ORBextractor.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <iostream>
#include <stdexcept>

namespace {

void Require(bool condition) {
    if (!condition) {
        throw std::runtime_error("Feature mask regression");
    }
}

}  // namespace

int main(int argc, char** argv) {
    cv::Mat image(240, 320, CV_8UC1);
    cv::RNG random(42);
    random.fill(image, cv::RNG::UNIFORM, 0, 256);
    ORB_SLAM3::ORBextractor extractor(200, 1.2, 4, 20, 7);
    std::vector<cv::KeyPoint> original;
    cv::Mat descriptors;
    std::vector<int> overlap{0, 0};
    extractor(image, cv::Mat(), original, descriptors, overlap);
    Require(original.size() > 20);

    // Bypass and explicit zero masks must preserve the extracted data exactly.
    for (bool empty : {false, true}) {
        auto keys = original;
        cv::Mat selected = descriptors.clone();
        cv::Mat mask = empty ? cv::Mat() : cv::Mat::zeros(image.size(), CV_8UC1);
        project_filtering::ApplyFeatureMask(image.size(), mask, keys, selected, true, nullptr);
        Require(keys.size() == original.size());
        Require(cv::norm(selected, descriptors, cv::NORM_INF) == 0);
        for (size_t i = 0; i < keys.size(); ++i) {
            Require(keys[i].pt == original[i].pt);
        }
    }

    cv::Mat mask(image.size(), CV_8UC1, cv::Scalar(0));
    mask.colRange(0, 160).setTo(255);
    auto keys = original;
    cv::Mat selected = descriptors.clone();
    project_filtering::FeatureFilterStats stats;
    project_filtering::ApplyFeatureMask(image.size(), mask, keys, selected, false, &stats);
    Require(keys.size() == original.size() && stats.excluded > 0);
    Require(cv::norm(selected, descriptors, cv::NORM_INF) == 0);

    project_filtering::ApplyFeatureMask(image.size(), mask, keys, selected, true, &stats);
    Require(keys.size() + stats.excluded == original.size());
    Require(selected.rows == static_cast<int>(keys.size()));
    int row = 0;
    for (const auto& decision : stats.decisions) {
        if (decision.eligible) {
            Require(keys[row].pt == original[decision.candidate].pt);
            Require(cv::norm(selected.row(row), descriptors.row(decision.candidate), cv::NORM_INF) == 0);
            ++row;
        }
    }
    mask.setTo(255);
    project_filtering::ApplyFeatureMask(image.size(), mask, keys, selected, true, &stats);
    Require(keys.empty() && selected.empty());

    bool rejected = false;
    try {
        project_filtering::ValidateMask(cv::Mat(1, 1, CV_8UC1), image.size());
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    Require(rejected);
    rejected = false;
    try {
        project_filtering::ValidateMask(cv::Mat(image.size(), CV_8UC1, cv::Scalar(1)), image.size());
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    Require(rejected);

    // Optional fixture exercises a real generated cache with source.png at 123ns.
    if (argc == 2) {
        project_filtering::CachedMaskFilter cache(argv[1]);
        cv::Mat bgr = cv::imread(std::string(argv[1]) + "/source.png");
        auto result = cache.process({bgr, "source.png", 123});
        Require(!result.exclusionMask.empty());
        rejected = false;
        try {
            cache.process({bgr, "source.png", 124});
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        Require(rejected);
        bgr.at<cv::Vec3b>(0, 0)[0] ^= 1;
        rejected = false;
        try {
            cache.process({bgr, "source.png", 123});
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        Require(rejected);
    }
    std::cout << "Mask filtering and descriptor alignment tests passed\n";
}
