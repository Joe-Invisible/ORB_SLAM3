#pragma once

#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>

#include <cmath>
#include <stdexcept>
#include <vector>

namespace project_filtering {

// Coordinates are distorted input-image pixels: 0 eligible, 255 excluded.
struct FeatureDecision {
    int candidate;
    cv::KeyPoint keypoint;
    bool eligible;
};

struct FeatureFilterStats {
    int detected = 0;
    int excluded = 0;
    int retained = 0;
    std::vector<FeatureDecision> decisions;
};

inline void ValidateMask(const cv::Mat& mask, cv::Size size) {
    if (mask.empty()) {
        return;
    }
    if (mask.type() != CV_8UC1 || mask.size() != size) {
        throw std::invalid_argument("Exclusion mask must be CV_8UC1 in input-image dimensions");
    }
    if (cv::countNonZero((mask != 0) & (mask != 255))) {
        throw std::invalid_argument("Exclusion mask must contain only 0 and 255");
    }
}

inline void ApplyFeatureMask(cv::Size size, const cv::Mat& mask,
                             std::vector<cv::KeyPoint>& keys, cv::Mat& descriptors,
                             bool reject, FeatureFilterStats* stats) {
    if (stats) {
        *stats = FeatureFilterStats();
    }
    if (mask.empty()) {
        return;  // Preserve the original extraction path exactly.
    }
    ValidateMask(mask, size);
    if (descriptors.rows != static_cast<int>(keys.size())) {
        throw std::logic_error("Keypoint/descriptor count mismatch before filtering");
    }

    std::vector<int> keep;
    for (int i = 0; i < static_cast<int>(keys.size()); ++i) {
        const cv::Point2f& point = keys[i].pt;
        if (!std::isfinite(point.x) || !std::isfinite(point.y)) {
            throw std::logic_error("Nonfinite keypoint");
        }
        const int x = cvRound(point.x);
        const int y = cvRound(point.y);
        const bool eligible = x >= 0 && y >= 0 && x < mask.cols && y < mask.rows &&
                              !mask.at<unsigned char>(y, x);
        if (eligible) {
            keep.push_back(i);
        }
        if (stats) {
            stats->decisions.push_back({i, keys[i], eligible});
        }
    }
    if (stats) {
        stats->detected = keys.size();
        stats->excluded = keys.size() - keep.size();
        stats->retained = reject ? keep.size() : keys.size();
    }
    if (!reject || keep.size() == keys.size()) {
        return;
    }

    std::vector<cv::KeyPoint> selected;
    cv::Mat selectedDescriptors(static_cast<int>(keep.size()), descriptors.cols, descriptors.type());
    for (int row = 0; row < static_cast<int>(keep.size()); ++row) {
        selected.push_back(keys[keep[row]]);
        descriptors.row(keep[row]).copyTo(selectedDescriptors.row(row));
    }
    keys.swap(selected);
    descriptors = selectedDescriptors;
}

}  // namespace project_filtering
