#pragma once

#include <opencv2/core.hpp>

#include <vector>

namespace project_filtering {

// One segmented object in one image.
//
// Instance IDs are local to the image that produced them: the same ID in two
// images does not imply the same physical object. Identity across images is
// assigned later by object association, outside the filtering layer.
struct Instance {
    static constexpr int BackgroundClassId = -1;

    int classId = BackgroundClassId;   // Model class ID; -1 for the background placeholder.
    float score = 0.0f; // Detection confidence; 0 for the background placeholder.
    cv::Rect box;       // Original-image pixels; empty for the background placeholder.

    bool isValid() const { return classId != BackgroundClassId; };
};

// Per-pixel instance labels for one image.
//
// labels is CV_32SC1 in original-image coordinates. A pixel value k refers
// directly to instances[k]. Label 0 is background, and instances[0] is a
// placeholder for it, so every label indexes the vector without an offset.
//
// Where instance masks overlap, the pixel belongs to the higher-scoring
// instance. Labels are not dilated, unlike the exclusion mask.
//
// A default-constructed value means the provider did not segment instances.
// A provider that ran segmentation but found nothing returns a label image
// of zeros with only the background placeholder.
struct InstanceSegmentation {
    static constexpr int BackgroundLabel = 0;

    cv::Mat labels;
    std::vector<Instance> instances;

    InstanceSegmentation() = default;

    explicit InstanceSegmentation(cv::Size imageSize) :
        labels(cv::Mat(imageSize, cv::DataType<int>::type, BackgroundLabel)),
        // instances[0] is background placeholder
        instances(1) {};

    bool available() const { return !labels.empty(); }

    // Number of detected instances, excluding the background placeholder.
    std::size_t count() const {
        return instances.empty() ? 0 : instances.size() - 1;
    }

    // owned refers to the portion of an instance mask that are not yet
    // claimed by earlier, 
    void setNextInstanceLabel(cv::Rect box, cv::Mat owned, int classId, float score) {
        if (cv::countNonZero(owned) > 0) {
            labels(box).setTo(instances.size(), owned);
            instances.push_back({classId, score, box});
        }
    }
};

}  // namespace project_filtering
