#pragma once

#include "YoloSegmentationFilter.h"

namespace project_filtering {
namespace detail {

// These operations are separate from the runtime so geometry, NMS and empty
// detections can be tested with known tensors instead of a particular model.
cv::Mat LetterboxBgr(const cv::Mat& image, cv::Size inputSize);

// Predictions: (4 + classes + mask channels) x anchors, channel-first FP32.
// Prototypes: mask channels x (prototype height * prototype width), FP32.
// Returns the dilated union of all kept masks as exclusionMask, and the
// undilated per-instance labels as instances.
FilterResult DecodeYoloMask(const cv::Mat& predictions,
                           const cv::Mat& prototypes,
                           cv::Size prototypeSize,
                           cv::Size inputSize,
                           cv::Size imageSize,
                           const YoloFilterOptions& options);

void ValidateYoloOptions(const YoloFilterOptions& options);

}  // namespace detail
}  // namespace project_filtering
