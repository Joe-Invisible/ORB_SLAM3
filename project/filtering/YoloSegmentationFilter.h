#pragma once

#include "FrameFilter.h"

#include <memory>
#include <vector>

namespace project_filtering {

struct YoloFilterOptions {
    std::vector<int> classes{0};  // COCO person, including stationary people.
    float confidence = 0.20f;
    float nmsIou = 0.70f;
    int dilationPixels = 2;
    int maxDetections = 300;
    int threads = 2;
};

// CPU ONNX Runtime backend for static FP32 YOLOv8/YOLO11 segmentation exports.
// One instance belongs to one consuming thread. There is no Python subprocess,
// frame skipping, asynchronous mask reuse, or change to the source timestamp.
class YoloSegmentationFilter : public FrameFilter {
public:
    YoloSegmentationFilter(const std::string& modelPath,
                           const YoloFilterOptions& options = {});
    ~YoloSegmentationFilter() override;

    YoloSegmentationFilter(const YoloSegmentationFilter&) = delete;
    YoloSegmentationFilter& operator=(const YoloSegmentationFilter&) = delete;

    FilterResult process(const FrameContext& frame) override;
    cv::Size inputSize() const;
    const YoloFilterOptions& options() const;
    static std::string runtimeVersion();

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace project_filtering
