#pragma once

#include "YoloSegmentationFilter.h"

namespace project_filtering {

// Shared by native replay, live input and the standalone mask generator.
struct FilterConfig {
    std::string maskCache;
    std::string model;
    YoloFilterOptions yolo;
    bool observeOnly = false;
    bool asyncSemantics = false;
    bool hasInferenceOptions = false;

    bool consumeArgument(int argc, char** argv, int& index);
    bool enabled() const;
    void validate() const;
    std::unique_ptr<FrameFilter> create() const;
    void writeMetadata(const std::string& path, int imageCount = -1,
                       const std::string& source = "") const;
};

std::string FilterUsage();

}  // namespace project_filtering
