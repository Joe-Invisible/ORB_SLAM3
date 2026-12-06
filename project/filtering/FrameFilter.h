#pragma once

#include "FeatureMask.h"
#include "InstanceSegmentation.h"

#include <cstdint>
#include <map>
#include <string>

namespace project_filtering {

struct FrameContext {
    const cv::Mat& image;
    std::string imageKey;  // Source-relative filename, not ORB frame ID.
    std::int64_t sourceTimestampNs;
};

struct FilterResult {
    cv::Mat exclusionMask;
    // Optional. Providers that do not segment instances leave it empty, so
    // consumers of exclusionMask alone are unaffected.
    InstanceSegmentation instances;
};

class FrameFilter {
public:
    virtual ~FrameFilter() = default;
    virtual FilterResult process(const FrameContext& frame) = 0;
};

class NoFilter : public FrameFilter {
public:
    FilterResult process(const FrameContext&) override { return {}; }
};

// Cache paths mirror source-relative filenames and append '.mask.png'.
// Missing files are errors; a saved zero mask explicitly means no exclusions.
class CachedMaskFilter : public FrameFilter {
public:
    explicit CachedMaskFilter(std::string root);
    FilterResult process(const FrameContext& frame) override;

private:
    struct Entry {
        std::string timestamp;
        std::string hash;
        int width;
        int height;
    };

    std::string root_;
    std::map<std::string, Entry> entries_;
};

}  // namespace project_filtering
