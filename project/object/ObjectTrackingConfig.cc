#include "project/object/ObjectTrackingConfig.h"

#include <opencv2/core/persistence.hpp>

#include <sstream>
#include <stdexcept>

namespace project_object {

namespace {

long ParseInteger(const std::string& option, const std::string& text) {
    std::size_t consumed = 0;
    long value = 0;
    try {
        value = std::stol(text, &consumed);
    } catch (const std::exception&) {
        consumed = 0;
    }
    if (consumed == 0 || consumed != text.size()) {
        throw std::invalid_argument(option + " expects an integer, got '" + text + "'");
    }
    return value;
}

float ParseFloat(const std::string& option, const std::string& text) {
    std::size_t consumed = 0;
    float value = 0.0f;
    try {
        value = std::stof(text, &consumed);
    } catch (const std::exception&) {
        consumed = 0;
    }
    if (consumed == 0 || consumed != text.size()) {
        throw std::invalid_argument(option + " expects a number, got '" + text + "'");
    }
    return value;
}

}  // namespace

bool ObjectTrackingConfig::consumeArgument(int argc, char** argv, int& index) {
    const std::string option = argv[index];

    if (option == "--object-tracking") {
        enabled = true;
        return true;
    }

    const bool takesValue = option == "--object-min-iou" ||
                            option == "--object-max-misses" ||
                            option == "--object-max-frame-gap" ||
                            option == "--object-queue";
    if (!takesValue) {
        return false;
    }

    if (++index >= argc) {
        throw std::invalid_argument(option + " requires a value");
    }
    const std::string value = argv[index];
    hasOptions = true;

    if (option == "--object-min-iou") {
        match.minIoU = ParseFloat(option, value);
    } else if (option == "--object-max-misses") {
        const long misses = ParseInteger(option, value);
        if (misses < 0) {
            throw std::invalid_argument("--object-max-misses must not be negative");
        }
        tracks.maxMisses = static_cast<int>(misses);
    } else if (option == "--object-max-frame-gap") {
        const long gap = ParseInteger(option, value);
        if (gap < 1) {
            throw std::invalid_argument("--object-max-frame-gap must be at least 1");
        }
        tracks.maxFrameGap = static_cast<unsigned long>(gap);
    } else if (option == "--object-queue") {
        const long queue = ParseInteger(option, value);
        if (queue < 1) {
            throw std::invalid_argument("--object-queue must be at least 1");
        }
        maxQueuedFrames = static_cast<std::size_t>(queue);
    }
    return true;
}

void ObjectTrackingConfig::validate(bool asyncSemantics) const {
    if (hasOptions && !enabled) {
        throw std::invalid_argument("--object-* options require --object-tracking");
    }
    if (enabled && !asyncSemantics) {
        throw std::invalid_argument("--object-tracking requires --async-semantics");
    }
    if (!(match.minIoU >= 0.0f && match.minIoU <= 1.0f)) {
        throw std::invalid_argument("--object-min-iou must be within [0, 1]");
    }
}

std::shared_ptr<ObjectTracking> ObjectTrackingConfig::create(const std::string& outputDir,
                                                             bool renderPreview) const {
    if (!enabled) {
        return nullptr;
    }

    std::unique_ptr<ObjectMatcher> matcher(new BoxIoUMatcher(match));
    ObjectTrackManager manager(std::move(matcher), tracks);

    ObjectTrackingOptions options;
    options.maxQueuedFrames = maxQueuedFrames;
    options.renderPreview = renderPreview;

    return std::make_shared<ObjectTracking>(std::move(manager), outputDir, options);
}

void ObjectTrackingConfig::writeMetadata(const std::string& path) const {
    cv::FileStorage output(path, cv::FileStorage::WRITE | cv::FileStorage::FORMAT_JSON);
    if (!output.isOpened()) {
        throw std::runtime_error("Cannot write object tracking metadata: " + path);
    }

    output << "schema" << 1
           << "input" << "async semantics: every segmented frame, delivered one frame late"
           << "matcher" << BoxIoUMatcher(match).name()
           << "matching" << "greedy one-to-one by descending box IoU against each "
                            "track's last box; no motion compensation"
           << "min_iou" << match.minIoU
           << "require_same_class" << (match.requireSameClass ? 1 : 0)
           << "max_misses" << tracks.maxMisses
           << "max_frame_gap" << static_cast<int>(tracks.maxFrameGap)
           << "max_queued_frames" << static_cast<int>(maxQueuedFrames)
           << "overload" << "drop the oldest queued observation"
           << "frame_renumbering" << "reset tracks and start a new sequence";
}

std::string ObjectTrackingUsage() {
    const ObjectTrackingConfig defaults;
    std::ostringstream usage;
    usage << "  --object-tracking          Track segmented instances across frames "
             "(requires --async-semantics)\n"
          << "  --object-min-iou X         Minimum box IoU to continue a track (default: "
          << defaults.match.minIoU << ")\n"
          << "  --object-max-misses N      Delete a track after more than N missed "
             "segmented frames (default: " << defaults.tracks.maxMisses << ")\n"
          << "  --object-max-frame-gap N   Delete a track unmatched for more than N "
             "frames (default: " << defaults.tracks.maxFrameGap << ")\n"
          << "  --object-queue N           Observations waiting for the tracker "
             "before dropping the oldest (default: " << defaults.maxQueuedFrames << ")\n";
    return usage.str();
}

std::string DescribeStatistics(const ObjectTracking::Statistics& statistics) {
    std::ostringstream text;
    text << "Object tracking: " << statistics.received << " observations, "
         << statistics.tracked << " tracked, "
         << statistics.noSegmentation << " without segmentation, "
         << statistics.dropped << " dropped, "
         << statistics.failed << " failed, "
         << statistics.sequences << " sequence(s)";
    return text.str();
}

}  // namespace project_object
