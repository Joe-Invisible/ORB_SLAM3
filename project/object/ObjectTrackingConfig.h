#ifndef OBJECT_TRACKING_CONFIG_H_
#define OBJECT_TRACKING_CONFIG_H_

#include "project/object/BoxIoUMatcher.h"
#include "project/object/ObjectTrackManager.h"
#include "project/object/ObjectTracking.h"

#include <cstddef>
#include <memory>
#include <string>

namespace project_object {

// Command-line configuration of object tracking, shared by the dataset player
// and the live runner. Mirrors project_filtering::FilterConfig.
//
// Object tracking consumes the per-frame observations of async semantics, so
// it requires --async-semantics.
struct ObjectTrackingConfig {
    bool enabled = false;

    BoxMatchOptions match;
    ObjectTrackOptions tracks;
    std::size_t maxQueuedFrames = ObjectTrackingOptions().maxQueuedFrames;

    // A tuning option was given; they require --object-tracking.
    bool hasOptions = false;

    // Consumes argv[index] (and its value) if it is an object tracking
    // option, advancing index past the value. Returns false for any other
    // argument. Throws std::invalid_argument for a missing or malformed value.
    bool consumeArgument(int argc, char** argv, int& index);

    // Throws std::invalid_argument for inconsistent options.
    void validate(bool asyncSemantics) const;

    // The configured sink: an ObjectTrackManager with a BoxIoUMatcher,
    // writing its logs to outputDir. Draws viewer previews only when
    // renderPreview is true. Returns null when object tracking is disabled.
    std::shared_ptr<ObjectTracking> create(const std::string& outputDir,
                                           bool renderPreview) const;

    // Records the configuration as JSON for reproducing an experiment.
    void writeMetadata(const std::string& path) const;
};

std::string ObjectTrackingUsage();

// One-line summary of a finished run, for the console.
std::string DescribeStatistics(const ObjectTracking::Statistics& statistics);

}  // namespace project_object

#endif  /* OBJECT_TRACKING_CONFIG_H_ */
