#ifndef OBJECT_TRACKING_CONFIG_H_
#define OBJECT_TRACKING_CONFIG_H_

#include "project/object/BoxIoUMatcher.h"
#include "project/object/DepthMeasurement.h"
#include "project/object/GaussianMatcher.h"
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
//
// Two matchers:
//   box_iou   image-space tracking by box overlap (the baseline);
//   gaussian  RGB-D tracking with a Gaussian state per object, matched by
//             Mahalanobis distance (GaussianMatcher, and an
//             ObjectTrackManager with a state model). Requires depth input.
//
// The gaussian matcher is geometric only unless --object-appearance colour
// adds colour histograms (ColourAppearance.h) to matching.
struct ObjectTrackingConfig {
    enum class Matcher { BoxIoU, Gaussian };
    enum class Appearance { None, Colour };

    // Frame gap limit of the gaussian matcher when --object-max-frame-gap is
    // not given: about 3 s at 30 Hz, so occluded tracks are ended by their
    // existence probability and position uncertainty rather than this limit.
    static constexpr unsigned long GaussianDefaultFrameGap = 90;

    bool enabled = false;
    Matcher matcher = Matcher::BoxIoU;
    Appearance appearance = Appearance::None;

    BoxMatchOptions match;
    ObjectTrackOptions tracks;
    std::size_t maxQueuedFrames = ObjectTrackingOptions().maxQueuedFrames;

    // Used by the gaussian matcher only. Its stage-2 box IoU threshold is
    // match.minIoU.
    GaussianMatchOptions gaussian;
    DepthMeasurementOptions depth;
    StateTrackingOptions state;

    // A tuning option was given; they require --object-tracking.
    bool hasOptions = false;

    // Options that apply to one matcher only were given.
    bool hasBoxOnlyOptions = false;
    bool hasGaussianOnlyOptions = false;

    // Colour tuning options were given; they require --object-appearance
    // colour.
    bool hasColourOptions = false;

    // --object-max-frame-gap was given.
    bool frameGapGiven = false;

    // Consumes argv[index] (and its value) if it is an object tracking
    // option, advancing index past the value. Returns false for any other
    // argument. Throws std::invalid_argument for a missing or malformed value.
    bool consumeArgument(int argc, char** argv, int& index);

    // Throws std::invalid_argument for inconsistent options. depthInput
    // tells whether the sensor provides registered depth (RGB-D).
    void validate(bool asyncSemantics, bool depthInput = false) const;

    // Track options after matcher-specific defaults are applied.
    ObjectTrackOptions effectiveTrackOptions() const;

    // Name of the configured matcher, as used in logs.
    std::string matcherName() const;

    // "none" or "colour".
    std::string appearanceName() const;

    // The configured sink: an ObjectTrackManager with the configured matcher
    // (and, for gaussian, an RGB-D measurement source), writing its logs to
    // outputDir. Draws viewer previews only when renderPreview is true.
    // Returns null when object tracking is disabled.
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
