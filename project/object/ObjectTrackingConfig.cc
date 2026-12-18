#include "project/object/ObjectTrackingConfig.h"

#include <opencv2/core/persistence.hpp>

#include <sstream>
#include <stdexcept>

namespace project_object {

constexpr unsigned long ObjectTrackingConfig::GaussianDefaultFrameGap;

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

    const bool takesValue = option == "--object-matcher" ||
                            option == "--object-min-iou" ||
                            option == "--object-max-misses" ||
                            option == "--object-max-frame-gap" ||
                            option == "--object-queue" ||
                            option == "--object-birth-score" ||
                            option == "--object-gate" ||
                            option == "--object-accel-noise" ||
                            option == "--object-half-thickness" ||
                            option == "--object-max-position-sigma" ||
                            option == "--object-appearance" ||
                            option == "--object-colour-max-distance" ||
                            option == "--object-colour-sigma";
    if (!takesValue) {
        return false;
    }

    if (++index >= argc) {
        throw std::invalid_argument(option + " requires a value");
    }
    const std::string value = argv[index];
    hasOptions = true;

    if (option == "--object-matcher") {
        if (value == "box_iou") {
            matcher = Matcher::BoxIoU;
        } else if (value == "gaussian") {
            matcher = Matcher::Gaussian;
        } else {
            throw std::invalid_argument("--object-matcher expects box_iou or gaussian, got '" +
                                        value + "'");
        }
    } else if (option == "--object-min-iou") {
        match.minIoU = ParseFloat(option, value);
    } else if (option == "--object-max-misses") {
        const long misses = ParseInteger(option, value);
        if (misses < 0) {
            throw std::invalid_argument("--object-max-misses must not be negative");
        }
        tracks.maxMisses = static_cast<int>(misses);
        hasBoxOnlyOptions = true;
    } else if (option == "--object-max-frame-gap") {
        const long gap = ParseInteger(option, value);
        if (gap < 1) {
            throw std::invalid_argument("--object-max-frame-gap must be at least 1");
        }
        tracks.maxFrameGap = static_cast<unsigned long>(gap);
        frameGapGiven = true;
    } else if (option == "--object-queue") {
        const long queue = ParseInteger(option, value);
        if (queue < 1) {
            throw std::invalid_argument("--object-queue must be at least 1");
        }
        maxQueuedFrames = static_cast<std::size_t>(queue);
    } else if (option == "--object-birth-score") {
        state.birthMinScore = ParseFloat(option, value);
        hasGaussianOnlyOptions = true;
    } else if (option == "--object-gate") {
        gaussian.gateChiSquare = ParseFloat(option, value);
        hasGaussianOnlyOptions = true;
    } else if (option == "--object-accel-noise") {
        state.state.accelerationNoise = ParseFloat(option, value);
        hasGaussianOnlyOptions = true;
    } else if (option == "--object-half-thickness") {
        depth.halfThickness = ParseFloat(option, value);
        hasGaussianOnlyOptions = true;
    } else if (option == "--object-max-position-sigma") {
        state.maxPositionSigma = ParseFloat(option, value);
        hasGaussianOnlyOptions = true;
    } else if (option == "--object-appearance") {
        if (value == "none") {
            appearance = Appearance::None;
        } else if (value == "colour") {
            appearance = Appearance::Colour;
        } else {
            throw std::invalid_argument("--object-appearance expects none or colour, got '" +
                                        value + "'");
        }
        hasGaussianOnlyOptions = true;
    } else if (option == "--object-colour-max-distance") {
        gaussian.maxColourDistance = ParseFloat(option, value);
        hasGaussianOnlyOptions = true;
        hasColourOptions = true;
    } else if (option == "--object-colour-sigma") {
        gaussian.colourSigma = ParseFloat(option, value);
        hasGaussianOnlyOptions = true;
        hasColourOptions = true;
    }
    return true;
}

void ObjectTrackingConfig::validate(bool asyncSemantics, bool depthInput) const {
    if (hasOptions && !enabled) {
        throw std::invalid_argument("--object-* options require --object-tracking");
    }
    if (enabled && !asyncSemantics) {
        throw std::invalid_argument("--object-tracking requires --async-semantics");
    }
    if (!(match.minIoU >= 0.0f && match.minIoU <= 1.0f)) {
        throw std::invalid_argument("--object-min-iou must be within [0, 1]");
    }

    if (matcher == Matcher::BoxIoU && hasGaussianOnlyOptions) {
        throw std::invalid_argument("--object-birth-score, --object-gate, --object-accel-noise, "
                                    "--object-half-thickness, --object-max-position-sigma, "
                                    "--object-appearance and --object-colour-* require "
                                    "--object-matcher gaussian");
    }
    if (matcher == Matcher::Gaussian && hasBoxOnlyOptions) {
        throw std::invalid_argument("--object-max-misses does not apply to --object-matcher "
                                    "gaussian, which deletes tracks by existence probability");
    }
    if (hasColourOptions && appearance != Appearance::Colour) {
        throw std::invalid_argument("--object-colour-* options require --object-appearance colour");
    }
    if (enabled && matcher == Matcher::Gaussian && !depthInput) {
        throw std::invalid_argument("--object-matcher gaussian requires RGB-D input");
    }

    if (!(state.birthMinScore >= 0.0f && state.birthMinScore <= 1.0f)) {
        throw std::invalid_argument("--object-birth-score must be within [0, 1]");
    }
    if (!(gaussian.gateChiSquare > 0.0)) {
        throw std::invalid_argument("--object-gate must be positive");
    }
    if (!(state.state.accelerationNoise > 0.0)) {
        throw std::invalid_argument("--object-accel-noise must be positive");
    }
    if (!(depth.halfThickness >= 0.0f)) {
        throw std::invalid_argument("--object-half-thickness must not be negative");
    }
    if (!(state.maxPositionSigma > 0.0)) {
        throw std::invalid_argument("--object-max-position-sigma must be positive");
    }
    if (!(gaussian.maxColourDistance > 0.0 && gaussian.maxColourDistance <= 1.0)) {
        throw std::invalid_argument("--object-colour-max-distance must be within (0, 1]");
    }
    if (!(gaussian.colourSigma > 0.0)) {
        throw std::invalid_argument("--object-colour-sigma must be positive");
    }
}

ObjectTrackOptions ObjectTrackingConfig::effectiveTrackOptions() const {
    ObjectTrackOptions options = tracks;
    if (matcher == Matcher::Gaussian && !frameGapGiven) {
        options.maxFrameGap = GaussianDefaultFrameGap;
    }
    return options;
}

std::string ObjectTrackingConfig::matcherName() const {
    return matcher == Matcher::Gaussian ? "gaussian" : "box_iou";
}

std::string ObjectTrackingConfig::appearanceName() const {
    return appearance == Appearance::Colour ? "colour" : "none";
}

std::shared_ptr<ObjectTracking> ObjectTrackingConfig::create(const std::string& outputDir,
                                                             bool renderPreview) const {
    if (!enabled) {
        return nullptr;
    }

    ObjectTrackingOptions options;
    options.maxQueuedFrames = maxQueuedFrames;
    options.renderPreview = renderPreview;

    if (matcher == Matcher::BoxIoU) {
        std::unique_ptr<ObjectMatcher> boxMatcher(new BoxIoUMatcher(match));
        ObjectTrackManager manager(std::move(boxMatcher), effectiveTrackOptions());
        return std::make_shared<ObjectTracking>(std::move(manager), outputDir, options);
    }

    const bool useColour = appearance == Appearance::Colour;

    GaussianMatchOptions gaussianOptions = gaussian;
    gaussianOptions.requireSameClass = match.requireSameClass;
    gaussianOptions.fallbackMinIoU = match.minIoU;
    gaussianOptions.useColour = useColour;

    StateTrackingOptions stateOptions = state;
    stateOptions.useColour = useColour;

    std::unique_ptr<ObjectMatcher> gaussianMatcher(new GaussianMatcher(gaussianOptions));
    std::unique_ptr<ObjectMeasurementSource> measurements(new DepthMeasurementSource(depth));
    ObjectTrackManager manager(std::move(gaussianMatcher), std::move(measurements), stateOptions,
                               effectiveTrackOptions());
    return std::make_shared<ObjectTracking>(std::move(manager), outputDir, options);
}

void ObjectTrackingConfig::writeMetadata(const std::string& path) const {
    cv::FileStorage output(path, cv::FileStorage::WRITE | cv::FileStorage::FORMAT_JSON);
    if (!output.isOpened()) {
        throw std::runtime_error("Cannot write object tracking metadata: " + path);
    }

    const ObjectTrackOptions trackOptions = effectiveTrackOptions();

    output << "schema" << 2
           << "input" << "async semantics: every segmented frame, delivered one frame late"
           << "matcher" << matcherName()
           << "min_iou" << match.minIoU
           << "require_same_class" << (match.requireSameClass ? 1 : 0)
           << "max_frame_gap" << static_cast<int>(trackOptions.maxFrameGap)
           << "max_queued_frames" << static_cast<int>(maxQueuedFrames)
           << "overload" << "drop the oldest queued observation"
           << "frame_renumbering" << "reset tracks and start a new sequence";

    if (matcher == Matcher::BoxIoU) {
        output << "matching" << "greedy one-to-one by descending box IoU against each "
                                "track's last box; no motion compensation"
               << "max_misses" << trackOptions.maxMisses;
        return;
    }

    const GaussianStateOptions& model = state.state;
    output << "matching" << "Hungarian one-to-one on NIS of RGB-D centre measurements "
                            "against constant-velocity predictions, chi-square gated; "
                            "greedy box IoU for tracks without prediction or instances "
                            "without measurement"
           << "measurement" << "rgbd_depth"
           << "gate_chi_square" << gaussian.gateChiSquare
           << "appearance" << appearanceName()
           << "state" << "{"
           << "acceleration_noise_m2_s3" << model.accelerationNoise
           << "initial_velocity_sigma_m_s" << model.initialVelocitySigma
           << "extent_smoothing" << model.extentSmoothing
           << "detection_probability" << model.detectionProbability
           << "box_sigmas" << model.boxSigmas
           << "occlusion_margin_m" << model.occlusionMargin
           << "occlusion_grid" << model.occlusionGrid
           << "}"
           << "existence" << "{"
           << "birth_min_score" << state.birthMinScore
           << "match_likelihood_ratio" << state.matchLikelihoodRatio
           << "min_existence" << state.minExistence
           << "max_existence" << state.maxExistence
           << "max_position_sigma_m" << state.maxPositionSigma
           << "}"
           << "depth" << "{"
           << "erosion_pixels" << depth.erosionPixels
           << "max_samples" << depth.maxSamples
           << "min_depth_m" << depth.minDepth
           << "max_depth_m" << depth.maxDepth
           << "mode_bin_width_m" << depth.modeBinWidth
           << "mode_window_bins" << depth.modeWindowBins
           << "depth_band_m" << depth.depthBand
           << "mad_gate" << depth.madGate
           << "minimum_band_m" << depth.minimumBand
           << "min_inliers" << depth.minInliers
           << "half_thickness_m" << depth.halfThickness
           << "centre_noise_scale" << depth.centreNoiseScale
           << "depth_noise_coefficient" << depth.depthNoiseCoefficient
           << "minimum_noise_m" << depth.minimumNoise
           << "border_margin_pixels" << depth.borderMargin
           << "occluder_probe_pixels" << depth.occluderProbePixels
           << "occluder_margin_m" << depth.occluderMargin
           << "truncation_fraction" << depth.truncationFraction
           << "truncation_noise_m" << depth.truncationNoise
           << "}";

    if (appearance == Appearance::Colour) {
        const ColourHistogramOptions& colour = state.colour;
        output << "colour" << "{"
               << "histogram" << "hue x saturation of chromatic pixels + value of "
                                 "achromatic pixels, eroded mask; Bhattacharyya distance"
               << "hue_bins" << colour.hueBins
               << "saturation_bins" << colour.saturationBins
               << "value_bins" << colour.valueBins
               << "min_saturation" << colour.minSaturation
               << "min_value" << colour.minValue
               << "erosion_pixels" << colour.erosionPixels
               << "max_samples" << colour.maxSamples
               << "min_pixels" << colour.minPixels
               << "model_rate" << state.colourModelRate
               << "max_distance" << gaussian.maxColourDistance
               << "sigma" << gaussian.colourSigma
               << "}";
    }
}

std::string ObjectTrackingUsage() {
    const ObjectTrackingConfig defaults;
    std::ostringstream usage;
    usage << "  --object-tracking          Track segmented instances across frames "
             "(requires --async-semantics)\n"
          << "  --object-matcher NAME      box_iou (default) or gaussian (RGB-D only: "
             "3D state per object)\n"
          << "  --object-min-iou X         Minimum box IoU to continue a track (default: "
          << defaults.match.minIoU << ")\n"
          << "  --object-max-misses N      box_iou: delete a track after more than N missed "
             "segmented frames (default: " << defaults.tracks.maxMisses << ")\n"
          << "  --object-max-frame-gap N   Delete a track unmatched for more than N "
             "frames (default: " << defaults.tracks.maxFrameGap << ", gaussian: "
          << ObjectTrackingConfig::GaussianDefaultFrameGap << ")\n"
          << "  --object-queue N           Observations waiting for the tracker "
             "before dropping the oldest (default: " << defaults.maxQueuedFrames << ")\n"
          << "  --object-birth-score X     gaussian: minimum detection score to start a "
             "track (default: " << defaults.state.birthMinScore << ")\n"
          << "  --object-gate X            gaussian: chi-square gate on the normalised "
             "innovation (default: " << defaults.gaussian.gateChiSquare << ")\n"
          << "  --object-accel-noise X     gaussian: white acceleration noise, m^2/s^3 "
             "(default: " << defaults.state.state.accelerationNoise << ")\n"
          << "  --object-half-thickness X  gaussian: visible surface to object centre, m "
             "(default: " << defaults.depth.halfThickness << ")\n"
          << "  --object-max-position-sigma X  gaussian: delete a track whose position "
             "sigma exceeds X m (default: " << defaults.state.maxPositionSigma << ")\n"
          << "  --object-appearance NAME   gaussian: none (default, geometric only) or "
             "colour (colour histogram re-identification)\n"
          << "  --object-colour-max-distance X  colour: never match above this "
             "Bhattacharyya distance (default: " << defaults.gaussian.maxColourDistance << ")\n"
          << "  --object-colour-sigma X    colour: scale of the colour term in the matching "
             "cost (default: " << defaults.gaussian.colourSigma << ")\n";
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
