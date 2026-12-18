#include "project/object/DepthMeasurement.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace project_object {

namespace {

// Scale from the median absolute deviation to the standard deviation of a
// normal distribution.
constexpr float MadToSigma = 1.4826f;

// One sampled mask pixel with its depth.
struct DepthSample {
    cv::Point2f pixel;   // tracked-image pixel (distorted)
    float depth = 0.0f;  // metres
};

bool HasDistortion(const cv::Mat& distortion) {
    return !distortion.empty() && cv::countNonZero(distortion) > 0;
}

// The instance mask inside its box, eroded unless that leaves too few
// pixels. Pixels outside the box count as background, so erosion also
// shrinks the mask away from the box edges.
cv::Mat ErodedMask(const cv::Mat& mask, int erosionPixels, int minPixels) {
    if (erosionPixels <= 0) {
        return mask;
    }

    const int size = 2 * erosionPixels + 1;
    const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(size, size));

    cv::Mat eroded;
    cv::erode(mask, eroded, kernel, cv::Point(-1, -1), 1, cv::BORDER_CONSTANT, cv::Scalar(0));

    if (cv::countNonZero(eroded) < minPixels) {
        return mask;
    }
    return eroded;
}

// Samples mask pixels on a regular grid and reads their depth. Returns the
// number of mask pixels sampled; samples receives those with a usable depth.
int SampleDepths(const cv::Mat& mask, const cv::Rect& box, const cv::Mat& depth,
                 cv::Size inputSize, const DepthMeasurementOptions& options,
                 std::vector<DepthSample>& samples) {
    const int maskPixels = cv::countNonZero(mask);
    if (maskPixels == 0) {
        return 0;
    }

    // Grid step so that roughly maxSamples pixels are visited.
    const double ratio = static_cast<double>(maskPixels) / std::max(1, options.maxSamples);
    const int step = std::max(1, static_cast<int>(std::ceil(std::sqrt(ratio))));

    // Input-image pixel centres map to tracked-image pixel centres.
    const float scaleX = static_cast<float>(depth.cols) / inputSize.width;
    const float scaleY = static_cast<float>(depth.rows) / inputSize.height;

    int visited = 0;
    for (int y = 0; y < mask.rows; y += step) {
        const unsigned char* maskRow = mask.ptr<unsigned char>(y);

        for (int x = 0; x < mask.cols; x += step) {
            if (maskRow[x] == 0) {
                continue;
            }
            visited += 1;

            const float u = (box.x + x + 0.5f) * scaleX - 0.5f;
            const float v = (box.y + y + 0.5f) * scaleY - 0.5f;
            const int column = static_cast<int>(std::lround(u));
            const int row = static_cast<int>(std::lround(v));
            if (column < 0 || row < 0 || column >= depth.cols || row >= depth.rows) {
                continue;
            }

            const float d = depth.at<float>(row, column);
            if (!std::isfinite(d) || d < options.minDepth || d > options.maxDepth) {
                continue;
            }

            DepthSample sample;
            sample.pixel = cv::Point2f(u, v);
            sample.depth = d;
            samples.push_back(sample);
        }
    }
    return visited;
}

// Centre of the most populated depth interval: histogram bins of
// modeBinWidth, each summed with modeWindowBins neighbours on either side.
// Ties go to the nearer depth.
float DepthMode(const std::vector<DepthSample>& samples, const DepthMeasurementOptions& options) {
    const float width = options.modeBinWidth;
    const int bins = std::max(1, static_cast<int>(
        std::ceil((options.maxDepth - options.minDepth) / width)));

    std::vector<int> counts(bins, 0);
    for (const DepthSample& sample : samples) {
        const int bin = static_cast<int>((sample.depth - options.minDepth) / width);
        counts[std::min(std::max(bin, 0), bins - 1)] += 1;
    }

    int bestBin = 0;
    int bestCount = -1;
    for (int bin = 0; bin < bins; ++bin) {
        const int first = std::max(0, bin - options.modeWindowBins);
        const int last = std::min(bins - 1, bin + options.modeWindowBins);

        int windowCount = 0;
        for (int neighbour = first; neighbour <= last; ++neighbour) {
            windowCount += counts[neighbour];
        }

        if (windowCount > bestCount) {
            bestCount = windowCount;
            bestBin = bin;
        }
    }

    return options.minDepth + (bestBin + 0.5f) * width;
}

// Median of values; values is reordered.
float Median(std::vector<float>& values) {
    const std::size_t middle = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + middle, values.end());
    return values[middle];
}

// Samples that belong to the object according to the two depth bands.
std::vector<DepthSample> SelectInliers(const std::vector<DepthSample>& samples,
                                       const DepthMeasurementOptions& options) {
    // First band: around the mode, which rejects a background or occluder
    // that fills a minority of the mask.
    const float mode = DepthMode(samples, options);

    std::vector<DepthSample> nearMode;
    for (const DepthSample& sample : samples) {
        if (std::abs(sample.depth - mode) <= options.depthBand) {
            nearMode.push_back(sample);
        }
    }
    if (nearMode.empty()) {
        return nearMode;
    }

    // Second band: robust spread of what is left.
    std::vector<float> depths;
    depths.reserve(nearMode.size());
    for (const DepthSample& sample : nearMode) {
        depths.push_back(sample.depth);
    }
    const float median = Median(depths);

    std::vector<float> deviations;
    deviations.reserve(depths.size());
    for (float d : depths) {
        deviations.push_back(std::abs(d - median));
    }
    const float mad = Median(deviations);
    const float band = std::max(options.madGate * MadToSigma * mad, options.minimumBand);

    std::vector<DepthSample> inliers;
    for (const DepthSample& sample : nearMode) {
        if (std::abs(sample.depth - median) <= band) {
            inliers.push_back(sample);
        }
    }
    return inliers;
}

// Normalised image coordinates (x/z, y/z) of tracked-image pixels.
std::vector<cv::Point2f> Normalise(const std::vector<DepthSample>& samples,
                                   const ObjectCamera& camera) {
    std::vector<cv::Point2f> pixels;
    pixels.reserve(samples.size());
    for (const DepthSample& sample : samples) {
        pixels.push_back(sample.pixel);
    }

    if (HasDistortion(camera.distortion)) {
        const cv::Matx33f K(camera.fx, 0.0f, camera.cx,
                            0.0f, camera.fy, camera.cy,
                            0.0f, 0.0f, 1.0f);
        std::vector<cv::Point2f> normalised;
        cv::undistortPoints(pixels, normalised, K, camera.distortion);
        return normalised;
    }

    std::vector<cv::Point2f> normalised;
    normalised.reserve(pixels.size());
    for (const cv::Point2f& pixel : pixels) {
        normalised.emplace_back((pixel.x - camera.cx) / camera.fx,
                                (pixel.y - camera.cy) / camera.fy);
    }
    return normalised;
}

struct CutOffSides {
    bool left = false;
    bool right = false;
    bool top = false;
    bool bottom = false;
};

// True when the depth at tracked-image position (u, v) is clearly nearer
// than objectDepth. Positions outside the image are not occluders.
bool OccluderAt(const cv::Mat& depth, float u, float v, float objectDepth,
                const DepthMeasurementOptions& options) {
    const int column = static_cast<int>(std::lround(u));
    const int row = static_cast<int>(std::lround(v));
    if (column < 0 || row < 0 || column >= depth.cols || row >= depth.rows) {
        return false;
    }

    const float d = depth.at<float>(row, column);
    return std::isfinite(d) && d > 0.0f && d < objectDepth - options.occluderMargin;
}

// Sides of the instance cut off by the image border, or hidden behind
// nearer depth just outside the mask edge. mask is the uneroded instance
// mask inside box (input-image pixels).
CutOffSides FindCutOffSides(const cv::Mat& mask, const cv::Rect& box, const cv::Mat& depth,
                            cv::Size inputSize, float objectDepth,
                            const DepthMeasurementOptions& options) {
    CutOffSides cut;

    const int margin = options.borderMargin;
    cut.left = box.x <= margin;
    cut.top = box.y <= margin;
    cut.right = box.x + box.width >= inputSize.width - margin;
    cut.bottom = box.y + box.height >= inputSize.height - margin;

    const float scaleX = static_cast<float>(depth.cols) / inputSize.width;
    const float scaleY = static_cast<float>(depth.rows) / inputSize.height;
    const float probe = static_cast<float>(options.occluderProbePixels);

    // Tracked-image coordinate of an input-image pixel centre.
    auto trackedU = [&](int x) { return (box.x + x + 0.5f) * scaleX - 0.5f; };
    auto trackedV = [&](int y) { return (box.y + y + 0.5f) * scaleY - 0.5f; };

    // Left and right: probe beyond the first and last mask pixel of each row.
    int rows = 0;
    int leftHits = 0;
    int rightHits = 0;
    for (int y = 0; y < mask.rows; ++y) {
        const unsigned char* maskRow = mask.ptr<unsigned char>(y);
        int first = -1;
        int last = -1;
        for (int x = 0; x < mask.cols; ++x) {
            if (maskRow[x] != 0) {
                if (first < 0) {
                    first = x;
                }
                last = x;
            }
        }
        if (first < 0) {
            continue;
        }

        rows += 1;
        const float v = trackedV(y);
        if (OccluderAt(depth, trackedU(first) - probe, v, objectDepth, options)) {
            leftHits += 1;
        }
        if (OccluderAt(depth, trackedU(last) + probe, v, objectDepth, options)) {
            rightHits += 1;
        }
    }

    // Top and bottom: the same for the first and last mask pixel of each
    // column.
    int columns = 0;
    int topHits = 0;
    int bottomHits = 0;
    for (int x = 0; x < mask.cols; ++x) {
        int first = -1;
        int last = -1;
        for (int y = 0; y < mask.rows; ++y) {
            if (mask.at<unsigned char>(y, x) != 0) {
                if (first < 0) {
                    first = y;
                }
                last = y;
            }
        }
        if (first < 0) {
            continue;
        }

        columns += 1;
        const float u = trackedU(x);
        if (OccluderAt(depth, u, trackedV(first) - probe, objectDepth, options)) {
            topHits += 1;
        }
        if (OccluderAt(depth, u, trackedV(last) + probe, objectDepth, options)) {
            bottomHits += 1;
        }
    }

    const float fraction = options.truncationFraction;
    cut.left = cut.left || (rows > 0 && leftHits >= fraction * rows);
    cut.right = cut.right || (rows > 0 && rightHits >= fraction * rows);
    cut.top = cut.top || (columns > 0 && topHits >= fraction * columns);
    cut.bottom = cut.bottom || (columns > 0 && bottomHits >= fraction * columns);
    return cut;
}

}  // namespace

ObjectMeasurement MeasureInstanceDepth(const ObjectFrameObservation& frame, int label,
                                       const DepthMeasurementOptions& options) {
    const project_filtering::InstanceSegmentation& segmentation = frame.segmentation;

    const bool labelInRange =
        label > 0 && static_cast<std::size_t>(label) < segmentation.instances.size();
    if (!labelInRange || !segmentation.instances[label].isValid()) {
        throw std::invalid_argument("MeasureInstanceDepth: label " + std::to_string(label) +
                                    " is not a valid instance of frame " +
                                    std::to_string(frame.frame));
    }

    ObjectMeasurement measurement;

    const bool haveDepth = !frame.depth.empty() && frame.depth.type() == CV_32FC1;
    if (!haveDepth || !frame.camera.isValid() || frame.depth.size() != frame.camera.imageSize) {
        return measurement;
    }

    const cv::Rect box = segmentation.instances[label].box;
    const cv::Size inputSize = segmentation.labels.size();

    // 1-2. Eroded mask, sampled with depth.
    const cv::Mat mask = segmentation.labels(box) == label;
    const cv::Mat eroded = ErodedMask(mask, options.erosionPixels, options.minInliers);

    std::vector<DepthSample> samples;
    measurement.samples = SampleDepths(eroded, box, frame.depth, inputSize, options, samples);
    measurement.validDepth = static_cast<int>(samples.size());
    if (measurement.validDepth < options.minInliers) {
        return measurement;
    }

    // 3. Depth outlier rejection.
    const std::vector<DepthSample> inliers = SelectInliers(samples, options);
    measurement.inliers = static_cast<int>(inliers.size());
    if (measurement.inliers < options.minInliers) {
        return measurement;
    }

    // 4. Back-projection, mean and covariance of the visible surface.
    const std::vector<cv::Point2f> normalised = Normalise(inliers, frame.camera);

    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    Eigen::Matrix3d sumOfSquares = Eigen::Matrix3d::Zero();
    for (std::size_t i = 0; i < inliers.size(); ++i) {
        const double z = inliers[i].depth;
        const Eigen::Vector3d point(normalised[i].x * z, normalised[i].y * z, z);

        sum += point;
        sumOfSquares += point * point.transpose();
    }

    const double count = static_cast<double>(inliers.size());
    const Eigen::Vector3d surfaceCentre = sum / count;
    const Eigen::Matrix3d surfaceSpread =
        sumOfSquares / count - surfaceCentre * surfaceCentre.transpose();

    // Shift from the visible surface to the object centre, along the ray.
    const Eigen::Vector3d ray = surfaceCentre.normalized();
    const Eigen::Matrix3d alongRay = ray * ray.transpose();
    const double thickness = 2.0 * options.halfThickness;

    measurement.centre = surfaceCentre + options.halfThickness * ray;
    measurement.extent = surfaceSpread + (thickness * thickness / 12.0) * alongRay;

    // 5. Cut-off sides.
    const CutOffSides cut = FindCutOffSides(mask, box, frame.depth, inputSize,
                                            static_cast<float>(surfaceCentre.z()), options);
    measurement.truncatedHorizontally = cut.left || cut.right;
    measurement.truncatedVertically = cut.top || cut.bottom;

    // Noise of the centre.
    const double z = measurement.centre.z();
    const double depthSigma = options.depthNoiseCoefficient * z * z;
    const double scale = options.centreNoiseScale;
    const double floor = options.minimumNoise;

    measurement.noise = scale * scale * surfaceSpread +
                        depthSigma * depthSigma * alongRay +
                        floor * floor * Eigen::Matrix3d::Identity();

    const double truncationVariance = options.truncationNoise * options.truncationNoise;
    if (measurement.truncatedHorizontally) {
        measurement.noise(0, 0) += truncationVariance;
    }
    if (measurement.truncatedVertically) {
        measurement.noise(1, 1) += truncationVariance;
    }

    measurement.valid = true;
    return measurement;
}

DepthMeasurementSource::DepthMeasurementSource(const DepthMeasurementOptions& options) :
    options_(options) {}

ObjectMeasurementList DepthMeasurementSource::measure(const ObjectFrameObservation& frame) const {
    const std::vector<project_filtering::Instance>& instances = frame.segmentation.instances;

    ObjectMeasurementList measurements(instances.size());
    for (std::size_t label = 1; label < instances.size(); ++label) {
        if (instances[label].isValid()) {
            measurements[label] = MeasureInstanceDepth(frame, static_cast<int>(label), options_);
        }
    }
    return measurements;
}

}  // namespace project_object
