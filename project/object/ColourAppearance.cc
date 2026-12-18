#include "project/object/ColourAppearance.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace project_object {

namespace {

// Eroded mask, or the mask itself when erosion leaves fewer than minPixels.
// Pixels outside the box count as background.
cv::Mat ErodeMask(const cv::Mat& mask, int erosionPixels, int minPixels) {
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

// HSV pixels of the box, or a single-channel V image for greyscale input.
// Empty for unsupported image types.
cv::Mat ColourPixels(const cv::Mat& image, const cv::Rect& box) {
    if (image.depth() != CV_8U) {
        return cv::Mat();
    }

    const cv::Mat crop = image(box);
    cv::Mat converted;

    switch (image.channels()) {
        case 1:
            return crop;
        case 3:
            cv::cvtColor(crop, converted, cv::COLOR_BGR2HSV);
            return converted;
        case 4: {
            cv::Mat bgr;
            cv::cvtColor(crop, bgr, cv::COLOR_BGRA2BGR);
            cv::cvtColor(bgr, converted, cv::COLOR_BGR2HSV);
            return converted;
        }
        default:
            return cv::Mat();
    }
}

int BinOf(int value, int range, int bins) {
    return std::min(bins - 1, value * bins / range);
}

}  // namespace

ColourHistogram ComputeColourHistogram(const ObjectFrameObservation& frame, int label,
                                       const ColourHistogramOptions& options) {
    const project_filtering::InstanceSegmentation& segmentation = frame.segmentation;

    const bool labelInRange =
        label > 0 && static_cast<std::size_t>(label) < segmentation.instances.size();
    if (!labelInRange || !segmentation.instances[label].isValid()) {
        throw std::invalid_argument("ComputeColourHistogram: label " + std::to_string(label) +
                                    " is not a valid instance of frame " +
                                    std::to_string(frame.frame));
    }

    // The image and the labels are both in input-image coordinates.
    if (frame.image.empty() || frame.image.size() != segmentation.labels.size()) {
        return ColourHistogram();
    }

    const cv::Rect box = segmentation.instances[label].box;
    const cv::Mat pixels = ColourPixels(frame.image, box);
    if (pixels.empty()) {
        return ColourHistogram();
    }

    const cv::Mat mask = segmentation.labels(box) == label;
    const cv::Mat eroded = ErodeMask(mask, options.erosionPixels, options.minPixels);

    const int maskPixels = cv::countNonZero(eroded);
    const double ratio = static_cast<double>(maskPixels) / std::max(1, options.maxSamples);
    const int step = std::max(1, static_cast<int>(std::ceil(std::sqrt(ratio))));

    const bool greyscale = pixels.channels() == 1;
    const int chromaticBins = options.hueBins * options.saturationBins;
    std::vector<double> counts(options.binCount(), 0.0);
    int sampled = 0;

    for (int y = 0; y < eroded.rows; y += step) {
        for (int x = 0; x < eroded.cols; x += step) {
            if (eroded.at<unsigned char>(y, x) == 0) {
                continue;
            }
            sampled += 1;

            if (greyscale) {
                const int value = pixels.at<unsigned char>(y, x);
                counts[chromaticBins + BinOf(value, 256, options.valueBins)] += 1.0;
                continue;
            }

            const cv::Vec3b hsv = pixels.at<cv::Vec3b>(y, x);
            const int hue = hsv[0];          // 0-179 in OpenCV
            const int saturation = hsv[1];
            const int value = hsv[2];

            const bool chromatic = saturation >= options.minSaturation &&
                                   value >= options.minValue;
            if (chromatic) {
                const int hueBin = BinOf(hue, 180, options.hueBins);
                const int saturationBin = BinOf(saturation, 256, options.saturationBins);
                counts[hueBin * options.saturationBins + saturationBin] += 1.0;
            } else {
                counts[chromaticBins + BinOf(value, 256, options.valueBins)] += 1.0;
            }
        }
    }

    if (sampled < options.minPixels) {
        return ColourHistogram();
    }

    ColourHistogram histogram(counts.size());
    for (std::size_t i = 0; i < counts.size(); ++i) {
        histogram[i] = static_cast<float>(counts[i] / sampled);
    }
    return histogram;
}

double BhattacharyyaDistance(const ColourHistogram& a, const ColourHistogram& b) {
    if (a.empty() || a.size() != b.size()) {
        throw std::invalid_argument("BhattacharyyaDistance needs two histograms of equal size");
    }

    double coefficient = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        coefficient += std::sqrt(static_cast<double>(a[i]) * b[i]);
    }
    return std::sqrt(std::max(0.0, 1.0 - coefficient));
}

void BlendHistogram(ColourHistogram& model, const ColourHistogram& observation, float weight) {
    if (observation.empty()) {
        return;
    }
    if (model.size() != observation.size()) {
        model = observation;
        return;
    }

    for (std::size_t i = 0; i < model.size(); ++i) {
        model[i] = (1.0f - weight) * model[i] + weight * observation[i];
    }
}

}  // namespace project_object
