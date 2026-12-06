#include "YoloPostprocess.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace project_filtering {
namespace detail {
namespace {

struct Detection {
    int anchor;
    int classId;
    float score;
    cv::Rect2f box;
};

// Match Python round() at exact half-integers (ties to even).
int RoundEven(double value) {
    const double lower = std::floor(value);
    const double fraction = value - lower;
    if (fraction == 0.5) {
        return static_cast<int>(lower) + (static_cast<int>(lower) % 2 != 0);
    }
    return static_cast<int>(std::floor(value + 0.5));
}

float IntersectionOverUnion(const cv::Rect2f& a, const cv::Rect2f& b) {
    const float intersection = (a & b).area();
    return intersection / (a.area() + b.area() - intersection + 1e-7f);
}

cv::Rect PrototypeContent(cv::Size prototypeSize, cv::Size imageSize) {
    const double gain = std::min(
        double(prototypeSize.width) / imageSize.width,
        double(prototypeSize.height) / imageSize.height);
    const double padX = (prototypeSize.width - RoundEven(imageSize.width * gain)) / 2.0;
    const double padY = (prototypeSize.height - RoundEven(imageSize.height * gain)) / 2.0;
    const int left = RoundEven(padX - 0.1);
    const int top = RoundEven(padY - 0.1);
    const int right = prototypeSize.width - RoundEven(padX + 0.1);
    const int bottom = prototypeSize.height - RoundEven(padY + 0.1);
    if (left >= right || top >= bottom) {
        throw std::invalid_argument("Image aspect ratio leaves no prototype mask pixels");
    }
    return cv::Rect(left, top, right - left, bottom - top);
}

}  // namespace

void ValidateYoloOptions(const YoloFilterOptions& options) {
    if (options.classes.empty() ||
        !std::isfinite(options.confidence) || options.confidence <= 0 || options.confidence > 1 ||
        !std::isfinite(options.nmsIou) || options.nmsIou < 0 || options.nmsIou > 1 ||
        options.dilationPixels < 0 || options.dilationPixels > 1024 ||
        options.maxDetections <= 0 || options.threads <= 0) {
        throw std::invalid_argument("Invalid YOLO classes/confidence/IoU/dilation/limits");
    }
    for (int classId : options.classes) {
        if (classId < 0) {
            throw std::invalid_argument("YOLO class IDs must be nonnegative");
        }
    }
}

cv::Mat LetterboxBgr(const cv::Mat& image, cv::Size inputSize) {
    if (image.empty() || image.type() != CV_8UC3 || inputSize.area() <= 0) {
        throw std::invalid_argument("YOLO requires a nonempty BGR8 input image");
    }
    const double gain = std::min(
        double(inputSize.width) / image.cols,
        double(inputSize.height) / image.rows);
    const cv::Size scaledSize(RoundEven(image.cols * gain), RoundEven(image.rows * gain));
    if (scaledSize.area() <= 0) {
        throw std::invalid_argument("Image aspect ratio cannot be letterboxed");
    }
    const int left = RoundEven((inputSize.width - scaledSize.width) / 2.0 - 0.1);
    const int top = RoundEven((inputSize.height - scaledSize.height) / 2.0 - 0.1);
    cv::Mat scaled;
    cv::resize(image, scaled, scaledSize, 0, 0, cv::INTER_LINEAR);
    cv::Mat padded(inputSize, CV_8UC3, cv::Scalar(114, 114, 114));
    scaled.copyTo(padded(cv::Rect(left, top, scaled.cols, scaled.rows)));
    return padded;
}

FilterResult DecodeYoloMask(const cv::Mat& predictions,
                           const cv::Mat& prototypes,
                           cv::Size prototypeSize,
                           cv::Size inputSize,
                           cv::Size imageSize,
                           const YoloFilterOptions& options) {
    ValidateYoloOptions(options);
    const int classCount = predictions.rows - 4 - prototypes.rows;
    if (predictions.type() != CV_32FC1 || prototypes.type() != CV_32FC1 ||
        classCount <= 0 || predictions.cols <= 0 || prototypes.rows <= 0 ||
        prototypeSize.area() <= 0 || prototypes.cols != prototypeSize.area() ||
        inputSize.area() <= 0 || imageSize.area() <= 0 ||
        !cv::checkRange(predictions) || !cv::checkRange(prototypes)) {
        throw std::invalid_argument("Unsupported or nonfinite YOLO segmentation tensors");
    }
    for (int classId : options.classes) {
        if (classId >= classCount) {
            throw std::invalid_argument("Requested class ID is absent from the model");
        }
    }

    std::vector<Detection> candidates;
    for (int anchor = 0; anchor < predictions.cols; ++anchor) {
        int bestClass = 0;
        float score = predictions.at<float>(4, anchor);
        for (int classId = 1; classId < classCount; ++classId) {
            const float candidateScore = predictions.at<float>(4 + classId, anchor);
            if (candidateScore > score) {
                bestClass = classId;
                score = candidateScore;
            }
        }
        if (score <= options.confidence ||
            std::find(options.classes.begin(), options.classes.end(), bestClass) == options.classes.end()) {
            continue;
        }
        const float width = predictions.at<float>(2, anchor);
        const float height = predictions.at<float>(3, anchor);
        if (width <= 0 || height <= 0) {
            continue;
        }
        const float left = predictions.at<float>(0, anchor) - width / 2;
        const float top = predictions.at<float>(1, anchor) - height / 2;
        candidates.push_back({anchor, bestClass, score, cv::Rect2f(left, top, width, height)});
    }
    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const Detection& a, const Detection& b) { return a.score > b.score; });

    std::vector<Detection> kept;
    for (const Detection& candidate : candidates) {
        bool suppressed = false;
        for (const Detection& previous : kept) {
            if (candidate.classId == previous.classId &&
                IntersectionOverUnion(candidate.box, previous.box) > options.nmsIou) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) {
            kept.push_back(candidate);
            if (static_cast<int>(kept.size()) == options.maxDetections) {
                break;
            }
        }
    }

    InstanceSegmentation seg(imageSize);

    cv::Mat unionMask = cv::Mat::zeros(imageSize, CV_8UC1);
    const cv::Rect content = PrototypeContent(prototypeSize, imageSize);
    const double gain = std::min(
        double(inputSize.width) / imageSize.width,
        double(inputSize.height) / imageSize.height);
    const int padX = RoundEven((inputSize.width - RoundEven(imageSize.width * gain)) / 2.0 - 0.1);
    const int padY = RoundEven((inputSize.height - RoundEven(imageSize.height * gain)) / 2.0 - 0.1);

    for (const Detection& detection : kept) {
        cv::Mat coefficients(1, prototypes.rows, CV_32F);
        for (int channel = 0; channel < prototypes.rows; ++channel) {
            coefficients.at<float>(0, channel) = predictions.at<float>(4 + classCount + channel, detection.anchor);
        }
        const cv::Mat flatLogits = coefficients * prototypes;
        const cv::Mat logits = flatLogits.reshape(1, prototypeSize.height);
        cv::Mat imageLogits;
        cv::resize(logits(content), imageLogits, imageSize, 0, 0, cv::INTER_LINEAR);

        // Match retina_masks: remove padding, upsample logits, threshold at 0,
        // then crop to the floating-point detection box in original pixels.
        const float x1 = std::max(0.0, std::min(double(imageSize.width), (detection.box.x - padX) / gain));
        const float y1 = std::max(0.0, std::min(double(imageSize.height), (detection.box.y - padY) / gain));
        const float x2 = std::max(0.0, std::min(double(imageSize.width), (detection.box.br().x - padX) / gain));
        const float y2 = std::max(0.0, std::min(double(imageSize.height), (detection.box.br().y - padY) / gain));
        const cv::Rect box(static_cast<int>(std::ceil(x1)), static_cast<int>(std::ceil(y1)),
                           static_cast<int>(std::ceil(x2)) - static_cast<int>(std::ceil(x1)),
                           static_cast<int>(std::ceil(y2)) - static_cast<int>(std::ceil(y1)));
        if (box.area() > 0) {
            cv::Mat positive;
            cv::compare(imageLogits(box), 0, positive, cv::CMP_GT);
            cv::bitwise_or(unionMask(box), positive, unionMask(box));
            
            // non-background pixels
            // detections are in descending score, so whichever
            // instanceId that writes first shall prevail.
            cv::Mat unclaimed;
            cv::compare(seg.labels(box), InstanceSegmentation::BackgroundLabel, unclaimed, cv::CMP_EQ);
            const cv::Mat owned = unclaimed & positive;

            seg.setNextInstanceLabel(box, owned, detection.classId, detection.score);

        }
    }
    if (options.dilationPixels > 0) {
        const int diameter = 2 * options.dilationPixels + 1;
        cv::dilate(unionMask, unionMask, cv::Mat::ones(diameter, diameter, CV_8UC1));
    }
    return {unionMask, std::move(seg)};
}

}  // namespace detail
}  // namespace project_filtering
