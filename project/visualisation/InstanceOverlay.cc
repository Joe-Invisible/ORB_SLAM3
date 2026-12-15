#include "project/visualisation/InstanceOverlay.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <stdexcept>

namespace project_visualisation {

using project_filtering::InstanceSegmentation;

namespace {

constexpr int HeaderHeight = 30;
constexpr int TagFont = cv::FONT_HERSHEY_SIMPLEX;
constexpr double TagScale = 0.45;
constexpr int TagPadding = 3;

// The 80 COCO classes in YOLO model order.
const char* const CocoClassNames[] = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
};
constexpr int CocoClassCount = sizeof(CocoClassNames) / sizeof(CocoClassNames[0]);

// Distinct, saturated colours (BGR), readable on camera images.
const cv::Scalar Palette[] = {
    {232, 163, 0},     // blue
    {0, 160, 255},     // orange
    {80, 200, 40},     // green
    {200, 60, 220},    // magenta
    {255, 230, 0},     // cyan
    {0, 230, 255},     // yellow
    {160, 80, 40},     // dark blue
    {130, 130, 255},   // pink
    {40, 120, 0},      // dark green
    {255, 120, 170},   // violet
    {0, 90, 180},      // brown
    {200, 200, 200},   // light grey
};
constexpr int PaletteSize = sizeof(Palette) / sizeof(Palette[0]);

bool IsValidLabel(const InstanceSegmentation& segmentation, int label) {
    return label > 0 &&
           static_cast<std::size_t>(label) < segmentation.instances.size() &&
           segmentation.instances[label].isValid();
}

// Black text on light colours, white text on dark ones.
cv::Scalar TextColorOn(const cv::Scalar& background) {
    const double luminance =
        0.114 * background[0] + 0.587 * background[1] + 0.299 * background[2];
    return luminance > 140.0 ? cv::Scalar(0, 0, 0) : cv::Scalar(255, 255, 255);
}

void FillMask(cv::Mat& region, const cv::Mat& mask, const cv::Scalar& color, double opacity) {
    cv::Mat blended;
    cv::addWeighted(region, 1.0 - opacity, cv::Mat(region.size(), region.type(), color),
                    opacity, 0.0, blended);
    blended.copyTo(region, mask);
}

void DrawOutline(cv::Mat& bgr, const cv::Mat& mask, cv::Point offset,
                 const cv::Scalar& color, int thickness) {
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE, offset);
    cv::drawContours(bgr, contours, -1, color, thickness, cv::LINE_AA);
}

// Draws the tag just above the box, or inside its top edge when the box
// touches the top of the image. A tag larger than the image is skipped:
// clipped, it would be unreadable and cover the whole image.
void DrawTag(cv::Mat& bgr, const cv::Rect& box, const std::string& text,
             const cv::Scalar& color) {
    int baseline = 0;
    const cv::Size textSize = cv::getTextSize(text, TagFont, TagScale, 1, &baseline);
    const int tagHeight = textSize.height + baseline + 2 * TagPadding;
    const int tagWidth = textSize.width + 2 * TagPadding;

    if (tagWidth > bgr.cols || tagHeight > bgr.rows) {
        return;
    }

    int top = box.y - tagHeight;
    if (top < 0) {
        top = box.y;
    }
    const int left = std::max(0, std::min(box.x, bgr.cols - tagWidth));

    const cv::Rect tag = cv::Rect(left, top, tagWidth, tagHeight) & cv::Rect(0, 0, bgr.cols, bgr.rows);
    cv::rectangle(bgr, tag, color, cv::FILLED);

    const cv::Point origin(left + TagPadding, top + TagPadding + textSize.height);
    cv::putText(bgr, text, origin, TagFont, TagScale, TextColorOn(color), 1, cv::LINE_AA);
}

}  // namespace

cv::Scalar PaletteColor(int index) {
    if (index < 0) {
        index = -index;
    }
    return Palette[index % PaletteSize];
}

std::string ClassName(int classId) {
    if (classId >= 0 && classId < CocoClassCount) {
        return CocoClassNames[classId];
    }
    return "class " + std::to_string(classId);
}

cv::Mat ToBgr(const cv::Mat& image) {
    cv::Mat bgr;
    if (image.channels() == 1) {
        cv::cvtColor(image, bgr, cv::COLOR_GRAY2BGR);
    } else if (image.channels() == 4) {
        cv::cvtColor(image, bgr, cv::COLOR_BGRA2BGR);
    } else {
        bgr = image.clone();
    }

    if (bgr.depth() != CV_8U) {
        bgr.convertTo(bgr, CV_8U);
    }
    return bgr;
}

void DrawInstances(cv::Mat& bgr, const InstanceSegmentation& segmentation,
                   const std::vector<InstanceAnnotation>& annotations,
                   const OverlayStyle& style) {
    if (!segmentation.available()) {
        return;
    }
    if (bgr.type() != CV_8UC3 || bgr.size() != segmentation.labels.size()) {
        throw std::invalid_argument("DrawInstances: image must be CV_8UC3 and the size of the labels");
    }

    // Fills and outlines first, so no instance covers another one's tag.
    for (const InstanceAnnotation& annotation : annotations) {
        if (!IsValidLabel(segmentation, annotation.label)) {
            continue;
        }

        const cv::Rect box = segmentation.instances[annotation.label].box;
        const cv::Mat mask = segmentation.labels(box) == annotation.label;

        if (style.fillOpacity > 0.0) {
            cv::Mat region = bgr(box);
            FillMask(region, mask, annotation.color, style.fillOpacity);
        }
        DrawOutline(bgr, mask, box.tl(), annotation.color, style.outlineThickness);
    }

    for (const InstanceAnnotation& annotation : annotations) {
        if (!IsValidLabel(segmentation, annotation.label) || annotation.text.empty()) {
            continue;
        }
        DrawTag(bgr, segmentation.instances[annotation.label].box, annotation.text,
                annotation.color);
    }
}

cv::Mat AddHeader(const cv::Mat& bgr, const std::string& text) {
    cv::Mat withHeader;
    cv::copyMakeBorder(bgr, withHeader, HeaderHeight, 0, 0, 0, cv::BORDER_CONSTANT,
                       cv::Scalar::all(25));
    cv::putText(withHeader, text, {8, 20}, cv::FONT_HERSHEY_SIMPLEX, 0.47,
                cv::Scalar::all(240), 1, cv::LINE_AA);
    return withHeader;
}

}  // namespace project_visualisation
