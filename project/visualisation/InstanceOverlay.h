#ifndef INSTANCE_OVERLAY_H_
#define INSTANCE_OVERLAY_H_

#include "project/filtering/InstanceSegmentation.h"

#include <opencv2/core.hpp>

#include <string>
#include <vector>

/*
 * Drawing of segmented instances for viewer previews.
 *
 * All functions draw in the coordinates of InstanceSegmentation::labels,
 * i.e. original input-image pixels. Colours are OpenCV BGR.
 */

namespace project_visualisation {

// How to draw one instance.
struct InstanceAnnotation {
    // Instance label in the segmentation (index into instances).
    int label = 0;

    cv::Scalar color;

    // Tag drawn at the top-left corner of the instance box. Empty: no tag.
    std::string text;
};

struct OverlayStyle {
    // Opacity of the colour filled over the instance mask; 0 draws only the
    // outline.
    double fillOpacity = 0.0;

    int outlineThickness = 2;
};

// A colour from a fixed palette of distinct colours, chosen by a
// non-negative index such as a track ID or an instance label. The same index
// always gives the same colour; the palette repeats after 12 entries.
cv::Scalar PaletteColor(int index);

// COCO class name for a model class ID, e.g. "person" for 0, or
// "class <id>" for IDs outside the 80 COCO classes.
std::string ClassName(int classId);

// A 3-channel 8-bit copy of a grayscale or BGR image, safe to draw on.
cv::Mat ToBgr(const cv::Mat& image);

// Draws each annotated instance onto bgr: optional translucent fill of its
// mask, the mask outline, and the text tag. Tags larger than the image are
// left out. bgr must be CV_8UC3 and the size of segmentation.labels.
// Annotations whose label is not a valid instance are skipped.
void DrawInstances(cv::Mat& bgr,
                   const project_filtering::InstanceSegmentation& segmentation,
                   const std::vector<InstanceAnnotation>& annotations,
                   const OverlayStyle& style = OverlayStyle());

// Returns bgr with a dark strip of the given text added above it.
cv::Mat AddHeader(const cv::Mat& bgr, const std::string& text);

}  // namespace project_visualisation

#endif  /* INSTANCE_OVERLAY_H_ */
